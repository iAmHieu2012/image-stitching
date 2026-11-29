/**
 * @file v3_parallel.cu
 * @brief Phiên bản V3: Thay đổi mẫu hình song song (xây trên V2).
 *
 * Thay đổi so với V2 (một ý tưởng chính: đưa các bước còn chạy trên CPU lên GPU bằng các
 * parallel pattern scan / radix sort / tiling / warp-level reduction):
 *   - Stage 2: NMS ghi cờ 0/1 cho mỗi pixel; danh sách keypoint ứng viên được nén bằng
 *              prefix-sum (scan) thay cho atomicAdd -> giữ đúng thứ tự quét raster như V0;
 *              Top-K chọn bằng radix sort (1 bit / lượt, rank tính từ scan) ngay trên GPU.
 *              Không còn copy ứng viên về CPU và sort bằng std::sort như V1/V2.
 *   - Stage 4: Tiled matching: mỗi block nạp lần lượt 256 descriptor của ảnh kia vào shared
 *              memory (giống tiled matrix multiplication); cross-check và nén danh sách match
 *              bằng scan đều chạy trên GPU.
 *   - Stage 5: RANSAC trên GPU, mỗi warp kiểm tra 1 giả thuyết; đếm inlier và tổng sai số bằng
 *              warp-shuffle reduction (__shfl_down_sync). Các bộ 4 mẫu sinh trên host bằng đúng
 *              RNG của V0; chọn giả thuyết tốt nhất + refine (vài trăm điểm) giữ trên CPU.
 *   Stage 1, 3, 6 giữ nguyên như V2.
 *
 * Tác giả: Group 18
 * Tham khảo: Slide CSC14120 Lecture 04 (reduction, __shfl_down_sync), Lecture 05 (tiled matrix
 *            multiplication), Lecture 08 (scan: work-efficient block scan + block sums),
 *            Lecture 09 (radix sort 1 bit / lượt dùng exclusive scan).
 */

#include "versions.h"
#include "v0_helpers.h"
#include "cuda_utils.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int BLOCK_2D = 16;    // Block 16 x 16 cho grayscale và các kernel Stage 2 (tile vuông)
constexpr int BLOCK_1D = 256;   // Block 256 thread cho các kernel theo keypoint
constexpr int TILE_W = 32;      // Block 32 x 8: mỗi warp phủ 32 pixel liên tiếp trên 1 hàng
constexpr int TILE_H = 8;
constexpr int MAX_GAUSS_RADIUS = 8;
constexpr int MAX_NMS_RADIUS = 4;

// Constant memory: dữ liệu nhỏ, chỉ đọc, mọi thread cùng đọc
__constant__ float c_gauss1d[2 * MAX_GAUSS_RADIUS + 1];   // Trọng số Gaussian 1D
__constant__ int8_t c_pattern[256 * 4];                    // 256 cặp BRIEF (dx1, dy1, dx2, dy2)

// Ma trận 3x3 dạng POD để truyền thẳng làm tham số kernel
struct Mat3 {
    double h[9];
};

__device__ __forceinline__ int clampi(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline dim3 grid_2d(int w, int h) {
    return dim3((w + BLOCK_2D - 1) / BLOCK_2D, (h + BLOCK_2D - 1) / BLOCK_2D);
}

inline dim3 grid_tile(int w, int h) {
    return dim3((w + TILE_W - 1) / TILE_W, (h + TILE_H - 1) / TILE_H);
}

inline int grid_1d(int n) {
    return (n + BLOCK_1D - 1) / BLOCK_1D;
}

// ============================================================================
// STAGE 1: Grayscale + Gaussian Blur 2D
// ============================================================================

__global__ void rgb_to_gray_kernel(const uint8_t* rgb, float* gray, int w, int h) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const size_t i = static_cast<size_t>(y) * w + x;
    const float r = static_cast<float>(rgb[i * 3 + 0]);
    const float g = static_cast<float>(rgb[i * 3 + 1]);
    const float b = static_cast<float>(rgb[i * 3 + 2]);
    gray[i] = 0.299f * r + 0.587f * g + 0.114f * b;
}

// Lọc 1D theo hàng. Block TILE_W x TILE_H; shared memory chứa TILE_H hàng, mỗi hàng
// TILE_W + 2r pixel (gồm halo r pixel hai bên). Biên ảnh xử lý bằng kẹp tọa độ như V0.
__global__ void blur_rows_kernel(const float* src, float* dst, int w, int h, int radius) {
    extern __shared__ float s_tile[];
    const int pitch = TILE_W + 2 * radius;
    const int x = blockIdx.x * TILE_W + threadIdx.x;
    const int y = blockIdx.y * TILE_H + threadIdx.y;
    const int sy = min(y, h - 1);

    float* row = s_tile + threadIdx.y * pitch;
    for (int i = threadIdx.x; i < pitch; i += TILE_W) {
        const int sx = clampi(blockIdx.x * TILE_W + i - radius, 0, w - 1);
        row[i] = src[static_cast<size_t>(sy) * w + sx];
    }
    __syncthreads();
    if (x >= w || y >= h) return;

    float acc = 0.0f;
    for (int k = 0; k <= 2 * radius; ++k) {
        acc += row[threadIdx.x + k] * c_gauss1d[k];
    }
    dst[static_cast<size_t>(y) * w + x] = acc;
}

// Lọc 1D theo cột. Shared memory chứa (TILE_H + 2r) hàng x TILE_W cột.
__global__ void blur_cols_kernel(const float* src, float* dst, int w, int h, int radius) {
    extern __shared__ float s_tile[];
    const int x = blockIdx.x * TILE_W + threadIdx.x;
    const int y = blockIdx.y * TILE_H + threadIdx.y;
    const int sx = min(x, w - 1);

    for (int i = threadIdx.y; i < TILE_H + 2 * radius; i += TILE_H) {
        const int sy = clampi(blockIdx.y * TILE_H + i - radius, 0, h - 1);
        s_tile[i * TILE_W + threadIdx.x] = src[static_cast<size_t>(sy) * w + sx];
    }
    __syncthreads();
    if (x >= w || y >= h) return;

    float acc = 0.0f;
    for (int k = 0; k <= 2 * radius; ++k) {
        acc += s_tile[(threadIdx.y + k) * TILE_W + threadIdx.x] * c_gauss1d[k];
    }
    dst[static_cast<size_t>(y) * w + x] = acc;
}

// ============================================================================
// STAGE 2: Harris (Sobel -> Response) + NMS (cờ) + nén bằng scan + Top-K bằng radix sort
// ============================================================================

// Nạp tile (BLOCK_2D + 2*halo)^2 của ảnh src (gốc tile tại (x0, y0)) vào shared memory.
// Pixel ngoài ảnh được gán 0 (chỉ thuộc vùng không được dùng tới).
__device__ __forceinline__ void load_tile(
    const float* src, int w, int h, int x0, int y0, float* tile, int tile_w
) {
    const int tid = threadIdx.y * BLOCK_2D + threadIdx.x;
    const int n = tile_w * tile_w;
    for (int i = tid; i < n; i += BLOCK_2D * BLOCK_2D) {
        const int gx = x0 + i % tile_w;
        const int gy = y0 + i / tile_w;
        tile[i] = (gx >= 0 && gx < w && gy >= 0 && gy < h) ? src[static_cast<size_t>(gy) * w + gx] : 0.0f;
    }
}

// Sobel 3x3: tile (16+2)^2 trong shared memory thay vì 8 lần đọc global memory / pixel
__global__ void sobel_products_kernel(
    const float* img, float* ix2, float* iy2, float* ixy, int w, int h
) {
    constexpr int T = BLOCK_2D + 2;
    __shared__ float s[T * T];
    load_tile(img, w, h, blockIdx.x * BLOCK_2D - 1, blockIdx.y * BLOCK_2D - 1, s, T);
    __syncthreads();

    const int x = blockIdx.x * BLOCK_2D + threadIdx.x;
    const int y = blockIdx.y * BLOCK_2D + threadIdx.y;
    if (x >= w || y >= h) return;

    const size_t idx = static_cast<size_t>(y) * w + x;
    if (x < 1 || y < 1 || x >= w - 1 || y >= h - 1) {
        ix2[idx] = 0.0f;
        iy2[idx] = 0.0f;
        ixy[idx] = 0.0f;
        return;
    }

    const int lx = threadIdx.x + 1, ly = threadIdx.y + 1;
    const float p00 = s[(ly - 1) * T + lx - 1], p01 = s[(ly - 1) * T + lx], p02 = s[(ly - 1) * T + lx + 1];
    const float p10 = s[ly * T + lx - 1],                                  p12 = s[ly * T + lx + 1];
    const float p20 = s[(ly + 1) * T + lx - 1], p21 = s[(ly + 1) * T + lx], p22 = s[(ly + 1) * T + lx + 1];

    const float gx = (p02 + 2.0f * p12 + p22) - (p00 + 2.0f * p10 + p20);
    const float gy = (p20 + 2.0f * p21 + p22) - (p00 + 2.0f * p01 + p02);

    ix2[idx] = gx * gx;
    iy2[idx] = gy * gy;
    ixy[idx] = gx * gy;
}

// Harris: 3 tile (16+2)^2 cho Ix^2, Iy^2, IxIy; cộng cửa sổ 3x3 ngay trên shared memory
__global__ void harris_response_kernel(
    const float* ix2, const float* iy2, const float* ixy, float* resp,
    int w, int h, int border, float k
) {
    constexpr int T = BLOCK_2D + 2;
    __shared__ float s_xx[T * T];
    __shared__ float s_yy[T * T];
    __shared__ float s_xy[T * T];
    const int x0 = blockIdx.x * BLOCK_2D - 1, y0 = blockIdx.y * BLOCK_2D - 1;
    load_tile(ix2, w, h, x0, y0, s_xx, T);
    load_tile(iy2, w, h, x0, y0, s_yy, T);
    load_tile(ixy, w, h, x0, y0, s_xy, T);
    __syncthreads();

    const int x = blockIdx.x * BLOCK_2D + threadIdx.x;
    const int y = blockIdx.y * BLOCK_2D + threadIdx.y;
    if (x >= w || y >= h) return;

    const size_t idx = static_cast<size_t>(y) * w + x;
    if (x < border || y < border || x >= w - border || y >= h - border) {
        resp[idx] = 0.0f;
        return;
    }

    float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        const int row = (threadIdx.y + 1 + dy) * T;
        for (int dx = -1; dx <= 1; ++dx) {
            const int j = row + (threadIdx.x + 1 + dx);
            sxx += s_xx[j];
            syy += s_yy[j];
            sxy += s_xy[j];
        }
    }
    const float det = sxx * syy - sxy * sxy;
    const float trace = sxx + syy;
    resp[idx] = det - k * trace * trace;
}

// NMS trên tile (16 + 2r)^2 trong shared memory. Thay vì atomicAdd, mỗi pixel ghi cờ 0/1
// vào flags; vị trí ghi keypoint được tính sau bằng prefix-sum.
__global__ void nms_flag_kernel(
    const float* resp, int w, int h, int border, int r, float thresh, int* flags
) {
    extern __shared__ float s_resp[];
    const int T = BLOCK_2D + 2 * r;
    load_tile(resp, w, h, blockIdx.x * BLOCK_2D - r, blockIdx.y * BLOCK_2D - r, s_resp, T);
    __syncthreads();

    const int x = blockIdx.x * BLOCK_2D + threadIdx.x;
    const int y = blockIdx.y * BLOCK_2D + threadIdx.y;
    if (x >= w || y >= h) return;

    int is_kp = 0;
    if (x >= border && y >= border && x < w - border && y < h - border) {
        const int lx = threadIdx.x + r, ly = threadIdx.y + r;
        const float val = s_resp[ly * T + lx];
        if (val > thresh) {
            is_kp = 1;
            for (int dy = -r; dy <= r && is_kp; ++dy) {
                for (int dx = -r; dx <= r; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    if (s_resp[(ly + dy) * T + (lx + dx)] >= val) {
                        is_kp = 0;
                        break;
                    }
                }
            }
        }
    }
    flags[static_cast<size_t>(y) * w + x] = is_kp;
}

// Stream compaction: pixel có cờ 1 ghi vào vị trí scan[i] - 1 (scan là inclusive scan của flags).
// Thứ tự kết quả trùng thứ tự quét raster -> tất định, giống V0.
// Đồng thời tạo khóa sắp xếp: response > ngưỡng > 0 nên bit pattern float so sánh được như số
// nguyên không dấu; đảo bit (~) để sắp TĂNG dần theo khóa = GIẢM dần theo response.
__global__ void scatter_candidates_kernel(
    const int* flags, const int* scan, const float* resp, int w, int n, int capacity,
    Keypoint* cand, uint32_t* keys, int* vals
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || flags[i] == 0) return;

    const int pos = scan[i] - 1;
    if (pos >= capacity) return;
    const float val = resp[i];
    Keypoint kp;
    kp.x = static_cast<float>(i % w);
    kp.y = static_cast<float>(i / w);
    kp.response = val;
    kp.angle = 0.0f;
    cand[pos] = kp;
    keys[pos] = ~__float_as_uint(val);
    vals[pos] = pos;
}

// Radix sort (Lecture 09): mỗi lượt xét 1 bit, sắp ổn định bằng counting sort với rank:
//   bit = 0: rank = i - onesBefore[i]
//   bit = 1: rank = nZeros + onesBefore[i]
// trong đó onesBefore là exclusive scan của bit (= inclusive scan - bit).
__global__ void extract_bit_kernel(const uint32_t* keys, int n, int bit, int* bits) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) bits[i] = (keys[i] >> bit) & 1u;
}

__global__ void radix_scatter_kernel(
    const uint32_t* keys_in, const int* vals_in, const int* bits, const int* scan, int n,
    uint32_t* keys_out, int* vals_out
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const int n_zeros = n - scan[n - 1];
    const int b = bits[i];
    const int ones_before = scan[i] - b;
    const int rank = b ? (n_zeros + ones_before) : (i - ones_before);
    keys_out[rank] = keys_in[i];
    vals_out[rank] = vals_in[i];
}

// Lấy K ứng viên đầu tiên sau khi sắp xếp
__global__ void gather_topk_kernel(const Keypoint* cand, const int* order, int k, Keypoint* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k) out[i] = cand[order[i]];
}

// ============================================================================
// SCAN (Lecture 08): work-efficient scan trong từng block + cộng block sums
// ============================================================================

constexpr int SCAN_THREADS = 512;
constexpr int SCAN_ELEMS = 2 * SCAN_THREADS;   // Mỗi block quét 1024 phần tử

// Inclusive scan dữ liệu của từng block trên shared memory (reduction + post-reduction),
// ghi tổng của block vào blk_sums (nếu khác NULL).
__global__ void scan_block_kernel(const int* in, int n, int* out, int* blk_sums) {
    __shared__ int s_data[SCAN_ELEMS];
    const int i1 = blockIdx.x * SCAN_ELEMS + threadIdx.x;
    const int i2 = i1 + SCAN_THREADS;
    s_data[threadIdx.x] = (i1 < n) ? in[i1] : 0;
    s_data[threadIdx.x + SCAN_THREADS] = (i2 < n) ? in[i2] : 0;
    __syncthreads();

    // Reduction phase
    for (int stride = 1; stride < SCAN_ELEMS; stride *= 2) {
        const int idx = (threadIdx.x + 1) * 2 * stride - 1;   // tránh warp divergence
        if (idx < SCAN_ELEMS) s_data[idx] += s_data[idx - stride];
        __syncthreads();
    }
    // Post-reduction phase
    for (int stride = SCAN_ELEMS / 4; stride > 0; stride /= 2) {
        const int idx = (threadIdx.x + 1) * 2 * stride - 1 + stride;
        if (idx < SCAN_ELEMS) s_data[idx] += s_data[idx - stride];
        __syncthreads();
    }

    if (i1 < n) out[i1] = s_data[threadIdx.x];
    if (i2 < n) out[i2] = s_data[threadIdx.x + SCAN_THREADS];
    if (blk_sums != nullptr && threadIdx.x == 0) blk_sums[blockIdx.x] = s_data[SCAN_ELEMS - 1];
}

// Block b (b >= 1) cộng tổng tích lũy của các block 0..b-1 vào kết quả scan cục bộ của nó
__global__ void add_block_sums_kernel(int* out, int n, const int* blk_sums_scan) {
    const int b = blockIdx.x + 1;
    const int add = blk_sums_scan[b - 1];
    for (int t = threadIdx.x; t < SCAN_ELEMS; t += blockDim.x) {
        const int i = b * SCAN_ELEMS + t;
        if (i < n) out[i] += add;
    }
}

// ============================================================================
// STAGE 3: Rotated BRIEF (1 thread / keypoint)
// ============================================================================

__global__ void rbrief_kernel(
    const float* img, int w, int h, int patch_radius,
    Keypoint* kps, int n, Descriptor* desc
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;

    const int cx = static_cast<int>(kps[i].x);
    const int cy = static_cast<int>(kps[i].y);
    const int r2 = patch_radius * patch_radius;

    // Góc hướng bằng Intensity Centroid
    float m10 = 0.0f, m01 = 0.0f;
    for (int dy = -patch_radius; dy <= patch_radius; ++dy) {
        const int py = clampi(cy + dy, 0, h - 1);
        for (int dx = -patch_radius; dx <= patch_radius; ++dx) {
            if (dx * dx + dy * dy <= r2) {
                const int px = clampi(cx + dx, 0, w - 1);
                const float v = img[static_cast<size_t>(py) * w + px];
                m10 += static_cast<float>(dx) * v;
                m01 += static_cast<float>(dy) * v;
            }
        }
    }
    const float angle = atan2f(m01, m10);
    kps[i].angle = angle;
    const float c = cosf(angle);
    const float s = sinf(angle);

    // Xoay 256 cặp điểm mẫu (đọc từ constant memory, broadcast cho cả warp) và so sánh độ sáng
    Descriptor d;
    for (int k = 0; k < 8; ++k) d.bits[k] = 0u;

    for (int b = 0; b < 256; ++b) {
        const float dx1 = c_pattern[b * 4 + 0], dy1 = c_pattern[b * 4 + 1];
        const float dx2 = c_pattern[b * 4 + 2], dy2 = c_pattern[b * 4 + 3];

        const int rx1 = static_cast<int>(roundf(dx1 * c - dy1 * s));
        const int ry1 = static_cast<int>(roundf(dx1 * s + dy1 * c));
        const int rx2 = static_cast<int>(roundf(dx2 * c - dy2 * s));
        const int ry2 = static_cast<int>(roundf(dx2 * s + dy2 * c));

        const int x1 = clampi(cx + rx1, 0, w - 1), y1 = clampi(cy + ry1, 0, h - 1);
        const int x2 = clampi(cx + rx2, 0, w - 1), y2 = clampi(cy + ry2, 0, h - 1);

        if (img[static_cast<size_t>(y1) * w + x1] < img[static_cast<size_t>(y2) * w + x2]) {
            d.bits[b >> 5] |= (1u << (b & 31));
        }
    }
    desc[i] = d;
}

// ============================================================================
// STAGE 4: Tiled brute-force Hamming (shared memory, __popc) + cross-check trên GPU
// ============================================================================

__device__ __forceinline__ int hamming256(const Descriptor& a, const Descriptor& b) {
    int d = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        d += __popc(a.bits[k] ^ b.bits[k]);
    }
    return d;
}

// Chiều Q -> T: mỗi thread giữ 1 descriptor truy vấn; block lần lượt nạp từng tile 256
// descriptor của tập T vào shared memory (giống tiled matrix multiplication), mọi thread
// trong block dùng chung tile đó. Thứ tự duyệt j giữ nguyên như V0 nên kết quả trùng V0.
// with_ratio = true : trả về láng giềng gần nhất nếu qua Lowe's ratio test (chiều A -> B)
// with_ratio = false: chỉ trả về láng giềng gần nhất (chiều B -> A để cross-check)
template <bool with_ratio>
__global__ void match_tiled_kernel(
    const Descriptor* dQ, int nQ, const Descriptor* dT, int nT,
    float ratio, int max_dist, int* best_idx, int* best_dist
) {
    __shared__ Descriptor s_tile[BLOCK_1D];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;

    Descriptor q;
    for (int k = 0; k < 8; ++k) q.bits[k] = 0u;
    if (i < nQ) q = dQ[i];

    int best_d = 256, second_d = 256, best_j = -1;
    for (int base = 0; base < nT; base += BLOCK_1D) {
        const int j = base + threadIdx.x;
        if (j < nT) s_tile[threadIdx.x] = dT[j];
        __syncthreads();

        const int len = min(BLOCK_1D, nT - base);
        if (i < nQ) {
            for (int t = 0; t < len; ++t) {
                const int d = hamming256(q, s_tile[t]);   // mọi thread đọc cùng s_tile[t] -> broadcast
                if (d < best_d) {
                    second_d = best_d;
                    best_d = d;
                    best_j = base + t;
                } else if (with_ratio && d < second_d) {
                    second_d = d;
                }
            }
        }
        __syncthreads();
    }
    if (i >= nQ) return;

    if (with_ratio) {
        const bool ok = best_j >= 0 && best_d <= max_dist &&
                        static_cast<float>(best_d) < ratio * static_cast<float>(second_d);
        best_idx[i] = ok ? best_j : -1;
        if (best_dist) best_dist[i] = ok ? best_d : 256;
    } else {
        best_idx[i] = best_j;
    }
}

// Cross-check: cặp (i, j) được giữ nếu j = A->B(i) và i = B->A(j)
__global__ void cross_check_flag_kernel(const int* a2b, const int* b2a, int nA, int* flags) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nA) return;
    const int j = a2b[i];
    flags[i] = (j >= 0 && b2a[j] == i) ? 1 : 0;
}

// Nén danh sách match bằng scan (giữ thứ tự i tăng dần như V0) và ghi luôn tọa độ 2 đầu
// của mỗi match cho RANSAC.
__global__ void scatter_matches_kernel(
    const int* flags, const int* scan, const int* a2b,
    const Keypoint* kpA, const Keypoint* kpB, int nA, float2* ptsA, float2* ptsB
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nA || flags[i] == 0) return;
    const int pos = scan[i] - 1;
    const int j = a2b[i];
    ptsA[pos] = make_float2(kpA[i].x, kpA[i].y);
    ptsB[pos] = make_float2(kpB[j].x, kpB[j].y);
}

// ============================================================================
// STAGE 5: RANSAC trên GPU (1 warp / giả thuyết, warp-shuffle reduction)
// ============================================================================

constexpr int RANSAC_BLOCK = 128;   // 4 warp / block

// Giải hệ 8x8 bằng khử Gauss có chọn trụ (giống solve_linear_8x8 của V0)
__device__ bool solve_linear_8x8_dev(double A[8][9], double x[8]) {
    for (int col = 0; col < 8; ++col) {
        int pivot_row = col;
        double max_val = fabs(A[col][col]);
        for (int row = col + 1; row < 8; ++row) {
            const double v = fabs(A[row][col]);
            if (v > max_val) {
                max_val = v;
                pivot_row = row;
            }
        }
        if (max_val < 1e-11) return false;
        if (pivot_row != col) {
            for (int k = col; k <= 8; ++k) {
                const double t = A[col][k];
                A[col][k] = A[pivot_row][k];
                A[pivot_row][k] = t;
            }
        }
        const double pivot = A[col][col];
        for (int row = col + 1; row < 8; ++row) {
            const double factor = A[row][col] / pivot;
            for (int k = col; k <= 8; ++k) A[row][k] -= factor * A[col][k];
        }
    }
    for (int row = 7; row >= 0; --row) {
        double sum = A[row][8];
        for (int col = row + 1; col < 8; ++col) sum -= A[row][col] * x[col];
        x[row] = sum / A[row][row];
    }
    return true;
}

// Normalized DLT từ 4 cặp điểm (giống compute_normalized_dlt_homography của V0 với N = 4)
__device__ bool dlt_4pt_dev(const float2* ptsA, const float2* ptsB, const int* s, double H[9]) {
    double mxA = 0.0, myA = 0.0, mxB = 0.0, myB = 0.0;
    for (int k = 0; k < 4; ++k) {
        mxA += ptsA[s[k]].x; myA += ptsA[s[k]].y;
        mxB += ptsB[s[k]].x; myB += ptsB[s[k]].y;
    }
    mxA /= 4; myA /= 4; mxB /= 4; myB /= 4;

    double dA = 0.0, dB = 0.0;
    for (int k = 0; k < 4; ++k) {
        const double dxA = ptsA[s[k]].x - mxA, dyA = ptsA[s[k]].y - myA;
        const double dxB = ptsB[s[k]].x - mxB, dyB = ptsB[s[k]].y - myB;
        dA += sqrt(dxA * dxA + dyA * dyA);
        dB += sqrt(dxB * dxB + dyB * dyB);
    }
    dA /= 4; dB /= 4;
    if (dA < 1e-6 || dB < 1e-6) return false;
    const double sA = sqrt(2.0) / dA, sB = sqrt(2.0) / dB;

    double ATA[8][9];
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 9; ++j) ATA[i][j] = 0.0;

    for (int k = 0; k < 4; ++k) {
        const double uA = (ptsA[s[k]].x - mxA) * sA, vA = (ptsA[s[k]].y - myA) * sA;
        const double uB = (ptsB[s[k]].x - mxB) * sB, vB = (ptsB[s[k]].y - myB) * sB;
        const double r1[8] = { uB, vB, 1.0, 0.0, 0.0, 0.0, -uA * uB, -uA * vB };
        const double r2[8] = { 0.0, 0.0, 0.0, uB, vB, 1.0, -vA * uB, -vA * vB };
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) ATA[i][j] += r1[i] * r1[j] + r2[i] * r2[j];
            ATA[i][8] += r1[i] * uA + r2[i] * vA;
        }
    }

    double h[8];
    if (!solve_linear_8x8_dev(ATA, h)) return false;
    const double Hn[9] = { h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0 };

    // H = T_A^{-1} * Hn * T_B
    const double TB[9] = { sB, 0.0, -sB * mxB, 0.0, sB, -sB * myB, 0.0, 0.0, 1.0 };
    const double TAi[9] = { 1.0 / sA, 0.0, mxA, 0.0, 1.0 / sA, myA, 0.0, 0.0, 1.0 };
    double tmp[9];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            tmp[r * 3 + c] = Hn[r * 3 + 0] * TB[c] + Hn[r * 3 + 1] * TB[3 + c] + Hn[r * 3 + 2] * TB[6 + c];
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            H[r * 3 + c] = TAi[r * 3 + 0] * tmp[c] + TAi[r * 3 + 1] * tmp[3 + c] + TAi[r * 3 + 2] * tmp[6 + c];

    if (fabs(H[8]) < 1e-12) return false;
    const double inv_h8 = 1.0 / H[8];
    for (int i = 0; i < 9; ++i) H[i] *= inv_h8;
    return true;
}

// Mỗi warp xử lý 1 giả thuyết: cả 32 lane cùng giải DLT (cùng dữ liệu nên không phân kỳ),
// sau đó mỗi lane đếm inlier trên M/32 match, cuối cùng cộng dồn bằng __shfl_down_sync.
__global__ void ransac_kernel(
    const float2* ptsA, const float2* ptsB, int M, const int* samples, int iters, double thresh2,
    int* out_count, double* out_err, double* out_H
) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    if (warp >= iters) return;   // cả warp cùng thoát (điều kiện giống nhau trong warp)

    double H[9];
    if (!dlt_4pt_dev(ptsA, ptsB, samples + warp * 4, H)) {
        if (lane == 0) out_count[warp] = -1;   // giả thuyết suy biến, bị bỏ qua như V0
        return;
    }

    int count = 0;
    double err = 0.0;
    for (int i = lane; i < M; i += 32) {
        const double bx = ptsB[i].x, by = ptsB[i].y;
        const double w = H[6] * bx + H[7] * by + H[8];
        if (w <= 1e-5) continue;
        const double inv_w = 1.0 / w;
        const double dx = (H[0] * bx + H[1] * by + H[2]) * inv_w - ptsA[i].x;
        const double dy = (H[3] * bx + H[4] * by + H[5]) * inv_w - ptsA[i].y;
        const double d2 = dx * dx + dy * dy;
        if (d2 < thresh2) {
            ++count;
            err += d2;
        }
    }

    // Warp-level reduction (Lecture 04)
    for (int offset = 16; offset > 0; offset >>= 1) {
        count += __shfl_down_sync(0xffffffffu, count, offset);
        err += __shfl_down_sync(0xffffffffu, err, offset);
    }
    if (lane == 0) {
        out_count[warp] = count;
        out_err[warp] = err;
        for (int k = 0; k < 9; ++k) out_H[warp * 9 + k] = H[k];
    }
}

// ============================================================================
// STAGE 6: Inverse Warping + Bilinear + Feathering (1 thread / pixel đầu ra)
// ============================================================================

__device__ __forceinline__ void sample_bilinear(
    const uint8_t* img, int w, int h, float u, float v, float out[3]
) {
    const int x0 = static_cast<int>(floorf(u));
    const int y0 = static_cast<int>(floorf(v));
    const int x1 = min(x0 + 1, w - 1);
    const int y1 = min(y0 + 1, h - 1);

    const float ax = u - static_cast<float>(x0);
    const float ay = v - static_cast<float>(y0);
    const float w00 = (1.0f - ax) * (1.0f - ay);
    const float w10 = ax * (1.0f - ay);
    const float w01 = (1.0f - ax) * ay;
    const float w11 = ax * ay;

    const uint8_t* p00 = img + (static_cast<size_t>(y0) * w + x0) * 3;
    const uint8_t* p10 = img + (static_cast<size_t>(y0) * w + x1) * 3;
    const uint8_t* p01 = img + (static_cast<size_t>(y1) * w + x0) * 3;
    const uint8_t* p11 = img + (static_cast<size_t>(y1) * w + x1) * 3;

    for (int c = 0; c < 3; ++c) {
        out[c] = w00 * p00[c] + w10 * p10[c] + w01 * p01[c] + w11 * p11[c];
    }
}

__global__ void warp_blend_kernel(
    const uint8_t* A, int wA, int hA,
    const uint8_t* B, int wB, int hB,
    Mat3 Hinv, int offset_x, int offset_y,
    uint8_t* pano, int out_w, int out_h
) {
    const int x_out = blockIdx.x * blockDim.x + threadIdx.x;
    const int y_out = blockIdx.y * blockDim.y + threadIdx.y;
    if (x_out >= out_w || y_out >= out_h) return;

    const int xA = x_out + offset_x;
    const int yA = y_out + offset_y;
    const bool in_A = (yA >= 0 && yA < hA && xA >= 0 && xA < wA);

    const float wB_max = static_cast<float>(wB - 1);
    const float hB_max = static_cast<float>(hB - 1);

    bool in_B = false;
    float uB = 0.0f, vB = 0.0f;
    const double denom = Hinv.h[6] * xA + Hinv.h[7] * yA + Hinv.h[8];
    if (denom > 1e-5) {
        const double inv_d = 1.0 / denom;
        uB = static_cast<float>((Hinv.h[0] * xA + Hinv.h[1] * yA + Hinv.h[2]) * inv_d);
        vB = static_cast<float>((Hinv.h[3] * xA + Hinv.h[4] * yA + Hinv.h[5]) * inv_d);
        in_B = (uB >= 0.0f && uB <= wB_max && vB >= 0.0f && vB <= hB_max);
    }

    uint8_t* dst = pano + (static_cast<size_t>(y_out) * out_w + x_out) * 3;

    if (in_A && in_B) {
        const float fx = static_cast<float>(xA), fy = static_cast<float>(yA);
        const float dist_A = fminf(fminf(fx, static_cast<float>(wA - 1) - fx),
                                   fminf(fy, static_cast<float>(hA - 1) - fy));
        const float dist_B = fminf(fminf(uB, wB_max - uB), fminf(vB, hB_max - vB));
        const float alpha = (dist_A + dist_B > 1e-5f) ? (dist_A / (dist_A + dist_B)) : 0.5f;

        float rgbB[3];
        sample_bilinear(B, wB, hB, uB, vB, rgbB);
        const uint8_t* rgbA = A + (static_cast<size_t>(yA) * wA + xA) * 3;
        for (int c = 0; c < 3; ++c) {
            const float blended = alpha * static_cast<float>(rgbA[c]) + (1.0f - alpha) * rgbB[c];
            dst[c] = static_cast<uint8_t>(clampi(static_cast<int>(roundf(blended)), 0, 255));
        }
    } else if (in_A) {
        const uint8_t* rgbA = A + (static_cast<size_t>(yA) * wA + xA) * 3;
        dst[0] = rgbA[0];
        dst[1] = rgbA[1];
        dst[2] = rgbA[2];
    } else if (in_B) {
        float rgbB[3];
        sample_bilinear(B, wB, hB, uB, vB, rgbB);
        for (int c = 0; c < 3; ++c) {
            dst[c] = static_cast<uint8_t>(clampi(static_cast<int>(roundf(rgbB[c])), 0, 255));
        }
    } else {
        dst[0] = 0;
        dst[1] = 0;
        dst[2] = 0;
    }
}

// ============================================================================
// HOST: điều phối Stage 2 cho 1 ảnh
// ============================================================================

struct DetectBuffers {
    float* ix2 = nullptr;
    float* iy2 = nullptr;
    float* ixy = nullptr;
    float* resp = nullptr;
    int* flags = nullptr;        // Cờ 0/1 (NMS, cross-check) hoặc bit của radix sort
    int* scan = nullptr;         // Kết quả inclusive scan
    int* scan_work = nullptr;    // Bộ nhớ block sums cho scan nhiều tầng
    Keypoint* cand = nullptr;    // Ứng viên keypoint sau khi nén
    uint32_t* keys[2] = {nullptr, nullptr};   // Khóa radix sort (ping-pong)
    int* vals[2] = {nullptr, nullptr};        // Chỉ số ứng viên đi kèm khóa
    int capacity = 0;
};

// Số phần tử block sums cần cho scan n phần tử (tổng các tầng)
size_t scan_workspace_size(size_t n) {
    size_t total = 0;
    while (n > static_cast<size_t>(SCAN_ELEMS)) {
        n = (n + SCAN_ELEMS - 1) / SCAN_ELEMS;
        total += n;
    }
    return total + 1;
}

// Inclusive scan toàn mảng trên GPU: scan từng block -> scan (đệ quy) mảng block sums -> cộng bù.
// Cho phép d_in == d_out (mỗi block nạp hết dữ liệu của mình vào shared memory trước khi ghi).
void scan_inclusive(const int* d_in, int* d_out, int n, int* d_work) {
    if (n <= 0) return;
    const int nb = (n + SCAN_ELEMS - 1) / SCAN_ELEMS;
    int* sums = (nb > 1) ? d_work : nullptr;
    scan_block_kernel<<<nb, SCAN_THREADS>>>(d_in, n, d_out, sums);
    CHECK(cudaGetLastError());
    if (nb > 1) {
        scan_inclusive(sums, sums, nb, d_work + nb);
        add_block_sums_kernel<<<nb - 1, SCAN_THREADS>>>(d_out, n, sums);
        CHECK(cudaGetLastError());
    }
}

// Harris + NMS + nén bằng scan + Top-K bằng radix sort, toàn bộ trên GPU.
// Ghi tối đa K keypoint vào d_kp_out và trả về số keypoint. Chỉ copy về host đúng 1 số nguyên
// (số ứng viên) để biết kích thước cho các kernel sau.
int detect_keypoints_v3(
    const float* d_blur, int w, int h, const StitchParams& params,
    const DetectBuffers& buf, Keypoint* d_kp_out
) {
    const dim3 block(BLOCK_2D, BLOCK_2D);
    const dim3 grid = grid_2d(w, h);
    const int border = std::max(params.patch_radius + 1, 16);
    const int n = w * h;

    sobel_products_kernel<<<grid, block>>>(d_blur, buf.ix2, buf.iy2, buf.ixy, w, h);
    CHECK(cudaGetLastError());
    harris_response_kernel<<<grid, block>>>(buf.ix2, buf.iy2, buf.ixy, buf.resp, w, h, border, params.harris_k);
    CHECK(cudaGetLastError());

    const int nms_tile = BLOCK_2D + 2 * params.nms_radius;
    nms_flag_kernel<<<grid, block, nms_tile * nms_tile * sizeof(float)>>>(
        buf.resp, w, h, border, params.nms_radius, params.harris_thresh, buf.flags);
    CHECK(cudaGetLastError());

    // Stream compaction bằng scan
    scan_inclusive(buf.flags, buf.scan, n, buf.scan_work);
    int count = 0;
    CHECK(cudaMemcpy(&count, buf.scan + (n - 1), sizeof(int), cudaMemcpyDeviceToHost));
    count = std::min(count, buf.capacity);
    if (count == 0) return 0;

    scatter_candidates_kernel<<<grid_1d(n), BLOCK_1D>>>(
        buf.flags, buf.scan, buf.resp, w, n, buf.capacity, buf.cand, buf.keys[0], buf.vals[0]);
    CHECK(cudaGetLastError());

    // Radix sort 32 bit (LSD, ổn định): sắp tăng dần theo khóa = giảm dần theo response;
    // các ứng viên bằng response giữ thứ tự raster.
    int cur = 0;
    for (int bit = 0; bit < 32; ++bit) {
        extract_bit_kernel<<<grid_1d(count), BLOCK_1D>>>(buf.keys[cur], count, bit, buf.flags);
        CHECK(cudaGetLastError());
        scan_inclusive(buf.flags, buf.scan, count, buf.scan_work);
        radix_scatter_kernel<<<grid_1d(count), BLOCK_1D>>>(
            buf.keys[cur], buf.vals[cur], buf.flags, buf.scan, count, buf.keys[1 - cur], buf.vals[1 - cur]);
        CHECK(cudaGetLastError());
        cur = 1 - cur;
    }

    const int k = std::min(count, params.max_keypoints);
    gather_topk_kernel<<<grid_1d(k), BLOCK_1D>>>(buf.cand, buf.vals[cur], k, d_kp_out);
    CHECK(cudaGetLastError());
    return k;
}

// Kernel Gaussian 1D chuẩn hóa tổng = 1. Tích ngoài g * g^T đúng bằng kernel 2D của V0
// (vì exp(-(x^2+y^2)/2s^2) = exp(-x^2/2s^2) * exp(-y^2/2s^2)), chỉ khác sai số làm tròn float.
std::vector<float> make_gaussian_kernel_1d(int radius, float sigma) {
    std::vector<float> g(2 * radius + 1);
    const float inv_2sigma2 = 1.0f / (2.0f * sigma * sigma);
    float sum = 0.0f;
    for (int d = -radius; d <= radius; ++d) {
        g[d + radius] = std::exp(-static_cast<float>(d * d) * inv_2sigma2);
        sum += g[d + radius];
    }
    for (float& v : g) v /= sum;
    return g;
}

} // anonymous namespace

// ============================================================================
// HÀM GIAO DIỆN CHÍNH CỦA PHIÊN BẢN V3
// ============================================================================

Image stitch_v3(
    const Image& imgA,
    const Image& imgB,
    const StitchParams& params,
    StageTimings& timings,
    StitchStats& stats
) {
    GpuTimer total_timer;
    GpuTimer timer;
    total_timer.Start();

    const int wA = imgA.width, hA = imgA.height;
    const int wB = imgB.width, hB = imgB.height;
    const size_t nPixA = static_cast<size_t>(wA) * hA;
    const size_t nPixB = static_cast<size_t>(wB) * hB;
    const size_t nPixMax = std::max(nPixA, nPixB);
    const int R = params.gaussian_radius;
    if (R > MAX_GAUSS_RADIUS || params.nms_radius > MAX_NMS_RADIUS) {
        std::fprintf(stderr, "Error: V3 supports gaussian_radius <= %d and nms_radius <= %d\n",
                     MAX_GAUSS_RADIUS, MAX_NMS_RADIUS);
        std::exit(EXIT_FAILURE);
    }
    const int K = params.max_keypoints;

    // ---------------- Cấp phát bộ nhớ device ----------------
    uint8_t *d_rgbA, *d_rgbB;
    float *d_grayA, *d_grayB, *d_blurA, *d_blurB, *d_tmp;
    Keypoint *d_kpA, *d_kpB;
    Descriptor *d_descA, *d_descB;
    int *d_a2b_idx, *d_a2b_dist, *d_b2a_idx;
    float2 *d_ptsA, *d_ptsB;
    int *d_samples, *d_rcount;
    double *d_rerr, *d_rH;
    const int iters = params.ransac_iters;
    DetectBuffers det;
    // Hai cực đại chặt trong cửa sổ 5x5 phải cách nhau >= 3 px -> số ứng viên <= (w/3+1)*(h/3+1)
    det.capacity = static_cast<int>((std::max(wA, wB) / 3 + 1) * (std::max(hA, hB) / 3 + 1));

    CHECK(cudaMalloc(&d_rgbA, nPixA * 3));
    CHECK(cudaMalloc(&d_rgbB, nPixB * 3));
    CHECK(cudaMalloc(&d_grayA, nPixA * sizeof(float)));
    CHECK(cudaMalloc(&d_grayB, nPixB * sizeof(float)));
    CHECK(cudaMalloc(&d_blurA, nPixA * sizeof(float)));
    CHECK(cudaMalloc(&d_blurB, nPixB * sizeof(float)));
    CHECK(cudaMalloc(&d_tmp, nPixMax * sizeof(float)));   // Kết quả trung gian sau lần lọc theo hàng
    CHECK(cudaMalloc(&det.ix2, nPixMax * sizeof(float)));
    CHECK(cudaMalloc(&det.iy2, nPixMax * sizeof(float)));
    CHECK(cudaMalloc(&det.ixy, nPixMax * sizeof(float)));
    CHECK(cudaMalloc(&det.resp, nPixMax * sizeof(float)));
    CHECK(cudaMalloc(&det.flags, nPixMax * sizeof(int)));
    CHECK(cudaMalloc(&det.scan, nPixMax * sizeof(int)));
    CHECK(cudaMalloc(&det.scan_work, scan_workspace_size(nPixMax) * sizeof(int)));
    CHECK(cudaMalloc(&det.cand, det.capacity * sizeof(Keypoint)));
    for (int b = 0; b < 2; ++b) {
        CHECK(cudaMalloc(&det.keys[b], det.capacity * sizeof(uint32_t)));
        CHECK(cudaMalloc(&det.vals[b], det.capacity * sizeof(int)));
    }
    CHECK(cudaMalloc(&d_kpA, K * sizeof(Keypoint)));
    CHECK(cudaMalloc(&d_kpB, K * sizeof(Keypoint)));
    CHECK(cudaMalloc(&d_descA, K * sizeof(Descriptor)));
    CHECK(cudaMalloc(&d_descB, K * sizeof(Descriptor)));
    CHECK(cudaMalloc(&d_a2b_idx, K * sizeof(int)));
    CHECK(cudaMalloc(&d_a2b_dist, K * sizeof(int)));
    CHECK(cudaMalloc(&d_b2a_idx, K * sizeof(int)));
    CHECK(cudaMalloc(&d_ptsA, K * sizeof(float2)));
    CHECK(cudaMalloc(&d_ptsB, K * sizeof(float2)));
    CHECK(cudaMalloc(&d_samples, iters * 4 * sizeof(int)));
    CHECK(cudaMalloc(&d_rcount, iters * sizeof(int)));
    CHECK(cudaMalloc(&d_rerr, iters * sizeof(double)));
    CHECK(cudaMalloc(&d_rH, iters * 9 * sizeof(double)));

    // ---------------- Host -> Device: 2 ảnh đầu vào ----------------
    timer.Start();
    CHECK(cudaMemcpy(d_rgbA, imgA.data, nPixA * 3, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_rgbB, imgB.data, nPixB * 3, cudaMemcpyHostToDevice));
    timer.Stop();
    timings.h2d_ms = timer.Elapsed();

    const dim3 block2d(BLOCK_2D, BLOCK_2D);

    // ---------------- Stage 1: Grayscale + Gaussian Blur ----------------
    timer.Start();
    {
        const std::vector<float> g1 = make_gaussian_kernel_1d(R, params.gaussian_sigma);
        CHECK(cudaMemcpyToSymbol(c_gauss1d, g1.data(), g1.size() * sizeof(float)));

        rgb_to_gray_kernel<<<grid_2d(wA, hA), block2d>>>(d_rgbA, d_grayA, wA, hA);
        CHECK(cudaGetLastError());
        rgb_to_gray_kernel<<<grid_2d(wB, hB), block2d>>>(d_rgbB, d_grayB, wB, hB);
        CHECK(cudaGetLastError());

        const dim3 tile_block(TILE_W, TILE_H);
        const size_t sh_rows = TILE_H * (TILE_W + 2 * R) * sizeof(float);
        const size_t sh_cols = (TILE_H + 2 * R) * TILE_W * sizeof(float);
        blur_rows_kernel<<<grid_tile(wA, hA), tile_block, sh_rows>>>(d_grayA, d_tmp, wA, hA, R);
        CHECK(cudaGetLastError());
        blur_cols_kernel<<<grid_tile(wA, hA), tile_block, sh_cols>>>(d_tmp, d_blurA, wA, hA, R);
        CHECK(cudaGetLastError());
        blur_rows_kernel<<<grid_tile(wB, hB), tile_block, sh_rows>>>(d_grayB, d_tmp, wB, hB, R);
        CHECK(cudaGetLastError());
        blur_cols_kernel<<<grid_tile(wB, hB), tile_block, sh_cols>>>(d_tmp, d_blurB, wB, hB, R);
        CHECK(cudaGetLastError());
    }
    timer.Stop();
    timings.preprocess_ms = timer.Elapsed();

    // ---------------- Stage 2: Harris + NMS + Scan compaction + Radix Top-K (GPU) ----------------
    timer.Start();
    const int nA = detect_keypoints_v3(d_blurA, wA, hA, params, det, d_kpA);
    const int nB = detect_keypoints_v3(d_blurB, wB, hB, params, det, d_kpB);
    timer.Stop();
    timings.detect_ms = timer.Elapsed();

    // ---------------- Stage 3: Rotated BRIEF ----------------
    timer.Start();
    {
        const std::vector<int8_t> pattern = v0_brief_pattern_flat(params.random_seed);
        CHECK(cudaMemcpyToSymbol(c_pattern, pattern.data(), pattern.size() * sizeof(int8_t)));
        if (nA > 0) {
            rbrief_kernel<<<grid_1d(nA), BLOCK_1D>>>(d_blurA, wA, hA, params.patch_radius, d_kpA, nA, d_descA);
            CHECK(cudaGetLastError());
        }
        if (nB > 0) {
            rbrief_kernel<<<grid_1d(nB), BLOCK_1D>>>(d_blurB, wB, hB, params.patch_radius, d_kpB, nB, d_descB);
            CHECK(cudaGetLastError());
        }
    }
    timer.Stop();
    timings.describe_ms = timer.Elapsed();

    // ---------------- Stage 4: Tiled matching + Cross-check + Compaction (GPU) ----------------
    timer.Start();
    int M = 0;   // Số cặp match
    if (nA > 0 && nB >= 2) {
        match_tiled_kernel<true><<<grid_1d(nA), BLOCK_1D>>>(
            d_descA, nA, d_descB, nB, params.ratio_thresh, params.max_hamming_dist, d_a2b_idx, d_a2b_dist);
        CHECK(cudaGetLastError());
        match_tiled_kernel<false><<<grid_1d(nB), BLOCK_1D>>>(
            d_descB, nB, d_descA, nA, 0.0f, 0, d_b2a_idx, nullptr);
        CHECK(cudaGetLastError());

        cross_check_flag_kernel<<<grid_1d(nA), BLOCK_1D>>>(d_a2b_idx, d_b2a_idx, nA, det.flags);
        CHECK(cudaGetLastError());
        scan_inclusive(det.flags, det.scan, nA, det.scan_work);
        CHECK(cudaMemcpy(&M, det.scan + (nA - 1), sizeof(int), cudaMemcpyDeviceToHost));
        scatter_matches_kernel<<<grid_1d(nA), BLOCK_1D>>>(
            det.flags, det.scan, d_a2b_idx, d_kpA, d_kpB, nA, d_ptsA, d_ptsB);
        CHECK(cudaGetLastError());
    }
    timer.Stop();
    timings.match_ms = timer.Elapsed();

    // ---------------- Stage 5: RANSAC (GPU: 1 warp / giả thuyết) + chọn & refine (CPU) ----------------
    timer.Start();
    Homography best_H;
    int best_inliers = 0;
    if (M >= 4) {
        // Dãy mẫu sinh bằng đúng RNG của V0 -> mỗi giả thuyết trùng với vòng lặp tương ứng của V0
        const std::vector<int> samples = v0_ransac_samples(M, params);
        CHECK(cudaMemcpy(d_samples, samples.data(), samples.size() * sizeof(int), cudaMemcpyHostToDevice));

        const double thresh2 = static_cast<double>(params.ransac_thresh) * params.ransac_thresh;
        const int n_threads = iters * 32;
        ransac_kernel<<<(n_threads + RANSAC_BLOCK - 1) / RANSAC_BLOCK, RANSAC_BLOCK>>>(
            d_ptsA, d_ptsB, M, d_samples, iters, thresh2, d_rcount, d_rerr, d_rH);
        CHECK(cudaGetLastError());

        std::vector<int> counts(iters);
        std::vector<double> errs(iters);
        CHECK(cudaMemcpy(counts.data(), d_rcount, iters * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(errs.data(), d_rerr, iters * sizeof(double), cudaMemcpyDeviceToHost));

        // Chọn giả thuyết theo đúng luật cập nhật tuần tự của V0
        int best_it = -1;
        double best_err = 1e300;
        for (int it = 0; it < iters; ++it) {
            const int c = counts[it];
            if (c < 0) continue;
            if (c > best_inliers || (c == best_inliers && c > 0 && errs[it] < best_err)) {
                best_inliers = c;
                best_err = errs[it];
                best_it = it;
            }
        }

        if (best_it >= 0) {
            CHECK(cudaMemcpy(best_H.h, d_rH + best_it * 9, 9 * sizeof(double), cudaMemcpyDeviceToHost));

            // Refine trên CPU bằng đúng hàm của V0 (chỉ M <= K điểm)
            std::vector<float2> ptsA(M), ptsB(M);
            CHECK(cudaMemcpy(ptsA.data(), d_ptsA, M * sizeof(float2), cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(ptsB.data(), d_ptsB, M * sizeof(float2), cudaMemcpyDeviceToHost));
            std::vector<Keypoint> kA(M), kB(M);
            std::vector<Match> mm(M);
            for (int i = 0; i < M; ++i) {
                kA[i].x = ptsA[i].x; kA[i].y = ptsA[i].y;
                kB[i].x = ptsB[i].x; kB[i].y = ptsB[i].y;
                mm[i].idxA = i;
                mm[i].idxB = i;
            }
            v0_refine_homography(kA, kB, mm, params, best_H, best_inliers);
        }
    }
    timer.Stop();
    timings.homography_ms = timer.Elapsed();

    // ---------------- Stage 6: Warping & Blending ----------------
    timer.Start();
    const PanoLayout layout = v0_pano_layout(imgA, imgB, best_H);
    const size_t pano_bytes = static_cast<size_t>(layout.out_w) * layout.out_h * 3;
    uint8_t* d_pano = nullptr;
    CHECK(cudaMalloc(&d_pano, pano_bytes));
    {
        Mat3 Hinv;
        for (int i = 0; i < 9; ++i) Hinv.h[i] = layout.H_inv.h[i];
        // Block 32 x 8: mỗi warp xử lý 32 pixel liên tiếp trên cùng 1 hàng panorama -> đọc ảnh A
        // và ghi panorama thành các đoạn liên tục 96 byte (V1 dùng 16 x 16: mỗi warp 2 đoạn 48 byte)
        warp_blend_kernel<<<grid_tile(layout.out_w, layout.out_h), dim3(TILE_W, TILE_H)>>>(
            d_rgbA, wA, hA, d_rgbB, wB, hB, Hinv,
            layout.offset_x, layout.offset_y, d_pano, layout.out_w, layout.out_h);
        CHECK(cudaGetLastError());
    }
    timer.Stop();
    timings.warp_blend_ms = timer.Elapsed();

    // ---------------- Device -> Host: ảnh panorama ----------------
    Image pano = Image::allocate(layout.out_w, layout.out_h, 3);
    timer.Start();
    CHECK(cudaMemcpy(pano.data, d_pano, pano_bytes, cudaMemcpyDeviceToHost));
    timer.Stop();
    timings.d2h_ms = timer.Elapsed();

    total_timer.Stop();
    timings.total_ms = total_timer.Elapsed();

    // ---------------- Giải phóng bộ nhớ ----------------
    CHECK(cudaFree(d_pano));
    CHECK(cudaFree(d_rgbA));
    CHECK(cudaFree(d_rgbB));
    CHECK(cudaFree(d_grayA));
    CHECK(cudaFree(d_grayB));
    CHECK(cudaFree(d_blurA));
    CHECK(cudaFree(d_blurB));
    CHECK(cudaFree(d_tmp));
    CHECK(cudaFree(det.ix2));
    CHECK(cudaFree(det.iy2));
    CHECK(cudaFree(det.ixy));
    CHECK(cudaFree(det.resp));
    CHECK(cudaFree(det.flags));
    CHECK(cudaFree(det.scan));
    CHECK(cudaFree(det.scan_work));
    CHECK(cudaFree(det.cand));
    for (int b = 0; b < 2; ++b) {
        CHECK(cudaFree(det.keys[b]));
        CHECK(cudaFree(det.vals[b]));
    }
    CHECK(cudaFree(d_kpA));
    CHECK(cudaFree(d_kpB));
    CHECK(cudaFree(d_descA));
    CHECK(cudaFree(d_descB));
    CHECK(cudaFree(d_a2b_idx));
    CHECK(cudaFree(d_a2b_dist));
    CHECK(cudaFree(d_b2a_idx));
    CHECK(cudaFree(d_ptsA));
    CHECK(cudaFree(d_ptsB));
    CHECK(cudaFree(d_samples));
    CHECK(cudaFree(d_rcount));
    CHECK(cudaFree(d_rerr));
    CHECK(cudaFree(d_rH));

    stats.num_kp_A = nA;
    stats.num_kp_B = nB;
    stats.num_matches = M;
    stats.num_inliers = best_inliers;
    stats.H = best_H;
    return pano;
}
