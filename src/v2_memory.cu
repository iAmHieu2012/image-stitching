/**
 * @file v2_memory.cu
 * @brief Phiên bản V2: Tối ưu phân cấp bộ nhớ (xây trên V1).
 *
 * Thay đổi so với V1 (một ý tưởng chính: khai thác shared / constant memory và truy cập coalesced):
 *   - Stage 1: Gaussian 5x5 tách thành 2 lần lọc 1D (separable: 25 -> 10 phép nhân / pixel);
 *              mỗi lần lọc nạp tile + halo vào shared memory; trọng số 1D nằm trong __constant__.
 *   - Stage 2: Sobel, Harris và NMS nạp tile + halo vào shared memory thay vì đọc lại global memory
 *              9 / 27 / 25 lần mỗi pixel.
 *   - Stage 3: 256 cặp mẫu BRIEF nằm trong __constant__ memory (mọi thread trong warp đọc cùng
 *              một phần tử -> broadcast).
 *   - Stage 6: block 32 x 8 để mỗi warp đọc/ghi trọn 32 pixel liên tiếp trên một hàng (coalesced).
 *   Stage 4, 5 và phần điều phối host giữ nguyên như V1.
 *
 * Tác giả: Group 18
 * Tham khảo: Slide CSC14120 Lecture 05-06 (CUDA Memories: shared memory, constant memory,
 *            tiled convolution, coalescing); HW3 (blur dùng shared + constant memory).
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
// STAGE 2: Harris (Sobel -> Response) + NMS (atomicAdd) ; Top-K trên CPU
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

// NMS trên tile (16 + 2r)^2 trong shared memory; gom keypoint bằng atomicAdd như V1
__global__ void nms_collect_kernel(
    const float* resp, int w, int h, int border, int r, float thresh,
    Keypoint* out, int* count, int capacity
) {
    extern __shared__ float s_resp[];
    const int T = BLOCK_2D + 2 * r;
    load_tile(resp, w, h, blockIdx.x * BLOCK_2D - r, blockIdx.y * BLOCK_2D - r, s_resp, T);
    __syncthreads();

    const int x = blockIdx.x * BLOCK_2D + threadIdx.x;
    const int y = blockIdx.y * BLOCK_2D + threadIdx.y;
    if (x < border || y < border || x >= w - border || y >= h - border) return;

    const int lx = threadIdx.x + r, ly = threadIdx.y + r;
    const float val = s_resp[ly * T + lx];
    if (val <= thresh) return;

    for (int dy = -r; dy <= r; ++dy) {
        for (int dx = -r; dx <= r; ++dx) {
            if (dx == 0 && dy == 0) continue;
            if (s_resp[(ly + dy) * T + (lx + dx)] >= val) return;
        }
    }

    const int slot = atomicAdd(count, 1);
    if (slot < capacity) {
        Keypoint kp;
        kp.x = static_cast<float>(x);
        kp.y = static_cast<float>(y);
        kp.response = val;
        kp.angle = 0.0f;
        out[slot] = kp;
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
// STAGE 4: Brute-force Hamming (1 thread / descriptor, __popc)
// ============================================================================

__device__ __forceinline__ int hamming256(const Descriptor& a, const Descriptor& b) {
    int d = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        d += __popc(a.bits[k] ^ b.bits[k]);
    }
    return d;
}

// Chiều A -> B: tìm láng giềng gần nhất + gần nhì, áp dụng Lowe's ratio test
__global__ void match_a_to_b_kernel(
    const Descriptor* dA, int nA, const Descriptor* dB, int nB,
    float ratio, int max_dist, int* best_idx, int* best_dist
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nA) return;

    const Descriptor a = dA[i];
    int best_d = 256, second_d = 256, best_j = -1;
    for (int j = 0; j < nB; ++j) {
        const int d = hamming256(a, dB[j]);
        if (d < best_d) {
            second_d = best_d;
            best_d = d;
            best_j = j;
        } else if (d < second_d) {
            second_d = d;
        }
    }

    const bool ok = best_j >= 0 && best_d <= max_dist &&
                    static_cast<float>(best_d) < ratio * static_cast<float>(second_d);
    best_idx[i] = ok ? best_j : -1;
    best_dist[i] = ok ? best_d : 256;
}

// Chiều B -> A: chỉ cần láng giềng gần nhất để kiểm tra chéo
__global__ void match_b_to_a_kernel(
    const Descriptor* dA, int nA, const Descriptor* dB, int nB, int* best_idx
) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= nB) return;

    const Descriptor b = dB[j];
    int best_d = 256, best_i = -1;
    for (int i = 0; i < nA; ++i) {
        const int d = hamming256(dA[i], b);
        if (d < best_d) {
            best_d = d;
            best_i = i;
        }
    }
    best_idx[j] = best_i;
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
    Keypoint* cand = nullptr;
    int* count = nullptr;
    int capacity = 0;
};

// Chạy Harris + NMS trên GPU, copy ứng viên về CPU và chọn Top-K giống V0.
void detect_keypoints_v2(
    const float* d_blur, int w, int h, const StitchParams& params,
    const DetectBuffers& buf, std::vector<Keypoint>& keypoints
) {
    const dim3 block(BLOCK_2D, BLOCK_2D);
    const dim3 grid = grid_2d(w, h);
    const int border = std::max(params.patch_radius + 1, 16);

    sobel_products_kernel<<<grid, block>>>(d_blur, buf.ix2, buf.iy2, buf.ixy, w, h);
    CHECK(cudaGetLastError());
    harris_response_kernel<<<grid, block>>>(buf.ix2, buf.iy2, buf.ixy, buf.resp, w, h, border, params.harris_k);
    CHECK(cudaGetLastError());

    CHECK(cudaMemset(buf.count, 0, sizeof(int)));
    const int nms_tile = BLOCK_2D + 2 * params.nms_radius;
    nms_collect_kernel<<<grid, block, nms_tile * nms_tile * sizeof(float)>>>(
        buf.resp, w, h, border, params.nms_radius, params.harris_thresh,
        buf.cand, buf.count, buf.capacity);
    CHECK(cudaGetLastError());

    int count = 0;
    CHECK(cudaMemcpy(&count, buf.count, sizeof(int), cudaMemcpyDeviceToHost));
    count = std::min(count, buf.capacity);

    keypoints.resize(count);
    if (count > 0) {
        CHECK(cudaMemcpy(keypoints.data(), buf.cand, count * sizeof(Keypoint), cudaMemcpyDeviceToHost));
    }

    // atomicAdd làm thứ tự ứng viên thay đổi giữa các lần chạy -> sắp lại theo thứ tự quét raster
    // (giống V0) rồi mới chọn Top-K để kết quả tất định và trùng V0.
    std::sort(keypoints.begin(), keypoints.end(), [](const Keypoint& a, const Keypoint& b) {
        return (a.y < b.y) || (a.y == b.y && a.x < b.x);
    });
    v0_select_top_k(keypoints, params.max_keypoints);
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
// HÀM GIAO DIỆN CHÍNH CỦA PHIÊN BẢN V2
// ============================================================================

Image stitch_v2(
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
        std::fprintf(stderr, "Error: V2 supports gaussian_radius <= %d and nms_radius <= %d\n",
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
    CHECK(cudaMalloc(&det.cand, det.capacity * sizeof(Keypoint)));
    CHECK(cudaMalloc(&det.count, sizeof(int)));
    CHECK(cudaMalloc(&d_kpA, K * sizeof(Keypoint)));
    CHECK(cudaMalloc(&d_kpB, K * sizeof(Keypoint)));
    CHECK(cudaMalloc(&d_descA, K * sizeof(Descriptor)));
    CHECK(cudaMalloc(&d_descB, K * sizeof(Descriptor)));
    CHECK(cudaMalloc(&d_a2b_idx, K * sizeof(int)));
    CHECK(cudaMalloc(&d_a2b_dist, K * sizeof(int)));
    CHECK(cudaMalloc(&d_b2a_idx, K * sizeof(int)));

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

    // ---------------- Stage 2: Harris + NMS (GPU) + Top-K (CPU) ----------------
    timer.Start();
    std::vector<Keypoint> kpA, kpB;
    detect_keypoints_v2(d_blurA, wA, hA, params, det, kpA);
    detect_keypoints_v2(d_blurB, wB, hB, params, det, kpB);
    const int nA = static_cast<int>(kpA.size());
    const int nB = static_cast<int>(kpB.size());
    if (nA > 0) CHECK(cudaMemcpy(d_kpA, kpA.data(), nA * sizeof(Keypoint), cudaMemcpyHostToDevice));
    if (nB > 0) CHECK(cudaMemcpy(d_kpB, kpB.data(), nB * sizeof(Keypoint), cudaMemcpyHostToDevice));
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

    // ---------------- Stage 4: Matching (GPU) + Cross-check (CPU) ----------------
    timer.Start();
    std::vector<Match> matches;
    if (nA > 0 && nB >= 2) {
        match_a_to_b_kernel<<<grid_1d(nA), BLOCK_1D>>>(
            d_descA, nA, d_descB, nB, params.ratio_thresh, params.max_hamming_dist, d_a2b_idx, d_a2b_dist);
        CHECK(cudaGetLastError());
        match_b_to_a_kernel<<<grid_1d(nB), BLOCK_1D>>>(d_descA, nA, d_descB, nB, d_b2a_idx);
        CHECK(cudaGetLastError());

        std::vector<int> a2b_idx(nA), a2b_dist(nA), b2a_idx(nB);
        CHECK(cudaMemcpy(a2b_idx.data(), d_a2b_idx, nA * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(a2b_dist.data(), d_a2b_dist, nA * sizeof(int), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(b2a_idx.data(), d_b2a_idx, nB * sizeof(int), cudaMemcpyDeviceToHost));

        for (int i = 0; i < nA; ++i) {
            const int j = a2b_idx[i];
            if (j >= 0 && b2a_idx[j] == i) {
                Match m;
                m.idxA = i;
                m.idxB = j;
                m.distance = a2b_dist[i];
                matches.push_back(m);
            }
        }
    }
    timer.Stop();
    timings.match_ms = timer.Elapsed();

    // ---------------- Stage 5: RANSAC (CPU, giống hệt V0) ----------------
    timer.Start();
    Homography best_H;
    int best_inliers = 0;
    v0_estimate_homography(kpA, kpB, matches, params, best_H, best_inliers);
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
    CHECK(cudaFree(det.cand));
    CHECK(cudaFree(det.count));
    CHECK(cudaFree(d_kpA));
    CHECK(cudaFree(d_kpB));
    CHECK(cudaFree(d_descA));
    CHECK(cudaFree(d_descB));
    CHECK(cudaFree(d_a2b_idx));
    CHECK(cudaFree(d_a2b_dist));
    CHECK(cudaFree(d_b2a_idx));

    stats.num_kp_A = nA;
    stats.num_kp_B = nB;
    stats.num_matches = static_cast<int>(matches.size());
    stats.num_inliers = best_inliers;
    stats.H = best_H;
    return pano;
}
