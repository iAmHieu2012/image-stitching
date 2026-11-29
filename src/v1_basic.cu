/**
 * @file v1_basic.cu
 * @brief Phiên bản V1: CUDA cơ bản (naive kernels, chỉ dùng global memory).
 *
 * Thread mapping (theo mục 7.2 báo cáo Midterm):
 *   - Stage 1: 1 thread / pixel (grayscale, Gaussian blur 2D 5x5 đọc thẳng global memory)
 *   - Stage 2: 1 thread / pixel (Sobel, Harris response, NMS); gom keypoint bằng atomicAdd;
 *              Top-K chạy trên CPU
 *   - Stage 3: 1 thread / keypoint (Intensity Centroid + Rotated BRIEF 256-bit)
 *   - Stage 4: 1 thread / descriptor (quét toàn bộ ảnh kia, Hamming bằng __popc), chạy 2 chiều
 *              A->B và B->A; cross-check trên CPU
 *   - Stage 5: CPU (RANSAC giống hệt V0)
 *   - Stage 6: 1 thread / pixel panorama (inverse warp + bilinear + feathering)
 *
 * Dữ liệu ảnh được copy lên GPU 1 lần ở đầu pipeline; giữa các stage chỉ copy các mảng nhỏ
 * (keypoint, chỉ số match) phục vụ phần chạy trên CPU.
 *
 * Tác giả: Group 18
 * Tham khảo: Slide CSC14120 (Lecture 01-05), cấu trúc kernel blur/grayscale từ HW1.
 */

#include "versions.h"
#include "v0_helpers.h"
#include "cuda_utils.cuh"

#include <algorithm>
#include <cmath>
#include <vector>

namespace {

constexpr int BLOCK_2D = 16;    // Block 16 x 16 cho các kernel theo pixel
constexpr int BLOCK_1D = 256;   // Block 256 thread cho các kernel theo keypoint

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

// Mỗi thread đọc (2r+1)^2 pixel lân cận trực tiếp từ global memory (chưa dùng shared memory)
__global__ void gaussian_blur_2d_kernel(
    const float* src, float* dst, int w, int h, const float* weights, int radius
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const int ksize = 2 * radius + 1;
    float acc = 0.0f;
    for (int dy = -radius; dy <= radius; ++dy) {
        const int sy = clampi(y + dy, 0, h - 1);
        const int ky = (dy + radius) * ksize;
        for (int dx = -radius; dx <= radius; ++dx) {
            const int sx = clampi(x + dx, 0, w - 1);
            acc += src[static_cast<size_t>(sy) * w + sx] * weights[ky + (dx + radius)];
        }
    }
    dst[static_cast<size_t>(y) * w + x] = acc;
}

// ============================================================================
// STAGE 2: Harris (Sobel -> Response) + NMS (atomicAdd) ; Top-K trên CPU
// ============================================================================

__global__ void sobel_products_kernel(
    const float* img, float* ix2, float* iy2, float* ixy, int w, int h
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const size_t idx = static_cast<size_t>(y) * w + x;
    if (x < 1 || y < 1 || x >= w - 1 || y >= h - 1) {
        ix2[idx] = 0.0f;
        iy2[idx] = 0.0f;
        ixy[idx] = 0.0f;
        return;
    }

    const float p00 = img[idx - w - 1], p01 = img[idx - w], p02 = img[idx - w + 1];
    const float p10 = img[idx - 1],                         p12 = img[idx + 1];
    const float p20 = img[idx + w - 1], p21 = img[idx + w], p22 = img[idx + w + 1];

    const float gx = (p02 + 2.0f * p12 + p22) - (p00 + 2.0f * p10 + p20);
    const float gy = (p20 + 2.0f * p21 + p22) - (p00 + 2.0f * p01 + p02);

    ix2[idx] = gx * gx;
    iy2[idx] = gy * gy;
    ixy[idx] = gx * gy;
}

__global__ void harris_response_kernel(
    const float* ix2, const float* iy2, const float* ixy, float* resp,
    int w, int h, int border, float k
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;

    const size_t idx = static_cast<size_t>(y) * w + x;
    if (x < border || y < border || x >= w - border || y >= h - border) {
        resp[idx] = 0.0f;
        return;
    }

    float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        const size_t row = static_cast<size_t>(y + dy) * w;
        for (int dx = -1; dx <= 1; ++dx) {
            const size_t j = row + (x + dx);
            sxx += ix2[j];
            syy += iy2[j];
            sxy += ixy[j];
        }
    }
    const float det = sxx * syy - sxy * sxy;
    const float trace = sxx + syy;
    resp[idx] = det - k * trace * trace;
}

// Mỗi thread kiểm tra 1 pixel có phải cực đại địa phương chặt trong cửa sổ (2r+1)^2 hay không.
// Số keypoint là biến động -> lấy vị trí ghi bằng atomicAdd trên một biến đếm toàn cục.
__global__ void nms_collect_kernel(
    const float* resp, int w, int h, int border, int r, float thresh,
    Keypoint* out, int* count, int capacity
) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x < border || y < border || x >= w - border || y >= h - border) return;

    const float val = resp[static_cast<size_t>(y) * w + x];
    if (val <= thresh) return;

    for (int dy = -r; dy <= r; ++dy) {
        const size_t row = static_cast<size_t>(y + dy) * w;
        for (int dx = -r; dx <= r; ++dx) {
            if (dx == 0 && dy == 0) continue;
            if (resp[row + (x + dx)] >= val) return;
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
    const float* img, int w, int h, const int8_t* pattern, int patch_radius,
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

    // Xoay 256 cặp điểm mẫu (đọc từ global memory) và so sánh độ sáng
    Descriptor d;
    for (int k = 0; k < 8; ++k) d.bits[k] = 0u;

    for (int b = 0; b < 256; ++b) {
        const float dx1 = pattern[b * 4 + 0], dy1 = pattern[b * 4 + 1];
        const float dx2 = pattern[b * 4 + 2], dy2 = pattern[b * 4 + 3];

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
void detect_keypoints_v1(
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
    nms_collect_kernel<<<grid, block>>>(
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

} // anonymous namespace

// ============================================================================
// HÀM GIAO DIỆN CHÍNH CỦA PHIÊN BẢN V1
// ============================================================================

Image stitch_v1(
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
    const int ksize = 2 * params.gaussian_radius + 1;
    const int K = params.max_keypoints;

    // ---------------- Cấp phát bộ nhớ device ----------------
    uint8_t *d_rgbA, *d_rgbB;
    float *d_grayA, *d_grayB, *d_blurA, *d_blurB, *d_gauss;
    int8_t* d_pattern;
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
    CHECK(cudaMalloc(&d_gauss, ksize * ksize * sizeof(float)));
    CHECK(cudaMalloc(&d_pattern, 256 * 4 * sizeof(int8_t)));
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
        const std::vector<float> gauss = v0_gaussian_kernel_2d(params.gaussian_radius, params.gaussian_sigma);
        CHECK(cudaMemcpy(d_gauss, gauss.data(), gauss.size() * sizeof(float), cudaMemcpyHostToDevice));

        rgb_to_gray_kernel<<<grid_2d(wA, hA), block2d>>>(d_rgbA, d_grayA, wA, hA);
        CHECK(cudaGetLastError());
        rgb_to_gray_kernel<<<grid_2d(wB, hB), block2d>>>(d_rgbB, d_grayB, wB, hB);
        CHECK(cudaGetLastError());
        gaussian_blur_2d_kernel<<<grid_2d(wA, hA), block2d>>>(d_grayA, d_blurA, wA, hA, d_gauss, params.gaussian_radius);
        CHECK(cudaGetLastError());
        gaussian_blur_2d_kernel<<<grid_2d(wB, hB), block2d>>>(d_grayB, d_blurB, wB, hB, d_gauss, params.gaussian_radius);
        CHECK(cudaGetLastError());
    }
    timer.Stop();
    timings.preprocess_ms = timer.Elapsed();

    // ---------------- Stage 2: Harris + NMS (GPU) + Top-K (CPU) ----------------
    timer.Start();
    std::vector<Keypoint> kpA, kpB;
    detect_keypoints_v1(d_blurA, wA, hA, params, det, kpA);
    detect_keypoints_v1(d_blurB, wB, hB, params, det, kpB);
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
        CHECK(cudaMemcpy(d_pattern, pattern.data(), pattern.size() * sizeof(int8_t), cudaMemcpyHostToDevice));
        if (nA > 0) {
            rbrief_kernel<<<grid_1d(nA), BLOCK_1D>>>(d_blurA, wA, hA, d_pattern, params.patch_radius, d_kpA, nA, d_descA);
            CHECK(cudaGetLastError());
        }
        if (nB > 0) {
            rbrief_kernel<<<grid_1d(nB), BLOCK_1D>>>(d_blurB, wB, hB, d_pattern, params.patch_radius, d_kpB, nB, d_descB);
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
        warp_blend_kernel<<<grid_2d(layout.out_w, layout.out_h), block2d>>>(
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
    CHECK(cudaFree(d_gauss));
    CHECK(cudaFree(d_pattern));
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
