/**
 * @file v0_helpers.h
 * @brief Khai báo các hàm CPU dùng chung (cài đặt trong v0_helpers.cpp, chép từ V0) để các phiên bản GPU (V1, V2, ...)
 *        dùng lại đúng cùng thuật toán và tham số, đảm bảo kết quả nhất quán với V0.
 *
 * Tác giả: Group 18
 */

#ifndef V0_HELPERS_H
#define V0_HELPERS_H

#include "common.h"

#include <cstdint>
#include <vector>

/**
 * @brief Bố cục khung ảnh Panorama: độ dời gốc tọa độ, kích thước đầu ra và ma trận H^{-1}.
 */
struct PanoLayout {
    int offset_x = 0;
    int offset_y = 0;
    int out_w = 1;
    int out_h = 1;
    Homography H_inv;   // Ma trận nghịch đảo (bằng ma trận đơn vị nếu H suy biến)
};

// Kernel Gaussian 2D (2r+1)x(2r+1), chuẩn hóa tổng = 1 (giống hệt V0)
std::vector<float> v0_gaussian_kernel_2d(int radius, float sigma);

// 256 cặp điểm BRIEF, xếp phẳng thành 256 x 4 số int8: (dx1, dy1, dx2, dy2)
std::vector<int8_t> v0_brief_pattern_flat(uint32_t seed);

// Sắp xếp giảm dần theo response và giữ Top-K (giống hệt V0).
// Lưu ý: đầu vào phải theo thứ tự quét raster (y, x) thì kết quả mới trùng V0.
void v0_select_top_k(std::vector<Keypoint>& keypoints, int max_keypoints);

// RANSAC + Normalized DLT + Refinement trên CPU (giống hệt V0)
void v0_estimate_homography(
    const std::vector<Keypoint>& kpA,
    const std::vector<Keypoint>& kpB,
    const std::vector<Match>& matches,
    const StitchParams& params,
    Homography& best_H,
    int& best_inliers
);

// Sinh trước ransac_iters bộ 4 chỉ số mẫu phân biệt (mảng iters x 4) bằng đúng RNG của V0
std::vector<int> v0_ransac_samples(int num_matches, const StitchParams& params);

// Bước refine của V0: giải lại DLT trên tập inlier của best_H (cập nhật best_H, best_inliers)
void v0_refine_homography(
    const std::vector<Keypoint>& kpA,
    const std::vector<Keypoint>& kpB,
    const std::vector<Match>& matches,
    const StitchParams& params,
    Homography& best_H,
    int& best_inliers
);

// Tính khung bao Panorama và H^{-1} (giống hệt V0)
PanoLayout v0_pano_layout(const Image& imgA, const Image& imgB, const Homography& H);

#endif // V0_HELPERS_H
