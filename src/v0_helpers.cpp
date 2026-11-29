/**
 * @file v0_helpers.cpp
 * @brief Bản sao các hàm CPU của V0 (v0_sequential.cpp) để các phiên bản GPU (V1, V2, V3, ...)
 *        dùng lại đúng cùng thuật toán và tham số. File v0_sequential.cpp (baseline đã nộp ở
 *        Midterm) được giữ nguyên, không chỉnh sửa.
 *
 * Nội dung được chép nguyên từ v0_sequential.cpp; chỉ tách thêm thành hàm riêng:
 *   - select_top_k            (bước 2.4 của detect_harris_keypoints)
 *   - generate_ransac_samples (vòng chọn 4 mẫu của estimate_homography_ransac, cùng RNG/seed)
 *   - refine_homography_on_inliers (bước refine cuối của estimate_homography_ransac)
 *   - compute_pano_layout     (phần tính khung bao đầu warp_and_blend)
 *
 * Tác giả: Group 18
 */

#include "v0_helpers.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {

// Kẹp giá trị chỉ số v nằm trong đoạn [lo, hi] để xử lý biên ảnh an toàn
inline int clamp_idx(int v, int lo, int hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

/**
 * @brief Tạo ma trận nhân lọc (kernel) Gaussian 2D kích thước (2*radius + 1) x (2*radius + 1),
 *        chuẩn hóa sao cho tổng các trọng số bằng 1.0f.
 */
std::vector<float> make_gaussian_kernel_2d(int radius, float sigma) {
    const int ksize = 2 * radius + 1;
    std::vector<float> kernel(ksize * ksize);
    float sum = 0.0f;
    const float inv_2sigma2 = 1.0f / (2.0f * sigma * sigma);

    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            float val = std::exp(-static_cast<float>(dx * dx + dy * dy) * inv_2sigma2);
            kernel[(dy + radius) * ksize + (dx + radius)] = val;
            sum += val;
        }
    }
    for (float& v : kernel) {
        v /= sum;
    }
    return kernel;
}

/**
 * @brief Sắp xếp giảm dần theo độ phản hồi R và chỉ giữ lại tối đa Top-K keypoints mạnh nhất.
 */
void select_top_k(std::vector<Keypoint>& keypoints, int max_keypoints) {
    if (static_cast<int>(keypoints.size()) > max_keypoints) {
        std::partial_sort(
            keypoints.begin(),
            keypoints.begin() + max_keypoints,
            keypoints.end(),
            [](const Keypoint& a, const Keypoint& b) {
                return a.response > b.response;
            }
        );
        keypoints.resize(max_keypoints);
    } else {
        std::sort(
            keypoints.begin(),
            keypoints.end(),
            [](const Keypoint& a, const Keypoint& b) {
                return a.response > b.response;
            }
        );
    }
}

struct BriefPair {
    int8_t dx1, dy1;
    int8_t dx2, dy2;
};

/**
 * @brief Khởi tạo cố định 256 cặp tọa độ lấy mẫu trong [-10, 10] x [-10, 10] bằng seed cố định.
 *        Khi xoay theo bất kỳ góc theta nào, tọa độ sau xoay vẫn nằm gọn trong bán kính 15 (patch 31x31).
 */
std::vector<BriefPair> generate_brief_pattern(uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 4.5f);
    std::vector<BriefPair> pattern(256);

    for (int i = 0; i < 256; ++i) {
        auto sample_coord = [&]() -> int8_t {
            int v = static_cast<int>(std::round(dist(rng)));
            return static_cast<int8_t>(clamp_idx(v, -10, 10));
        };
        pattern[i].dx1 = sample_coord();
        pattern[i].dy1 = sample_coord();
        pattern[i].dx2 = sample_coord();
        pattern[i].dy2 = sample_coord();
        if (pattern[i].dx1 == pattern[i].dx2 && pattern[i].dy1 == pattern[i].dy2) {
            pattern[i].dx2 = static_cast<int8_t>((pattern[i].dx1 < 10) ? (pattern[i].dx1 + 1) : (pattern[i].dx1 - 1));
        }
    }
    return pattern;
}

/**
 * @brief Giải hệ phương trình tuyến tính 8 ẩn (ma trận mở rộng 8x9) bằng phương pháp
 *        Khử Gauss có chọn phần tử trụ lớn nhất theo cột (Partial Pivoting).
 */
bool solve_linear_8x8(double A[8][9], double x_out[8]) {
    for (int col = 0; col < 8; ++col) {
        // Tìm hàng có trị tuyệt đối lớn nhất ở cột `col` làm phần tử trụ (pivot)
        int pivot_row = col;
        double max_val = std::fabs(A[col][col]);
        for (int row = col + 1; row < 8; ++row) {
            const double v = std::fabs(A[row][col]);
            if (v > max_val) {
                max_val = v;
                pivot_row = row;
            }
        }

        if (max_val < 1e-11) {
            return false; // Ma trận suy biến (4 điểm thẳng hàng hoặc trùng nhau)
        }

        if (pivot_row != col) {
            for (int k = col; k <= 8; ++k) {
                std::swap(A[col][k], A[pivot_row][k]);
            }
        }

        // Khử xuôi các hàng bên dưới hàng trụ
        const double pivot = A[col][col];
        for (int row = col + 1; row < 8; ++row) {
            const double factor = A[row][col] / pivot;
            for (int k = col; k <= 8; ++k) {
                A[row][k] -= factor * A[col][k];
            }
        }
    }

    // Thế ngược từ hàng 7 về hàng 0 để tìm nghiệm x_out[0..7]
    for (int row = 7; row >= 0; --row) {
        double sum = A[row][8];
        for (int col = row + 1; col < 8; ++col) {
            sum -= A[row][col] * x_out[col];
        }
        x_out[row] = sum / A[row][row];
    }
    return true;
}

/**
 * @brief Ước lượng ma trận Homography 3x3 H (ánh xạ p_A ~ H * p_B) từ N >= 4 cặp điểm tương ứng
 *        bằng phương pháp Chuẩn hóa Hartley (Hartley Normalization) kết hợp hệ phương trình chuẩn DLT.
 */
bool compute_normalized_dlt_homography(
    const std::vector<Keypoint>& kpA,
    const std::vector<Keypoint>& kpB,
    const std::vector<Match>& matches,
    const int* sample_indices,
    int num_samples,
    Homography& H_out
) {
    if (num_samples < 4) return false;

    // 1. Tính tọa độ trọng tâm của tập điểm trên ảnh A và ảnh B
    double mean_xA = 0.0, mean_yA = 0.0;
    double mean_xB = 0.0, mean_yB = 0.0;
    for (int k = 0; k < num_samples; ++k) {
        const Match& m = matches[sample_indices[k]];
        mean_xA += kpA[m.idxA].x;
        mean_yA += kpA[m.idxA].y;
        mean_xB += kpB[m.idxB].x;
        mean_yB += kpB[m.idxB].y;
    }
    mean_xA /= num_samples;
    mean_yA /= num_samples;
    mean_xB /= num_samples;
    mean_yB /= num_samples;

    // 2. Tính khoảng cách trung bình từ các điểm tới trọng tâm để co giãn về sqrt(2)
    double dist_A = 0.0, dist_B = 0.0;
    for (int k = 0; k < num_samples; ++k) {
        const Match& m = matches[sample_indices[k]];
        const double dxA = kpA[m.idxA].x - mean_xA;
        const double dyA = kpA[m.idxA].y - mean_yA;
        const double dxB = kpB[m.idxB].x - mean_xB;
        const double dyB = kpB[m.idxB].y - mean_yB;
        dist_A += std::sqrt(dxA * dxA + dyA * dyA);
        dist_B += std::sqrt(dxB * dxB + dyB * dyB);
    }
    dist_A /= num_samples;
    dist_B /= num_samples;

    if (dist_A < 1e-6 || dist_B < 1e-6) {
        return false;
    }

    const double scale_A = std::sqrt(2.0) / dist_A;
    const double scale_B = std::sqrt(2.0) / dist_B;

    // 3. Lập hệ phương trình chuẩn bình phương tối thiểu (A^T * A) * h = A^T * b cho 8 ẩn (cố định h_8 = 1)
    double ATA[8][9] = {{0.0}};

    for (int k = 0; k < num_samples; ++k) {
        const Match& m = matches[sample_indices[k]];
        const double uA = (kpA[m.idxA].x - mean_xA) * scale_A;
        const double vA = (kpA[m.idxA].y - mean_yA) * scale_A;
        const double uB = (kpB[m.idxB].x - mean_xB) * scale_B;
        const double vB = (kpB[m.idxB].y - mean_yB) * scale_B;

        // Phương trình ngang: [ uB, vB, 1,  0,  0, 0, -uA*uB, -uA*vB ] * h = uA
        const double r1[8] = { uB, vB, 1.0, 0.0, 0.0, 0.0, -uA * uB, -uA * vB };
        const double b1 = uA;

        // Phương trình dọc:   [  0,  0, 0, uB, vB, 1, -vA*uB, -vA*vB ] * h = vA
        const double r2[8] = { 0.0, 0.0, 0.0, uB, vB, 1.0, -vA * uB, -vA * vB };
        const double b2 = vA;

        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                ATA[i][j] += r1[i] * r1[j] + r2[i] * r2[j];
            }
            ATA[i][8] += r1[i] * b1 + r2[i] * b2;
        }
    }

    double h_norm[8];
    if (!solve_linear_8x8(ATA, h_norm)) {
        return false;
    }

    const double Hn[9] = {
        h_norm[0], h_norm[1], h_norm[2],
        h_norm[3], h_norm[4], h_norm[5],
        h_norm[6], h_norm[7], 1.0
    };

    // 4. Khử chuẩn hóa (Denormalization): H = T_A^{-1} * Hn * T_B
    const double TB[9] = {
        scale_B, 0.0, -scale_B * mean_xB,
        0.0, scale_B, -scale_B * mean_yB,
        0.0, 0.0, 1.0
    };
    const double TA_inv[9] = {
        1.0 / scale_A, 0.0, mean_xA,
        0.0, 1.0 / scale_A, mean_yA,
        0.0, 0.0, 1.0
    };

    double temp[9] = {0.0};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            temp[r * 3 + c] = Hn[r * 3 + 0] * TB[0 * 3 + c] +
                              Hn[r * 3 + 1] * TB[1 * 3 + c] +
                              Hn[r * 3 + 2] * TB[2 * 3 + c];
        }
    }

    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            H_out.h[r * 3 + c] = TA_inv[r * 3 + 0] * temp[0 * 3 + c] +
                                 TA_inv[r * 3 + 1] * temp[1 * 3 + c] +
                                 TA_inv[r * 3 + 2] * temp[2 * 3 + c];
        }
    }

    if (std::fabs(H_out.h[8]) < 1e-12) {
        return false;
    }
    // Chuẩn hóa lại ma trận sao cho phần tử cuối H[2][2] (tức h[8]) = 1.0
    const double inv_h8 = 1.0 / H_out.h[8];
    for (int i = 0; i < 9; ++i) {
        H_out.h[i] *= inv_h8;
    }
    return true;
}

/**
 * @brief Sinh trước toàn bộ các bộ 4 chỉ số mẫu (phân biệt) cho RANSAC bằng seed cố định.
 *        Trả về mảng ransac_iters x 4 phần tử. Các phiên bản GPU dùng lại đúng hàm này
 *        để có cùng dãy mẫu với V0.
 */
std::vector<int> generate_ransac_samples(int num_matches, const StitchParams& params) {
    std::vector<int> samples(static_cast<size_t>(params.ransac_iters) * 4);
    std::mt19937 rng(params.random_seed);
    std::uniform_int_distribution<int> uni(0, num_matches - 1);

    for (int iter = 0; iter < params.ransac_iters; ++iter) {
        int* sample = samples.data() + static_cast<size_t>(iter) * 4;
        for (int s = 0; s < 4; ++s) {
            bool unique = false;
            while (!unique) {
                sample[s] = uni(rng);
                unique = true;
                for (int prev = 0; prev < s; ++prev) {
                    if (sample[prev] == sample[s]) {
                        unique = false;
                        break;
                    }
                }
            }
        }
    }
    return samples;
}

void refine_homography_on_inliers(
    const std::vector<Keypoint>& kpA,
    const std::vector<Keypoint>& kpB,
    const std::vector<Match>& matches,
    const StitchParams& params,
    Homography& best_H,
    int& best_inliers
);

/**
 * @brief Tìm ma trận Homography tốt nhất bằng thuật toán RANSAC và tinh chỉnh lại trên tập Inliers.
 */
void estimate_homography_ransac(
    const std::vector<Keypoint>& kpA,
    const std::vector<Keypoint>& kpB,
    const std::vector<Match>& matches,
    const StitchParams& params,
    Homography& best_H,
    int& best_inliers
) {
    best_H = Homography{};
    best_inliers = 0;

    const int num_matches = static_cast<int>(matches.size());
    if (num_matches < 4) {
        return;
    }

    // Chọn ngẫu nhiên 4 chỉ số cặp điểm phân biệt cho mỗi vòng lặp (sinh trước bằng seed cố định)
    const std::vector<int> samples = generate_ransac_samples(num_matches, params);

    const double thresh2 = static_cast<double>(params.ransac_thresh) * params.ransac_thresh;
    double best_error_sum = std::numeric_limits<double>::max();

    for (int iter = 0; iter < params.ransac_iters; ++iter) {
        const int* sample = samples.data() + static_cast<size_t>(iter) * 4;

        Homography H_cand;
        if (!compute_normalized_dlt_homography(kpA, kpB, matches, sample, 4, H_cand)) {
            continue;
        }

        // Đếm số lượng điểm khớp thuận (Inliers) thỏa mãn sai số chiếu lại < ransac_thresh
        int inlier_count = 0;
        double error_sum = 0.0;

        for (int i = 0; i < num_matches; ++i) {
            const Keypoint& pA = kpA[matches[i].idxA];
            const Keypoint& pB = kpB[matches[i].idxB];

            const double w = H_cand.h[6] * pB.x + H_cand.h[7] * pB.y + H_cand.h[8];
            if (w <= 1e-5) {
                continue; // Loại bỏ các phép chiếu bị lật ra sau mặt phẳng camera
            }
            const double inv_w = 1.0 / w;
            const double proj_x = (H_cand.h[0] * pB.x + H_cand.h[1] * pB.y + H_cand.h[2]) * inv_w;
            const double proj_y = (H_cand.h[3] * pB.x + H_cand.h[4] * pB.y + H_cand.h[5]) * inv_w;

            const double dx = proj_x - pA.x;
            const double dy = proj_y - pA.y;
            const double d2 = dx * dx + dy * dy;

            if (d2 < thresh2) {
                ++inlier_count;
                error_sum += d2;
            }
        }

        // Cập nhật giả thuyết tốt nhất nếu có nhiều inliers hơn (hoặc bằng nhưng tổng sai số nhỏ hơn)
        if (inlier_count > best_inliers ||
            (inlier_count == best_inliers && inlier_count > 0 && error_sum < best_error_sum)) {
            best_inliers = inlier_count;
            best_error_sum = error_sum;
            best_H = H_cand;
        }
    }

    refine_homography_on_inliers(kpA, kpB, matches, params, best_H, best_inliers);
}

/**
 * @brief Bước tinh chỉnh (Least-Squares Refinement): giải lại DLT trên toàn bộ tập Inliers
 *        của giả thuyết tốt nhất; chỉ nhận kết quả nếu số inlier không giảm quá 2.
 */
void refine_homography_on_inliers(
    const std::vector<Keypoint>& kpA,
    const std::vector<Keypoint>& kpB,
    const std::vector<Match>& matches,
    const StitchParams& params,
    Homography& best_H,
    int& best_inliers
) {
    const int num_matches = static_cast<int>(matches.size());
    const double thresh2 = static_cast<double>(params.ransac_thresh) * params.ransac_thresh;

    if (best_inliers >= 4) {
        std::vector<int> inlier_indices;
        inlier_indices.reserve(best_inliers);

        for (int i = 0; i < num_matches; ++i) {
            const Keypoint& pA = kpA[matches[i].idxA];
            const Keypoint& pB = kpB[matches[i].idxB];

            const double w = best_H.h[6] * pB.x + best_H.h[7] * pB.y + best_H.h[8];
            if (w <= 1e-5) continue;
            const double inv_w = 1.0 / w;
            const double proj_x = (best_H.h[0] * pB.x + best_H.h[1] * pB.y + best_H.h[2]) * inv_w;
            const double proj_y = (best_H.h[3] * pB.x + best_H.h[4] * pB.y + best_H.h[5]) * inv_w;

            const double dx = proj_x - pA.x;
            const double dy = proj_y - pA.y;
            if (dx * dx + dy * dy < thresh2) {
                inlier_indices.push_back(i);
            }
        }

        Homography H_refined;
        if (static_cast<int>(inlier_indices.size()) >= 4 &&
            compute_normalized_dlt_homography(
                kpA, kpB, matches, inlier_indices.data(),
                static_cast<int>(inlier_indices.size()), H_refined)) {
            int refined_inliers = 0;
            for (int i = 0; i < num_matches; ++i) {
                const Keypoint& pA = kpA[matches[i].idxA];
                const Keypoint& pB = kpB[matches[i].idxB];
                const double w = H_refined.h[6] * pB.x + H_refined.h[7] * pB.y + H_refined.h[8];
                if (w <= 1e-5) continue;
                const double inv_w = 1.0 / w;
                const double proj_x = (H_refined.h[0] * pB.x + H_refined.h[1] * pB.y + H_refined.h[2]) * inv_w;
                const double proj_y = (H_refined.h[3] * pB.x + H_refined.h[4] * pB.y + H_refined.h[5]) * inv_w;
                const double dx = proj_x - pA.x;
                const double dy = proj_y - pA.y;
                if (dx * dx + dy * dy < thresh2) {
                    ++refined_inliers;
                }
            }
            if (refined_inliers >= best_inliers - 2) {
                best_H = H_refined;
                best_inliers = refined_inliers;
            }
        }
    }
}

/**
 * @brief Tính ma trận nghịch đảo H^{-1} kích thước 3x3 bằng định thức và ma trận phụ hợp (adjugate).
 */
bool invert_homography_3x3(const Homography& H, Homography& H_inv) {
    const double* m = H.h;
    const double c00 =  (m[4] * m[8] - m[5] * m[7]);
    const double c01 = -(m[3] * m[8] - m[5] * m[6]);
    const double c02 =  (m[3] * m[7] - m[4] * m[6]);

    const double c10 = -(m[1] * m[8] - m[2] * m[7]);
    const double c11 =  (m[0] * m[8] - m[2] * m[6]);
    const double c12 = -(m[0] * m[7] - m[1] * m[6]);

    const double c20 =  (m[1] * m[5] - m[2] * m[4]);
    const double c21 = -(m[0] * m[5] - m[2] * m[3]);
    const double c22 =  (m[0] * m[4] - m[1] * m[3]);

    const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (std::fabs(det) < 1e-12) {
        return false;
    }

    const double inv_det = 1.0 / det;
    H_inv.h[0] = c00 * inv_det;
    H_inv.h[1] = c10 * inv_det;
    H_inv.h[2] = c20 * inv_det;
    H_inv.h[3] = c01 * inv_det;
    H_inv.h[4] = c11 * inv_det;
    H_inv.h[5] = c21 * inv_det;
    H_inv.h[6] = c02 * inv_det;
    H_inv.h[7] = c12 * inv_det;
    H_inv.h[8] = c22 * inv_det;
    return true;
}

/**
 * @brief Tính H^{-1} và khung bao (Bounding Box) của ảnh Panorama trong hệ tọa độ ảnh A.
 */
PanoLayout compute_pano_layout(const Image& imgA, const Image& imgB, const Homography& H) {
    PanoLayout layout;
    if (!invert_homography_3x3(H, layout.H_inv)) {
        layout.H_inv = Homography{};
    }

    // Chiếu 4 góc của ảnh B qua ma trận H sang hệ quy chiếu của ảnh A để tìm khung bao (Bounding Box)
    const double corners_B[4][2] = {
        {0.0, 0.0},
        {static_cast<double>(imgB.width - 1), 0.0},
        {static_cast<double>(imgB.width - 1), static_cast<double>(imgB.height - 1)},
        {0.0, static_cast<double>(imgB.height - 1)}
    };

    double min_x = 0.0;
    double max_x = static_cast<double>(imgA.width - 1);
    double min_y = 0.0;
    double max_y = static_cast<double>(imgA.height - 1);

    for (int i = 0; i < 4; ++i) {
        const double x = corners_B[i][0];
        const double y = corners_B[i][1];
        const double w = H.h[6] * x + H.h[7] * y + H.h[8];
        if (w > 1e-4) {
            const double px = (H.h[0] * x + H.h[1] * y + H.h[2]) / w;
            const double py = (H.h[3] * x + H.h[4] * y + H.h[5]) / w;
            min_x = std::min(min_x, px);
            max_x = std::max(max_x, px);
            min_y = std::min(min_y, py);
            max_y = std::max(max_y, py);
        }
    }

    // Giới hạn kích thước khung ảnh tối đa để tránh tràn bộ nhớ khi gặp cặp ảnh lỗi suy biến
    const double max_span_w = static_cast<double>(imgA.width) * 2.5;
    const double max_span_h = static_cast<double>(imgA.height) * 2.0;
    min_x = std::max(min_x, -max_span_w);
    max_x = std::min(max_x,  max_span_w);
    min_y = std::max(min_y, -max_span_h);
    max_y = std::min(max_y,  max_span_h);

    layout.offset_x = static_cast<int>(std::floor(min_x));
    layout.offset_y = static_cast<int>(std::floor(min_y));
    layout.out_w = std::max(1, static_cast<int>(std::ceil(max_x)) - layout.offset_x + 1);
    layout.out_h = std::max(1, static_cast<int>(std::ceil(max_y)) - layout.offset_y + 1);
    return layout;
}

} // anonymous namespace

// ============================================================================
// CÁC HÀM DÙNG CHUNG CHO PHIÊN BẢN GPU (khai báo trong v0_helpers.h)
// ============================================================================

std::vector<float> v0_gaussian_kernel_2d(int radius, float sigma) {
    return make_gaussian_kernel_2d(radius, sigma);
}

std::vector<int8_t> v0_brief_pattern_flat(uint32_t seed) {
    const std::vector<BriefPair> pattern = generate_brief_pattern(seed);
    std::vector<int8_t> flat(pattern.size() * 4);
    for (size_t i = 0; i < pattern.size(); ++i) {
        flat[i * 4 + 0] = pattern[i].dx1;
        flat[i * 4 + 1] = pattern[i].dy1;
        flat[i * 4 + 2] = pattern[i].dx2;
        flat[i * 4 + 3] = pattern[i].dy2;
    }
    return flat;
}

void v0_select_top_k(std::vector<Keypoint>& keypoints, int max_keypoints) {
    select_top_k(keypoints, max_keypoints);
}

void v0_estimate_homography(
    const std::vector<Keypoint>& kpA,
    const std::vector<Keypoint>& kpB,
    const std::vector<Match>& matches,
    const StitchParams& params,
    Homography& best_H,
    int& best_inliers
) {
    estimate_homography_ransac(kpA, kpB, matches, params, best_H, best_inliers);
}

std::vector<int> v0_ransac_samples(int num_matches, const StitchParams& params) {
    return generate_ransac_samples(num_matches, params);
}

void v0_refine_homography(
    const std::vector<Keypoint>& kpA,
    const std::vector<Keypoint>& kpB,
    const std::vector<Match>& matches,
    const StitchParams& params,
    Homography& best_H,
    int& best_inliers
) {
    refine_homography_on_inliers(kpA, kpB, matches, params, best_H, best_inliers);
}

PanoLayout v0_pano_layout(const Image& imgA, const Image& imgB, const Homography& H) {
    return compute_pano_layout(imgA, imgB, H);
}
