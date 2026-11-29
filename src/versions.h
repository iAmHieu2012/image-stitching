/**
 * @file versions.h
 * @brief Khai báo hàm giao diện cho các phiên bản pipeline ghép ảnh Panorama (V0, V1, V2...).
 *
 * Tác giả: Group 18
 */

#ifndef VERSIONS_H
#define VERSIONS_H

#include "common.h"

/**
 * @brief Phiên bản V0: Cài đặt tuần tự chuẩn (baseline) trên 1 luồng CPU.
 *
 * @param imgA      Ảnh RGB bên trái (ảnh gốc tham chiếu).
 * @param imgB      Ảnh RGB bên phải (ảnh cần biến đổi về hệ quy chiếu của imgA).
 * @param params    Bộ siêu tham số cấu hình pipeline.
 * @param timings   Đầu ra thời gian thực thi của từng stage (mili-giây).
 * @param stats     Đầu ra thông số thống kê (số keypoints, matches, inliers, ma trận Homography).
 * @return          Ảnh RGB Panorama đã ghép (người gọi hàm chịu trách nhiệm giải phóng bằng free_data()).
 */
Image stitch_v0(
    const Image& imgA,
    const Image& imgB,
    const StitchParams& params,
    StageTimings& timings,
    StitchStats& stats
);

/**
 * @brief Phiên bản V1: CUDA cơ bản (1 thread / pixel, keypoint hoặc descriptor; chỉ dùng global memory).
 *        Cùng giao diện và ngữ nghĩa với stitch_v0. Chỉ có khi biên dịch bằng nvcc.
 */
Image stitch_v1(
    const Image& imgA,
    const Image& imgB,
    const StitchParams& params,
    StageTimings& timings,
    StitchStats& stats
);

/**
 * @brief Phiên bản V2: Tối ưu bộ nhớ (separable Gaussian, shared memory + halo, constant memory,
 *        block 32x8 cho Stage 6). Chỉ có khi biên dịch bằng nvcc.
 */
Image stitch_v2(
    const Image& imgA,
    const Image& imgB,
    const StitchParams& params,
    StageTimings& timings,
    StitchStats& stats
);

/**
 * @brief Phiên bản V3: Parallel patterns (scan compaction + radix sort Top-K, tiled matching,
 *        RANSAC 1 warp / giả thuyết với warp-shuffle reduction). Chỉ có khi biên dịch bằng nvcc.
 */
Image stitch_v3(
    const Image& imgA,
    const Image& imgB,
    const StitchParams& params,
    StageTimings& timings,
    StitchStats& stats
);

/**
 * @brief Phiên bản V4: Tối ưu mức pipeline (pinned memory + D2H theo khúc, 2 CUDA stream cho
 *        ảnh A/B ở Stage 1-3, fusion grayscale + blur). Chỉ có khi biên dịch bằng nvcc.
 */
Image stitch_v4(
    const Image& imgA,
    const Image& imgB,
    const StitchParams& params,
    StageTimings& timings,
    StitchStats& stats
);

// Bỏ page-lock ảnh đầu vào và giải phóng các buffer pinned mà V4 giữ lại giữa các lần chạy.
// Gọi trước khi giải phóng bộ nhớ ảnh đầu vào.
void stitch_v4_release_host_buffers();

#endif // VERSIONS_H
