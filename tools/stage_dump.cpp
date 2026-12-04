/**
 * @file stage_dump.cpp
 * @brief Chạy pipeline V0 trên một cặp ảnh và ghi ra kết quả trung gian của từng stage
 *        (ảnh + file CSV) để minh hoạ / đưa vào báo cáo. Không dùng để đo thời gian.
 *
 * Cách dùng:
 *   ./stage_dump <left_image> <right_image> <out_dir>
 *
 * Chương trình #include thẳng src/v0_sequential.cpp để gọi đúng các hàm từng stage của V0
 * (file V0 giữ nguyên, không chỉnh sửa). V1 - V4 cho cùng keypoint / match / inlier / H với V0
 * (đã kiểm tra bằng --verify), nên kết quả từng stage ở đây cũng là của mọi phiên bản.
 *
 * File ghi ra trong <out_dir>:
 *   stage1_gray_{A,B}.png, stage1_blur_{A,B}.png   ảnh xám và ảnh sau Gaussian blur
 *   stage2_response_{A,B}.png                       bản đồ Harris response (log, chuẩn hoá)
 *   keypoints_{A,B}.csv                             Top-K keypoint: x, y, response, angle (rad)
 *   matches.csv                                     idxA, idxB, distance, inlier (0/1)
 *   homography.txt                                  ma trận H (B -> A), 3 dòng
 *   stage6_warpB.png, stage6_panorama.png           ảnh B sau warp (chưa blend) và panorama
 *
 * Tác giả: Group 18
 */

#include "../src/v0_sequential.cpp"

#include "stb_image.h"
#include "stb_image_write.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>

namespace {

bool load_rgb(const std::string& path, Image& img) {
    int w = 0, h = 0, c = 0;
    uint8_t* raw = stbi_load(path.c_str(), &w, &h, &c, 3);
    if (!raw) {
        std::fprintf(stderr, "Error: cannot load '%s'\n", path.c_str());
        return false;
    }
    img.width = w;
    img.height = h;
    img.channels = 3;
    img.data = raw;
    return true;
}

// Ghi ảnh float (giá trị 0..255) thành PNG xám 8-bit
void write_gray(const std::string& path, const std::vector<float>& v, int w, int h) {
    std::vector<uint8_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        out[i] = static_cast<uint8_t>(clamp_idx(static_cast<int>(std::lround(v[i])), 0, 255));
    }
    stbi_write_png(path.c_str(), w, h, 1, out.data(), w);
}

// Tính lại bản đồ Harris response đúng như Bước 2.1 - 2.2 của V0 (chỉ để hiển thị:
// detect_harris_keypoints của V0 không trả bản đồ này ra ngoài).
std::vector<float> harris_response_map(const std::vector<float>& img, int w, int h, const StitchParams& p) {
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<float> ix2(n, 0.0f), iy2(n, 0.0f), ixy(n, 0.0f), resp(n, 0.0f);
    for (int y = 1; y < h - 1; ++y) {
        for (int x = 1; x < w - 1; ++x) {
            const size_t i = static_cast<size_t>(y) * w + x;
            const float gx = (img[i - w + 1] + 2.0f * img[i + 1] + img[i + w + 1]) - (img[i - w - 1] + 2.0f * img[i - 1] + img[i + w - 1]);
            const float gy = (img[i + w - 1] + 2.0f * img[i + w] + img[i + w + 1]) - (img[i - w - 1] + 2.0f * img[i - w] + img[i - w + 1]);
            ix2[i] = gx * gx;
            iy2[i] = gy * gy;
            ixy[i] = gx * gy;
        }
    }
    const int border = std::max(p.patch_radius + 1, 16);
    for (int y = border; y < h - border; ++y) {
        for (int x = border; x < w - border; ++x) {
            float sxx = 0.0f, syy = 0.0f, sxy = 0.0f;
            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    const size_t j = static_cast<size_t>(y + dy) * w + (x + dx);
                    sxx += ix2[j];
                    syy += iy2[j];
                    sxy += ixy[j];
                }
            }
            const float det = sxx * syy - sxy * sxy;
            const float trace = sxx + syy;
            resp[static_cast<size_t>(y) * w + x] = det - p.harris_k * trace * trace;
        }
    }
    return resp;
}

// Chỉ giữ phần response dương, nén bằng log để nhìn rõ, rồi chuẩn hoá về 0..255
void write_response(const std::string& path, const std::vector<float>& resp, int w, int h) {
    std::vector<float> v(resp.size());
    float vmax = 0.0f;
    for (size_t i = 0; i < resp.size(); ++i) {
        v[i] = resp[i] > 0.0f ? std::log1p(resp[i]) : 0.0f;
        vmax = std::max(vmax, v[i]);
    }
    if (vmax > 0.0f) {
        for (float& x : v) x = 255.0f * x / vmax;
    }
    write_gray(path, v, w, h);
}

void write_keypoints(const std::string& path, const std::vector<Keypoint>& kps) {
    std::ofstream f(path);
    f << "x,y,response,angle\n";
    for (const Keypoint& k : kps) f << k.x << ',' << k.y << ',' << k.response << ',' << k.angle << '\n';
}

// Một cặp match là inlier của H nếu sai số chiếu lại < ngưỡng RANSAC (cùng công thức với V0)
bool is_inlier(const Homography& H, const Keypoint& a, const Keypoint& b, double thresh2) {
    const double w = H.h[6] * b.x + H.h[7] * b.y + H.h[8];
    if (w <= 1e-5) return false;
    const double px = (H.h[0] * b.x + H.h[1] * b.y + H.h[2]) / w;
    const double py = (H.h[3] * b.x + H.h[4] * b.y + H.h[5]) / w;
    const double dx = px - a.x, dy = py - a.y;
    return dx * dx + dy * dy < thresh2;
}

// Ảnh B sau inverse warp lên khung panorama (chưa hoà trộn với A). Khung bao tính giống
// warp_and_blend của V0 để ảnh này trùng khít với stage6_panorama.png.
Image warp_b_only(const Image& imgA, const Image& imgB, const Homography& H) {
    Homography H_inv;
    if (!invert_homography_3x3(H, H_inv)) H_inv = Homography{};

    const double cB[4][2] = {{0.0, 0.0}, {imgB.width - 1.0, 0.0}, {imgB.width - 1.0, imgB.height - 1.0}, {0.0, imgB.height - 1.0}};
    double min_x = 0.0, max_x = imgA.width - 1.0, min_y = 0.0, max_y = imgA.height - 1.0;
    for (const auto& c : cB) {
        const double w = H.h[6] * c[0] + H.h[7] * c[1] + H.h[8];
        if (w > 1e-4) {
            const double px = (H.h[0] * c[0] + H.h[1] * c[1] + H.h[2]) / w;
            const double py = (H.h[3] * c[0] + H.h[4] * c[1] + H.h[5]) / w;
            min_x = std::min(min_x, px); max_x = std::max(max_x, px);
            min_y = std::min(min_y, py); max_y = std::max(max_y, py);
        }
    }
    min_x = std::max(min_x, -imgA.width * 2.5);  max_x = std::min(max_x, imgA.width * 2.5);
    min_y = std::max(min_y, -imgA.height * 2.0); max_y = std::min(max_y, imgA.height * 2.0);
    const int ox = static_cast<int>(std::floor(min_x)), oy = static_cast<int>(std::floor(min_y));
    const int out_w = std::max(1, static_cast<int>(std::ceil(max_x)) - ox + 1);
    const int out_h = std::max(1, static_cast<int>(std::ceil(max_y)) - oy + 1);

    Image out = Image::allocate(out_w, out_h, 3);
    for (int y = 0; y < out_h; ++y) {
        for (int x = 0; x < out_w; ++x) {
            const int xA = x + ox, yA = y + oy;
            const double d = H_inv.h[6] * xA + H_inv.h[7] * yA + H_inv.h[8];
            if (d <= 1e-5) continue;
            const float u = static_cast<float>((H_inv.h[0] * xA + H_inv.h[1] * yA + H_inv.h[2]) / d);
            const float v = static_cast<float>((H_inv.h[3] * xA + H_inv.h[4] * yA + H_inv.h[5]) / d);
            if (u < 0.0f || u > imgB.width - 1.0f || v < 0.0f || v > imgB.height - 1.0f) continue;
            float rgb[3];
            sample_bilinear_rgb(imgB, u, v, rgb);
            uint8_t* p = out.data + (static_cast<size_t>(y) * out_w + x) * 3;
            for (int c = 0; c < 3; ++c) p[c] = static_cast<uint8_t>(clamp_idx(static_cast<int>(std::round(rgb[c])), 0, 255));
        }
    }
    return out;
}

void write_rgb(const std::string& path, const Image& img) {
    stbi_write_png(path.c_str(), img.width, img.height, 3, img.data, img.width * 3);
}

} // anonymous namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "Usage: %s <left_image> <right_image> <out_dir>\n", argv[0]);
        return EXIT_FAILURE;
    }
    const std::string dir = argv[3];
    std::filesystem::create_directories(dir);
    const auto P = [&](const std::string& name) { return dir + "/" + name; };

    Image imgA, imgB;
    if (!load_rgb(argv[1], imgA) || !load_rgb(argv[2], imgB)) return EXIT_FAILURE;
    const StitchParams params;

    // Stage 1: Grayscale + Gaussian blur
    const std::vector<float> kernel = make_gaussian_kernel_2d(params.gaussian_radius, params.gaussian_sigma);
    std::vector<float> grayA, grayB, blurA, blurB;
    rgb_to_grayscale(imgA, grayA);
    rgb_to_grayscale(imgB, grayB);
    gaussian_blur_2d(grayA, blurA, imgA.width, imgA.height, params.gaussian_radius, kernel);
    gaussian_blur_2d(grayB, blurB, imgB.width, imgB.height, params.gaussian_radius, kernel);
    write_gray(P("stage1_gray_A.png"), grayA, imgA.width, imgA.height);
    write_gray(P("stage1_gray_B.png"), grayB, imgB.width, imgB.height);
    write_gray(P("stage1_blur_A.png"), blurA, imgA.width, imgA.height);
    write_gray(P("stage1_blur_B.png"), blurB, imgB.width, imgB.height);

    // Stage 2: Harris + NMS + Top-K
    write_response(P("stage2_response_A.png"), harris_response_map(blurA, imgA.width, imgA.height, params), imgA.width, imgA.height);
    write_response(P("stage2_response_B.png"), harris_response_map(blurB, imgB.width, imgB.height, params), imgB.width, imgB.height);
    std::vector<Keypoint> kpA, kpB;
    detect_harris_keypoints(blurA, imgA.width, imgA.height, params, kpA);
    detect_harris_keypoints(blurB, imgB.width, imgB.height, params, kpB);

    // Stage 3: Rotated BRIEF (điền thêm góc hướng vào keypoint)
    const std::vector<BriefPair> pattern = generate_brief_pattern(params.random_seed);
    std::vector<Descriptor> descA, descB;
    compute_rotated_brief_descriptors(blurA, imgA.width, imgA.height, pattern, params.patch_radius, kpA, descA);
    compute_rotated_brief_descriptors(blurB, imgB.width, imgB.height, pattern, params.patch_radius, kpB, descB);
    write_keypoints(P("keypoints_A.csv"), kpA);
    write_keypoints(P("keypoints_B.csv"), kpB);

    // Stage 4: Matching
    std::vector<Match> matches;
    match_descriptors(descA, descB, params, matches);

    // Stage 5: RANSAC + DLT + refine
    Homography H;
    int inliers = 0;
    estimate_homography_ransac(kpA, kpB, matches, params, H, inliers);
    const double thresh2 = static_cast<double>(params.ransac_thresh) * params.ransac_thresh;
    {
        std::ofstream f(P("matches.csv"));
        f << "idxA,idxB,distance,inlier\n";
        for (const Match& m : matches) {
            f << m.idxA << ',' << m.idxB << ',' << m.distance << ',' << (is_inlier(H, kpA[m.idxA], kpB[m.idxB], thresh2) ? 1 : 0) << '\n';
        }
        std::ofstream fh(P("homography.txt"));
        fh.precision(10);
        for (int r = 0; r < 3; ++r) fh << H.h[r * 3] << ' ' << H.h[r * 3 + 1] << ' ' << H.h[r * 3 + 2] << '\n';
    }

    // Stage 6: Warp + blend
    Image warpB = warp_b_only(imgA, imgB, H);
    Image pano = warp_and_blend(imgA, imgB, H);
    write_rgb(P("stage6_warpB.png"), warpB);
    write_rgb(P("stage6_panorama.png"), pano);

    std::printf("Image A / B      : %d x %d / %d x %d\n", imgA.width, imgA.height, imgB.width, imgB.height);
    std::printf("Keypoints A / B  : %zu / %zu\n", kpA.size(), kpB.size());
    std::printf("Matches          : %zu\n", matches.size());
    std::printf("RANSAC inliers   : %d\n", inliers);
    std::printf("Panorama         : %d x %d\n", pano.width, pano.height);
    std::printf("Output written to: %s\n", dir.c_str());

    warpB.free_data();
    pano.free_data();
    stbi_image_free(imgA.data);
    stbi_image_free(imgB.data);
    return EXIT_SUCCESS;
}
