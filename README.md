# Panorama Image Stitching trên GPU — Nhóm 18 (CSC14120 Lập trình song song)

Ghép 2 ảnh chụp chồng lấp thành 1 ảnh panorama bằng pipeline 6 giai đoạn (Grayscale + Gaussian → Harris + NMS + Top-K → rBRIEF → Hamming matching → RANSAC homography → inverse warping + feathering). Dự án gồm 1 phiên bản tuần tự trên CPU (V0) và 4 phiên bản CUDA tối ưu dần (V1 → V4); mọi phiên bản GPU cho kết quả trùng V0 (kiểm chứng bằng cờ `--verify`).

| Phiên bản | Nội dung chính | Mã nguồn |
| :--- | :--- | :--- |
| **V0** | Tuần tự trên 1 luồng CPU (baseline đúng đắn và tốc độ) | `src/v0_sequential.cpp` |
| **V1** | CUDA cơ bản: 1 thread / pixel, keypoint, descriptor; chỉ dùng Global Memory | `src/v1_basic.cu` |
| **V2** | Phân cấp bộ nhớ: lọc Gaussian tách 1D + Shared Memory tile, Constant Memory, block 32×8 | `src/v2_memory.cu` |
| **V3** | Parallel patterns: scan + radix sort chọn Top-K trên GPU, tiled matching, RANSAC 1 warp / giả thuyết | `src/v3_parallel.cu` |
| **V4** | Pipeline: pinned memory, D2H theo khúc 8 MB (double buffering), 2 CUDA stream, kernel fusion | `src/v4_pipeline.cu` |

- **Báo cáo (notebook):** [`Group18_Final.ipynb`](Group18_Final.ipynb) — chạy được trên Google Colab bằng `Runtime → Run all`.
- **Video trình bày (YouTube, Unlisted):** *(cập nhật link video)*
- **Tài liệu thêm:** [`PIPELINE_FLOW.md`](PIPELINE_FLOW.md) (sơ đồ luồng xử lý của V0), [`VERSIONS.md`](VERSIONS.md) (tóm tắt thiết kế từng phiên bản).

---

## 1. Cấu trúc mã nguồn

| Đường dẫn | Vai trò |
| :--- | :--- |
| `src/main.cu` | Chương trình chính: đọc tham số, đọc / ghi ảnh, warm-up + đo thời gian, in bảng kết quả, kiểm chứng với V0 |
| `src/common.h` | Kiểu dữ liệu chung (`Image`, `Keypoint`, `Descriptor`, `Match`, `Homography`), tham số `StitchParams`, `StageTimings` |
| `src/versions.h` | Khai báo hàm `stitch_v0` … `stitch_v4` |
| `src/v0_sequential.cpp` | V0 — cài đặt tuần tự 6 stage |
| `src/v0_helpers.h`, `src/v0_helpers.cpp` | Các hàm của V0 dùng lại ở bản GPU (Top-K, cross-check, RANSAC trên CPU, khung panorama, mẫu BRIEF) |
| `src/v1_basic.cu` … `src/v4_pipeline.cu` | V1 – V4 |
| `src/cuda_utils.cuh` | Macro kiểm tra lỗi `CHECK(...)` và bộ đo thời gian `GpuTimer` (CUDA events) |
| `src/stb_image.h`, `src/stb_image_write.h`, `src/stb_impl.cpp` | Thư viện đọc / ghi ảnh stb (public domain, đi kèm mã nguồn) |
| `src/gen_synthetic.cpp` | Sinh cặp ảnh tổng hợp kèm homography chuẩn (dùng với cờ `--gt`) |
| `tools/stage_dump.cpp` | Công cụ ghi kết quả trung gian từng stage của V0 (minh hoạ, không thuộc benchmark) |
| `Makefile` | Biên dịch |

## 2. Yêu cầu phần cứng

- **GPU:** NVIDIA có hỗ trợ CUDA. Mặc định biên dịch cho `sm_75` (Tesla T4) kèm PTX, nên chạy được trên GPU có compute capability **≥ 7.5** (T4, L4, A100, …); GPU đời cũ hơn cần biên dịch lại với `ARCH` phù hợp (mục 4).
- **Cấu hình đã dùng để đo toàn bộ kết quả trong báo cáo:** Google Colab, **Tesla T4 16 GB** (driver 580.82.07, CUDA 13.0), CPU 2 nhân.
- **Không có GPU:** vẫn biên dịch và chạy được V0 trên CPU (mục 4).

## 3. Cài đặt

| Thành phần | Yêu cầu |
| :--- | :--- |
| CUDA Toolkit | `nvcc` hỗ trợ C++17 (CUDA 11 trở lên); đã kiểm thử với CUDA 13.x |
| Trình biên dịch C++ | `g++` hỗ trợ C++17 |
| Build tool | `make` |
| Thư viện ngoài | Không cần cài thêm: đọc / ghi ảnh dùng stb đã nằm trong `src/` |
| Profiling (tuỳ chọn) | Nsight Systems (`nsys`), Nsight Compute (`ncu`) — có sẵn trên Colab |

Bộ dữ liệu (4 cặp ảnh × 3 độ phân giải) nằm trên Google Drive và được notebook tự tải về thư mục `Dataset_ltss/`:

```bash
pip install gdown
gdown --folder "https://drive.google.com/drive/folders/1I9BgEL_8Cngj2Z8MjeMReCGUq0ppzxUS?usp=drive_link" -O Dataset_ltss
```

Cấu trúc thư mục dữ liệu: `Dataset_ltss/<cặp ảnh>/<độ phân giải>/img1.jpg, img2.jpg`, với `<cặp ảnh>` ∈ {`indoor`, `outdoor`, `other`, `challenge`} và `<độ phân giải>` ∈ {`1280x720`, `1920x1080`, `3840x2160`}.

## 4. Biên dịch

```bash
git clone https://github.com/iAmHieu2012/image-stitching.git
cd image-stitching
make                         # build ./stitch gồm V0 – V4 (nvcc, -O3 -std=c++17 -arch=sm_75)
```

| Lệnh | Kết quả |
| :--- | :--- |
| `make` | Build `./stitch` đầy đủ V0 – V4 bằng `nvcc`. Nếu máy không có `nvcc`, tự chuyển sang build CPU chỉ gồm V0 |
| `make ARCH=-arch=sm_86` | Build cho GPU khác T4 (thay `sm_86` bằng compute capability của GPU) |
| `make cpu` | Build bản CPU (chỉ V0) bằng `g++`, không cần CUDA |
| `make stage_dump` | Build công cụ `./stage_dump` (minh hoạ từng stage của V0) |
| `make clean` | Xoá `stitch` và `stage_dump` |

## 5. Chạy chương trình

```text
./stitch <left_image> <right_image> <output_image> --version <0|1|2|3|4> [--runs N] [--verify] [--gt <gt_homography.txt>]
```

| Tham số | Ý nghĩa |
| :--- | :--- |
| `<left_image>`, `<right_image>` | Ảnh A (trái) và ảnh B (phải); ảnh B được biến đổi về khung toạ độ của ảnh A |
| `<output_image>` | Đường dẫn ảnh panorama đầu ra (`.png` hoặc `.jpg`) |
| `--version V` | Phiên bản cần chạy: `0` (CPU tuần tự) … `4` (mặc định `0`) |
| `--runs N` | Số lần đo; chương trình luôn chạy thêm 1 lần warm-up không tính giờ rồi báo trung bình và nhỏ nhất của `N` lần (mặc định `5`) |
| `--verify` | Với `--version ≥ 1`: chạy thêm V0 trên cùng cặp ảnh và so sánh keypoint, match, inlier, ma trận $H$ và ảnh panorama |
| `--gt FILE` | Tuỳ chọn: so sánh $H$ ước lượng với homography chuẩn trong `FILE` (dùng với ảnh từ `gen_synthetic`) |

Thời gian đo không bao gồm đọc / ghi ảnh trên đĩa. Stage trên CPU đo bằng `std::chrono::high_resolution_clock`, stage trên GPU đo bằng CUDA events.

**Ví dụ:**

```bash
# V0 tuần tự trên cặp outdoor 1080p, 5 lần đo
./stitch Dataset_ltss/outdoor/1920x1080/img1.jpg Dataset_ltss/outdoor/1920x1080/img2.jpg pano_v0.png --version 0

# V4 trên cặp outdoor 4K, 10 lần đo, kiểm chứng với V0
./stitch Dataset_ltss/outdoor/3840x2160/img1.jpg Dataset_ltss/outdoor/3840x2160/img2.jpg pano_v4.png --version 4 --runs 10 --verify

# Profiling V4 bằng Nsight Systems (1 warm-up + 1 lần đo)
nsys profile -o prof_v4 --force-overwrite true \
    ./stitch Dataset_ltss/outdoor/3840x2160/img1.jpg Dataset_ltss/outdoor/3840x2160/img2.jpg pano_v4.png --version 4 --runs 1
nsys stats --report cuda_gpu_kern_sum --report cuda_gpu_mem_time_sum prof_v4.nsys-rep
```

**Chạy toàn bộ benchmark và báo cáo trên Google Colab:** mở `Group18_Final.ipynb`, chọn `Runtime → Change runtime type → T4 GPU`, rồi `Runtime → Run all`. Notebook tự clone repo, tải dataset, biên dịch, chạy V0 – V4 trên 4 cặp × 3 độ phân giải (1 warm-up + 10 lần đo), chạy profiling `nsys` / `ncu` và vẽ biểu đồ (ảnh lưu vào `figures/`, panorama lưu vào `output/`).

## 6. Kết quả đầu ra mong đợi

**1. Ảnh panorama** tại `<output_image>`. Mọi phiên bản GPU cho ảnh trùng V0.

**2. Thông tin in ra màn hình.** Ví dụ thực tế khi chạy V0 trên cặp `challenge` 1280×720 (máy không có GPU, ảnh đặt trong thư mục `test/`):

```bash
./stitch test/img1.jpg test/img2.jpg pano_v0.png --version 0 --runs 1
```

```text
GPU Device : None (CPU execution)
Input A    : test/img1.jpg (1280 x 720)
Input B    : test/img2.jpg (1280 x 720)
Version    : V0 (1 timed runs + 1 warm-up run)

--- Pipeline Statistics ---
Keypoints (Image A / Image B) : 3000 / 3000
Matched Keypoint Pairs        : 363
RANSAC Inliers                : 334
Output Panorama Size          : 3120 x 1601
Estimated Homography H (B -> A):
  [     0.366413     -0.052236    659.275765 ]
  [    -0.182925      0.795126    119.806267 ]
  [    -0.000474     -0.000061      1.000000 ]

--- Stage Timing Breakdown (Average of 1 runs) ---
Stage                          |     Avg (ms) |     Min (ms) | Share (%)
------------------------------------------------------------------------
1. Preprocessing               |       81.339 |       81.339 |    12.89%
2. Keypoint Detection          |       25.612 |       25.612 |     4.06%
3. Description (rBRIEF)        |       66.133 |       66.133 |    10.48%
4. Feature Matching            |      327.762 |      327.762 |    51.96%
5. Homography (RANSAC)         |        8.831 |        8.831 |     1.40%
6. Warping & Blending          |      121.122 |      121.122 |    19.20%
------------------------------------------------------------------------
Total End-to-End Time          |      630.801 |      630.801 |   100.00%

--- Amdahl's Law Analysis ---
Parallelizable fraction (Stages 1,2,3,4,6) : p = 0.9860 -> Max Speedup = 71.42x
Parallelizable fraction (All 6 Stages)     : p = 0.9999 -> Max Speedup = 10000.00x

Saved stitched panorama to 'pano_v0.png'
```

Với `--version 1` … `4`:

- Dòng đầu in tên GPU (ví dụ `GPU Device : Tesla T4`).
- Bảng thời gian có thêm 2 dòng `H2D Transfer (input images)` và `D2H Transfer (panorama)`.
- Không in phần Amdahl.
- Khi có `--verify`, in thêm khối `--- Verification against V0 ---` (so sánh keypoint, match, inlier, sai khác $H$ tại 4 góc + tâm ảnh, sai khác pixel của panorama), kết thúc bằng dòng `Consistency with V0 : PASS (threshold: max H difference < 1 px)`.

**3. Kết quả tham chiếu** (Tesla T4 trên Colab, trung bình 4 cặp ảnh, 1 warm-up + 10 lần đo; chi tiết trong `Group18_Final.ipynb`, Mục 7):

| Độ phân giải | V0 (ms) | V1 (ms) | V2 (ms) | V3 (ms) | V4 (ms) | V4 so với V0 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1280×720 | 687.97 | 21.01 | 21.45 | 14.13 | 12.55 | **54.83×** |
| 1920×1080 | 1045.52 | 32.67 | 32.02 | 21.62 | 19.80 | **52.81×** |
| 3840×2160 | 2668.63 | 127.73 | 134.78 | 106.20 | 85.03 | **31.38×** |

Cả 4 phiên bản GPU đều đạt **12/12 `PASS`** khi kiểm chứng với V0 (sai khác $H$ = 0.0 px). Thời gian trên Colab có dao động giữa các lần chạy (CPU và GPU dùng chung), nên số đo lại có thể lệch vài phần trăm so với bảng trên.
