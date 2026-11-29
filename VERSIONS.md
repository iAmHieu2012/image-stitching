# Tổng Hợp Các Phiên Bản V0 – V4

Tài liệu này tóm tắt nội dung của từng phiên bản trong pipeline ghép ảnh Panorama: điểm nghẽn dẫn tới phiên bản đó, các thay đổi theo từng stage, kết quả đo và phân tích.

**Nguồn số liệu:** mọi con số thời gian và profiling dưới đây lấy từ output của `Group18_Final.ipynb` ở commit V4, nơi V0 → V4 chạy **trong cùng một session Colab trên Tesla T4**:
- **Benchmark:** 4 cặp ảnh × 3 độ phân giải, mỗi cấu hình chạy 1 lần warm-up rồi 5 lần đo; bảng dưới là trung bình của 4 cặp.
- **Profiling:** Nsight Systems trên cặp `outdoor` 3840×2160. Mỗi lần profile gồm 1 warm-up + 1 lần đo, nên số lần gọi và tổng thời gian trong bảng nsys là của **2 lần chạy**.

---

## 1. Tổng Quan

| Phiên bản | File | Ý tưởng chính | Commit |
| :--- | :--- | :--- | :--- |
| **V0** | `src/v0_sequential.cpp` | Baseline tuần tự 1 luồng CPU (bản đã nộp ở Midterm, không chỉnh sửa) | Midterm |
| **V1** | `src/v1_basic.cu` | CUDA cơ bản: 1 thread / pixel, keypoint hoặc descriptor, chỉ dùng global memory | `feat: add V1 basic CUDA version` |
| **V2** | `src/v2_memory.cu` | Phân cấp bộ nhớ: separable filter, shared memory có halo, constant memory, truy cập coalesced | `feat: add V2 memory-optimized CUDA version` |
| **V3** | `src/v3_parallel.cu` | Parallel patterns: scan compaction, radix sort Top-K, tiled matching, RANSAC 1 warp / giả thuyết | `feat: add V3 parallel-pattern CUDA version` |
| **V4** | `src/v4_pipeline.cu` | Mức pipeline: pinned memory, 2 CUDA stream, kernel fusion | `feat: add V4 pipeline-level CUDA version` |

**Các file dùng chung:**
- `src/v0_helpers.h/.cpp`: bản chép các hàm CPU của V0 (Top-K, RANSAC, sinh mẫu RANSAC, refine, khung panorama), để các phiên bản GPU dùng lại đúng thuật toán mà không phải sửa `v0_sequential.cpp`.
- `src/main.cu`: chọn phiên bản bằng `--version`, đo warm-up + N lần chạy, in bảng thời gian (kèm H2D / D2H), và cờ `--verify` so sánh với V0.

**Nguyên tắc chung:** mọi phiên bản dùng cùng thuật toán và cùng tham số (`StitchParams` trong `src/common.h`). Mỗi phiên bản xây trên phiên bản trước và giữ các tối ưu đã có.

---

## 2. Kết Quả Tổng Hợp

### 2.1. Thời gian end-to-end (ms, trung bình 4 cặp)

| Độ phân giải | V0 | V1 | V2 | V3 | V4 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 1280×720 | 737.43 | 21.97 | 24.08 | 14.25 | **12.23** |
| 1920×1080 | 1060.78 | 35.44 | 32.52 | 25.10 | **21.92** |
| 3840×2160 | 2676.68 | 135.63 | 122.98 | 106.25 | **85.26** |

### 2.2. Speedup (tính trên thời gian trung bình ở bảng 2.1)

| Độ phân giải | V1 vs V0 | V2 vs V0 | V3 vs V0 | V4 vs V0 | V2 vs V1 | V3 vs V2 | V4 vs V3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1280×720 | 33.6× | 30.6× | 51.7× | **60.3×** | 0.91× | 1.69× | 1.17× |
| 1920×1080 | 29.9× | 32.6× | 42.3× | **48.4×** | 1.09× | 1.30× | 1.15× |
| 3840×2160 | 19.7× | 21.8× | 25.2× | **31.4×** | 1.10× | 1.16× | 1.25× |

Theo từng cấu hình, V4 nhanh hơn V0 từ **27.4×** (`challenge` 4K) tới **83.6×** (`indoor` 720p).

### 2.3. Thời gian từng stage (ms, trung bình 4 cặp)

| Độ phân giải | Phiên bản | S1 | S2 | S3 | S4 | S5 | S6 | H2D | D2H | Tổng |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1280×720 | V0 | 80.62 | 35.73 | 75.38 | 430.76 | 7.60 | 107.36 | – | – | 737.43 |
| | V1 | 0.44 | 3.98 | 0.81 | 1.70 | 7.30 | 1.38 | 1.33 | 2.93 | 21.97 |
| | V2 | 0.34 | 4.46 | 0.76 | 1.63 | 8.66 | 1.42 | 1.32 | 3.14 | 24.08 |
| | V3 | 0.30 | 2.33 | 0.65 | 0.89 | 1.97 | 1.22 | 1.33 | 3.13 | 14.25 |
| | V4 | 0.22 | 2.00 | 0.49 | 0.81 | 1.82 | 1.05 | 0.65 | 2.73 | 12.23 |
| 1920×1080 | V0 | 187.55 | 82.40 | 80.82 | 459.72 | 7.09 | 243.20 | – | – | 1060.78 |
| | V1 | 1.06 | 8.02 | 0.94 | 1.88 | 7.13 | 3.24 | 2.97 | 6.62 | 35.44 |
| | V2 | 0.62 | 7.42 | 0.68 | 1.39 | 6.90 | 2.23 | 2.98 | 6.65 | 32.52 |
| | V3 | 0.71 | 4.18 | 0.79 | 1.06 | 2.26 | 2.67 | 2.93 | 6.61 | 25.10 |
| | V4 | 0.55 | 3.69 | 0.66 | 1.03 | 2.19 | 2.66 | 1.36 | 5.80 | 21.92 |
| 3840×2160 | V0 | 747.80 | 344.29 | 86.76 | 444.33 | 4.88 | 1048.61 | – | – | 2676.68 |
| | V1 | 4.50 | 30.96 | 1.21 | 2.05 | 5.24 | 15.15 | 11.35 | 63.41 | 135.63 |
| | V2 | 2.57 | 27.74 | 0.86 | 1.50 | 4.67 | 10.41 | 11.04 | 62.71 | 122.98 |
| | V3 | 2.63 | 12.34 | 0.88 | 1.01 | 2.12 | 10.65 | 11.23 | 63.21 | 106.25 |
| | V4 | 1.74 | 9.90 | 1.02 | 0.81 | 1.76 | 8.29 | 5.00 | 53.97 | 85.26 |

S1 – S6 lần lượt là: tiền xử lý, phát hiện keypoint, mô tả rBRIEF, so khớp, RANSAC, warping & blending.

### 2.4. Tính đúng

Mọi phiên bản GPU đều **PASS** khi so với V0 (`--verify`) ở cả 12 cấu hình. Với cặp `indoor` 1920×1080, cả V1 – V4 cho đúng 3000 / 3000 keypoint, 192 match, 48 inlier như V0; ma trận H lệch **0.0000 px** và panorama lệch tối đa 1 giá trị màu.

---

## 3. V0 — Baseline Tuần Tự

Phiên bản đã nộp ở Midterm, chạy trên 1 luồng CPU, không OpenMP / `std::thread` / SIMD viết tay. Chi tiết thuật toán xem `EXPLAIN.md` và `PIPELINE_FLOW.md`.

| Stage | Phương pháp | Tham số |
| :--- | :--- | :--- |
| 1. Tiền xử lý | Grayscale (BT.601) + Gaussian 2D | 5×5, σ = 1.4 |
| 2. Keypoint | Harris (Sobel 3×3, cửa sổ 3×3) + NMS + Top-K | k = 0.04, ngưỡng 10⁴, NMS 5×5, K = 3000, viền 16 px |
| 3. Mô tả | Rotated BRIEF 256-bit, hướng bằng Intensity Centroid | patch r = 15, 256 cặp, seed 42 |
| 4. So khớp | Brute-force Hamming + Lowe's ratio + cross-check | ratio 0.75, Hamming ≤ 64 |
| 5. Homography | RANSAC + Hartley-normalized DLT + refine trên inlier | 2000 vòng, ngưỡng 3 px, seed 42 |
| 6. Warp & blend | Inverse warping + bilinear + feathering theo khoảng cách biên | — |

**Điểm nóng** (bảng 2.3):
- Ở 720p và 1080p, S4 chiếm phần lớn thời gian (430.76 / 737.43 ms ở 720p), gần như không đổi theo độ phân giải vì chi phí là K × K = 3000 × 3000 phép so Hamming.
- Ở 4K, S6 (1048.61 ms) và S1 (747.80 ms) lớn nhất vì tỷ lệ với số pixel.

---

## 4. V1 — CUDA Cơ Bản

**Điểm nghẽn dẫn tới V1:** profiling V0. Cả 5 stage tính theo pixel / keypoint / cặp descriptor (S1, S2, S3, S4, S6) đều độc lập dữ liệu, chiếm gần toàn bộ thời gian V0.

**Thread mapping:**

| Stage | 1 thread xử lý | Ghi chú |
| :--- | :--- | :--- |
| S1 | 1 pixel (grayscale; Gaussian 5×5 đọc 25 pixel từ global memory) | Block 16×16 |
| S2 | 1 pixel (Sobel, Harris response, NMS) | Gom keypoint bằng `atomicAdd`; copy ứng viên về CPU, sắp theo thứ tự raster rồi chọn Top-K giống V0 |
| S3 | 1 keypoint (Intensity Centroid + xoay 256 cặp mẫu) | Mẫu BRIEF đọc từ global memory |
| S4 | 1 descriptor truy vấn, quét toàn bộ tập kia | Hamming bằng `__popc`; chạy 2 chiều A→B, B→A; cross-check trên CPU |
| S5 | — | RANSAC trên CPU (gọi lại code V0) |
| S6 | 1 pixel panorama (nhân H⁻¹, bilinear, feathering) | Block 16×16 |

Dữ liệu ảnh được copy lên GPU một lần; giữa các stage chỉ copy các mảng nhỏ (keypoint, chỉ số match) cho phần chạy trên CPU.

**Kết quả:** nhanh hơn V0 **19.7× – 33.6×** (trung bình theo độ phân giải). Kết quả trùng V0 tuyệt đối (H lệch 0 px).

**Phân tích:** sau V1, thời gian dồn về những phần nằm **ngoài kernel**. Ở 4K (135.63 ms):
- **D2H panorama:** 63.41 ms;
- **S2:** 30.96 ms, phần lớn là sort ứng viên trên CPU;
- **H2D:** 11.35 ms.

Profiling V1 (nsys, 2 lần chạy) cho thấy tổng thời gian kernel chỉ 53.74 ms, trong khi riêng copy D2H đã là 87.59 ms. Kernel lớn nhất là `warp_blend_kernel` (11.69 ms / lần gọi), tiếp theo là `gaussian_blur_2d_kernel` (2.05 ms / lần gọi).

---

## 5. V2 — Tối Ưu Phân Cấp Bộ Nhớ

**Điểm nghẽn dẫn tới V2** (profiling V1): `gaussian_blur_2d_kernel` là kernel lớn thứ hai, mỗi pixel đọc lại 25 giá trị từ global memory. Sobel / Harris / NMS cũng đọc lại lân cận 9 / 27 / 25 lần mỗi pixel.

**Thay đổi so với V1:**
- **S1:**
  - Gaussian 5×5 tách thành 2 lần lọc 1D (separable), mỗi pixel còn 10 thay vì 25 phép nhân.
  - Mỗi lần lọc nạp tile + halo vào shared memory.
  - Trọng số 1D đặt trong `__constant__`.
- **S2:** Sobel, Harris, NMS nạp tile + halo vào shared memory.
- **S3:** 256 cặp mẫu BRIEF trong `__constant__`; cả warp đọc cùng một phần tử nên được broadcast.
- **S6:** block 32×8 để mỗi warp đọc / ghi 32 pixel liên tiếp trên một hàng.

**Kết quả** (nsys, mỗi lần gọi kernel, `outdoor` 4K):

| Kernel | V1 | V2 | Thay đổi |
| :--- | ---: | ---: | :--- |
| Gaussian (2D → 2 lần 1D) | 2.054 ms | 0.672 + 0.673 = 1.345 ms | nhanh hơn 1.53× |
| `harris_response_kernel` | 1.469 ms | 1.944 ms | **chậm hơn 32%** |
| `sobel_products_kernel` | 0.666 ms | 0.864 ms | **chậm hơn 30%** |
| `nms_collect_kernel` | 1.394 ms | 1.314 ms | nhanh hơn 6% |
| `rbrief_kernel` | 0.564 ms | 0.478 ms | nhanh hơn 1.18× |
| `warp_blend_kernel` | 11.689 ms | 9.494 ms | nhanh hơn 1.23× (thời gian kernel này dao động giữa các lần chạy) |

End-to-end: V2 so với V1 là **0.91× – 1.10×**.

**Phân tích:**
1. **Separable filter có tác dụng** vì giảm số phép tính.
2. **Shared memory cho Sobel / Harris làm chậm đi:**
   - Trên T4 (Turing), các lần đọc global memory đã được cache L1/L2. Với stencil 3×3, tỉ lệ cache hit cao, nên shared memory không giảm được lưu lượng DRAM.
   - Ngược lại, `load_tile` tốn thêm phép chia / lấy dư số nguyên cho mỗi phần tử, nạp thêm viền (tile 18² so với 16²) và `__syncthreads`. Harris nạp 3 tile nên chịu ảnh hưởng nặng nhất.
3. **End-to-end gần như không đổi** vì các stage V2 tối ưu chỉ chiếm phần nhỏ. Phần lớn thời gian vẫn là D2H, H2D, phần CPU của S2 và RANSAC trên CPU — những phần V2 không đụng tới.
4. **Vài cấu hình V2 chậm hơn V1** chủ yếu do các phần chạy trên CPU (RANSAC, sort Top-K) và copy pageable dao động giữa các lần đo. Code các phần này ở V1 và V2 là một.

Đây là trường hợp "ý tưởng không hiệu quả" mà đề bài chấp nhận nếu giải thích được.

---

## 6. V3 — Parallel Patterns

**Điểm nghẽn dẫn tới V3** (số liệu V2):
- **S2 ở 4K mất 27.74 ms,** trong khi tổng kernel S2 của V2 (Harris + NMS + Sobel, nsys) chỉ khoảng 8.2 ms mỗi lần chạy. Phần còn lại là copy ứng viên về CPU, `std::sort` theo raster và chọn Top-K trên CPU.
- **RANSAC trên CPU** chiếm 8.66 / 24.08 ms ở 720p, là stage lớn nhất ở độ phân giải này.

**Thay đổi so với V2:**
- **S2:**
  - NMS ghi cờ 0/1 cho mỗi pixel.
  - Danh sách ứng viên được nén bằng **prefix-sum (scan)** thay cho `atomicAdd`, giữ đúng thứ tự raster như V0.
  - Top-K chọn bằng **radix sort 1 bit / lượt** (rank tính từ exclusive scan) ngay trên GPU.
  - Chỉ còn copy về host 1 số nguyên (số ứng viên).
- **S4:**
  - **Tiled matching:** mỗi block nạp lần lượt 256 descriptor vào shared memory, giống tiled matrix multiplication.
  - Cross-check và nén danh sách match bằng scan chạy trên GPU.
- **S5:**
  - RANSAC trên GPU, **1 warp / giả thuyết**; đếm inlier và cộng sai số bằng `__shfl_down_sync`.
  - Bộ 4 mẫu sinh trên host bằng đúng RNG của V0.
  - Chọn giả thuyết tốt nhất và refine (vài trăm điểm) giữ trên CPU.
- S1, S3, S6 giữ nguyên như V2.

**Kết quả** (bảng 2.3, V2 → V3):

| Stage | 720p | 1080p | 4K |
| :--- | ---: | ---: | ---: |
| S2 | 4.46 → 2.33 | 7.42 → 4.18 | 27.74 → **12.34 (2.2×)** |
| S4 | 1.63 → 0.89 | 1.39 → 1.06 | 1.50 → 1.01 |
| S5 | 8.66 → **1.97 (4.4×)** | 6.90 → 2.26 | 4.67 → 2.12 |
| Tổng | 24.08 → 14.25 (**1.69×**) | 32.52 → 25.10 (1.30×) | 122.98 → 106.25 (1.16×) |

**Phân tích:**
- **Tổng kernel tăng là đúng dự kiến:** V3 đưa thêm việc lên GPU (scan, radix sort, RANSAC), nên tổng thời gian kernel nsys tăng từ 47.83 ms (V2) lên 70.98 ms. Đổi lại, phần CPU và các lần đồng bộ host – device được loại bỏ.
- **Scan có chi phí khởi chạy:** `scan_block_kernel` chiếm 9.13 ms qua 272 lần gọi, nhiều nhất trong các kernel mới. Radix sort 32 lượt, mỗi lượt có một lần scan.
- **Speedup giảm theo độ phân giải:** V3 nhanh hơn V2 rõ nhất ở 720p. Ở 4K, thời gian bị chặn bởi truyền dữ liệu: D2H 63.21 ms + H2D 11.23 ms, tức 70% của 106.25 ms.

---

## 7. V4 — Tối Ưu Mức Pipeline

**Điểm nghẽn dẫn tới V4** (số liệu V3):
- Ở 4K, **D2H chiếm 63.21 / 106.25 ms (59%)** và H2D 11.23 ms.
- nsys V3: copy D2H tổng 91.30 ms qua 2 lần chạy, panorama khoảng 66 MB được copy từ bộ nhớ **pageable**.

**Thay đổi so với V3:**
- **Pinned memory:**
  - 2 ảnh đầu vào được page-lock bằng `cudaHostRegister` một lần, ở lần chạy warm-up, rồi giữ qua các lần chạy. H2D đi thẳng bằng `cudaMemcpyAsync`.
  - Panorama được copy về theo khúc 8 MB qua 2 buffer pinned (double buffering): GPU copy khúc *i* trong lúc CPU chép khúc *i − 1* vào ảnh kết quả.
  - `main.cu` gọi `stitch_v4_release_host_buffers()` sau các lần chạy để trả lại bộ nhớ pinned.
- **2 CUDA stream:**
  - Stage 1 – 3 của ảnh A và ảnh B chạy trên 2 stream, mỗi ảnh có bộ buffer device riêng.
  - Stage 2 tách làm 2 pha nên host chỉ chờ từng ảnh khi cần số ứng viên, trong lúc ảnh kia vẫn chạy trên GPU.
- **Kernel fusion:** grayscale + lần lọc Gaussian theo hàng gộp thành 1 kernel đọc thẳng RGB, bỏ mảng ảnh xám trung gian. Kết quả tính giống V3 từng bit.
- Stage 4 – 6 giữ nguyên như V3.

**Kết quả** (bảng 2.3, V3 → V4):

| Phần | 720p | 1080p | 4K |
| :--- | ---: | ---: | ---: |
| H2D | 1.33 → 0.65 | 2.93 → 1.36 | 11.23 → **5.00 (2.2×)** |
| S1 (fusion) | 0.30 → 0.22 | 0.71 → 0.55 | 2.63 → **1.74 (1.5×)** |
| S2 (2 stream) | 2.33 → 2.00 | 4.18 → 3.69 | 12.34 → 9.90 |
| D2H | 3.13 → 2.73 | 6.61 → 5.80 | 63.21 → 53.97 (**chỉ −15%**) |
| Tổng | 14.25 → 12.23 (1.17×) | 25.10 → 21.92 (1.15×) | 106.25 → 85.26 (**1.25×**) |

**Phân tích:**
1. **Pinned memory làm phần truyền PCIe nhanh lên gần 9 lần:** copy D2H trên GPU (nsys, 2 lần chạy) giảm từ **91.30 ms (V3) xuống 10.17 ms (V4)**; H2D từ 22.31 ms xuống 8.15 ms. `cudaHostRegister` chỉ được gọi 2 lần (ở lần warm-up), tổng 3.92 ms.
2. **Khoảng D2H đo được vẫn còn 53.97 ms ở 4K.** Phần DMA chỉ còn khoảng 5 ms mỗi lần chạy, phần còn lại là bước CPU chép từ buffer pinned sang ảnh panorama:
   - ảnh panorama là vùng nhớ cấp phát mới ở mỗi lần chạy (`Image::allocate`);
   - lần ghi đầu tiên vào vùng nhớ mới gây page fault và zero-fill từng trang.

   Điểm nghẽn giờ là phía host, không còn là băng thông PCIe. Muốn bỏ được phải dùng lại buffer đầu ra giữa các lần chạy; khung đo hiện tại (`main.cu`) giải phóng panorama sau mỗi lần chạy.
3. **Thời gian từng kernel trong nsys của V4 lớn hơn V3** (ví dụ `rbrief_kernel` 1.047 ms so với 0.523 ms mỗi lần gọi). Lý do là kernel của 2 ảnh chạy chồng lấp và chia nhau GPU; thời gian thực của stage (bảng 2.3) vẫn giảm hoặc giữ nguyên.

---

## 8. Ghi Chú Về Cách Đo

- **Cách đo:** thời gian GPU đo bằng CUDA events (`GpuTimer`), V0 đo bằng `std::chrono`. Mỗi cấu hình có 1 lần warm-up không tính, rồi lấy trung bình 5 lần đo. Thời gian đọc / ghi ảnh từ đĩa không tính.
- **Thời gian mỗi stage gồm cả copy trung gian:** ở V1 – V3, S2, S4, S5 có copy các mảng nhỏ giữa host và device; thời gian của các copy này nằm trong stage tương ứng. H2D / D2H trong bảng chỉ là copy 2 ảnh đầu vào và panorama.
- **D2H của V4** tính cả bước CPU chép từ buffer pinned vào ảnh kết quả.
- **Bộ nhớ pinned của V4** được cấp phát / page-lock ở lần warm-up và dùng lại, nên chi phí đó không nằm trong thời gian đo.
- **Các phần chạy trên CPU dao động:** RANSAC và sort ở V1/V2, copy pageable ở V1–V3. Chênh lệch nhỏ giữa hai phiên bản ở một cấu hình riêng lẻ (khoảng ±20%) có thể chỉ là nhiễu đo. Muốn so kernel thì số liệu nsys đáng tin hơn.

---

## 9. Chạy Lại

```bash
make clean && make
./stitch <left> <right> <out.png> --version <0|1|2|3|4> --runs 5 [--verify]
```

`Group18_Final.ipynb` (commit V4) chạy toàn bộ: build, kiểm tra với V0, benchmark 4 cặp × 3 độ phân giải, speedup, profiling nsys và hiển thị panorama. Notebook ở mỗi commit V1 – V3 là lần chạy tương ứng với phiên bản đó.
