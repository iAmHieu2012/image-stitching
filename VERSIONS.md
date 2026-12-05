# Tổng Hợp Các Phiên Bản V0 – V4

Tài liệu này tóm tắt nội dung của từng phiên bản trong pipeline ghép ảnh Panorama: điểm nghẽn dẫn tới phiên bản đó, các thay đổi theo từng stage, kết quả đo và phân tích.

**Nguồn số liệu:** mọi con số thời gian và profiling dưới đây lấy từ output của bản cuối `Group18_Final.ipynb`, nơi V0 → V4 chạy **trong cùng một session Colab trên Tesla T4**:
- **Benchmark:** 4 cặp ảnh × 3 độ phân giải, mỗi cấu hình chạy 1 lần warm-up rồi 10 lần đo; bảng dưới là trung bình của 4 cặp.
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
| 1280×720 | 687.97 | 21.01 | 21.45 | 14.13 | **12.55** |
| 1920×1080 | 1045.52 | 32.67 | 32.02 | 21.62 | **19.80** |
| 3840×2160 | 2668.63 | 127.73 | 134.78 | 106.20 | **85.03** |

### 2.2. Speedup (tính trên thời gian trung bình ở bảng 2.1)

| Độ phân giải | V1 vs V0 | V2 vs V0 | V3 vs V0 | V4 vs V0 | V2 vs V1 | V3 vs V2 | V4 vs V3 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1280×720 | 32.8× | 32.1× | 48.7× | **54.8×** | 0.98× | 1.52× | 1.13× |
| 1920×1080 | 32.0× | 32.7× | 48.4× | **52.8×** | 1.02× | 1.48× | 1.09× |
| 3840×2160 | 20.9× | 19.8× | 25.1× | **31.4×** | 0.95× | 1.27× | 1.25× |

Theo từng cấu hình, V4 nhanh hơn V0 từ **25.5×** (`challenge` 4K) tới **62.8×** (`outdoor` 1080p).

### 2.3. Thời gian từng stage (ms, trung bình 4 cặp)

| Độ phân giải | Phiên bản | S1 | S2 | S3 | S4 | S5 | S6 | H2D | D2H | Tổng |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1280×720 | V0 | 74.42 | 35.37 | 73.26 | 393.05 | 6.93 | 104.94 | – | – | 687.97 |
| | V1 | 0.38 | 3.89 | 0.69 | 1.44 | 7.30 | 1.20 | 1.34 | 2.58 | 21.01 |
| | V2 | 0.34 | 3.97 | 0.74 | 1.59 | 7.28 | 1.29 | 1.33 | 2.65 | 21.45 |
| | V3 | 0.32 | 2.48 | 0.70 | 0.97 | 2.11 | 1.19 | 1.32 | 2.62 | 14.13 |
| | V4 | 0.24 | 2.13 | 0.53 | 0.89 | 1.98 | 1.16 | 0.71 | 2.34 | 12.55 |
| 1920×1080 | V0 | 187.93 | 83.28 | 82.19 | 448.63 | 6.47 | 237.01 | – | – | 1045.52 |
| | V1 | 0.93 | 7.50 | 0.83 | 1.65 | 6.57 | 2.87 | 2.96 | 5.57 | 32.67 |
| | V2 | 0.63 | 7.50 | 0.69 | 1.38 | 6.80 | 2.41 | 3.00 | 5.74 | 32.02 |
| | V3 | 0.59 | 3.35 | 0.64 | 0.81 | 1.82 | 2.01 | 2.94 | 5.38 | 21.62 |
| | V4 | 0.46 | 3.06 | 0.59 | 0.79 | 1.79 | 2.04 | 1.40 | 5.27 | 19.80 |
| 3840×2160 | V0 | 756.94 | 344.31 | 85.61 | 449.72 | 4.81 | 1027.25 | – | – | 2668.63 |
| | V1 | 3.54 | 28.96 | 0.93 | 1.60 | 5.08 | 12.20 | 11.27 | 62.59 | 127.73 |
| | V2 | 2.75 | 31.91 | 0.93 | 1.66 | 5.76 | 11.13 | 11.67 | 67.05 | 134.78 |
| | V3 | 2.35 | 10.85 | 0.81 | 0.85 | 1.85 | 9.49 | 11.33 | 66.51 | 106.20 |
| | V4 | 1.60 | 9.16 | 1.01 | 0.71 | 1.63 | 7.58 | 4.74 | 55.55 | 85.03 |

S1 – S6 lần lượt là: tiền xử lý, phát hiện keypoint, mô tả rBRIEF, so khớp, RANSAC, warping & blending.

### 2.4. Tính đúng

Mọi phiên bản GPU đều **PASS** khi so với V0 (`--verify`) ở cả 12 cấu hình: số keypoint (3000 / 3000), số match và số inlier trùng V0, ma trận H lệch **0.0 px** và không có giá trị màu nào của panorama lệch quá 1 (`pixel_diff_gt1_pct = 0.0%`).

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
- Ở 720p và 1080p, S4 chiếm phần lớn thời gian (393.05 / 687.97 ms ở 720p), gần như không đổi theo độ phân giải vì chi phí là K × K = 3000 × 3000 phép so Hamming.
- Ở 4K, S6 (1027.25 ms) và S1 (756.94 ms) lớn nhất vì tỷ lệ với số pixel.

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

**Kết quả:** nhanh hơn V0 **20.9× – 32.8×** (trung bình theo độ phân giải). Kết quả trùng V0 tuyệt đối (H lệch 0 px).

**Phân tích:** sau V1, thời gian dồn về những phần nằm **ngoài kernel**. Ở 4K (127.73 ms):
- **D2H panorama:** 62.59 ms;
- **S2:** 28.96 ms, phần lớn là sort ứng viên trên CPU;
- **H2D:** 11.27 ms.

Profiling V1 (nsys, 2 lần chạy) cho thấy tổng thời gian kernel chỉ 49.11 ms, trong khi riêng copy D2H đã là 86.83 ms. Kernel lớn nhất là `warp_blend_kernel` (10.60 ms / lần gọi), tiếp theo là `gaussian_blur_2d_kernel` (1.88 ms / lần gọi).

---

## 5. V2 — Tối Ưu Phân Cấp Bộ Nhớ

**Điểm nghẽn dẫn tới V2** (profiling V1): `gaussian_blur_2d_kernel` là kernel lớn thứ hai, mỗi pixel đọc lại 25 giá trị từ global memory; `ncu` đo được kernel này đọc **41.19 lần** lượng dữ liệu tối thiểu của 1 ảnh. Sobel / Harris / NMS cũng đọc lại lân cận 9 / 27 / 25 lần mỗi pixel.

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
| Gaussian (2D → 2 lần 1D) | 1.884 ms | 0.572 + 0.579 = 1.151 ms | nhanh hơn 1.64× |
| `harris_response_kernel` | 1.337 ms | 1.610 ms | **chậm hơn 20%** |
| `sobel_products_kernel` | 0.615 ms | 0.745 ms | **chậm hơn 21%** |
| `nms_collect_kernel` | 1.281 ms | 1.069 ms | nhanh hơn 1.20× |
| `rbrief_kernel` | 0.526 ms | 0.444 ms | nhanh hơn 1.18× |
| `warp_blend_kernel` | 10.601 ms | 8.285 ms | nhanh hơn 1.28× |

Lưu ý: các kernel **không đổi mã** giữa V1 và V2 (`rgb_to_gray`, `match_a_to_b`, `match_b_to_a`) cũng nhanh hơn 1.11 – 1.22× trong file profile của V2, tức file profile của V1 được ghi lúc GPU chạy xung nhịp thấp hơn; mức tăng của `warp_blend`, `rbrief`, `nms_collect` phần lớn nằm trong độ lệch này. Số liệu không phụ thuộc xung nhịp từ `ncu`: số sector đọc global memory của Gaussian cho 1 ảnh giảm từ 42.7 triệu xuống 3.37 triệu (**12.7×**).

End-to-end: V2 so với V1 là **0.95× – 1.02×**.

**Phân tích:**
1. **Separable filter + shared memory có tác dụng** với Gaussian vì giảm cả số phép tính lẫn số lần đọc global memory.
2. **Shared memory cho Sobel / Harris làm chậm đi:**
   - Trên T4 (Turing), các lần đọc global memory đã được cache L1/L2. Với stencil 3×3, tỉ lệ cache hit cao, nên shared memory không giảm được lưu lượng DRAM.
   - Ngược lại, `load_tile` tốn thêm phép chia / lấy dư số nguyên cho mỗi phần tử, nạp thêm viền (tile 18² so với 16²) và `__syncthreads`. Harris nạp 3 tile nên chịu ảnh hưởng nặng nhất.
3. **End-to-end gần như không đổi** vì tổng thời gian kernel chỉ chiếm khoảng một phần tư end-to-end (V1 ở `outdoor` 4K: 24.55 ms kernel / lần chạy so với 100.12 ms end-to-end). Phần lớn thời gian vẫn là D2H, H2D, phần CPU của S2 và RANSAC trên CPU — những phần V2 không đụng tới.
4. **Vài cấu hình V2 chậm hơn V1** chủ yếu do các phần chạy trên CPU (RANSAC, sort Top-K) và copy pageable dao động giữa các lần đo. Code các phần này ở V1 và V2 là một. Ví dụ ở 4K, V2 chậm hơn chủ yếu do cặp `outdoor` (131.62 so với 100.12 ms), phần chênh nằm ở S2 và D2H.

Đây là trường hợp "ý tưởng không hiệu quả" mà đề bài chấp nhận nếu giải thích được.

---

## 6. V3 — Parallel Patterns

**Điểm nghẽn dẫn tới V3** (số liệu V2):
- **S2 ở 4K mất 31.91 ms,** trong khi tổng kernel S2 của V2 (Harris + NMS + Sobel, nsys) chỉ khoảng 6.85 ms mỗi lần chạy. Phần còn lại là copy ứng viên về CPU, `std::sort` theo raster và chọn Top-K trên CPU.
- **RANSAC trên CPU** chiếm 7.28 / 21.45 ms ở 720p, là stage lớn nhất ở độ phân giải này.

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
| S2 | 3.97 → 2.48 | 7.50 → 3.35 | 31.91 → **10.85 (2.9×)** |
| S4 | 1.59 → 0.97 | 1.38 → 0.81 | 1.66 → 0.85 |
| S5 | 7.28 → **2.11 (3.5×)** | 6.80 → 1.82 | 5.76 → 1.85 |
| Tổng | 21.45 → 14.13 (**1.52×**) | 32.02 → 21.62 (1.48×) | 134.78 → 106.20 (1.27×) |

**Phân tích:**
- **Tổng kernel tăng là đúng dự kiến:** V3 đưa thêm việc lên GPU (scan, radix sort, RANSAC), nên tổng thời gian kernel nsys tăng từ 41.15 ms (V2) lên 62.22 ms, số lần khởi chạy kernel tăng từ 34 lên 714 (2 lần chạy). Đổi lại, phần CPU và các lần đồng bộ host – device được loại bỏ.
- **Scan có chi phí khởi chạy:** `scan_block_kernel` chiếm 7.87 ms qua 272 lần gọi, nhiều nhất trong các kernel mới. Radix sort 32 lượt, mỗi lượt có một lần scan.
- **Speedup giảm theo độ phân giải:** V3 nhanh hơn V2 rõ nhất ở 720p. Ở 4K, thời gian bị chặn bởi truyền dữ liệu: D2H 66.51 ms + H2D 11.33 ms, tức 73% của 106.20 ms. Trung bình 4K của V3 còn bị cặp `challenge` kéo lên (156.91 ms trung bình so với 130.34 ms nhỏ nhất).

---

## 7. V4 — Tối Ưu Mức Pipeline

**Điểm nghẽn dẫn tới V4** (số liệu V3):
- Ở 4K, **D2H chiếm 66.51 / 106.20 ms (63%)** và H2D 11.33 ms.
- nsys V3: copy D2H tổng 86.19 ms qua 2 lần chạy, panorama khoảng 66 MB được copy từ bộ nhớ **pageable**.
- Micro-benchmark trên cùng GPU (63.47 MB): D2H pageable 4.36 GB/s so với pinned 13.12 GB/s (3.0×); CPU chép từ buffer pinned vào vùng nhớ `calloc` mới mất 41.25 ms, vào vùng nhớ dùng lại chỉ 12.62 ms.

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
| H2D | 1.32 → 0.71 | 2.94 → 1.40 | 11.33 → **4.74 (2.4×)** |
| S1 (fusion) | 0.32 → 0.24 | 0.59 → 0.46 | 2.35 → **1.60 (1.5×)** |
| S2 (2 stream) | 2.48 → 2.13 | 3.35 → 3.06 | 10.85 → 9.16 |
| D2H | 2.62 → 2.34 | 5.38 → 5.27 | 66.51 → 55.55 (**chỉ −16%**) |
| Tổng | 14.13 → 12.55 (1.13×) | 21.62 → 19.80 (1.09×) | 106.20 → 85.03 (**1.25×**) |

**Phân tích:**
1. **Pinned memory làm phần truyền PCIe nhanh lên khoảng 8 lần:** copy D2H trên GPU (nsys, 2 lần chạy) giảm từ **86.19 ms (V3) xuống 10.29 ms (V4)**; H2D từ 22.70 ms xuống 8.19 ms. `cudaHostRegister` chỉ được gọi 2 lần (ở lần warm-up), tổng 5.31 ms.
2. **Khoảng D2H đo được vẫn còn 55.55 ms ở 4K** (65% end-to-end của V4). Phần DMA chỉ còn khoảng 5.1 ms mỗi lần chạy, phần còn lại là bước CPU chép từ buffer pinned sang ảnh panorama:
   - ảnh panorama là vùng nhớ cấp phát mới ở mỗi lần chạy (`Image::allocate`);
   - lần ghi đầu tiên vào vùng nhớ mới gây page fault và zero-fill từng trang.

   Điểm nghẽn giờ là phía host, không còn là băng thông PCIe. Muốn bỏ được phải dùng lại buffer đầu ra giữa các lần chạy; khung đo hiện tại (`main.cu`) giải phóng panorama sau mỗi lần chạy.
3. **Thời gian từng kernel trong nsys của V4 lớn hơn V3** (ví dụ `rbrief_kernel` 1.031 ms so với 0.475 ms mỗi lần gọi). Lý do là kernel của 2 ảnh chạy chồng lấp và chia nhau GPU; thời gian thực của stage (bảng 2.3) vẫn giảm hoặc giữ nguyên, trừ S3 ở 4K (0.81 → 1.01 ms).

---

## 8. Ghi Chú Về Cách Đo

- **Cách đo:** thời gian GPU đo bằng CUDA events (`GpuTimer`), V0 đo bằng `std::chrono`. Mỗi cấu hình có 1 lần warm-up không tính, rồi lấy trung bình 10 lần đo. Thời gian đọc / ghi ảnh từ đĩa không tính.
- **Thời gian mỗi stage gồm cả copy trung gian:** ở V1 – V3, S2, S4, S5 có copy các mảng nhỏ giữa host và device; thời gian của các copy này nằm trong stage tương ứng. H2D / D2H trong bảng chỉ là copy 2 ảnh đầu vào và panorama.
- **D2H của V4** tính cả bước CPU chép từ buffer pinned vào ảnh kết quả.
- **Bộ nhớ pinned của V4** được cấp phát / page-lock ở lần warm-up và dùng lại, nên chi phí đó không nằm trong thời gian đo.
- **Các phần chạy trên CPU dao động:** RANSAC và sort ở V1/V2, copy pageable ở V1–V3. Chênh lệch nhỏ giữa hai phiên bản ở một cấu hình riêng lẻ (khoảng ±20%) có thể chỉ là nhiễu đo. Muốn so kernel thì số liệu nsys đáng tin hơn.
- **Xung nhịp GPU khác nhau giữa các file profile:** cùng `warp_blend_kernel` (không đổi mã từ V2) đo được 10.60 / 8.29 / 9.30 / 8.68 ms ở profile V1 / V2 / V3 / V4. Khi so kernel giữa 2 file profile, nên đối chiếu thêm với các kernel không đổi mã hoặc với chỉ số `ncu` không phụ thuộc xung nhịp (số sector).

---

## 9. Chạy Lại

```bash
make clean && make
./stitch <left> <right> <out.png> --version <0|1|2|3|4> --runs 10 [--verify]
```

`Group18_Final.ipynb` (bản cuối) chạy toàn bộ: build, kiểm tra với V0, benchmark 4 cặp × 3 độ phân giải, speedup, profiling nsys / ncu, micro-benchmark băng thông, biểu đồ và hiển thị panorama. Notebook ở mỗi commit V1 – V4 là lần chạy tương ứng với phiên bản đó.
