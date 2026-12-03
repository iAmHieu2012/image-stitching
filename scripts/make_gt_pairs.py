"""
make_gt_pairs.py
Tạo cặp ảnh có Ground-Truth từ ảnh thật: cắt + resize 3 cỡ 16:9, tách thành ảnh trái / ảnh phải
với vùng chồng lắp 30-50%, và ảnh phải được XOAY + biến dạng phối cảnh nhẹ theo một homography đã biết.

Với mỗi cỡ W x H (small/medium/large):
  - H_gt (ánh xạ p_B -> p_A, cùng quy ước với gen_synthetic.cpp)
        H_gt = T(tx, ty) * Rot(theta quanh tâm ảnh B) * Persp(p1, p2)
    với tx = (1 - overlap) * W, ty = 0.02 * H, p1, p2 tỉ lệ nghịch với kích thước ảnh
    => cùng một cảnh / cùng một phép biến đổi hình học ở cả 3 cỡ.
  - Canvas = vùng bao (A ∪ H_gt(B)) + lề, được crop chính giữa từ ảnh gốc rồi resize (Lanczos).
  - Ảnh trái  = cắt thẳng từ canvas (khung tham chiếu A).
  - Ảnh phải  = với mỗi pixel (xB, yB): lấy mẫu bilinear canvas tại H_gt(xB, yB)
    => không có góc đen vì canvas phủ toàn bộ H_gt(B).
  - _gt.png  = panorama đúng trong khung A (vùng ngoài A ∪ H_gt(B) để đen, giống output của stitch).

Usage (chạy từ thư mục gốc project):
  python scripts/make_gt_pairs.py
  python scripts/make_gt_pairs.py --overlap 0.35 --angle 4 --images a.jpg --out dataset/split

Course: CSC14120 - Parallel Programming (Final Project)
Authors: Group XX
"""

import argparse
import math
import os

import numpy as np
from PIL import Image, ImageDraw

SIZES = {
    "small": (1280, 720),
    "medium": (1920, 1080),
    "large": (3840, 2160),
}

# (ảnh gốc, góc xoay mặc định theo độ) - mỗi site một góc khác nhau
DEFAULT_IMAGES = [
    ("dataset/building/indoor.jpg", 6.0),
    ("dataset/building/outdoor.jpg", -8.0),
    ("dataset/building/night.jpg", 10.0),
]

PAD = 2  # pixel lề thêm để nội suy bilinear không chạm biên canvas


def build_homography(W, H, overlap, angle_deg):
    """H_gt: B -> A = T(tx, ty) * Rot quanh tâm B * Persp."""
    t = math.radians(angle_deg)
    c, s = math.cos(t), math.sin(t)
    cx, cy = W / 2.0, H / 2.0
    tx = (1.0 - overlap) * W
    ty = 0.02 * H
    p1 = -1.5e-5 * (1280.0 / W)
    p2 = 1.0e-5 * (720.0 / H)

    T = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=np.float64)
    C = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float64)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)
    Cinv = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    P = np.array([[1, 0, 0], [0, 1, 0], [p1, p2, 1]], dtype=np.float64)

    Hm = T @ C @ R @ Cinv @ P
    return Hm / Hm[2, 2]


def project(Hm, xs, ys):
    w = Hm[2, 0] * xs + Hm[2, 1] * ys + Hm[2, 2]
    return (Hm[0, 0] * xs + Hm[0, 1] * ys + Hm[0, 2]) / w, (Hm[1, 0] * xs + Hm[1, 1] * ys + Hm[1, 2]) / w


def center_crop_to_aspect(img, aspect):
    """Cắt chính giữa ảnh sao cho width / height = aspect."""
    w, h = img.size
    if w / h > aspect:
        new_w = round(h * aspect)
        left = (w - new_w) // 2
        return img.crop((left, 0, left + new_w, h))
    new_h = round(w / aspect)
    top = (h - new_h) // 2
    return img.crop((0, top, w, top + new_h))


def sample_bilinear(canvas, xs, ys):
    """Lấy mẫu bilinear canvas (h, w, 3) float tại toạ độ thực (xs, ys)."""
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    fx = (xs - x0)[..., None]
    fy = (ys - y0)[..., None]
    p00 = canvas[y0, x0]
    p01 = canvas[y0, x0 + 1]
    p10 = canvas[y0 + 1, x0]
    p11 = canvas[y0 + 1, x0 + 1]
    top = p00 * (1 - fx) + p01 * fx
    bot = p10 * (1 - fx) + p11 * fx
    return top * (1 - fy) + bot * fy


def make_pair(src_path, out_dir, overlap, angle_deg):
    name = os.path.splitext(os.path.basename(src_path))[0]
    site_dir = os.path.join(out_dir, name)
    os.makedirs(site_dir, exist_ok=True)

    src = Image.open(src_path).convert("RGB")

    for size_name, (W, H) in SIZES.items():
        Hm = build_homography(W, H, overlap, angle_deg)

        # Vùng bao của A ∪ H_gt(B) trong khung A
        bx, by = project(Hm, np.array([0, W, W, 0], float), np.array([0, 0, H, H], float))
        min_x = math.floor(min(0.0, bx.min())) - PAD
        min_y = math.floor(min(0.0, by.min())) - PAD
        max_x = math.ceil(max(float(W), bx.max())) + PAD
        max_y = math.ceil(max(float(H), by.max())) + PAD
        cw, ch = max_x - min_x, max_y - min_y

        # Canvas: crop đúng tỉ lệ vùng bao rồi resize; gốc khung A nằm tại (-min_x, -min_y)
        canvas_img = center_crop_to_aspect(src, cw / ch).resize((cw, ch), Image.LANCZOS)
        canvas = np.asarray(canvas_img, dtype=np.float64)
        ox, oy = -min_x, -min_y

        left = canvas_img.crop((ox, oy, ox + W, oy + H))

        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        xa, ya = project(Hm, xx, yy)
        right_arr = sample_bilinear(canvas, xa + ox, ya + oy)
        right = Image.fromarray(np.clip(np.rint(right_arr), 0, 255).astype(np.uint8))

        # Panorama GT: giữ phần A ∪ H_gt(B), còn lại để đen; cắt từ PAD để khớp khung output của stitch
        mask = Image.new("L", (cw, ch), 0)
        draw = ImageDraw.Draw(mask)
        draw.rectangle((ox, oy, ox + W - 1, oy + H - 1), fill=255)
        draw.polygon([(float(x + ox), float(y + oy)) for x, y in zip(bx, by)], fill=255)
        gt = Image.composite(canvas_img, Image.new("RGB", (cw, ch)), mask)
        gt = gt.crop((PAD, PAD, cw - PAD, ch - PAD))

        # Tỉ lệ chồng lắp thực tế = |A ∩ H_gt(B)| / |A|
        mask_b = Image.new("L", (cw, ch), 0)
        ImageDraw.Draw(mask_b).polygon([(float(x + ox), float(y + oy)) for x, y in zip(bx, by)], fill=1)
        inter = np.asarray(mask_b)[oy:oy + H, ox:ox + W].sum()
        real_overlap = inter / (W * H)

        prefix = os.path.join(site_dir, f"{name}_{size_name}")
        gt.save(prefix + "_gt.png")
        left.save(prefix + "_left.png")
        right.save(prefix + "_right.png")
        with open(prefix + "_gt.txt", "w") as f:
            for r in range(3):
                f.write(" ".join(f"{v:.10g}" for v in Hm[r]) + "\n")

        print(f"{prefix}: {W}x{H}, angle {angle_deg:+.1f} deg, overlap {real_overlap:.0%}, "
              f"GT panorama {gt.size[0]}x{gt.size[1]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", nargs="+", help="Ảnh gốc (mặc định: indoor/outdoor/night trong dataset/building)")
    parser.add_argument("--out", default="dataset/split", help="Thư mục đầu ra")
    parser.add_argument("--overlap", type=float, default=0.40, help="Tỉ lệ chồng lắp (0.30 - 0.50)")
    parser.add_argument("--angle", type=float, help="Góc xoay ảnh phải (độ), áp dụng cho mọi ảnh")
    args = parser.parse_args()

    if not 0.30 <= args.overlap <= 0.50:
        parser.error("--overlap phải nằm trong khoảng 0.30 - 0.50 theo PROJECT_SPEC")

    if args.images:
        jobs = [(p, args.angle if args.angle is not None else 3.0) for p in args.images]
    else:
        jobs = [(p, args.angle if args.angle is not None else a) for p, a in DEFAULT_IMAGES]

    for path, angle in jobs:
        make_pair(path, args.out, args.overlap, angle)


if __name__ == "__main__":
    main()
