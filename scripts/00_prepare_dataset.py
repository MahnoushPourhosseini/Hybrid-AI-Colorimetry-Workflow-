# 00_prepare_dataset.py
# Combines: rotation, flip, random crop, and grayscale-pair generation (OpenCV).

import cv2
import random
import argparse
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def list_images(input_dir: Path):
    files = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
    return sorted(files, key=lambda p: p.name)


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


def rotate_image(img, angle_deg: float):
    if angle_deg % 360 == 0:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def horizontal_flip(img):
    return cv2.flip(img, 1)


def random_crop_then_resize(img, out_size: int, crop_ratio_max: float):
    """
    Crop up to crop_ratio_max from each side (randomly) and resize back to out_size.
    Example: out_size=256, crop_ratio_max=0.15 means crop box can be as small as ~70% area.
    """
    h, w = img.shape[:2]
    if h < 2 or w < 2:
        return cv2.resize(img, (out_size, out_size), interpolation=cv2.INTER_AREA)

    max_crop_px_h = int(h * crop_ratio_max)
    max_crop_px_w = int(w * crop_ratio_max)

    top = random.randint(0, max(0, max_crop_px_h))
    bottom = random.randint(0, max(0, max_crop_px_h))
    left = random.randint(0, max(0, max_crop_px_w))
    right = random.randint(0, max(0, max_crop_px_w))

    y1 = top
    y2 = max(y1 + 2, h - bottom)
    x1 = left
    x2 = max(x1 + 2, w - right)

    cropped = img[y1:y2, x1:x2]
    return cv2.resize(cropped, (out_size, out_size), interpolation=cv2.INTER_AREA)


def to_grayscale_3ch(bgr_img):
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_dir", type=str, required=True, help="Folder with input color images")
    ap.add_argument("--out_dir", type=str, required=True, help="Output root folder")
    ap.add_argument("--size", type=int, default=256, help="Resize output to size x size")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for crop/angle sampling")

    # Aug options
    ap.add_argument("--do_flip", action="store_true", help="Add horizontal flip")
    ap.add_argument("--do_rot180", action="store_true", help="Add 180-degree rotation")
    ap.add_argument("--do_rot_random", action="store_true", help="Add random rotation in [-rot_deg, +rot_deg]")
    ap.add_argument("--rot_deg", type=float, default=20.0, help="Max absolute degrees for random rotation")
    ap.add_argument("--do_crop", action="store_true", help="Add random crop (then resize back)")
    ap.add_argument("--crop_ratio_max", type=float, default=0.15, help="Max crop ratio per side (0.15 = 15%)")

    # Counts
    ap.add_argument("--copies_original", type=int, default=1, help="How many resized originals to export")
    ap.add_argument("--copies_flip", type=int, default=1, help="How many flip variants per image (if do_flip)")
    ap.add_argument("--copies_rot180", type=int, default=1, help="How many rot180 variants per image (if do_rot180)")
    ap.add_argument("--copies_rot_random", type=int, default=1, help="How many random-rot variants per image (if do_rot_random)")
    ap.add_argument("--copies_crop", type=int, default=1, help="How many crop variants per image (if do_crop)")

    # Grayscale pairs
    ap.add_argument("--make_gray_pairs", action="store_true", help="Also write grayscale 3-channel pairs")

    args = ap.parse_args()
    random.seed(args.seed)

    input_dir = Path(args.input_dir)
    out_root = Path(args.out_dir)

    out_color = out_root / "color"
    out_gray = out_root / "gray"
    ensure_dir(out_color)
    if args.make_gray_pairs:
        ensure_dir(out_gray)

    images = list_images(input_dir)
    if not images:
        raise FileNotFoundError(f"No images found in {input_dir}")

    counter = 1

    def save_variant(bgr_img, stem: str, tag: str):
        nonlocal counter
        bgr_resized = cv2.resize(bgr_img, (args.size, args.size), interpolation=cv2.INTER_AREA)

        fname = f"{counter:05d}_{stem}_{tag}.jpg"
        cv2.imwrite(str(out_color / fname), bgr_resized)

        if args.make_gray_pairs:
            g3 = to_grayscale_3ch(bgr_resized)
            cv2.imwrite(str(out_gray / fname.replace(".jpg", "_gray.jpg")), g3)

        counter += 1

    for p in images:
        img = cv2.imread(str(p))
        if img is None:
            print(f"Could not read {p.name}. Skipping.")
            continue

        stem = p.stem

        # 1) Original (resized)
        for k in range(args.copies_original):
            save_variant(img, stem, f"orig{k+1}")

        # 2) Flip
        if args.do_flip:
            flipped = horizontal_flip(img)
            for k in range(args.copies_flip):
                save_variant(flipped, stem, f"flip{k+1}")

        # 3) Rot 180
        if args.do_rot180:
            rot180 = cv2.rotate(img, cv2.ROTATE_180)
            for k in range(args.copies_rot180):
                save_variant(rot180, stem, f"rot180_{k+1}")

        # 4) Random rotation
        if args.do_rot_random:
            for k in range(args.copies_rot_random):
                ang = random.uniform(-args.rot_deg, args.rot_deg)
                rimg = rotate_image(img, ang)
                save_variant(rimg, stem, f"rot{ang:+.1f}".replace(".", "p") + f"_{k+1}")

        # 5) Random crop (then resize back)
        if args.do_crop:
            for k in range(args.copies_crop):
                cimg = random_crop_then_resize(img, args.size, args.crop_ratio_max)
                save_variant(cimg, stem, f"crop{k+1}")

    print(f"Done. Wrote augmented images to: {out_color}")
    if args.make_gray_pairs:
        print(f"Grayscale pairs written to: {out_gray}")


if __name__ == "__main__":
    main()
