# 06_metrics_psnr_ssim.py
# Compute PSNR and SSIM against a reference image

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim


def load_rgb(path: Path):
    return np.array(Image.open(path).convert("RGB"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", type=str, required=True, help="Directory containing reference and result images")
    ap.add_argument("--reference", type=str, required=True, help="Reference image filename")
    ap.add_argument(
        "--outputs",
        nargs="+",
        required=True,
        help="Pairs of label=filename, e.g. ModelA=a.jpg ModelB=b.jpg",
    )
    ap.add_argument("--csv_out", type=str, default="psnr_ssim_results.csv", help="CSV output filename")
    args = ap.parse_args()

    base_dir = Path(args.base_dir)
    ref_img = load_rgb(base_dir / args.reference)

    results = []

    print("PSNR / SSIM (vs. reference):")
    for item in args.outputs:
        label, fname = item.split("=", 1)
        img = load_rgb(base_dir / fname)

        if img.shape != ref_img.shape:
            img = np.array(Image.fromarray(img).resize(ref_img.shape[1::-1]))

        psnr_val = psnr(ref_img, img, data_range=255)
        ssim_val = ssim(ref_img, img, channel_axis=-1)

        results.append((label, psnr_val, ssim_val))

        print(f"{label:30s} PSNR: {psnr_val:.2f} | SSIM: {ssim_val:.4f}")

    csv_path = base_dir / args.csv_out
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Method", "PSNR", "SSIM"])
        for row in results:
            writer.writerow(row)

    print(f"\nResults saved to: {csv_path}")


if __name__ == "__main__":
    main()
