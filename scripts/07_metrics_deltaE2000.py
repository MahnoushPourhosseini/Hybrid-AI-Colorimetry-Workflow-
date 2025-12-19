#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
deltaE2000_error_maps.py

Generate CIEDE2000 (ΔE2000) per-pixel error maps + summary statistics for multiple
colorized outputs against a reference image.

Outputs:
- CSV summary table (mean/median/std/p95)
- One PNG ΔE2000 heatmap per generated image (vmax = p95 by default)

Dependencies:
  pip install numpy opencv-python scikit-image matplotlib

Example (Windows):
  python deltaE2000_error_maps.py ^
    --base_dir "C:\Users\capal\OneDrive\Desktop\evaluation colorization\0" ^
    --reference "0_Rembrandt.jpg" ^
    --generated "0_Rembrandt_fine tuning_57-57.jpg" "0_Rembrandt_fine tuning_228-57.jpg" ^
               "0_Rembrandt_fine tuning_228-228.jpg" "0_Rembrandt_mask.jpg" ^
               "0_Rembrandt_post_processed.jpg" "0_Rembrandt_MyHeritage.jpg"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage.color import rgb2lab


# -----------------------------
# ΔE2000 (CIEDE2000) implementation (vectorized)
# Reference: Sharma, Wu, Dalal (2005)
# -----------------------------
def deltaE2000(Lab1: np.ndarray, Lab2: np.ndarray, kL: float = 1.0, kC: float = 1.0, kH: float = 1.0) -> np.ndarray:
    L1, a1, b1 = Lab1[..., 0], Lab1[..., 1], Lab1[..., 2]
    L2, a2, b2 = Lab2[..., 0], Lab2[..., 1], Lab2[..., 2]

    C1 = np.sqrt(a1**2 + b1**2)
    C2 = np.sqrt(a2**2 + b2**2)
    C_bar = (C1 + C2) / 2.0

    C_bar7 = C_bar**7
    G = 0.5 * (1.0 - np.sqrt(C_bar7 / (C_bar7 + 25.0**7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.sqrt(a1p**2 + b1**2)
    C2p = np.sqrt(a2p**2 + b2**2)

    h1p = (np.degrees(np.arctan2(b1, a1p)) % 360.0).astype(np.float64)
    h2p = (np.degrees(np.arctan2(b2, a2p)) % 360.0).astype(np.float64)

    dLp = L2 - L1
    dCp = C2p - C1p

    dhp = h2p - h1p
    dhp = np.where(dhp > 180.0, dhp - 360.0, dhp)
    dhp = np.where(dhp < -180.0, dhp + 360.0, dhp)
    dhp = np.where((C1p * C2p) == 0.0, 0.0, dhp)

    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2.0))

    L_bar_p = (L1 + L2) / 2.0
    C_bar_p = (C1p + C2p) / 2.0

    h_sum = h1p + h2p
    h_bar_p = np.where(
        (C1p * C2p) == 0.0,
        h_sum,
        np.where(np.abs(h1p - h2p) > 180.0, (h_sum + 360.0) / 2.0, h_sum / 2.0),
    )
    h_bar_p = (h_bar_p % 360.0).astype(np.float64)

    T = (
        1.0
        - 0.17 * np.cos(np.radians(h_bar_p - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * h_bar_p))
        + 0.32 * np.cos(np.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * h_bar_p - 63.0))
    )

    dtheta = 30.0 * np.exp(-((h_bar_p - 275.0) / 25.0) ** 2)
    Rc = 2.0 * np.sqrt((C_bar_p**7) / (C_bar_p**7 + 25.0**7))

    Sl = 1.0 + (0.015 * (L_bar_p - 50.0) ** 2) / np.sqrt(20.0 + (L_bar_p - 50.0) ** 2)
    Sc = 1.0 + 0.045 * C_bar_p
    Sh = 1.0 + 0.015 * C_bar_p * T
    Rt = -np.sin(np.radians(2.0 * dtheta)) * Rc

    dE = np.sqrt(
        (dLp / (kL * Sl)) ** 2
        + (dCp / (kC * Sc)) ** 2
        + (dHp / (kH * Sh)) ** 2
        + Rt * (dCp / (kC * Sc)) * (dHp / (kH * Sh))
    )

    return dE


# -----------------------------
# IO helpers
# -----------------------------
def read_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb


def to_lab(rgb_uint8: np.ndarray) -> np.ndarray:
    rgb = rgb_uint8.astype(np.float32) / 255.0
    return rgb2lab(rgb).astype(np.float32)


def ensure_same_size(img: np.ndarray, ref_shape: Tuple[int, int, int]) -> np.ndarray:
    if img.shape == ref_shape:
        return img
    h, w = ref_shape[:2]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)


def save_heatmap(dE_map: np.ndarray, out_path: Path, title: str, vmax_mode: str = "p95") -> None:
    if vmax_mode == "max":
        vmax = float(np.max(dE_map))
    else:
        vmax = float(np.percentile(dE_map, 95))

    plt.figure(figsize=(6, 6))
    plt.imshow(dE_map, cmap="inferno", vmin=0, vmax=vmax)
    plt.colorbar(label="ΔE2000")
    plt.title(title)
    plt.axis("off")
    plt.savefig(str(out_path), dpi=300, bbox_inches="tight")
    plt.close()


def write_csv(rows: List[dict], out_csv: Path) -> None:
    import csv

    fieldnames = ["image", "mean", "median", "std", "p95"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# -----------------------------
# Main
# -----------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute ΔE2000 stats + error maps for generated images vs reference.")
    p.add_argument("--base_dir", type=str, required=True, help="Directory containing reference and generated images.")
    p.add_argument("--reference", type=str, required=True, help="Reference image filename (e.g., 0_Rembrandt.jpg).")
    p.add_argument(
        "--generated",
        type=str,
        nargs="+",
        required=True,
        help="One or more generated image filenames to compare against the reference.",
    )
    p.add_argument(
        "--out_dir",
        type=str,
        default="deltaE2000_maps",
        help="Output directory name (created inside base_dir unless absolute path is provided).",
    )
    p.add_argument(
        "--vmax",
        type=str,
        choices=["p95", "max"],
        default="p95",
        help="Heatmap scaling: p95 (recommended) or max.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    base_dir = Path(args.base_dir).expanduser().resolve()
    ref_path = base_dir / args.reference
    gen_names = args.generated

    if not base_dir.exists():
        raise FileNotFoundError(f"base_dir not found: {base_dir}")
    if not ref_path.exists():
        raise FileNotFoundError(f"reference image not found: {ref_path}")

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = base_dir / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load reference
    ref_rgb = read_rgb(ref_path)
    ref_lab = to_lab(ref_rgb)

    print(f"Reference: {ref_path.name} | shape={ref_rgb.shape}")

    rows = []

    print("\nΔE2000 Statistics (mean / median / std / p95)")
    print("-" * 95)
    print(f"{'Image':55s} {'mean':>7s} {'median':>8s} {'std':>7s} {'p95':>7s}")
    print("-" * 95)

    for name in gen_names:
        gen_path = base_dir / name
        if not gen_path.exists():
            print(f"⚠️  Skipping (not found): {name}")
            continue

        gen_rgb = read_rgb(gen_path)
        gen_rgb = ensure_same_size(gen_rgb, ref_rgb.shape)
        gen_lab = to_lab(gen_rgb)

        dE_map = deltaE2000(ref_lab, gen_lab)

        mean_de = float(np.mean(dE_map))
        median_de = float(np.median(dE_map))
        std_de = float(np.std(dE_map))
        p95_de = float(np.percentile(dE_map, 95))

        rows.append(
            {
                "image": name,
                "mean": f"{mean_de:.4f}",
                "median": f"{median_de:.4f}",
                "std": f"{std_de:.4f}",
                "p95": f"{p95_de:.4f}",
            }
        )

        print(f"{name:55s} {mean_de:7.2f} {median_de:8.2f} {std_de:7.2f} {p95_de:7.2f}")

        # Save heatmap
        safe_stem = Path(name).stem.replace(" ", "_").replace("/", "_")
        out_png = out_dir / f"{safe_stem}_deltaE2000_map.png"
        save_heatmap(
            dE_map=dE_map,
            out_path=out_png,
            title=f"ΔE2000 Error Map\n{name}",
            vmax_mode=args.vmax,
        )
        print(f"   🖼️  saved: {out_png}")

    # Save CSV summary
    out_csv = out_dir / "deltaE2000_summary.csv"
    write_csv(rows, out_csv)
    print(f"\n✅ Saved summary CSV: {out_csv}")
    print(f"✅ Saved maps in: {out_dir}")


if __name__ == "__main__":
    main()
