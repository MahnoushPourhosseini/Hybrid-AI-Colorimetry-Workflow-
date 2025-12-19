# Color Reconstruction of Heritage Artworks under Data Scarcity  
### A Hybrid AI–Human Workflow for Digital Cultural Heritage

This repository accompanies the paper:

**Color Reconstruction of Heritage Artworks under Data Scarcity:  
A Case Study on a Rembrandt Studio Painting**

submitted to *Digital Applications in Archaeology and Cultural Heritage* (Elsevier).

The repository provides a **fully reproducible, resource-conscious pipeline** for AI-based color reconstruction of historical paintings under severe data scarcity, integrating deep learning, perceptual evaluation, and expert-guided chromatic correction.

---

## Project Overview

Colorization of historical artworks is an inherently ill-posed problem, particularly in cultural heritage contexts where:

- authentic color references are missing or incomplete,
- training data are scarce and heterogeneous,
- full automation risks stylistic or historical inaccuracies.

This project proposes a **hybrid workflow** that combines:
- lightweight deep learning models (CNN, U-Net),
- domain-adapted fine-tuning of DeOldify,
- global chromatic bias correction,
- and **HEX-guided masked colorization** informed by art-historical expertise.

The methodology is explicitly designed for **small and medium-sized institutions** with limited computational and archival resources.

---

## Methods Implemented

### 1. Dataset Preparation
- Public-domain, low-quality reproductions of Rembrandt and his circle
- Severe data scarcity (57 images), expanded via controlled augmentation
- All augmentation scripts provided (rotation, flipping, cropping, grayscale pairing)

> **No original artwork images are distributed** to avoid copyright and licensing issues.  
> See the `data/data_list.txt` file for full artwork metadata and sources.

---

### 2. Learning-Based Colorization
Implemented models include:

- **SCNN-L2-Lab**  
  Shallow CNN predicting *a*, *b* channels in CIELAB space

- **U-Net-PMSE-Lab**  
  Lightweight U-Net with combined MSE + perceptual loss (VGG19)

- **DeOldify Fine-Tuning**  
  Domain-adapted GAN fine-tuning using selective grayscale–color pairing

All training scripts are designed to run on **Google Colab Free** or equivalent hardware.

---

### 3. Post-Processing and Human-in-the-Loop Correction

- **Global Chromatic Bias Correction**  
  Channel-wise RGB adjustments to mitigate cold-tone bias inherited from photographic datasets

- **HEX-Guided Masked Colorization**  
  Exact chromatic enforcement on semantically meaningful regions (skin, textiles, background, metal)
  
Masks are provided in the `data/masks/` directory and were manually created by the author.

---

### 4. Evaluation

Evaluation prioritizes **interpretability and colorimetric relevance**:

- PSNR — reconstruction fidelity
- SSIM — structural preservation
- ΔE2000 — perceptual color difference in CIELAB space

Evaluation scripts are provided and operate on user-supplied images.

---

## Repository Structure

```text
.
├── data/
│   ├── data_list.txt        # Artwork metadata, sources, institutions
│   └── masks/               # Binary and soft masks used for HEX-guided recoloring
│
├── scripts/
│   ├── 00_prepare_dataset.py
│   ├── 06_metrics_psnr_ssim.py
│   └── 07_metrics_deltaE2000.py
│
├── notebooks/
│   ├── 01_train_SCNN_L2_Lab.ipynb
│   ├── 02_train_UNet_PMSE_Lab.ipynb
│   ├── 03_finetune_DeOldify.ipynb
│   ├── 04_exact_color_masking.ipynb
│   └── 05_warm_tone_correction.ipynb
│
├── LICENSE
└── README.md


## Data Availability and Copyright

No copyrighted images are included in this repository.
All artworks used in the study are public-domain works, but their digital reproductions may be subject to institutional restrictions.
To ensure legal clarity and ethical reuse, only:
metadata (data_list.txt)
derived annotations (masks)
code
are distributed.
Users must supply their own image files for training or evaluation.

## Reproducibility

All experiments were conducted with:
fixed random seeds,
explicit preprocessing assumptions,
documented normalization ranges,
and saved metadata per training run.

The repository is compatible with:
Python ≥ 3.9
TensorFlow ≥ 2.10
Google Colab Free (GPU)

## Citation

If you use this code or methodology, please cite the associated paper:

@article{Author2025ColorReconstruction,
  title   = {Color Reconstruction of Heritage Artworks under Data Scarcity: A Case Study on a Rembrandt Studio Painting},
  author  = {Mahnoush Pourhosseini Akbarie},
  journal = {Digital Applications in Archaeology and Cultural Heritage},
  year    = {2025}
}

## First Author

Developed by [Mahnoush Pourhosseini Akbarie]
PhD Researcher in Heritage Science
Sapienza University of Rome

License

This project is released under the MIT License.
See the LICENSE file for details.


---

## `LICENSE` (MIT)

```text
MIT License

Copyright (c) 2025 [Your Name]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.