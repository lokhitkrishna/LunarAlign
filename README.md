# LunarAlign: Multi-Modal & Scale-Invariant Lunar Image Correspondence

**Smart India Hackathon (SIH26166)**  
*"Multi-modal, Sun-angle and Scale-invariant Image Correspondence using Chandrayaan-2 Optical Images"*

---

## 1. Project Overview

The objective of this project is to develop a generic computer-vision software system capable of automatically finding corresponding physical features between two lunar images and accurately registering (aligning/warping) them.

This repository implements the **Phase 1: Basic Computer-Vision Prototype**, establishing a reliable classical baseline using:
- Intensity Normalization & CLAHE Preprocessing
- SIFT (Scale-Invariant Feature Transform) Keypoint Detection & Descriptor Extraction
- KNN Matching ($k=2$) with Lowe's Distance Ratio Test
- RANSAC Homography Estimation & Outlier Rejection
- Perspective Warping & Multi-Modal Transparency Blending
- Geometrically Rigorous Inlier Reprojection Error Evaluation

> [!NOTE]
> **Scientific Modeling Notice:**
> A single planar homography is used here as a standard baseline. In later phases, we will explore affine, piecewise, and local non-rigid models, multi-scale correspondence, deep learning matchers (SuperPoint + LightGlue), sub-pixel refinement, and cross-sensor modalities (OHRC, TMC-2, IIRS).

---

## 2. Directory Structure

```text
LunarAlign/
│
├── data/
│   ├── raw/                       # Input source and reference images
│   │   ├── image1.png             # Reference image
│   │   └── image2.png             # Source image
│   └── processed/                 # CLAHE-enhanced intermediate images
│
├── results/                       # Generated outputs and visualizations
│   ├── matches.png                # Correspondence lines visualization
│   ├── registered.png             # Warped source image
│   ├── overlay.png                # 50/50 transparency overlay
│   └── comparison.png             # Side-by-side comparison
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py           # Intensity normalization & CLAHE
│   ├── features.py                # OpenCV SIFT feature extraction
│   ├── matching.py                # FLANN/KNN matcher with Lowe's ratio test
│   ├── geometry.py                # RANSAC homography estimation & warping
│   ├── evaluation.py              # Inlier ratio & inlier reprojection RMSE
│   └── visualization.py           # Correspondence drawing & overlay blending
│
├── generate_test_data.py          # Synthetic lunar crater terrain generator
├── main.py                        # Pipeline entry point & terminal summary
├── requirements.txt               # Dependency specifications
└── README.md                      # Project documentation
```

---

## 3. Installation

Ensure you have Python 3.10+ installed.

```bash
# Clone the repository
git clone https://github.com/lokhitkrishna/LunarAlign.git
cd LunarAlign

# Install dependencies
pip install -r requirements.txt
```

Core dependencies:
- `numpy>=2.0.0`
- `opencv-python>=4.8.0`
- `matplotlib>=3.8.0`

---

## 4. Usage

### Step 1: Generate Test Lunar Images (Optional)
If you do not have Chandrayaan-2 images on hand, generate synthetic lunar crater terrain:
```bash
python generate_test_data.py
```
This generates:
- `data/raw/image1.png` (Reference lunar surface)
- `data/raw/image2.png` (Transformed source surface with rotation, translation, and sun-angle lighting shift)

### Step 2: Run Registration Pipeline

#### Interactive Mode:
```bash
python main.py
```
You will be prompted:
```text
Enter source image path: data/raw/image2.png
Enter reference image path: data/raw/image1.png
```

#### Command-Line Arguments Mode:
```bash
python main.py --source data/raw/image2.png --reference data/raw/image1.png
```

Configurable parameters:
- `--features`: Maximum SIFT features to detect (default: `5000`)
- `--ratio`: Lowe's ratio threshold (default: `0.7`)
- `--ransac-thresh`: Maximum pixel reprojection error for RANSAC inliers (default: `3.0`)

---

## 5. Pipeline Modules & Self-Tests

Each module in `src/` can be executed independently for modular testing:

```bash
# Test Preprocessing (Grayscale, Normalization, CLAHE)
python -m src.preprocessing

# Test SIFT Feature Detection & Descriptor Extraction
python -m src.features

# Test FLANN/KNN Matching & Lowe's Ratio Filtering
python -m src.matching

# Test RANSAC Homography Estimation & Warping
python -m src.geometry

# Test Evaluation Metrics & Reprojection Error
python -m src.evaluation

# Test Visualizations (matches, overlay, comparison)
python -m src.visualization
```

---

## 6. Metrics & Scientific Rigor

- **Inlier Ratio**: $\frac{\text{RANSAC Inliers}}{\text{Good Matches}} \times 100\%$
- **Reprojection Error**: Measured strictly on RANSAC inliers:
  $$\text{RMSE} = \sqrt{\frac{1}{N_{\text{inliers}}} \sum_{i=1}^{N_{\text{inliers}}} \|\hat{P}_{2, i} - P_{2, i}\|^2}$$
- **Ground-Truth Notice**: When true physical ground-truth is not available, the system explicitly reports:
  *"Ground-truth RMSE cannot be reliably calculated for this image pair."*
  (Preventing confusion between inlier reprojection residuals and true ground-truth accuracy).

---

## 7. Roadmap to SIH Final Solution

- [x] **Phase 1**: Classical Baseline (SIFT + Ratio Test + RANSAC Homography + Overlay)
- [ ] **Phase 2**: Deep Learning Correspondence (SuperPoint + LightGlue)
- [ ] **Phase 3**: Quantitative Comparison (SIFT vs. SuperPoint + LightGlue)
- [ ] **Phase 4**: Illumination Robustness (Differing Solar Angles / Shadow Invariance)
- [ ] **Phase 5**: Multi-Scale Pyramid Registration
- [ ] **Phase 6**: Spatially Uniform Feature Grid Selection
- [ ] **Phase 7**: Sub-pixel Correspondence Refinement
- [ ] **Phase 8**: Chandrayaan-2 Benchmark Dataset (OHRC, TMC-2, IIRS)
- [ ] **Phase 9**: FastAPI Backend Service
- [ ] **Phase 10**: Interactive React Frontend
- [ ] **Phase 11**: Final SIH Demonstration Dashboard

