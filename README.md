<div align="center">

# CCTV Video Forensics & Forgery Detection

**An end-to-end pipeline for CCTV dataset preparation, controlled forgery generation, direct FFmpeg raw-Y C++17 forensic feature extraction, zero-leakage rule-based decision modeling, and machine learning (ML) benchmarking.**

![Python](https://img.shields.io/badge/Python-3.10+-2563eb?style=flat-square&logo=python&logoColor=white)
![C++17](https://img.shields.io/badge/C%2B%2B-17-7c3aed?style=flat-square&logo=cplusplus&logoColor=white)
![FFmpeg](https://img.shields.io/badge/FFmpeg-libav*%20%26%20H.264-0d9488?style=flat-square&logo=ffmpeg&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5.x-d97706?style=flat-square&logo=opencv&logoColor=white)
![YOLO11n](https://img.shields.io/badge/Ultralytics-YOLO11n-dc2626?style=flat-square)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20(4%20Models)-059669?style=flat-square&logo=scikitlearn&logoColor=white)
[![Dataset](https://img.shields.io/badge/Dataset-25%20Cameras%20%E2%80%A2%20321%20Videos%20(Google%20Drive)-0f172a?style=flat-square&logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1YA7qC44yJsDiH9MoMpWCzxBZO8Nu7PvZ?usp=share_link)

</div>

---

## Project Objective & Overview

Surveillance (CCTV) footage serves as critical forensic evidence in legal investigations; however, attackers can conceal an active intrusion or theft by **freezing an empty background frame (`Frame Freezing`)**, **repeating a static background segment (`Temporal Looping`)**, or **locally freezing only the active region (`Region Freezing`)**. Because every pixel in these attacks originates from the exact same camera, lens, and H.264 compression profile, conventional single-frame (image-based) splicing detectors fail to detect them.

The objective of this project is to build a **reproducible, codec-fair CCTV manipulation dataset**, develop a **high-speed C++17 forensic feature extraction engine** operating directly on the FFmpeg raw luminance (`Y`) channel to capture spatio-temporal and sensor-noise anomalies, and benchmark those features across both an **interpretable, ML-free C++17 rule-based decision engine (Phase 4)** and **4 classical machine learning models (Phase 5)** under strict **zero-data-leakage (camera-disjoint)** protocols.

---

## 1. System Architecture & Data Flow

The project is organized as a unidirectional, modular, zero-leakage **5-phase pipeline** plus a single-video end-to-end inference runner (`run_pipeline.py`). The first two phases (**Python**) standardize raw CCTV recordings and synthesize pixel/frame-level Ground-Truth labeled forged videos. **Phase 3 and Phase 4 (C++17)** are pure forensic engines without machine learning: Phase 3 decodes the raw luminance (`Y`) plane, exact `PTS` timestamps, and `I/P/B` frame types directly through FFmpeg `libavformat`/`libavcodec` with zero color-space rounding loss to extract **133 physical features**, while Phase 4 evaluates a camera-independent adaptive rule tree. **Phase 5 (Python / `scikit-learn`)** feeds all 133 features (without manual selection) into 4 modular ML algorithms under the exact same camera-disjoint splits.

![5-Phase Architecture and Data Flow](docs/images/pipeline_architecture.png)

---

## 2. Repository Structure

All raw recordings, prepared/manipulated videos, Phase 3 feature CSVs, and Phase 4/5 evaluation outputs reside inside a single root **`Dataset/`** directory (`Dataset/raw/` is strictly read-only and never modified). Code directories (`01`..`05`) contain only source code, compiled binaries, and permanent technical documentation.

![Folder Architecture](docs/images/folder_architecture.png)

---

## 3. Technology Stack

| Layer | Tools / Libraries | Role |
| :--- | :--- | :--- |
| **Phase 1 & 2 (Python)** | **FFmpeg & FFprobe** | Fast metadata probing, duration trimming, cropping, and fair encoding of all authentic/forged clips with identical **H.264 (CRF 18, `yuv420p`)** profiles |
| **Phase 1 & 2 (Python)** | **OpenCV, NumPy, Matplotlib** | Smart OSD/REC border cropping, MOG2 background subtraction, distance-transform seamless region blending, adaptive sensor noise estimation, and diagnostic plots |
| **Phase 1 (Python)** | **Ultralytics (`YOLO11n`)** | Detects stationary people/vehicles so the selected empty background interval is genuinely vacant (including static storefront/parked-decor filtering) |
| **Phase 3 (C++17)** | **FFmpeg (`libavformat`, `libavcodec`, `libavutil`, `libswscale`)** | Zero-loss direct access to raw **Y-plane (`AVFrame->data[0]`)**, exact `PTS` timestamps, and `I/P/B` frame types |
| **Phase 3 & 4 (C++17)** | **CMake, OpenCV (`core`, `imgproc`, `video`), `std::thread`** | 7 forensic feature modules (133 features), multi-threaded batch CSV extraction, and 4 independent rule-based decision & cross-validation modules |
| **Phase 5 (Python ML)** | **scikit-learn, SciPy, NumPy, Matplotlib, joblib** | Modular Logistic Regression, Random Forest, Platt-Calibrated SVM (RBF), and Gradient Boosting (`models/`), Nested Group CV tuning, Permutation Importance, and tree/weight exports |

---

## 4. Installation

### Download the Dataset (Google Drive)

Due to large video file sizes, the `Dataset/` directory is excluded from Git. Download the full dataset (raw footage, prepared/manipulated clips, and feature CSVs) and place it under **`Dataset/`** in the project root:

> **Dataset (Google Drive):** [CCTV Video Forensics Dataset (25 Cameras • 321 Videos)](https://drive.google.com/drive/folders/1YA7qC44yJsDiH9MoMpWCzxBZO8Nu7PvZ?usp=share_link)

### System Dependencies (macOS / Homebrew)

```bash
brew install ffmpeg cmake pkg-config opencv
```

### Python Virtual Environment (Phases 1, 2, 5 & Single-Video Runner)

```bash
cd CCTV-PROJECT
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### C++17 Build (Phases 3 & 4)

```bash
# Phase 3 — C++17 Forensic Feature Extraction Engine
cmake -S 03-Forgery-Detection -B 03-Forgery-Detection/build
cmake --build 03-Forgery-Detection/build -j4

# Phase 4 — Build and run all 4 independent Decision Engine & CV modules
./04-Decision-Engine/run_all.sh
```

> **Note:** Without activating the virtual environment, replace `python` with `.venv/bin/python` in any Python command below.

---

## 5. End-to-End Single-Video Pipeline (`run_pipeline.py`)

Analyze any single video end-to-end (**[Optional Phase 1 Crop] → Phase 3 C++17 → Phase 4 8-Branch Rules → Phase 5 4 ML Models**) or ingest a brand-new raw video through all 5 phases without modifying any individual phase script:

```bash
# 1) Analyze any external video (direct inference)
python run_pipeline.py /path/to/suspect_cctv.mp4

# 2) Raw CCTV footage with OSD/timestamp: apply Phase 1 auto-crop first (original untouched)
python run_pipeline.py /path/to/raw_cctv.mp4 --prepare --out-json report.json

# 3) Strict 100% blind demo on a dataset video (excludes that camera from training)
python run_pipeline.py Dataset/output/video-1/videos/authentic/video-1.mp4 --blind

# 4) Ingest a new raw video into the full 5-phase dataset pipeline
python run_pipeline.py /path/to/video-26.mp4 --full-dataset
```

---

## 6. Phase 1 — Video Preparation (`01-Video-Preparation`)

Standardizes raw CCTV footage (`Dataset/raw/`) into clean, manipulation-ready clips without modifying a single byte of the originals (**SHA-256 verified**).

![Phase 1 Workflow](docs/images/phase1_workflow.png)

### How It Works (10-Stage Flow)

1. **Readability & SHA-256 Fingerprint:** Computes the raw file's SHA-256 digest and verifies stream integrity with `FFprobe`. Corrupted streams are moved to `Dataset/rejected/`.
2. **Metadata & Resolution Check:** Extracts FPS, duration, and codec metadata. Clips shorter than `30s` or smaller than `512×512` are rejected; **no upscaling** is ever performed.
3. **Pre-Analysis Crop Plan (OSD / `REC`):** Detects black borders, date-time overlays, camera labels, and blinking red `REC` indicators before motion detection to define a clean working ROI.
4. **Hybrid Motion & Occupancy Analysis:** Combines **Frame Differencing + MOG2 background subtraction (with shadow handling) + local `YOLO11n` object detection + sudden lighting change filtering** inside the clean ROI. Stationary people/vehicles are captured while static decor is filtered out.
5. **Duration Normalization (`30–60s`):** Preserves `30–60s` clips intact; extracts the most balanced `60s` window from longer recordings. Requires a continuous empty/static interval (`>= 3s`) while also supporting completely empty static cameras.
6. **FFmpeg Spatial Cropping & Encoding:** Applies the planned ROI crop, encodes to standardized **H.264 (`CRF 18`, `yuv420p`)**, and renders `crop_preview.png`.
7. **Final Motion Verification:** Re-runs motion analysis on trimmed `60s` clips; reuses Step 4 results when duration was unchanged.
8. **Empty Background & Motion Timeline:** Extracts the midpoint frame of the longest static interval as `background.png` and plots the activity timeline (`motion_graph.png`).
9. **Final Compliance & Immutability Check:** Verifies all output standards and confirms the raw file's **SHA-256** hash in `Dataset/raw/` is unchanged.
10. **Packaging & Reporting:** Saves the clean clip under `videos/authentic/` and metadata/visuals under `metadata/preparation/`.

### Sample Phase 1 Output (Motion / Static Timeline)

![Phase 1 Sample Motion Graph](docs/images/sample_phase1_motion.png)

### Phase 1 Commands

```bash
# Prepare all raw videos in Dataset/raw/ (auto-skips completed videos)
python 01-Video-Preparation/main.py

# Prepare selected video(s)
python 01-Video-Preparation/main.py video-1 video-12

# Force reprocessing or specify manual crop
python 01-Video-Preparation/main.py video-1 --force
python 01-Video-Preparation/main.py video-1 --crop 0,24,720,552
python 01-Video-Preparation/main.py video-1 --crop none
```

### Phase 1 Output Locations (`Dataset/output/<video_name>/`)

| Path | Description |
| :--- | :--- |
| `videos/authentic/<video_name>.mp4` | Cropped, `30–60s` normalized H.264 (CRF 18) authentic video |
| `metadata/preparation/<video_name>_analysis.json` | Metadata, crop box, motion/static intervals, and SHA-256 verification report |
| `metadata/preparation/<video_name>_background.png` | Reference empty background frame sampled from the longest static interval |
| `metadata/preparation/<video_name>_motion_graph.png` | Timeline plot highlighting active motion and static intervals |
| `metadata/preparation/<video_name>_crop_preview.png` | Visual verification image with crop box and pixel ruler |

---

## 7. Phase 2 — Controlled Video Manipulation (`02-Video-Manipulation`)

Uses Phase 1 outputs (`authentic/*.mp4`, `analysis.json`, `background.png`) to synthesize realistic CCTV background-locking attacks: **3 core attack families × 4 variants = 12 forged videos per camera**.

![Phase 2 Workflow](docs/images/phase2_workflow.png)

### How It Works

- **Automatic Target & Sensor Noise Profiling:** Reads the longest static interval, motion intervals, and `background.png` from `analysis.json`. For `noisy` variants, automatically estimates the camera's true **sensor noise standard deviation (`σ`)** from consecutive static authentic frames (overridable via `--noise`).
- **1. Temporal Looping (`loop`):** Selects a `3–5s` clean segment from the longest static interval with edge safety margins. `forward` repeats `[0..K-1]`; `pingpong` cycles `[0..K-1, K-2..1]` without duplicating boundary frames. `full` spans the entire clip; `partial` masks the target motion event.
- **2. Frame Freezing (`freeze`):** Locks the empty background frame across the whole clip (`full`) or the active event (`partial`). `pure` writes identical frames (`0` difference); `noisy` injects independent Gaussian noise calibrated to the camera's measured `σ` to disguise the freeze.
- **3. Region Freezing (`region`):** Freezes only the active motion bounding box (ROI) while keeping the rest of the scene live. Automatically selects the ROI via a motion heatmap (or `--roi`), applies **distance-transform soft feathering** and **local illumination matching** to eliminate seam edges, and outputs a pixel-level binary mask (`255` = forged region, `0` = authentic background).
- **O(1) Streaming Memory & Codec Fairness:** Streams frames directly into an `FFmpeg` pipe with the exact same **FPS, resolution, and H.264 (`CRF 18`, `yuv420p`)** settings as the authentic clip so detectors learn physical forgery traces rather than encoding artifacts.

| Method | Short Key | Variants (4 Total) | Highlights |
| :--- | :---: | :--- | :--- |
| **1. Temporal Looping** | `loop` | `full_forward`, `full_pingpong`, `partial_forward`, `partial_pingpong` | `3–5s` static clip; ping-pong avoids endpoint frame duplication |
| **2. Frame Freezing** | `freeze` | `full_pure`, `full_noisy`, `partial_pure`, `partial_noisy` | `noisy` mode injects adaptive Gaussian noise matching the camera's own sensor `σ` |
| **3. Region Freezing** | `region` | `full_pure`, `full_noisy`, `partial_pure`, `partial_noisy` | Heatmap auto-ROI, distance-transform feathering, lighting match + pixel mask |

### Sample Phase 2 Output (Region Freezing & Binary Ground-Truth Mask)

![Phase 2 Sample Region Freezing Preview](docs/images/sample_phase2_region.png)

### Phase 2 Commands

```bash
# Generate all 3 methods for every prepared camera (auto-skips completed)
python 02-Video-Manipulation/main.py

# Selected camera(s) only
python 02-Video-Manipulation/main.py video-1 video-12

# Single method, variants, manual ROI / interval / noise
python 02-Video-Manipulation/main.py video-1 --method loop
python 02-Video-Manipulation/main.py video-1 --method freeze --variant full_pure partial_noisy --noise 2.5
python 02-Video-Manipulation/main.py video-1 --method region --roi 200,140,180,220
python 02-Video-Manipulation/main.py video-16 --method freeze --start 15 --end 30 --force
```

### Phase 2 Output Locations (`Dataset/output/<video_name>/`)

| Path | Description |
| :--- | :--- |
| `videos/<method>/*_<variant>.mp4` | Synthesized forged CCTV videos (`.mp4` only) |
| `metadata/<method>/*_gt.json` | Frame-level manipulation intervals, RLE labels, source frame/segment, noise profile, and ROI |
| `metadata/<method>/*_<method>_timeline.png` | Summary timeline comparing authentic vs. manipulated seconds across all 4 variants |
| `metadata/region_freezing/*_region_mask.png` | Pixel-level Ground-Truth binary mask (`255` = forged region, `0` = authentic scene) |
| `metadata/region_freezing/*_region_preview.png` | 3-panel visual preview (Original + ROI, Seamless Region Freeze, Binary Mask) |

---

## 8. Phase 3 — C++17 Forensic Feature Extraction Engine (`03-Forgery-Detection`)

A high-speed, zero-conversion **C++17 + FFmpeg (`libav*`)** forensic extractor that computes **133 physical and statistical features across 7 independent modules** (142 total CSV columns including 9 metadata columns).

> **Detailed Technical Documentation:** [Video_Forgery_Detection_Technical_Documentation.pdf](03-Forgery-Detection/docs/Video_Forgery_Detection_Technical_Documentation.pdf) | [technical_documentation.html](03-Forgery-Detection/docs/technical_documentation.html)

![Phase 3 Workflow](docs/images/phase3_workflow.png)

### How It Works

1. **Dataset Scanner & Thread Pool:** `DatasetScanner` discovers all camera groups under `config/dataset.cfg` (`../Dataset/output`) or a single `--group`. `AnalysisPipeline::analyzeBatch` processes videos in parallel via `std::thread` while pinning OpenCV/FFmpeg internal threads to `1` to prevent CPU oversubscription.
2. **Zero-Loss Direct FFmpeg Decoder (`VideoLoader`):** H.264/H.265 streams natively store `YUV420p`. Skipping OpenCV's `YUV → BGR → Gray` rounding losses, the decoder reads the raw luminance plane directly from `AVFrame->data[0]`, along with exact `PTS` timestamps and `I/P/B` picture types.
3. **Single-Pass Streaming (`Packet 0 → N`):** Frames are never buffered in RAM. Each decoded `FramePacket` streams sequentially through all 7 modules' `processFrame()` hooks; `finalize()` aggregates all 133 numerical descriptors at EOF.
4. **Dual-Layer CSV Output (`CsvWriter`):** Writes each camera's features to `Dataset/features/cameras/<video_name>.csv` and automatically merges all cameras in natural numeric order (`video-1`..`video-25`) into `Dataset/features/all_features.csv`.

### 7 Forensic Feature Modules (133 Features)

| # | Module | Prefix | Features | What It Measures |
| :-: | :--- | :---: | :-: | :--- |
| **1** | **Frame Similarity** | `fs_*` | 30 | MAE, MSE, PSNR, SSIM, NCC statistics, exact/near-duplicate ratios, forward & ping-pong dynamic loop lengths |
| **2** | **Temporal Analysis** | `ta_*` | 22 | 1st/2nd-order temporal derivatives, histogram L1 distance, luma drift, I-frame difference ratio, `PTS` interval jitter & monotonicity |
| **3** | **Motion Analysis** | `ma_*` | 19 | Optical flow magnitude, peak/active ratios, direction coherence, abrupt flow spikes, autocorrelation, and zero-motion ratio |
| **4** | **Static Interval** | `si_*` | 18 | Strict and structural freeze durations, noise-suppressed static runs, and 4×4 regional static contrast |
| **5** | **Variogram Analysis** | `va_*` | 13 | Multi-lag temporal (`lag 1/2/4/8`, growth ratio, nugget, log-slope) and spatial (`h1/h2/h4`) variogram profiles |
| **6** | **Residual Analysis** | `ra_*` | 17 | High-frequency residual energy, CV, kurtosis, step spikes, and consecutive residual correlation |
| **7** | **Camera Noise (PRNU)** | `cn_*` | 14 | Wiener sensor noise std, consecutive noise correlation, PRNU fingerprint correlation, 4×4 spatial block CV, and PRNU persistence |

### Phase 3 Commands

```bash
cd 03-Forgery-Detection

# 1) Process entire dataset -> per-camera CSVs + merged all_features.csv
./bin/forgery_detector --split all --threads 4

# 2) Process a newly added camera group (e.g. video-26) and auto-update all_features.csv
./bin/forgery_detector --group video-26 --threads 4

# 3) Instantly merge existing per-camera CSVs without re-decoding videos
./bin/forgery_detector --merge-only

# 4) Extract 133 features from a single video to a custom CSV
./bin/forgery_detector ../Dataset/output/video-1/videos/authentic/video-1.mp4 --out ../Dataset/features/single_test.csv
```

### Phase 3 Output Locations (`Dataset/features/`)

| Path | Description |
| :--- | :--- |
| `Dataset/features/cameras/<video_name>.csv` | Per-camera 142-column feature table (25 cameras) |
| `Dataset/features/all_features.csv` | Master naturally sorted feature table across all cameras (321 rows) |

---

## 9. Phase 4 — C++17 Decision Engine & Cross-Validation (`04-Decision-Engine`)

Reads directly from **`Dataset/features/cameras/`** to run 4-stage scientific evaluations over **25 cameras / 321 videos** (`25` authentic + `296` manipulated) under strict **zero-data-leakage (camera-disjoint)** partitioning, writing all outputs under **`Dataset/evaluation/`**.

> **Comprehensive Evaluation Report:** [04_Decision_Engine_Comprehensive_Report.pdf](04-Decision-Engine/docs/04_Decision_Engine_Comprehensive_Report.pdf) | [comprehensive_report.html](04-Decision-Engine/docs/comprehensive_report.html)

![Phase 4 Workflow](docs/images/phase4_workflow.png)

### How It Works

1. **Zero-Leakage Camera Partitioning:** Splits are strictly grouped by camera; authentic and forged clips from the same camera never cross between train and test sets.
2. **Adaptive Threshold Learning from Authentic Videos Only (`fit`):** Computes 8 physical branch boundaries strictly from the extreme statistics of **authentic** training cameras. A sample-size safety margin `scale = max(1.0, √(20 / N_auth))` widens thresholds when training cameras are scarce and naturally tightens as diversity grows.
3. **Interpretable 8-Branch Physical Rule Tree (`predict`):** Evaluates 8 independent physical branches — frame similarity (`D1: fs_ncc_mean`, `D2: fs_near_dup_ratio`), optical flow direction coherence (`D3: ma_coherence_std`, `D4: ma_coherence_mean`), temporal variogram (`D5: va_temp_lag1_mean`), freeze durations (`D6: si_longest_strict_sec`, `D7: si_longest_struct_ratio`), and sensor noise stability (`D8: cn_consec_corr_std`). Triggering any branch flags **FORGED**, reports every violated branch with exact threshold values, and computes confidence as `triggered_branches / 8`.
4. **4-Stage Evaluation Suite:** Fixed-threshold `01_baseline_rule_tree` (overfitting proof), progressive `02_adaptive_rule_tree` (`7k → 13k` learning curve), **`03_loco_25fold_cv`** (Leave-One-Camera-Out), and **`04_group_5fold_cv`** (5 camera-disjoint groups).

### Actual Evaluation Results (25 Cameras • 321 Videos)

![Phase 4 Evaluation Results](docs/images/benchmark_dashboard.png)

### Full 321-Video Benchmark Table (`Dataset/evaluation/benchmark_summary.csv`)

| Module | Evaluation Protocol | Videos | Specificity (Auth) | Recall (Forged) | Balanced Accuracy | Precision | F1 Score | FF / TL / RF Recall |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`01_baseline_rule_tree`** | 7k Fixed → 18k Blind Test | 230 | 16.67% | 94.34% | 55.50% | 93.02% | 93.68% | 97.2% / 94.1% / 91.7% |
| **`02_adaptive_rule_tree`** | 7k Adaptive → 18k Blind Test | 230 | 77.78% | 82.08% | 79.93% | 97.75% | 89.23% | 94.4% / 88.2% / 63.9% |
| **`02_adaptive_rule_tree`** | 13k Adaptive → 12k Blind Test | 156 | **100.00%** | **84.03%** | **92.01%** | **100.00%** | **91.32%** | 95.8% / 91.7% / 64.6% |
| **`03_loco_25fold_cv`** | **25-Fold LOCO (Each Camera Blind)** | 321 | **92.00%** *(23/25)* | 70.61% | **81.30%** | **99.05%** | 82.45% | 92.0% / 79.2% / 41.0% |
| **`04_group_5fold_cv`** | **5-Fold Group CV (20 Train / 5 Blind)** | 321 | **88.00%** *(22/25)* | 73.65% | **80.82%** | **98.64%** | **84.33%** | 94.0% / 81.3% / 46.0% |

### Phase 4 Commands

```bash
# Build, execute, and summarize all 4 independent C++17 modules in one command
./04-Decision-Engine/run_all.sh
```

---

## 10. Phase 5 — Machine Learning Forgery Detection (`05-ML-Detection`)

Feeds **all 133 physical features** from **`Dataset/features/all_features.csv`** (strictly excluding camera-identifying metadata such as resolution, FPS, and frame count) with zero manual feature selection into **4 modular ML algorithms** (`models/logistic_regression.py`, `models/random_forest.py`, `models/svm_rbf.py`, `models/gradient_boosting.py`), evaluated on the **exact same camera-disjoint splits as Phase 4**.

![Phase 5 Workflow](docs/images/phase5_workflow.png)

### How It Works

1. **All 133 Features & Hard Zero-Leakage Guard (`data_loader.py`):** Excludes metadata columns and enforces `train_cams ∩ test_cams = ∅` via runtime assertions. `StandardScaler`, nested hyperparameter tuning, probability calibration, and training are strictly fitted inside training cameras only.
2. **4 Modular ML Algorithms (`05-ML-Detection/models/`):**
   - **Logistic Regression (`models/logistic_regression.py`):** `StandardScaler` + L2 regularization assigning signed linear weights to all 133 features; highly resistant to overfitting with 25 authentic cameras.
   - **Random Forest (`models/random_forest.py`):** 300 bagged decision trees automatically selecting discriminative forensic splits via Gini impurity.
   - **SVM (RBF + Platt Sigmoid Calibration) (`models/svm_rbf.py`):** Non-linear RBF boundary paired with camera-disjoint `GroupKFold` `CalibratedClassifierCV(method='sigmoid')` for calibrated `[0, 1]` probabilities.
   - **Gradient Boosting (`models/gradient_boosting.py`):** Sequential residual-correcting trees achieving the highest recall on challenging **Region Freezing (`RF`)** attacks.
3. **Imbalanced Class Weighting & Nested Group CV Tuning (`models/base.py`):** Applies `class_weight='balanced'` (with optional `--auth-weight`) to counter the `25 authentic / 296 forged` (`~1:12`) ratio. Hyperparameters (`C`, `max_depth`, `gamma`, `learning_rate`) are tuned exclusively inside training cameras via inner `GroupKFold`.
4. **Identical 4-Stage Evaluation & Interpretability (`stages.py`):**
   - Mirrors **Stage 1 (`7k → 18k`)**, **Stage 2 (`7k → 13k`)**, **Stage 3 (`25-Fold LOCO`)**, and **Stage 4 (`5-Fold Group CV`)** camera-for-camera against Phase 4.
   - Computes model-agnostic **Permutation Importance** across all 4 models (including RBF SVM) and exports sample decision trees (PNG/TXT) and signed LR weights under **`model_internals/`**.

### Phase 4 Rule Engine vs. 4 ML Models — Real Evaluation Results

![Phase 4 vs Phase 5 ML Dashboard](docs/images/phase5_ml_dashboard.png)

### 25-Fold LOCO & 5-Fold Group CV Summary (`321 Videos • Zero Data Leakage`)

| Protocol | System / Model | Specificity (Auth) | Recall (Forged) | Balanced Accuracy | Precision | F1 Score | ROC-AUC | FF / TL / RF Recall |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **25-Fold LOCO** | **Phase 4 C++ Rule Engine (8-Branch)** | **92.00%** *(23/25)* | 70.61% | **81.30%** | **99.05%** | 82.45% | — | 92.0% / 79.2% / 41.0% |
| **25-Fold LOCO** | **SVM (RBF, Calibrated + Tuned)** | 84.00% *(21/25)* | 70.61% | 77.30% | 98.12% | 82.12% | 83.0% | 82.0% / 77.1% / 53.0% |
| **25-Fold LOCO** | **Logistic Regression (Tuned)** | 72.00% *(18/25)* | 82.43% | 77.22% | 97.21% | **89.21%** | **84.6%** | **94.0%** / 85.4% / **68.0%** |
| **25-Fold LOCO** | **Random Forest (Tuned)** | 76.00% *(19/25)* | 71.28% | 73.64% | 97.24% | 82.26% | 81.6% | 90.0% / 77.1% / 47.0% |
| **25-Fold LOCO** | **Gradient Boosting (Tuned)** | 52.00% *(13/25)* | **82.77%** | 67.39% | 95.33% | 88.61% | 82.6% | 92.0% / **89.6%** / 67.0% |
| **5-Fold Group CV** | **Phase 4 C++ Rule Engine (8-Branch)** | **88.00%** *(22/25)* | 73.65% | 80.82% | **98.64%** | 84.33% | — | **94.0%** / 81.3% / 46.0% |
| **5-Fold Group CV** | **Logistic Regression (Tuned)** | 84.00% *(21/25)* | 79.73% | **81.86%** | 98.33% | 88.06% | **87.8%** | 92.0% / 85.4% / 62.0% |
| **5-Fold Group CV** | **SVM (RBF, Calibrated + Tuned)** | 80.00% *(20/25)* | 67.23% | 73.61% | 97.55% | 79.60% | 81.4% | 76.0% / 77.1% / 49.0% |
| **5-Fold Group CV** | **Random Forest (Tuned)** | 56.00% *(14/25)* | 81.08% | 68.54% | 95.62% | 87.75% | 81.3% | **94.0%** / 85.4% / 64.0% |
| **5-Fold Group CV** | **Gradient Boosting (Tuned)** | 48.00% *(12/25)* | **85.81%** | 66.91% | 95.13% | **90.23%** | 80.7% | **94.0%** / **90.6%** / **73.0%** |

> **Key Finding:** The pure C++ Phase 4 rule engine delivers the highest authentic-camera protection (**92.0% Specificity**, **99.05% Precision**), while **Logistic Regression** in Phase 5 leads 5-Fold Group CV with **81.86% Balanced Accuracy** and **87.8% ROC-AUC**, boosting **Region Freezing (`RF`)** recall from `46%` to `62–73%`.

### Feature Importance Across All 4 ML Models (Permutation Importance — 5-Fold Blind Test)

![4 ML Models Permutation Importance](docs/images/phase5_permutation_importance.png)

### Phase 5 Commands

```bash
# Run all 4 ML models across all 4 stages with Nested Tuning + Calibration + Permutation Importance
python 05-ML-Detection/main.py

# Fast run without nested tuning (~20s)
python 05-ML-Detection/main.py --no-tune

# Increase authentic class weight (lower false alarms)
python 05-ML-Detection/main.py --auth-weight 2.0

# Run selected models only (lr, rf, svm, gb)
python 05-ML-Detection/main.py --model lr svm
```

### Phase 5 Output Locations (`Dataset/evaluation/05_ml_detection/`)

| Path | Description |
| :--- | :--- |
| `phase4_vs_ml_summary.csv` | Side-by-side metric table comparing Phase 4 C++ rules against all 4 ML models |
| `phase4_vs_ml_dashboard.png` | 3-panel visual comparison dashboard (LOCO, 7→13 learning curve, attack recall) |
| `permutation_importance_all4.png` | Blind-test Permutation Importance plot covering all 4 ML models (including RBF SVM) |
| `stage1..4_*/` | Per-stage camera predictions, fold breakdowns, and learning curves |
| `model_internals/` | Random Forest & Gradient Boosting sample trees (PNG/TXT) and Logistic Regression signed weights |

---

## 11. Safe Cleanup Utility (`clean_outputs.py`)

Cleans only generated outputs (`Dataset/output/`, `Dataset/rejected/`, `Dataset/features/`, `Dataset/evaluation/`) and build/Python caches while **strictly preserving** `Dataset/raw/`, `.venv/`, `models/yolo11n.pt`, permanent PDF/HTML docs (`03-Forgery-Detection/docs/`, `04-Decision-Engine/docs/`), and all source code:

```bash
# Preview targets and reclaimable space before deleting
python clean_outputs.py --dry-run

# Clean a specific phase only (1, 2, 3, 4, or 5)
python clean_outputs.py --phase 3 --dry-run
python clean_outputs.py --phase 5

# Clean all generated outputs and caches
python clean_outputs.py
```
