# Project 4 Results & Error Analysis Summary

## 1. Local CPU Runtime Benchmark
- Measured dummy pipeline throughput: **19.58 FPS** (target minimum: **10.0 FPS**)
- Configured liveness threshold: **0.697** | Face cosine threshold: **0.144** | Open-set threshold: **0.3151**

## 2. Detector & Alignment Results
- **LFW (1000 images):** YuNet achieves **100.0%** detection rate at **254.6 CPU FPS** (`3.93 ms/img`), vs SCRFD at **100.0%** and **19.6 FPS**.
- **CelebA-Spoof (1000 images):** YuNet and SCRFD both reach **98.4%** detection rate, with YuNet at **39.7 FPS** vs SCRFD at **25.2 FPS**.
- **5-Point Alignment (LFW 6,000 pairs):** Mean accuracy improves from **98.33% +/- 0.68%** to **99.85% +/- 0.17%**, and `TAR@FAR=1%` rises from **97.73%** to **99.83%**.

## 3. Open-Set & Attribute Slices
- **Open-Set:** Gallery **1680**, Known Probes **7484**, Unknown Probes **1000** -> **DIR@1%FAR = 99.69%** (threshold `0.3151`).
- **Attribute Slices:** Overall LFW **99.85%**, Eyeglasses **99.93%** (`-0.08 pp`), Sunglasses **100.0%** (`-0.15 pp`), Hat **99.87%** (`-0.02 pp`), Harsh Lighting **99.86%** (`-0.01 pp`).

## 4. Spoof & Cross-Dataset Error Analysis
- **CelebA-Spoof Per-Type (525 samples each, BPCER = 0.42%):**
  - Highest error is on `07_pc` (**APCER = 67.24%**, **ACER = 33.83%**), followed by `05_upper_body_mask` (**APCER = 19.43%**, **ACER = 9.92%**) and `03_a4` (**APCER = 9.9%**, **ACER = 5.16%**).
  - Lowest error types include `10_3d_mask` (**0.0% APCER**, **0.21% ACER**), `06_region_mask` (**0.38% APCER**, **0.4% ACER**), `01_photo` (**1.14% APCER**, **0.78% ACER**), and `04_face_mask` (**1.33% APCER**, **0.88% ACER**).
- **LCC-FASD Cross-Dataset (18,827 images total):**
  - Overall **APCER = 23.52%**, **BPCER = 19.1%**, **ACER = 21.31%**.
  - Split breakdown (`group` reflects `lcc_split`): `LCC_FASD_training` (**19.53% ACER**), `LCC_FASD_evaluation` (**23.44% ACER**), and `LCC_FASD_development` (**28.1% ACER**, **36.69% APCER**).
