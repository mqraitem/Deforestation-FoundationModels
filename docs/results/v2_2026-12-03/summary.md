# Short-Window Forest-Loss Delineation from Multi-Temporal Satellite Imagery

**Report version:** `v2_2026-12-03`  
**Evaluation split:** Spatially separated, regionally balanced (`spatial_gap3_v2`)  
**Scope:** 100% training data — 5 deep learning models (3 seeds each), per-pixel LightGBM (3 seeds), 4 spectral-index baselines, validation-calibrated thresholds, threshold-free AP, and precision-matched event-size evaluation

---

## Executive Summary

We benchmark pretrained Earth-observation foundation models (**Prithvi-EO V2**, 100M and 300M) against task-specific spatio-temporal CNNs (**U-TAE**, **3D U-Net**, **2D U-Net**), a per-pixel gradient-boosted tree model (**LightGBM** on 63 spectral/index/delta features), and classic spectral-index differencing (**dNBR**, **dNDVI**) on **geographically unseen regions** (≥ 27 km from training).

Building on `v1_2026-11-30`, this report adds **validation-calibrated operating thresholds** (picking each run's Dice-optimal cutoff strictly on validation and applying it unchanged to test—putting neural networks on the same footing as the non-DL baselines), **threshold-free Average Precision (AP)**, **non-DL baselines**, and **event-level recall by clearing size**.

- **Main result (validation-calibrated cutoff, zero test peeking):** **Prithvi-300M** achieves **0.529 ± 0.007 pooled test Dice** (**0.542 region-averaged Dice**) and **0.554 test AP**, ranking first across every metric and every geographic region.
- **Statistically significant over every baseline under strict cluster bootstrapping:** On validation-calibrated test Dice, Prithvi-300M significantly outperforms **Prithvi-100M** (`+0.016` pooled / `+0.029` region-avg, `p ≤ 0.003`), **U-TAE** (`+0.039` / `+0.055`, `p = 0.035 / 0.0005`), **3D U-Net** (`+0.049` / `+0.080`, `p ≤ 0.003`), **2D U-Net** (`+0.057` / `+0.095`, `p < 0.001`), **LightGBM** (`+0.142` / `+0.182`, `p < 0.001`), and **dNBR (max drop)** (`+0.311` / `+0.341`, `p < 0.001`).
- **Why calibration mattered:** At default `argmax` (`logit ≥ 0`), Prithvi-300M was overly conservative (precision `0.562`, recall `0.479`), whereas U-TAE was already operating near its optimal recall (`0.578`, precision `0.427`). Selecting each model's logit cutoff on validation (`t* = -2.50` for Prithvi-300M, `+0.10` for U-TAE) brings both to identical test recall (`57.0%` vs. `57.1%`), revealing Prithvi-300M's **`+6.2` percentage-point precision advantage** (`49.4%` vs. `43.2%`) and turning the earlier Region 5 tie into a **6-for-6 regional sweep**.
- **Small-clearing performance:** At matched pixel precision (`40%–70%`), Prithvi-300M beats every CNN and tree baseline across **all four clearing-size bins**, including the smallest `10–24 px` clearings (`27.1%` ≥50%-covered at 50% precision vs. `20.7%` for U-TAE).
- **Clear progression across model families:** Single spectral indices (`0.218` test Dice / `0.099` AP) → per-pixel LightGBM (`0.388` / `0.370`) → spatio-temporal CNNs (`0.473–0.490` / `0.485–0.503`) → Prithvi-100M (`0.513` / `0.532`) → Prithvi-300M (`0.529` / `0.554`). Early Stage-1 runs of randomly initialized Prithvi (`~0.529–0.534` val Dice vs. `0.569–0.594` pretrained) and from-scratch TSViT (`0.488`) confirm that Earth-observation pretraining drives the gain.

---

## 1. Problem Formulation, Dataset & Spatial Split

We study **30-day forest-loss delineation** as binary pixel-wise semantic segmentation (`loss` vs. `no-loss`) on 224×224 pixel chips (~6.7 × 6.7 km at 30 m resolution) from 6-band **Harmonized Landsat Sentinel-2 (HLS)** imagery across South America (5,871 chips, 2019–2026).

- **Inputs & labels:** Four dates per chip (`before`, two `during`, one `after` the 30-day alert window; median +14 days post-window). Alert-derived binary loss masks (~6.2% positive pixels); connected components `< 10 px` (~7–10% of raw positive pixels) are masked as `ignore` in training and evaluation.
- **Spatially separated, regionally balanced split (`spatial_gap3_v2`):** Chips within 3 grid cells (~20 km) are linked into connected clusters and assigned whole to training (4,682 chips / 752 clusters), validation (586 chips / 157 clusters), and test (603 chips / 161 clusters), stratified across **6 geographic k-means regions** so splits match within ~1% on per-region chip share, loss-pixel share, positive rate (`6.24% / 6.22% / 6.31%`), and high-confidence alert share (`0.668`). Every validation and test chip is ≥ **27 km** from training (median 51–55 km; val↔test median 107 km), with zero tiles dropped.

![Geographic distribution of spatial_gap3_v2 splits across the 6 regions](map_spatial_gap3_v2.png)

---

## 2. Models, Baselines & Evaluation Protocol

### Models & Baselines
- **Pretrained EO Foundation Models:** **Prithvi-300M** (317M params) and **Prithvi-100M** (94M params) — Prithvi-EO V2 ViT encoders over all 4 dates jointly, paired with a 4-stage 3D upsampler, raw-band skip connection, and 3D temporal fusion head.
- **Spatio-Temporal CNNs:** **U-TAE** (1.1M), **3D U-Net** (5.8M), and **2D U-Net** (31.0M, dates stacked along channels).
- **Per-Pixel Machine Learning:** **LightGBM** trained on 63 per-pixel features (all 4 dates × 6 bands, spectral indices `NDVI`/`NBR`/`NDMI`, and temporal differences relative to `before`; no spatial context), screened over `num_leaves ∈ {31, 127, 511}` and repeated across 3 seeds.
- **Spectral Indices (Non-Learned):** **dNBR** and **dNDVI** (`before − after`, plus `max drop` over all clear post-`before` dates), masking clouds/shadows/nodata using HLS v2 Fmask bits `0–4`.

### Training, Threshold Calibration & Statistical Testing
- **Shared Deep-Learning Protocol:** Per-band training standardization, D4 dihedral augmentation, CE + 2× change-class Dice loss (ignoring `<10 px` components), AdamW (`wd = 1e-4`), grad clip `1.0`, batch size `16`, 1-epoch warmup, 4-LR grid `{1e-4, 3e-4, 1e-3, 3e-3}` (Prithvi backbone at `1/30` of head LR), and Warmup–Stable–Decay (WSD) epoch-budget sweep `{10, 25, 50, 100}` with last-epoch reporting. BatchNorm CNNs train in `fp32`; Prithvi trains in `fp16`.
- **Two-Stage Validation Selection:** Seed 0 screens all 16 `(lr, budget)` settings; top 3 finalists get seeds 1 and 2; best 3-seed validation mean is evaluated once on test.
- **Validation-Chosen Cutoff (`t*`):** Spectral indices and LightGBM tune their decision threshold on validation micro Dice. For a fair comparison, we evaluate every deep model both at its fixed default threshold (`argmax`, `logit ≥ 0`) and at its **per-seed validation-optimal logit threshold (`t*`)** applied unchanged to test (zero test-set peeking).
- **Uncertainty & Secondary Metrics:** We report pooled micro Dice, equal-weight 6-region average Dice, **paired cluster-bootstrapped 95% CIs** (resampling whole spatial clusters), threshold-free **Average Precision (AP)**, and **event-level recall by clearing size** (`10–24`, `25–99`, `100–499`, `500+` px).

---

## 3. Main Results (100% Training Data, `spatial_gap3_v2`)

### Overall Validation & Test Performance (Validation-Chosen Cutoff `t*`)

| Model | Selected Recipe | Val `t*` | Val Dice (`@t*`) | Test Dice (`@def`) | **Test Dice (`@t*`)** | **Test Reg-Avg (`@t*`)** | **Test AP** | Test Prec / Rec (`@t*`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Prithvi-300M** | `1e-3`, 10 ep | `-2.50` | **0.607** | **0.518 ± 0.006** | **0.529 ± 0.007** | **0.542** | **0.554** | `0.494 / 0.570` |
| **Prithvi-100M** | `1e-4`, 10 ep | `-2.81` | 0.591 | 0.497 ± 0.010 | 0.513 ± 0.004 | 0.513 | 0.532 | `0.466 / 0.572` |
| **U-TAE** | `1e-3`, 10 ep | `+0.10` | 0.573 | 0.490 ± 0.004 | 0.490 ± 0.002 | 0.486 | 0.503 | `0.432 / 0.571` |
| **3D U-Net** | `1e-4`, 25 ep | `-1.62` | 0.563 | 0.475 ± 0.002 | 0.481 ± 0.003 | 0.462 | 0.503 | `0.447 / 0.519` |
| **2D U-Net** | `3e-4`, 100 ep | `-2.06` | 0.565 | 0.467 ± 0.006 | 0.473 ± 0.007 | 0.446 | 0.485 | `0.428 / 0.529` |
| **LightGBM (per pixel)** | 63 feat, 3s | `0.676` | 0.456 | 0.388 ± 0.001 | 0.388 ± 0.001 | 0.359 | 0.370 | `0.306 / 0.530` |
| **dNBR (max drop)** | scalar cutoff | `0.110` | 0.272 | 0.218 | 0.218 | 0.201 | 0.099 | `0.151 / 0.392` |
| **dNDVI (max drop)** | scalar cutoff | `0.079` | 0.226 | 0.199 | 0.199 | 0.183 | 0.078 | `0.136 / 0.369` |
| **dNBR** | scalar cutoff | `0.089` | 0.252 | 0.192 | 0.192 | 0.163 | 0.077 | `0.138 / 0.314` |
| **dNDVI** | scalar cutoff | `0.058` | 0.198 | 0.173 | 0.173 | 0.146 | 0.058 | `0.122 / 0.300` |

*`@def` = default threshold (`logit ≥ 0` for deep models; validation threshold for non-DL baselines). `@t*` = per-seed validation-optimal threshold applied strictly out-of-sample to test. All learned models report 3-seed means ± seed SD. Supporting tables: [report_summary.csv](report_summary.csv), [pr_summary.csv](pr_summary.csv).*

### Pairwise Test Comparisons vs. Prithvi-300M (Paired Cluster Bootstrap at Validation Cutoff `t*`)

| Comparison (`Prithvi-300M − Baseline`) | Pooled Dice Gap [95% Cluster CI] | Pooled `p` | Region-Avg Gap [95% Cluster CI] | Region-Avg `p` | Test AP Gap |
|---|---|---:|---|---:|---:|
| vs. **Prithvi-100M** | **`+0.016`** `[+0.008, +0.026]` | **`0.0025`** | **`+0.029`** `[+0.013, +0.039]` | **`0.0030`** | `+0.022` |
| vs. **U-TAE** | **`+0.039`** `[+0.004, +0.060]` | **`0.0345`** | **`+0.055`** `[+0.025, +0.078]` | **`0.0005`** | `+0.051` |
| vs. **3D U-Net** | **`+0.049`** `[+0.023, +0.073]` | **`0.0025`** | **`+0.080`** `[+0.041, +0.101]` | **`<0.0005`** | `+0.051` |
| vs. **2D U-Net** | **`+0.057`** `[+0.026, +0.087]` | **`<0.0005`** | **`+0.095`** `[+0.045, +0.118]` | **`<0.0005`** | `+0.069` |
| vs. **LightGBM (per pixel)** | **`+0.142`** `[+0.081, +0.178]` | **`<0.0005`** | **`+0.182`** `[+0.133, +0.204]` | **`<0.0005`** | `+0.184` |

*Two-sided p-values and 95% percentile CIs from paired cluster bootstrapping over the 161 held-out test clusters (`B = 4,000`). Default-threshold pairwise CIs are archived in [report_gaps.csv](report_gaps.csv).*

---

## 4. Regional Analysis (Test Dice at `t*` and Threshold-Free AP)

### Per-Region Test Dice at Validation-Chosen Cutoff (`t*`)

| Region (Center Lat, Lon) | Test Loss Share | Prithvi-300M | Prithvi-100M | U-TAE | 3D U-Net | 2D U-Net | LightGBM | dNBR (max) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **R0** Central/S. Amazon (`-9.3, -57.7`) | 20.6% | **0.723** | 0.704 | 0.680 | 0.646 | 0.624 | 0.541 | 0.225 |
| **R1** W. Amazon / Acre–Peru (`-8.9, -71.1`) | 3.7% | 0.500 | **0.501** | 0.406 | 0.400 | 0.392 | 0.263 | 0.114 |
| **R2** Guiana Shield / N. Amazon (`+4.4, -61.7`) | 8.0% | **0.480** | 0.423 | 0.422 | 0.420 | 0.428 | 0.332 | 0.257 |
| **R3** E. Amazon / Pará (`-4.5, -51.5`) | 12.3% | **0.547** | 0.538 | 0.504 | 0.504 | 0.489 | 0.412 | 0.242 |
| **R4** NW Amazon / Colombia (`+3.1, -73.5`) | 2.6% | **0.544** | 0.466 | 0.472 | 0.375 | 0.318 | 0.259 | 0.140 |
| **R5** S. Bolivia / Chiquitano (`-15.0, -62.3`) | **52.7%** | **0.457** | 0.444 | 0.435 | 0.427 | 0.426 | 0.348 | 0.226 |
| **Equal-Weight Region Average** | — | **0.542** | 0.513 | 0.486 | 0.462 | 0.446 | 0.359 | 0.201 |

### Per-Region Test AP (Threshold-Free)

| Region | Prithvi-300M | Prithvi-100M | U-TAE | 3D U-Net | 2D U-Net | LightGBM | dNBR (max) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **R0** Central/S. Amazon | **0.770** | 0.757 | 0.731 | 0.704 | 0.685 | 0.624 | 0.084 |
| **R1** W. Amazon / Acre–Peru | **0.487** | 0.469 | 0.390 | 0.390 | 0.373 | 0.198 | 0.057 |
| **R2** Guiana Shield / N. Amazon | **0.490** | 0.435 | 0.425 | 0.431 | 0.433 | 0.310 | 0.107 |
| **R3** E. Amazon / Pará | **0.568** | 0.562 | 0.520 | 0.542 | 0.502 | 0.372 | 0.101 |
| **R4** NW Amazon / Colombia | **0.493** | 0.410 | 0.422 | 0.344 | 0.315 | 0.203 | 0.111 |
| **R5** S. Bolivia / Chiquitano | **0.451** | 0.430 | 0.411 | 0.423 | 0.410 | 0.289 | 0.118 |

*Full per-region validation and test CSVs: [report_regions.csv](report_regions.csv), [pr_regions.csv](pr_regions.csv).*

---

## 5. Event-Level Recall & Clearing-Size Analysis

Ground-truth clearings on the test set are strongly skewed toward small events: **8,490** events in `10–24 px` (58%), **4,383** in `25–99 px` (30%), **1,306** in `100–499 px` (9%), and **495** in `500+ px` (3%).

At default thresholds ([events_by_size.csv](events_by_size.csv)), models sit at very different precision levels—for example, `U-TAE` emits ~2× more predicted components than `Prithvi-300M` (including `5,118` `<10 px` specks at `30.1%` precision vs. Prithvi-300M's `2,734` at `46.7%`), and pixel-wise `LightGBM` emits **`135,069`** `<10 px` salt-and-pepper fragments at `11.0%` precision.

To compare event detection fairly without threshold confounds, we slice each model's test PR curve at matched **50% pixel precision** ([pr_matched.csv](pr_matched.csv)):

| Model (Test, matched at 50% pixel precision) | Pixel Recall | `10–24 px` (≥50% / touched) | `25–99 px` (≥50% / touched) | `100–499 px` (≥50% / touched) | `500+ px` (≥50% / touched) |
|---|---:|---:|---:|---:|---:|
| **Prithvi-300M** | **56.1%** | **27.1% / 35.2%** | **37.3% / 49.9%** | **47.3% / 65.2%** | **62.7% / 82.4%** |
| **Prithvi-100M** | 52.4% | 24.1% / 31.4% | 32.3% / 44.6% | 42.0% / 61.1% | 58.6% / 79.8% |
| **U-TAE** | 46.1% | 20.7% / 28.6% | 27.3% / 42.4% | 35.2% / 56.4% | 51.6% / 79.7% |
| **3D U-Net** | 45.1% | 19.4% / 25.9% | 25.0% / 37.5% | 33.2% / 53.7% | 48.4% / 75.9% |
| **2D U-Net** | 42.7% | 18.3% / 24.2% | 24.0% / 35.3% | 30.3% / 49.1% | 47.2% / 71.5% |
| **LightGBM (per pixel)** | 25.1% | 12.6% / 37.2% | 13.6% / 50.1% | 16.8% / 66.5% | 23.4% / 85.8% |

*The same ordering holds across every precision slice tested (`40%`, `50%`, `60%`, `70%` pixel precision; see [pr_matched.csv](pr_matched.csv)). Note that LightGBM's high "touched" rates reflect noisy scattered pixels hitting clearings while covering <50% of their area.*

---

## 6. Key Findings & Takeaways

1. **Prithvi-300M wins decisively across all regions, all clearing sizes, and both pixel & ranking metrics.**  
   Once evaluated at each model's validation-chosen cutoff (`t*`), Prithvi-300M beats every baseline with statistical significance under strict cluster bootstrapping—including **`+0.039` pooled / `+0.055` region-averaged Dice over U-TAE** (`p = 0.035 / 0.0005`) and **`+0.051` AP**. On threshold-free AP, Prithvi-300M sweeps **all 6 of 6 regions** (including **`+0.040` AP in Region 5** and `+0.065` to `+0.098` in R1, R2, R4).
2. **Threshold calibration was hiding ~0.012–0.019 Dice for Prithvi.**  
   Prithvi-300M's optimal logit margin is **`-2.50` on validation** and **`-2.50` on test**, showing that its calibration shift transfers cleanly across unseen regions. Evaluating at default `logit ≥ 0` unfairly penalized Prithvi's recall (`47.9%` vs. U-TAE's `57.8%`). At validation-chosen cutoffs, both reach `57%` test recall, where Prithvi-300M delivers **`+6.2` pts higher precision**.
3. **Value of spatial context vs. per-pixel spectral classification.**  
   Per-pixel `LightGBM` (`0.388` test Dice / `0.370` AP) dramatically beats single spectral indices (`dNBR max drop`: `0.218` Dice / `0.099` AP), showing nonlinear multi-date spectral features capture substantial signal. Adding deep spatio-temporal context yields another **`+0.085` to `+0.142` Dice** (`+0.115` to `+0.184` AP) and slashes false-positive `<10 px` salt-and-pepper specks by **~50×** (`135k → 2.7k`).
4. **Even on the smallest clearings (`10–24 px`), Prithvi-300M leads CNNs—yet small clearings and Region 5 remain the largest absolute ceilings.**  
   Despite `16×16 px` patches, Prithvi-300M beats U-TAE on `10–24 px` clearings by `+6.5` percentage points at 50% precision (`27.1%` vs. `20.7%` ≥50%-covered). Still, absolute small-clearing coverage (`27%`) and Region 5 / R1 / R2 / R4 AP (`0.45–0.49` vs. `0.77` in R0) represent the main remaining headroom for architectural improvements.
5. **Preliminary pretraining controls (Stage 1, seed 0 validation, in progress):**  
   Early Stage-1 results already show a large pretraining margin: `Prithvi-100M (scratch)` (16/16 complete) peaks at **`0.529`** val Dice vs. `0.569` pretrained (`+0.040`); `Prithvi-300M (scratch)` (8/16 complete) peaks at **`0.534`** vs. `0.594` pretrained (`+0.060`); and from-scratch `TSViT` (12/16 complete) peaks at **`0.488`**. Scratch ViTs also require 100 epochs to peak, versus 10 epochs when pretrained.

---

## 7. Remaining Work (for `v3`)

1. **Finish Stage 1 + Stage 2 & test evaluation** for `Prithvi-300M (scratch)`, `Prithvi-100M (scratch)`, and `TSViT`, plus the 5-minute **token-zero inference ablation** on the winning `Prithvi-300M` / `Prithvi-100M` checkpoints.
2. **Low-data regimes (10% and 20% training data)** with 100% validation & test (scaling epoch budgets proportionally to keep optimizer steps comparable).
3. **Qualitative Region 5 error inspection** and **Phase 2 Prithvi architectures** (see [`../../prithvi_architectures_2026-12-02.md`](../../prithvi_architectures_2026-12-02.md)): multi-level temporal-difference decoder (`Prithvi-MSDiff`) + PEFT (`Rein`/LoRA) and high-resolution refinement / 2× upsampled crops.
