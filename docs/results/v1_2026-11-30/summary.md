# Short-Window Forest-Loss Delineation from Multi-Temporal Satellite Imagery

**Report version:** `v1_2026-11-30`  
**Evaluation split:** Spatially separated, regionally balanced (`spatial_gap3_v2`)  
**Scope:** 100% training data, first 5 models (3 random seeds each)

---

## Executive Summary

We investigate whether pretrained Earth-observation foundation models (**Prithvi-EO V2**, 100M and 300M parameters) outperform task-specific spatio-temporal convolutional architectures (**U-TAE**, **3D U-Net**, **2D U-Net**) at mapping recent forest loss from short-window multispectral satellite time series when evaluated on **geographically unseen regions**.

- **Main result:** Under a unified training and model-selection protocol on spatially held-out regions (≥ 27 km from training), **Prithvi-300M achieves the highest accuracy on both validation and held-out test**, reaching **0.518 pooled test Dice** (**0.520 region-averaged Dice**).
- **Significant scaling and CNN margins:** Using paired cluster-bootstrapped 95% confidence intervals (resampling whole spatial clusters), Prithvi-300M significantly outperforms **Prithvi-100M** (`+0.020` pooled / `+0.036` region-avg, `p ≤ 0.016`), **3D U-Net** (`+0.043` / `+0.070`, `p ≤ 0.006`), and **2D U-Net** (`+0.051` / `+0.089`, `p ≤ 0.003`).
- **Regional pattern vs. U-TAE:** Prithvi-300M outperforms **U-TAE** (the strongest CNN baseline tested so far) in every one of the 5 Amazonian/northern sub-regions (`+0.024` to `+0.047`; `0.605` vs. `0.551` pooled outside Region 5). However, both models tie in **Region 5** (southern Bolivia/Chiquitano, `0.433` vs. `0.435`), which holds **52.7% of all test loss pixels**, leaving the overall cluster-bootstrapped difference vs. U-TAE noisy on pooled Dice (`+0.028`, `p = 0.21`) and borderline on equal-weight region average (`+0.033`, `p = 0.076`).
- **Short fine-tuning wins under geographic shift:** All three top-performing models (`Prithvi-300M`, `Prithvi-100M`, `U-TAE`) peak at **10 epochs** and degrade substantially when trained for 50–100 epochs, indicating rapid regional overfitting when training longer.

---

## 1. Problem Formulation & Dataset

We formulate short-window deforestation mapping as **binary pixel-wise semantic segmentation** (`loss` vs. `no-loss`) over 224×224 pixel chips (~6.7 × 6.7 km at 30 m native resolution) from **Harmonized Landsat Sentinel-2 (HLS)** imagery across South America.

- **Inputs:** Each sample is a 4-timestep stack of 6 multispectral bands (Blue, Green, Red, NIR, SWIR-1, SWIR-2):
  1. one `before` image preceding a 30-day forest-loss alert window,
  2. two `during` images acquired inside the 30-day window, and
  3. one `after` image following the window (median +14 days post-window).
- **Supervision:** Binary forest-loss masks derived from alert records across **5,871 chips** spanning 2019–2026 (~6.2% positive pixels overall). Very small connected components (`< 10` pixels, ~7–10% of raw alert pixels) are masked as `ignore` in both the training loss and evaluation metrics so models are neither forced to fit sub-hectare label noise nor penalized for detecting genuine small clearings.
- **Scope note:** Because the `after` observation follows the 30-day window and chips are sampled around known alert activity, this benchmark measures **short-window retrospective forest-loss delineation** rather than zero-lag operational alert triggering over alert-free forest.

---

## 2. Spatially Separated Evaluation Split

In remote sensing, random tile splits place training and test chips immediately adjacent to one another, letting models exploit local landscape, soil, and phenology memorization. To measure **out-of-region spatial generalization**, we construct a cluster-blocked split (`spatial_gap3_v2`):

1. **Spatial clustering:** Chips within 3 grid cells (~20 km) of each other are grouped into connected spatial clusters, and **entire clusters** are assigned to training, validation, or test—keeping 100% of chips (zero dropped buffer tiles).
2. **Minimum geographic gap:** Every validation and test chip is at least **27 km** (4 grid cells) from every training chip (median **51–55 km**), and validation and test are separated by ≥ 27 km from each other (median **107 km**). Four giant deforestation-front clusters (>150 chips each) are kept in training.
3. **Regional stratification:** Chips are partitioned into **6 geographic sub-regions** via k-means on `(lon, lat)`. Cluster assignment balances all splits within ~1% on per-region chip share, per-region loss-pixel share, overall positive fraction, and high-confidence alert share:

| Split | Chips | Spatial Clusters | Loss Pixel Fraction | High-Confidence Alert Share |
|---|---:|---:|---:|---:|
| **Training** | 4,682 | 752 | 6.24% | 0.668 |
| **Validation** | 586 | 157 | 6.22% | 0.668 |
| **Testing** | 603 | 161 | 6.31% | 0.668 |

![Geographic distribution of spatial_gap3_v2 splits across the 6 regions](split_v2_map.png)

---

## 3. Models & Experimental Protocol

### Models Evaluated
- **Prithvi-300M** (317M params) & **Prithvi-100M** (94M params): Pretrained Prithvi-EO V2 masked-autoencoder Vision Transformer backbones processing all 4 dates jointly, paired with a 4-stage 3D transposed-convolution spatial upsampler, a raw-band skip connection, and a 3D temporal fusion head.
- **U-TAE** (1.1M params): Compact multi-scale U-Net with Lightweight Temporal Attention Encoding across dates—a strong domain-specific baseline for satellite time series.
- **3D U-Net** (5.8M params): Spatio-temporal 3D convolutional encoder-decoder operating jointly over `(time, height, width)`.
- **2D U-Net** (31.0M params): Standard U-Net baseline with the 4 timesteps flattened into the input channel dimension (24 channels).

### Training & Selection Protocol
All models share an identical, controlled training and model-selection protocol:
- **Normalization & Augmentation:** Per-band training-set standardization; random dihedral (D4) flips and 90° rotations applied identically across all 4 timesteps and the label mask during training.
- **Loss & Optimization:** Cross-Entropy + 2× soft Dice loss on the `loss` class (ignoring `<10 px` components), AdamW (`weight_decay = 1e-4`), global gradient-norm clipping (`1.0`), batch size `16`, and 1-epoch linear warmup. BatchNorm CNN baselines train in `fp32`; Prithvi models train with mixed precision (`fp16`).
- **Learning-Rate Grid:** Four learning rates `{1e-4, 3e-4, 1e-3, 3e-3}` for every model. For Prithvi models, the grid value sets the randomly initialized decoder/head learning rate while the pretrained ViT backbone trains at `1/30` of that rate.
- **Epoch Budget as a Hyperparameter (WSD):** Rather than fixing a single epoch count or using validation early stopping, we sweep total training budgets of `{10, 25, 50, 100}` epochs using a **Warmup–Stable–Decay (WSD)** schedule (constant LR during the stable phase, linear decay to `0.001×` over the final 20% of each budget, branching shorter budgets from shared stable-phase snapshots) and always report the final epoch.
- **Two-Stage Validation Selection & Statistical Testing:** Seed 0 screens all 16 `(lr, budget)` configurations per model on validation only; the top 3 configurations are repeated with seeds 1 and 2, and the best configuration by 3-seed mean validation micro Dice is evaluated once on the held-out test set.
- **Metrics & Uncertainty:** We report both **pooled micro Dice** (pixel-weighted globally) and **region-averaged Dice** (mean of micro Dice across the 6 regions, weighting each region equally), averaged over 3 seeds. Pairwise differences use a **paired cluster bootstrap** (10,000 resamples over whole spatial clusters) to account for spatial correlation within clusters.

---

## 4. Results (100% Training Data)

### Overall Validation & Test Performance

| Model | Params | Selected Recipe (`lr`, budget) | Val Pooled Dice | Val Region-Avg | Test Pooled Dice | Test Region-Avg |
|---|---:|---|---:|---:|---:|---:|
| **Prithvi-300M** | 317M | `1e-3` (backbone `3.3e-5`), 10 ep | **0.589 ± 0.007** | **0.539** | **0.518 ± 0.006** | **0.520** |
| **Prithvi-100M** | 94M | `1e-4` (backbone `3.3e-6`), 10 ep | 0.569 ± 0.008 | 0.518 | 0.497 ± 0.010 | 0.484 |
| **U-TAE** | 1.1M | `1e-3`, 10 ep | 0.573 ± 0.004 | 0.524 | 0.490 ± 0.004 | 0.487 |
| **3D U-Net** | 5.8M | `1e-4`, 25 ep | 0.554 ± 0.006 | 0.511 | 0.475 ± 0.002 | 0.450 |
| **2D U-Net** | 31.0M | `3e-4`, 100 ep | 0.552 ± 0.004 | 0.506 | 0.467 ± 0.006 | 0.431 |

*All Dice values are change-class micro Dice averaged across 3 seeds (± seed SD shown for pooled Dice). Source: [test_report_summary.csv](test_report_summary.csv).*

### Pairwise Test Comparisons vs. Prithvi-300M (Paired Cluster Bootstrap)

| Comparison (`Prithvi-300M − Baseline`) | Pooled Gap [95% Cluster CI] | Pooled `p` | Region-Avg Gap [95% Cluster CI] | Region-Avg `p` |
|---|---|---:|---|---:|
| vs. **U-TAE** | `+0.028` `[-0.019, +0.054]` | `0.207` | `+0.033` `[-0.004, +0.051]` | `0.076` |
| vs. **Prithvi-100M** | **`+0.020`** `[+0.007, +0.038]` | **`0.003`** | **`+0.036`** `[+0.004, +0.048]` | **`0.016`** |
| vs. **3D U-Net** | **`+0.043`** `[+0.013, +0.068]` | **`0.006`** | **`+0.070`** `[+0.029, +0.088]` | **`0.0002`** |
| vs. **2D U-Net** | **`+0.051`** `[+0.015, +0.084]` | **`0.003`** | **`+0.089`** `[+0.033, +0.108]` | **`<0.0001`** |

*Two-sided bootstrap p-values and 95% percentile CIs from 10,000 paired resamples of the 161 test clusters. Full pairwise matrix: [test_report_gaps.csv](test_report_gaps.csv).*

### Per-Region Test Breakdown (3-Seed Mean Dice)

| Region (Center Lat, Lon) | Test Loss Share | Prithvi-300M | Prithvi-100M | U-TAE | 3D U-Net | 2D U-Net |
|---|---:|---:|---:|---:|---:|---:|
| **R0** Central/Southern Amazon (`-9.3, -57.7`) | 20.6% | **0.726** | 0.720 | 0.679 | 0.651 | 0.631 |
| **R1** Western Amazon / Acre–Peru (`-8.9, -71.1`) | 3.7% | **0.434** | 0.433 | 0.410 | 0.366 | 0.375 |
| **R2** Guiana Shield / Northern Amazon (`+4.4, -61.7`) | 8.0% | **0.466** | 0.426 | 0.421 | 0.430 | 0.428 |
| **R3** Eastern Amazon / Pará (`-4.5, -51.5`) | 12.3% | 0.547 | **0.548** | 0.503 | 0.513 | 0.501 |
| **R4** Northwestern Amazon / Colombia (`+3.1, -73.5`) | 2.6% | **0.511** | 0.376 | 0.472 | 0.329 | 0.242 |
| **R5** Southern Bolivia / Chiquitano (`-15.0, -62.3`) | **52.7%** | 0.433 | 0.400 | **0.435** | 0.410 | 0.410 |
| **Non-R5 Pooled (R0–R4 combined)** | 47.3% | **0.605** | 0.590 | 0.551 | 0.540 | 0.527 |
| **Equal-Weight Region Average (R0–R5)** | — | **0.520** | 0.484 | 0.487 | 0.450 | 0.431 |

*Full per-region validation and test breakdown: [test_report_regions.csv](test_report_regions.csv).*

---

## 5. Analysis & Key Takeaways

1. **Clear advantage and scale effect for Prithvi-300M under spatial OOD.**  
   Prithvi-300M leads on both validation and test, beats 3D U-Net and 2D U-Net by `+0.043` to `+0.089` Dice with high statistical confidence, and outperforms its smaller 100M counterpart by `+0.020` pooled / `+0.036` region-averaged (`p ≤ 0.016`). Notably, the largest gains appear on equal-weight regional averages, reflecting stronger generalization across sparser, harder-to-learn regions such as R4 (Colombia) and R2 (Guiana Shield).
2. **Geographic concentration in Region 5 dominates pooled uncertainty.**  
   Across the five Amazonian/northern regions (`R0–R4`), Prithvi-300M outperforms U-TAE in every single region by `+0.024` to `+0.047` (`0.605` vs. `0.551` pooled outside R5). In contrast, **Region 5** (southern Bolivia/Chiquitano) alone contributes **52.7% of all test loss pixels**, and all models perform substantially worse there (`~0.40–0.43`, where Prithvi-300M and U-TAE tie). Because just a handful of dense clusters carry most of Region 5's loss pixels, resampling whole clusters yields wide CIs for `Prithvi-300M − U-TAE` on pooled Dice (`p = 0.207`), while equal-weight region averaging sharpens the gap (`+0.033`, `p = 0.076`).
3. **Short training budgets prevent regional memorization.**  
   All three top models (`Prithvi-300M`, `Prithvi-100M`, `U-TAE`) selected **10 epochs**—the lowest budget in our `{10, 25, 50, 100}` grid—and degraded steadily with longer training (e.g., Prithvi-300M dropped from `0.589` at 10 epochs to `0.562` at 100 epochs on validation; U-TAE dropped from `0.573` to `0.535`). Under geographic holdout, extended fine-tuning memorizes regional spectral characteristics of training clusters rather than transferable forest-loss signatures.
4. **Consistent model ordering despite a uniform val-to-test shift.**  
   Every model drops by `~0.07–0.08` pooled Dice from validation to test. Per-region scores show this shift is concentrated in Region 5 (where held-out test clusters score `~0.40–0.43` vs. `~0.54–0.60` in validation), affecting all architectures equally while preserving relative model rankings.

---

## 6. Planned Next Experiments

1. **Complete the baseline suite:** Finish evaluating the remaining architectures under the same protocol—including lightweight local temporal CNNs (`liteta_noprithvi`, `local_unet`), `Prithvi-tiny`, `TSViT`, bi-temporal (`before`/`after`-only) change-detection models (`FC-Siam-diff`, `TinyCD`, `BIT`), and Prithvi+CNN fusion variants.
2. **Mechanistic controls for Prithvi-300M:**
   - *Token-zero ablation at inference:* verify directly that the ViT backbone's tokens (rather than the raw-band skip connection and 3D head alone) carry the predictive gain.
   - *Random-initialization control:* train Prithvi-300M from scratch under the exact same protocol to separate the benefit of Earth-observation pretraining from model scale and architecture.
3. **Label-efficiency (low-data) sweep:** Repeat the benchmark at **10% and 20% training data** to test whether foundation-model pretraining widens the spatial-generalization margin when labeled training regions are scarce.
4. **Diagnostic error analysis & secondary metrics:** Investigate why all models drop to `~0.40–0.43` in Region 5 (e.g., dry-forest seasonality, fire scars, or cloud dynamics), and supplement pixel micro Dice with threshold-free Average Precision (AP) and event-level recall/precision stratified by clearing size.
