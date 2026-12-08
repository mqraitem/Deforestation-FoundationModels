# Earth-Observation Foundation Models for Short-Window Tropical Forest-Loss Delineation

**Version:** `v3_2026-12-07` · **Split:** `spatial_gap3_v2` (≥ 27 km train–eval separation) · **Operating point:** Validation-tuned cutoffs (`t*`) applied once to test (3 seeds)

---

## Abstract & Key Findings

We evaluate pretrained Earth-observation foundation models (**Prithvi-EO V2**, 100M and 300M) against randomly initialized controls (**Prithvi-scratch**, **TSViT**), spatio-temporal CNNs (**U-TAE**, **3D U-Net**, **2D U-Net**), per-pixel gradient-boosted trees (**LightGBM**), and spectral-index differencing (**dNBR**, **dNDVI**) on **30-day forest-loss delineation** across South America. All models are trained and evaluated on a geographically separated, regionally balanced split (`spatial_gap3_v2`; 603 test tiles across 161 independent spatial clusters).

- **EO pretraining—not ViT architecture—drives the gain:** `Prithvi-300M` with pretraining band normalization (**PN**) reaches **`0.531 ± 0.001`** pooled test Dice (**`0.546`** region-averaged, **`0.559`** AP), beating the identical randomly initialized ViT by **`+0.056`** pooled / **`+0.103`** region-avg (`p ≤ 0.005`) and the best CNN (`U-TAE`) by **`+0.041`** / **`+0.059`** (`p ≤ 0.005`). From scratch, Prithvi (`0.475–0.476`) sits at or below CNNs with zero scaling between 100M and 300M.
- **Matching pretraining normalization matters—and makes 100M nearly match 300M:** Switching from training-split band statistics to Prithvi-EO V2's global pretraining statistics lifts `100M` by **`+0.029`** region-avg test Dice (`0.542` vs. `0.513`, CI `[+0.016, +0.048]`) and stabilizes `300M` (`±0.001` vs. `±0.007`). With `PN`, `100M` (`0.521` pooled, `0.542` reg-avg) already beats `U-TAE` by `+0.030` (`p < 0.05`) and trails `300M` by only `+0.011` pooled (`+0.004` reg-avg, n.s.).
- **5× label efficiency:** Trained on just **20% of the training data**, `Prithvi-300M (PN)` (`0.498` pooled / `0.506` reg-avg) **outperforms `U-TAE` trained on 100%** (`0.490` / `0.487`).
- **Where pretraining helps—and where all models fail:** Prithvi's lead is largest under **wet-season cloud cover (`+0.070` over scratch)**, **mixed savannas (`+0.09–0.10`)**, and **moderate seasonal browning (`+0.104`, cutting browning false alarms by ≥50%)**. Every model collapses in **dry-season deciduous dry forest** (Chiquitano, R5; Dice `0.21–0.30`), where `62%` of uncleared background pixels brown by `>0.1` NDVI, hiding true clearings.
- **Better object detection and calibrated area estimation:** At equal 50% pixel precision, `Prithvi-300M (PN)` detects more clearings in every size bin (`10–24 px`: `31%` vs. `21%` U-TAE/scratch), shifts errors from missed clearings toward boundary disagreements, and achieves nearly unbiased total area (`0.95×` reference) with a validation area-matched cutoff.

---

## 1. Task, Dataset & Spatial Split

Each sample is a `224 × 224` pixel chip (~6.7 × 6.7 km at 30 m) from 6-band **Harmonized Landsat Sentinel-2 (HLS)** imagery across South America (5,871 chips, 2019–2026) with four ordered dates (`before`, two `during`, `after` a 30-day alert window) and alert-derived binary forest-loss masks (~6.2% positive pixels; components `<10 px` masked as ignore). To eliminate spatial leakage, chips within ~20 km are grouped into connected clusters and assigned whole to training (4,682 tiles / 752 clusters), validation (586 / 157), and test (603 / 161), stratified across six geographic regions mapped to **RESOLVE 2017 ecoregions** (`≥27 km` min and `51–55 km` median train-to-eval distance; zero tiles dropped).

![Figure 1. Study area and spatial_gap3_v2 split](fig1_study_area.png)

---

## 2. Main Benchmark & Pretraining Attribution

Every model's operating threshold `t*` (maximizing pooled validation Dice) is selected strictly on validation and applied unchanged to test. Paired significance is tested via cluster bootstrapping (`B = 4,000` over the 161 test clusters).

| Model | Test Pooled Dice | Test Region-Avg | Test AP | Val Pooled Dice | Δ vs. `300M PN` (Pooled, 95% CI) |
|---|---:|---:|---:|---:|---:|
| **Prithvi-300M (PN)** | **0.531 ± 0.001** | **0.546** | **0.559** | **0.622** | — |
| Prithvi-300M (dataset norm) | 0.529 ± 0.007 | 0.542 | 0.554 | 0.607 | +0.002 [−0.009, +0.022] |
| **Prithvi-100M (PN)** | **0.521 ± 0.001** | **0.542** | **0.544** | **0.605** | **+0.011** [+0.003, +0.021]** |
| Prithvi-100M (dataset norm) | 0.513 ± 0.004 | 0.513 | 0.532 | 0.591 | **+0.018** [+0.008, +0.038]** |
| U-TAE | 0.490 ± 0.002 | 0.487 | 0.503 | 0.573 | **+0.041** [+0.016, +0.066]** |
| 3D U-Net | 0.481 ± 0.003 | 0.462 | 0.503 | 0.563 | **+0.051** [+0.029, +0.080]** |
| Prithvi-300M (scratch) | 0.476 ± 0.001 | 0.443 | 0.491 | 0.548 | **+0.056** [+0.022, +0.088]** |
| Prithvi-100M (scratch) | 0.475 ± 0.004 | 0.444 | 0.487 | 0.549 | **+0.056** [+0.026, +0.086]** |
| 2D U-Net | 0.473 ± 0.007 | 0.447 | 0.485 | 0.565 | **+0.058** [+0.030, +0.092]** |
| TSViT | 0.427 ± 0.009 | 0.406 | 0.420 | 0.506 | **+0.104** [+0.062, +0.142]** |
| LightGBM (per pixel) | 0.388 ± 0.001 | 0.359 | 0.370 | 0.456 | **+0.144** [+0.097, +0.181]** |
| dNBR (max drop) | 0.218 | 0.200 | 0.099 | 0.272 | **+0.313** [+0.196, +0.407]** |

*\* `p < 0.05`, \*\* `p < 0.01` (paired cluster bootstrap).*

![Figure 2. Test PR curves and paired cluster-bootstrap CIs](fig2_benchmark_pr_ci.png)

- **Clean pretraining attribution:** Both scratch Prithvi architectures (`0.475–0.476`) perform no better than a 2D U-Net (`0.473`), while EO pretraining adds `+0.056` (`300M`) and `+0.046` (`100M`) pooled Dice—and `+0.10` region-averaged Dice. Token-zero ablations on validation (`AP 0.646 → 0.219`) confirm that the segmentation head depends heavily on Prithvi's backbone tokens rather than the raw-band skip connection.
- **Simple recipe suffices:** Beyond matching Prithvi's pretraining band statistics (`PN`), an 11-variant validation study (layer-wise LR decay, LoRA, temporal change adapters, cloud-biased attention, acquisition dates, and task augmentations; see [`prithvi_iter_2026-12-05`](../prithvi_iter_2026-12-05/summary.md)) stayed within `±0.003` of standard `PN` fine-tuning.

---

## 3. Where Pretraining Wins—and Why Everything Fails in Dry Forest

Stratifying test predictions by **RESOLVE biome**, **season**, **Fmask cloud fraction**, **clear-pixel NDVI browning** (`NDVI_before − NDVI_after` on background pixels `>2 px` from loss), and **clearing size** reveals the physical mechanisms behind the aggregate gap.

![Figure 3. Stratified test diagnostics across biome, browning, clearing size, and error types](fig3_error_stratification.png)

- **Cloudy & wet-season robustness:** Pretraining delivers its biggest gains under wet-season and heavy-cloud conditions (`>50%` mean cloud: `0.576` vs. `0.506` scratch / `0.530` U-TAE, while `dNBR` collapses to `0.07`) as well as moist forest (`0.610`) and mixed savannas (`+0.09–0.10`).
- **Resistance to moderate seasonal browning:** On tiles where `10–30%` of background pixels brown (`>0.1` NDVI drop), `Prithvi-300M (PN)` widens its lead to **`+0.104`** over scratch (`0.608` vs. `0.505`), cutting false alarms per 1,000 browned background pixels by **more than half** (`16–35` vs. `37–122` for scratch/U-TAE and `138–180` for LightGBM).
- **Universal collapse in dry-season deciduous dry forest (Chiquitano, R5):** Test contains nearly twice the dry-forest loss of validation (`385k` vs. `206k` px). In dry-season dry forest, **`62%` of uncleared background pixels brown by `>0.1` NDVI** (nearly matching the `76%` of true loss pixels, vs. `35%` on validation). Every model drops to `0.21–0.30` Dice because widespread leaf-off / fire-season browning hides clearings (tile browning correlates negatively with recall, Spearman `−0.27` to `−0.42`). Pretraining shows a strong season interaction in dry forest: **`+0.172`** over scratch in wet season vs. `−0.084` (n.s., lower recall) in dry season.
- **Object detection & error character:** At equal 50% pixel precision, `Prithvi-300M (PN)` leads every clearing-size bin (`10–24 px`: `31%` vs. `21%`; `500+ px`: `64%` vs. `52%` U-TAE / `45%` scratch), though `10–24 px` clearings (~58% of events, ~7% of pixels) remain hardest for all models. More of Prithvi's false positives sit at clearing edges (`45%` within 2 px vs. `38%` U-TAE / `34%` scratch) and fewer of its misses are whole clearings (`35%` vs. `45%` U-TAE). All models recall high-confidence (`conf 4`) alerts far better than `conf 2–3` (`0.65` vs. `0.46` for PN).

---

## 4. Label Efficiency & Area Accounting

Using nested `10%`, `20%`, `50%`, and `100%` training subsets (equalized optimizer steps, 3 seeds, full validation and test):

| Model | 10% Labels | 20% Labels | 50% Labels | 100% Labels |
|---|---:|---:|---:|---:|
| **Prithvi-300M (PN)** | `0.450 ± 0.030` | **`0.498 ± 0.000`** | **`0.519 ± 0.002`** | **`0.531 ± 0.001`** |
| U-TAE | `0.441 ± 0.010` | `0.463 ± 0.011` | `0.485 ± 0.005` | `0.490 ± 0.002` |
| Prithvi-300M (scratch) | `0.424 ± 0.002` | `0.440 ± 0.004` | `0.459 ± 0.001` | `0.476 ± 0.001` |
| LightGBM (per pixel) | `0.371 ± 0.002` | `0.388 ± 0.002` | `0.389 ± 0.001` | `0.388 ± 0.001` |

![Figure 4. Label efficiency and tile-level deforested area accounting](fig4_label_efficiency_area.png)

- **5× label savings:** At **20% of labels**, `Prithvi-300M (PN)` (`0.498` pooled / `0.506` reg-avg) already beats `U-TAE` trained on **100%** (`0.490` / `0.487`) and exceeds `U-TAE` at 20% by `+0.035` (`CI [+0.022, +0.051]`). At 10%, the fixed schedule leaves only ~30 warmup steps, destabilizing one 300M seed (`±0.030`); scaling warmup steps is an easy fix for extreme low-data regimes.
- **Area estimation depends on the chosen operating point:** Default `argmax` underestimates total test loss area (`0.86×` for `Prithvi-300M PN`, `R² = 0.40`), whereas the Dice-optimal cutoff `t*` improves tile-level fit (`R² = 0.53` vs. `0.43` U-TAE) but overestimates total area (`1.22×`). Choosing an **area-matched cutoff on validation** (`t = −1.14` for `300M PN`, `−1.27` for `100M PN`) restores nearly unbiased test area (**`0.95×`** for `300M PN`, **`1.00×`** for `100M PN`, vs. `1.12×` for `U-TAE`) while retaining `0.521` test Dice.

---

## 5. Qualitative Comparison

Four representative test chips (`6.7 × 6.7 km`, HLS false-color `SWIR1–NIR–Red` where forest appears green, bare clearings magenta, and clouds white) illustrate the regimes above:

![Figure 5. Qualitative test-set gallery across four regimes](fig5_qualitative_gallery.png)

1. **Clear moist forest (`r219_c303`, R0):** `Prithvi-300M (PN)` cleanly delineates the clearing (`Dice 0.97`, 47 FP), while `U-TAE` (`0.79`) and `scratch` (`0.62`) scatter false alarms across nearby pastures.
2. **Heavy wet-season cloud (`r196_c143`, R1, 65% mean cloud / 80% on `after`):** Pretraining enables `Prithvi-300M (PN)` (`0.83`) to recover the clearing despite heavy cloud cover where `U-TAE` (`0.63`) and especially `scratch` (`0.12`) break down.
3. **Moderate seasonal browning (`r217_c311`, R0, 32% browned):** As surrounding pasture dries in the `After` image, `Prithvi-300M (PN)` (`0.79`) isolates the true forest clearings cleanly while `U-TAE` (`0.54`) and `scratch` (`0.56`) miss half the main clearing and add edge/browning false positives.
4. **Dry-season Chiquitano dry forest (`r032_c342`, R5, 71% browned):** Uniform canopy browning in `After` breaks every model (`Dice 0.03–0.07`). While `U-TAE` and `scratch` flood most of the tile with browning false alarms (`>32k` FP), `Prithvi-300M (PN)` avoids widespread hallucination (`1.9k` FP) but still misses the camouflaged clearing.

---

## 6. Takeaways & Remaining Bottlenecks

1. **Simple, well-normalized foundation-model fine-tuning wins:** Matching pretraining band statistics (`PN`) and tuning the decision cutoff on validation (`t*` for delineation, or area-matched for area accounting) delivers strong, low-variance gains across biomes, cloud regimes, clearing sizes, and label budgets—with `Prithvi-100M (PN)` offering a highly competitive lighter alternative.
2. **Two concrete physical limits remain for 30 m optical HLS monitoring:** (i) **dry-season deciduous / fire-season browning** (where separating leaf-off from burn scars via NBR and/or explicit seasonality conditioning merits targeted study), and (ii) **sub-hectare (`10–24 px`) clearings**, which account for most events (`58%`) and remain fundamentally constrained by 30 m spatial resolution.
