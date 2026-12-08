# Short-Window Tropical Forest-Loss Mapping with Earth-Observation Foundation Models

*`v3` benchmark report (2026-12-07) · South America (`spatial_gap3_v2`) · 3 seeds per model*

---

## 1. Setup & Spatial Split

We benchmark 30-day tropical forest-loss delineation on `224 × 224` pixel chips (`6.7 × 6.7 km` at 30 m) from 6-band **Harmonized Landsat Sentinel-2 (HLS)** imagery across South America (5,871 chips, 2019–2026). Each chip contains four ordered dates—`before`, two `during`, and `after` a 30-day alert window—paired with a binary alert-derived forest-loss mask (~6.2% positive pixels; components smaller than 10 pixels are ignored).

To prevent spatial leakage, nearby chips (within ~20 km) are clustered and assigned whole to training (4,682 tiles / 752 clusters), validation (586 / 157), and test (603 / 161), balanced across six ecological regions named from **RESOLVE 2017 ecoregions**. Every validation and test chip is at least **27 km** from the nearest training chip (median 51–55 km).

![Study area and spatial split](fig1_study_area.png)

---

## 2. Main Results: Pretraining Drives the Gain

We compare pretrained **Prithvi-EO V2** (100M and 300M) against identical randomly initialized ViTs (**Prithvi-scratch**), **TSViT**, spatio-temporal CNNs (**U-TAE**, **3D U-Net**, **2D U-Net**), per-pixel **LightGBM**, and spectral differencing (**dNBR**, **dNDVI**). Every model's cutoff is picked once on validation (maximizing pooled validation Dice) and applied unchanged to test; significance uses paired cluster bootstrapping over the 161 test clusters.

| Model | Test Pooled Dice | Test Region-Avg | Test AP | Val Pooled Dice | Gap vs. `300M PN` (95% CI) |
|---|---:|---:|---:|---:|---:|
| **Prithvi-300M (pretraining norm)** | **0.531 ± 0.001** | **0.546** | **0.559** | **0.622** | — |
| Prithvi-300M (dataset norm) | 0.529 ± 0.007 | 0.542 | 0.554 | 0.607 | +0.002 [−0.009, +0.022] |
| **Prithvi-100M (pretraining norm)** | **0.521 ± 0.001** | **0.542** | **0.544** | **0.605** | +0.011 [+0.003, +0.021]** |
| Prithvi-100M (dataset norm) | 0.513 ± 0.004 | 0.513 | 0.532 | 0.591 | +0.018 [+0.008, +0.038]** |
| U-TAE | 0.490 ± 0.002 | 0.487 | 0.503 | 0.573 | +0.041 [+0.016, +0.066]** |
| 3D U-Net | 0.481 ± 0.003 | 0.462 | 0.503 | 0.563 | +0.051 [+0.029, +0.080]** |
| Prithvi-300M (scratch) | 0.476 ± 0.001 | 0.443 | 0.491 | 0.548 | +0.056 [+0.022, +0.088]** |
| Prithvi-100M (scratch) | 0.475 ± 0.004 | 0.444 | 0.487 | 0.549 | +0.056 [+0.026, +0.086]** |
| 2D U-Net | 0.473 ± 0.007 | 0.447 | 0.485 | 0.565 | +0.058 [+0.030, +0.092]** |
| TSViT | 0.427 ± 0.009 | 0.406 | 0.420 | 0.506 | +0.104 [+0.062, +0.142]** |
| LightGBM (per pixel) | 0.388 ± 0.001 | 0.359 | 0.370 | 0.456 | +0.144 [+0.097, +0.181]** |
| dNBR (max drop) | 0.218 | 0.200 | 0.099 | 0.272 | +0.313 [+0.196, +0.407]** |

*\*\* `p < 0.01` (paired cluster bootstrap).*

![Test PR curves and pooled Dice by model](fig2_benchmark_pr_ci.png)

- **Pretraining is the entire advantage:** From scratch, Prithvi (`0.475–0.476`) matches a 2D U-Net (`0.473`) with no difference between 100M and 300M. Earth-observation pretraining adds `+0.056` (300M) and `+0.046` (100M) pooled Dice—and `+0.10` region-averaged Dice. Zeroing Prithvi's backbone tokens at inference drops validation AP from `0.646` to `0.219`, confirming the model relies heavily on pretrained features rather than its raw-band skip connection.
- **Pretraining normalization (`PN`) helps both sizes:** Tropical forest chips are much darker than global HLS averages, so dataset z-scoring distorts inputs relative to pretraining. Switching to Prithvi's native band statistics stabilizes 300M (`±0.001` vs. `±0.007`) and lifts 100M by `+0.029` region-averaged Dice (`0.542` vs. `0.513`). With `PN`, **Prithvi-100M (`0.521` / `0.542`) is nearly as strong as 300M (`0.531` / `0.546`)** and already beats U-TAE by `+0.030`.
- **Standard fine-tuning suffices:** Across 11 validation-only follow-ups on top of `Prithvi-300M (PN)` (LoRA, temporal change adapters, layer-wise LR decay, cloud attention, acquisition dates), nothing beat simple `PN` fine-tuning beyond seed noise (`±0.003`; see [`prithvi_iter_2026-12-05`](../prithvi_iter_2026-12-05/summary.md)).

---

## 3. Where Prithvi Wins—and Where Every Model Struggles

Stratifying test results by biome, season, seasonal browning, clearing size, and error type shows where pretraining pays off and what limits all models.

![Stratified test performance by biome, seasonal browning, and clearing size](fig3_error_stratification.png)

- **Wet-season clouds and mixed landscapes:** Pretraining helps most in cloudy wet-season scenes (`>50%` cloud: `0.576` for `300M PN` vs. `0.506` scratch and `0.530` U-TAE, while `dNBR` collapses to `0.07`), moist forest (`0.610`), and mixed savanna/flooded landscapes (`+0.09–0.10` over both CNN and scratch). Deep models handle clouds well on their own; hard cloud masking hurts by discarding signal under thin haze.
- **Moderate seasonal browning:** When `10–30%` of clear background pixels brown (`>0.1` NDVI drop between `before` and `after`), Prithvi's lead widens to **`+0.104`** over scratch (`0.608` vs. `0.505`), with **less than half as many browning false alarms** (`16–35` per 1,000 browned pixels vs. `37–122` for scratch/U-TAE and `138–180` for LightGBM).
- **Dry-season dry forest (shared failure mode):** Every model drops to `0.21–0.30` Dice in dry-season deciduous dry forest (Chiquitano, R5), where **`62%` of uncleared background pixels brown by `>0.1` NDVI**—nearly matching the `76%` of actual loss pixels. Widespread leaf-off and fire-season browning hides true clearings and cuts recall across all models. In dry forest, pretraining adds `+0.172` over scratch in the wet season but loses that edge (`−0.084`, not significant) in the dry season.
- **Clearing size and error character:** At equal 50% pixel precision, `Prithvi-300M (PN)` catches more clearings in every size bin (`10–24 px`: `31%` vs. `21%`; `500+ px`: `64%` vs. `52%` U-TAE / `45%` scratch), though `10–24 px` clearings (58% of all events) remain hardest for everyone.

| Model (Test, Tuned Cutoff) | Recall (`conf 4` alerts) | Recall (`conf 2–3`) | FPs Within 2 px of Loss | FNs in Totally Missed Clearings |
|---|---:|---:|---:|---:|
| **Prithvi-300M (PN)** | **0.65** | **0.46** | **45%** | **35%** |
| U-TAE | 0.65 | 0.41 | 38% | 45% |
| Prithvi-300M (scratch) | 0.63 | 0.40 | 34% | 26% |
| LightGBM (per pixel) | 0.58 | 0.43 | 24% | 12% |

More of Prithvi's false positives are boundary disagreements along real clearings (`45%`), and fewer of its misses are completely overlooked events (`35%` vs. `45%` for U-TAE). Every model recalls confirmed (`conf 4`) alerts much better than lower-confidence ones.

---

## 4. Label Efficiency & Area Estimation

We trained models on nested `10%`, `20%`, `50%`, and `100%` training subsets (equal optimizer steps) and tested all of them on the full test set.

| Model | 10% Labels | 20% Labels | 50% Labels | 100% Labels |
|---|---:|---:|---:|---:|
| **Prithvi-300M (PN)** | `0.450 ± 0.030` | **`0.498 ± 0.000`** | **`0.519 ± 0.002`** | **`0.531 ± 0.001`** |
| U-TAE | `0.441 ± 0.010` | `0.463 ± 0.011` | `0.485 ± 0.005` | `0.490 ± 0.002` |
| Prithvi-300M (scratch) | `0.424 ± 0.002` | `0.440 ± 0.004` | `0.459 ± 0.001` | `0.476 ± 0.001` |
| LightGBM (per pixel) | `0.371 ± 0.002` | `0.388 ± 0.002` | `0.389 ± 0.001` | `0.388 ± 0.001` |

![Label efficiency and tile-level area estimation](fig4_label_efficiency_area.png)

- **~5× label savings:** With just **20% of the training data**, `Prithvi-300M (PN)` (`0.498` pooled / `0.506` reg-avg) already beats `U-TAE` trained on **100%** (`0.490` / `0.487`). At 10%, the fixed schedule gives only ~30 warmup steps, making 300M noisy across seeds (`±0.030`, tying U-TAE).
- **Area estimation depends on the cutoff:** Default `argmax` underestimates total test loss area (`0.86×` for `300M PN`), while the Dice-optimal cutoff improves per-tile fit (`R² = 0.53` vs. `0.43` U-TAE) but overestimates total area (`1.22×`). Picking an **area-matched cutoff on validation** brings test area close to unbiased (**`0.95×`** for `300M PN`, **`1.00×`** for `100M PN`, vs. `1.12×` for U-TAE) while keeping `0.521` test Dice.

---

## 5. Visual Examples

Four representative `6.7 × 6.7 km` test chips in HLS false color (`SWIR1–NIR–Red`: forest = green, bare/clearing = pink, cloud = white), with seed-0 predictions at validation-tuned cutoffs:

![Qualitative comparison across four test regimes](fig5_qualitative_gallery.png)

1. **Clear moist forest (`r219_c303`):** `Prithvi-300M (PN)` cleanly outlines the clearing (`Dice 0.97`), while `U-TAE` (`0.79`) and `scratch` (`0.62`) scatter false alarms across nearby pastures.
2. **Heavy wet-season cloud (`r196_c143`, 65% cloud / 80% on `after`):** `Prithvi-300M (PN)` (`0.83`) recovers the clearing beside dense clouds where `U-TAE` (`0.63`) misses half and `scratch` (`0.12`) fails.
3. **Moderate seasonal browning (`r217_c311`, 32% browned):** As surrounding pasture browns in `After`, `Prithvi-300M (PN)` (`0.79`) isolates the true clearings while `U-TAE` (`0.54`) and `scratch` (`0.56`) miss half the main clearing and add false positives.
4. **Dry-season dry forest (`r032_c342`, Chiquitano, 71% browned):** Uniform canopy browning defeats every model (`Dice 0.03–0.07`). `U-TAE` and `scratch` flood most of the chip with false alarms (`>32k` FP); `Prithvi-300M (PN)` avoids widespread false alarms (`1.9k` FP) but still misses the camouflaged clearing.

---

## 6. Takeaways

- **Simple fine-tuning with pretraining normalization works best:** Matching Prithvi's pretraining band statistics and tuning the cutoff on validation (for Dice or for area) captures essentially all of the gain—and makes the lighter `Prithvi-100M (PN)` a strong practical alternative to 300M.
- **Pretraining buys robustness and label efficiency:** The biggest gains appear in cloudy wet-season scenes, moderately browning landscapes, and low-label regimes (20% labels beating a fully trained CNN).
- **Two physical limits remain at 30 m optical resolution:** dry-season deciduous / fire-season browning in dry forests, and sub-hectare (`10–24 px`) clearings.
