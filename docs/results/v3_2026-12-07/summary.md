# Short-Window Tropical Forest-Loss Mapping with Earth-Observation Foundation Models

*`v3` benchmark report (2026-12-07) · South America (`spatial_gap3_v2`) · 3 seeds per model*

---

## 1. Setup & Spatial Split

We benchmark 30-day tropical forest-loss delineation on `224 × 224` pixel chips (`6.7 × 6.7 km` at 30 m) from 6-band **Harmonized Landsat Sentinel-2 (HLS)** imagery across South America (5,871 chips, 2019–2026). Each chip contains four ordered dates—`before`, two `during`, and `after` a 30-day alert window—paired with a binary alert-derived forest-loss mask (~6.2% positive pixels; components smaller than 10 pixels are ignored).

To prevent spatial leakage, nearby chips (within ~20 km) are clustered and assigned whole to training (4,682 tiles / 752 clusters), validation (586 / 157), and test (603 / 161), balanced across six ecological regions named from **RESOLVE 2017 ecoregions**. Every validation and test chip is at least **27 km** from the nearest training chip (median 51–55 km).

![Figure 1. Study area and spatial split](fig1_study_area.png)

---

## 2. Main Results: Pretraining Drives the Gain

We compare pretrained **Prithvi-EO V2** (100M and 300M) against identical randomly initialized ViTs (**Prithvi-scratch**), **TSViT**, spatio-temporal CNNs (**U-TAE**, **3D U-Net**, **2D U-Net**), per-pixel **LightGBM**, and spectral differencing (**dNBR**, **dNDVI**).

**Evaluation metrics.** Because forest loss is rare (~6.2% of pixels), overall pixel accuracy is uninformative; we evaluate on the loss class using three complementary measures (excluding ignored `<10 px` components):

**Loss Dice (F1) — Pooled and Region-Averaged.** Summing true positives (TP), false positives (FP), and false negatives (FN) over valid pixels gives:

$$
\text{Dice} = \frac{2\,\text{TP}}{2\,\text{TP} + \text{FP} + \text{FN}} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
$$

Dice balances false alarms and missed clearings without giving credit for trivial background pixels. **Pooled Dice** sums TP, FP, and FN across all 603 test tiles (weighting regions by deforested area); **Region-Avg Dice** computes pooled Dice inside each of the 6 regions `R0–R5` and averages them equally so smaller regions carry the same weight as major hotspots.

**Validation-tuned cutoff (`t*`).** Each model outputs a continuous per-pixel score *s* (for neural networks, *s* = logit(loss) − logit(no-loss)). Rather than using an arbitrary default cutoff (*s* ≥ 0), we pick the threshold `t*` that maximizes pooled Dice **strictly on validation**, then apply that fixed `t*` once to test. This puts all deep and non-DL models on the same footing.

**Average Precision (AP).** Sweeping the cutoff from high to low traces the Precision–Recall curve, and AP is the area under it:

$$
\text{AP} = \sum_k (R_k - R_{k-1})\,P_k
$$

This provides a **threshold-free** summary of how well a model ranks true clearing pixels above background across every operating point.

**Uncertainty.** Model means and `±` spreads are reported over 3 training seeds. To account for spatial autocorrelation when comparing two models, 95% confidence intervals and *p*-values use a **paired cluster bootstrap** (*B* = 4,000) resampling the **161 spatially independent test clusters** with replacement.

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

![Figure 2. Test PR curves and pooled Dice by model](fig2_benchmark_pr_ci.png)

- **Pretraining is the entire advantage:** From scratch, Prithvi (`0.475–0.476`) matches a 2D U-Net (`0.473`) with no difference between 100M and 300M. Earth-observation pretraining adds `+0.056` (300M) and `+0.046` (100M) pooled Dice—and `+0.10` region-averaged Dice. Zeroing Prithvi's backbone tokens at inference drops validation AP from `0.646` to `0.219`, confirming the model relies heavily on pretrained representations rather than its raw-band skip connection.
- **Pretraining normalization (`PN`) helps both sizes:** Tropical forest chips are much darker than global HLS averages, so dataset z-scoring distorts inputs relative to pretraining. Switching to Prithvi's native band statistics stabilizes 300M (`±0.001` vs. `±0.007`) and lifts 100M by `+0.029` region-averaged Dice (`0.542` vs. `0.513`). With `PN`, **Prithvi-100M (`0.521` / `0.542`) is nearly as strong as 300M (`0.531` / `0.546`)** and already beats U-TAE by `+0.030`.
- **Standard fine-tuning suffices:** Across 11 validation-only follow-ups on top of `Prithvi-300M (PN)` (LoRA, temporal change adapters, layer-wise LR decay, cloud attention, acquisition dates), nothing beat simple `PN` fine-tuning beyond seed noise (`±0.003`; see [`prithvi_iter_2026-12-05`](../prithvi_iter_2026-12-05/summary.md)).

---

## 3. Where Prithvi Wins—and Where Every Model Struggles

### 3.1 Biome and Dry-Forest Season

![Figure 3a. Test Dice by biome and dry-forest season](fig3a_biome_season.png)

Pretraining delivers consistent gains in moist forest (`0.610` vs. `0.569` U-TAE and `0.550` scratch), savannas (`+0.05–0.06`), flooded savannas (`+0.09–0.10`), and wet-season dry forest (`+0.172` over scratch). In **dry-season deciduous dry forest** (Chiquitano, R5), however, every model collapses (`0.21–0.30`), and pretraining's advantage disappears (`−0.084` vs. scratch, not significant; season interaction `−0.25`, 95% CI `[−0.43, −0.06]`).

### 3.2 Seasonal Background Browning

![Figure 3b. Test Dice by background browning](fig3b_browning.png)

Measuring background browning as the `before → after` NDVI drop on clear pixels `>2 px` from loss explains both the dry-forest failure and Prithvi's robustness. Under **moderate browning (`10–30%` of background browned `>0.1` NDVI)**, Prithvi's lead widens to **`+0.104`** over scratch (`0.608` vs. `0.505`), cutting browning false alarms in half (`16–35` per 1,000 browned pixels vs. `37–122` for scratch/U-TAE and `138–180` for LightGBM). Under **extreme browning (`>50%`, 82% dry forest)**, `62%` of uncleared background browns—nearly matching true clearings (`76%`)—which camouflages clearings and drops recall for every model. (The 104 `Cloudy` tiles lack enough clear background pixels to measure NDVI browning.)

### 3.3 Cloud Contamination

![Figure 3c. Test Dice stratified by 4-date cloud cover in moist forest](fig3c_clouds.png)

Cloud cover is pervasive across the test set: tiles average **`34.3%` Fmask cloud/shadow contamination** across the four dates, **`34.5%` of tiles average `>50%` cloud**, and **`61.7%` have at least one date `>50%` cloudy**. Because clear (`<10%`) tiles across the whole test set are heavily skewed toward dry-season Chiquitano dry forest, Figure 3c stratifies **moist-forest tiles** (438 of 603 test tiles) to isolate the cloud effect cleanly. Under clear skies (`<10%`), `U-TAE` (`0.637`) nearly matches `Prithvi-300M (PN)` (`0.646`); once cloud cover exceeds 30%, `U-TAE` and `scratch` drop sharply (`−0.08` to `−0.09`), while `Prithvi-300M (PN)` holds steady (`0.638` at `30–50%` cloud, `+0.081` over U-TAE) and remains strong even above `50%` cloud (`0.579`, where `dNBR` collapses to `0.109`).

### 3.4 Event Recall by Clearing Size

![Figure 3d. Event recall by clearing size at equal 50% pixel precision](fig3d_clearing_size.png)

Evaluated at a common 50% pixel precision, `Prithvi-300M (PN)` detects substantially more clearings (≥50% covered) in every size bin—from small `10–24 px` clearings (`31%` vs. `21%` for U-TAE and scratch) to large `500+ px` clearings (`64%` vs. `52%` U-TAE and `45%` scratch). Randomly initialized Prithvi stays at or below CNN level across all sizes, and small `10–24 px` clearings (~58% of all events) remain the main detection bottleneck for every method.

### 3.5 Alert-Confidence Recall

![Figure 3e. Pixel recall by alert confidence](fig3e_alert_confidence.png)

All models recall high-confidence alerts (`conf 4`) substantially better than lower-confidence alerts (`conf 2–3`): `0.65` vs. `0.46` for `Prithvi-300M (PN)` (`0.65` vs. `0.41` for `U-TAE`, `0.63` vs. `0.40` for `scratch`). Part of the remaining omission error tracks label uncertainty in lower-confidence alerts, where `Prithvi-300M (PN)` still holds a `+0.05–0.06` recall edge.

### 3.6 Error Decomposition: Boundaries vs. Missed Clearings

![Figure 3f. Spatial error decomposition into boundary FPs and missed-event FNs](fig3f_error_decomposition.png)

Compared with `U-TAE` and `Prithvi-300M (scratch)`, a larger share of `Prithvi-300M (PN)`'s false positives sit directly along clearing edges (`44–45%` within 2 pixels of true loss vs. `38%` U-TAE and `34%` scratch), while fewer of its false negatives belong to entirely missed clearings (`35%` vs. `45%` U-TAE). In other words, more of Prithvi's remaining errors are delineation disagreements rather than missed events.

---

## 4. Label Efficiency

We trained models on nested `10%`, `20%`, `50%`, and `100%` training subsets (equal optimizer steps) and evaluated all of them on the full test set.

| Model | 10% Labels | 20% Labels | 50% Labels | 100% Labels |
|---|---:|---:|---:|---:|
| **Prithvi-300M (PN)** | `0.450 ± 0.030` | **`0.498 ± 0.000`** | **`0.519 ± 0.002`** | **`0.531 ± 0.001`** |
| U-TAE | `0.441 ± 0.010` | `0.463 ± 0.011` | `0.485 ± 0.005` | `0.490 ± 0.002` |
| Prithvi-300M (scratch) | `0.424 ± 0.002` | `0.440 ± 0.004` | `0.459 ± 0.001` | `0.476 ± 0.001` |
| LightGBM (per pixel) | `0.371 ± 0.002` | `0.388 ± 0.002` | `0.389 ± 0.001` | `0.388 ± 0.001` |

![Figure 4. Label efficiency from 10% to 100% training data](fig4_label_efficiency.png)

With just **20% of the training data**, `Prithvi-300M (PN)` (`0.498` pooled / `0.506` reg-avg) already outperforms `U-TAE` trained on **100%** (`0.490` / `0.487`), and at 50% it is within `0.012` of its full-data score. Only at 10% does 300M become noisy (`±0.030`, tying U-TAE), likely because the fixed schedule leaves ~30 warmup steps.

**Note on total area estimation:** Default `argmax` underestimates test loss area (`0.86×` reference for `300M PN`, `R² = 0.40`), whereas the Dice-optimal cutoff improves per-tile fit (`R² = 0.53` vs. `0.43` U-TAE) but overestimates total area (`1.22×`). Selecting an **area-matched cutoff on validation** restores nearly unbiased test area (**`0.95×`** for `300M PN`, **`1.00×`** for `100M PN`, vs. `1.12×` for `U-TAE`) while keeping `0.521` test Dice.

---

## 5. Visual Examples

Twelve representative `6.7 × 6.7 km` test chips (three per regime, separated by horizontal dividers) in HLS false color (`SWIR1–NIR–Red`: forest = green, bare/clearing = pink, cloud = white), with seed-0 predictions at validation-tuned cutoffs:

![Figure 5. Qualitative comparison across four test regimes (three chips per regime)](fig5_qualitative_gallery.png)

1. **Clear moist forest (`r219_c303`, `r253_c371`, `r139_c204`):** `Prithvi-300M (PN)` (`Dice 0.74–0.97`) delineates clearings cleanly across R0, R3, and R5, whereas `U-TAE` and `scratch` scatter false alarms across nearby pastures and roads.
2. **Heavy wet-season cloud (`r196_c143`, `r431_c305`, `r292_c435`; 59–67% mean cloud):** `Prithvi-300M (PN)` (`0.82–0.84`) reliably recovers clearings adjacent to or under dense clouds—including `r431_c305` (88% cloud on `after`), where `U-TAE` (`0.00`) and `scratch` (`0.05`) miss the clearing entirely.
3. **Moderate seasonal browning (`r217_c311`, `r221_c310`, `r142_c068`; 25–32% browned):** As surrounding pasture dries in `After`, `Prithvi-300M (PN)` (`0.66–0.85`) isolates true clearings while `scratch` and `U-TAE` miss clearing cores and produce heavier browning false alarms.
4. **Dry-season dry forest (`r032_c342`, `r030_c325`, `r031_c334`; Chiquitano, 71–98% browned):** Uniform dry-season canopy browning defeats every model (`Dice 0.00–0.19`). `U-TAE` and `scratch` often flood large parts of the chip with browning false alarms (e.g., `r032_c342`, `r030_c325`), whereas `Prithvi-300M (PN)` avoids widespread hallucination but still misses camouflaged clearings.

---

## 6. Takeaways

- **Simple fine-tuning with pretraining normalization works best:** Matching Prithvi's pretraining band statistics and calibrating the cutoff on validation (for Dice or for area) captures essentially all of the gain—and makes the lighter `Prithvi-100M (PN)` a strong practical alternative to 300M.
- **Pretraining buys robustness and label efficiency:** The biggest gains appear in cloudy wet-season scenes, moderately browning landscapes, and low-label regimes (20% labels beating a fully trained CNN).
- **Two physical limits remain at 30 m optical resolution:** dry-season deciduous / fire-season browning in dry forests, and sub-hectare (`10–24 px`) clearings.
