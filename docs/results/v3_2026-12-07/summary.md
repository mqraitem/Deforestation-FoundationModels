# Short-Window Tropical Forest-Loss Mapping with Earth-Observation Foundation Models

*`v3` benchmark report (2026-12-07; numbers updated 2026-12-08 after the codebase audit, see [`decisions_2026-12-07`](../../audits/decisions_2026-12-07.md) and Section 7) · South America (`spatial_gap3_v2`) · 3 seeds per model*

*Figures are generated from the result tables by [`figures.py`](../../../figures.py) (`python figures.py`); the values behind Figures 3a–c are saved to `artifacts/tables/spatial_gap3_v2/datapct-1/figure_strata.csv`.*

---

## 1. Setup & Spatial Split

We benchmark 30-day tropical forest-loss delineation on `224 × 224` pixel chips (`6.7 × 6.7 km` at 30 m) from 6-band **Harmonized Landsat Sentinel-2 (HLS)** imagery across South America (5,871 chips, 2019–2026). Each chip contains four ordered dates—`before`, two `during`, and `after` a 30-day alert window—paired with a binary alert-derived forest-loss mask (~6.2% positive pixels; components smaller than 10 pixels are ignored).

To prevent spatial leakage, nearby chips (within ~20 km) are clustered and assigned whole to training (4,682 tiles / 752 clusters), validation (586 / 157), and test (603 / 161), balanced across six ecological regions named from **RESOLVE 2017 ecoregions**. Chips in different splits are separated by at least three empty `6.7 km` grid cells, so every validation and test chip is at least **25 km** from the nearest training chip (minimum centre-to-centre distance `25.4 km`; median 51–55 km).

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

**Uncertainty.** All values are means over 3 training seeds; `±` is the standard deviation across seeds (LightGBM: 3 seeds; spectral differencing is deterministic). We report no bootstrap intervals or significance tests.

**Model selection.** Hyperparameters (learning rate × epoch budget) are selected in two stages on validation Dice at the default cutoff (`argmax`): seed 0 screens the grid, the top 3 settings get seeds 1–2, and the best 3-seed mean wins. The tuned cutoff `t*` is then fitted on validation for the selected runs and used for every thresholded result below.

| Model | Test Pooled Dice | Test Region-Avg | Test AP | Val Pooled Dice |
|---|---:|---:|---:|---:|
| **Prithvi-300M (pretraining norm)** | **0.531 ± 0.001** | **0.546 ± 0.002** | **0.559** | **0.622** |
| Prithvi-300M (dataset norm) | 0.529 ± 0.007 | 0.542 ± 0.006 | 0.554 | 0.607 |
| **Prithvi-100M (pretraining norm)** | **0.521 ± 0.001** | **0.542 ± 0.004** | **0.544** | **0.605** |
| Prithvi-100M (dataset norm) | 0.513 ± 0.004 | 0.513 ± 0.006 | 0.532 | 0.591 |
| U-TAE | 0.502 ± 0.005 | 0.504 ± 0.003 | 0.522 | 0.578 |
| 3D U-Net | 0.481 ± 0.003 | 0.462 ± 0.005 | 0.503 | 0.563 |
| Prithvi-300M (scratch) | 0.476 ± 0.001 | 0.443 ± 0.001 | 0.491 | 0.548 |
| Prithvi-100M (scratch) | 0.475 ± 0.004 | 0.443 ± 0.004 | 0.487 | 0.549 |
| 2D U-Net | 0.473 ± 0.007 | 0.446 ± 0.012 | 0.485 | 0.565 |
| TSViT | 0.427 ± 0.009 | 0.406 ± 0.012 | 0.420 | 0.505 |
| LightGBM (per pixel) | 0.387 ± 0.002 | 0.358 ± 0.002 | 0.371 | 0.455 |
| dNBR (max drop) | 0.219 | 0.202 | 0.101 | 0.272 |

*Test AP and validation Dice are seed means. Changes from the 2026-12-07 version: U-TAE was retrained with a corrected output head (Section 7, C1); LightGBM and the spectral baselines were rerun after a reflectance fix (`≤ 0.002`); region-averaged Dice now assigns each tile to its own region.*

![Figure 2. Test PR curves and pooled Dice by model](fig2_benchmark_pr_ci.png)

- **Pretraining is the entire advantage:** From scratch, Prithvi (`0.475–0.476`) matches a 2D U-Net (`0.473`) with no difference between 100M and 300M. Earth-observation pretraining adds `+0.055` (300M) and `+0.046` (100M) pooled Dice—and `+0.10` region-averaged Dice. Zeroing Prithvi's backbone tokens at inference drops validation AP from `0.646` to `0.219`, and removing the raw-band skip costs the pretrained model nothing overall (Section 2.1): the model relies on its pretrained representations.
- **Pretraining normalization (`PN`) helps both sizes:** Tropical forest chips are much darker than global HLS averages, so dataset z-scoring distorts inputs relative to pretraining. Switching to Prithvi's native band statistics stabilizes 300M (`±0.001` vs. `±0.007`) and lifts 100M by `+0.029` region-averaged Dice (`0.542` vs. `0.513`). With `PN`, **Prithvi-100M (`0.521` / `0.542`) is nearly as strong as 300M (`0.531` / `0.546`)** and still beats U-TAE (`+0.019` pooled, `+0.038` region-averaged).
- **Best CNN:** `Prithvi-300M (PN)` leads `U-TAE` by `+0.029` pooled and `+0.042` region-averaged Dice; the region-averaged gap is larger because the biggest per-region gaps are in R2 (`+0.077`) and R4 (`+0.080`), which together hold only ~11% of test loss pixels, while R5 (half of all test loss pixels) shows the smallest (`+0.019`).
- **Standard fine-tuning suffices:** Across 11 validation-only follow-ups on top of `Prithvi-300M (PN)` (LoRA, temporal change adapters, layer-wise LR decay, cloud attention, acquisition dates), nothing beat simple `PN` fine-tuning beyond seed noise (`±0.003`; see [`prithvi_iter_2026-12-05`](../prithvi_iter_2026-12-05/summary.md)).

### 2.1 Ablation: Raw-Band Skip Connection

Prithvi's segmentation head concatenates the raw input bands with the upsampled encoder features. We retrained `Prithvi-300M` (PN and scratch) without this concatenation, 3 seeds each at the selected settings (`3e-4 @ 25` and `1e-4 @ 100` epochs).

| Model | Test Pooled Dice | Test Region-Avg | Val Pooled Dice | Event recall `10–24 px` | `25–99` | `100–499` | `500+` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prithvi-300M (PN) | 0.531 ± 0.001 | 0.546 ± 0.002 | 0.622 | 0.432 | 0.580 | 0.736 | 0.902 |
| Prithvi-300M (PN), no raw bands | 0.530 ± 0.001 | 0.541 ± 0.001 | 0.616 | 0.402 | 0.566 | 0.728 | 0.894 |
| Prithvi-300M (scratch) | 0.476 ± 0.001 | 0.443 ± 0.001 | 0.548 | 0.508 | 0.659 | 0.791 | 0.919 |
| Prithvi-300M (scratch), no raw bands | 0.403 ± 0.042 | 0.363 ± 0.047 | 0.442 | 0.295 | 0.389 | 0.527 | 0.778 |

*Event recall = share of reference clearings touched by the prediction at the tuned cutoff, by clearing size.*

- **Pretrained:** the encoder features carry nearly all the information. Without raw bands, pooled Dice is unchanged (`0.530` vs. `0.531`); the only consistent loss is on the smallest clearings (`10–24 px` recall `0.402` vs. `0.432`), plausibly because the full-resolution bands add detail below Prithvi's `16 × 16` patch size. We keep the raw bands in all main results.
- **Scratch:** without raw bands, the randomly initialized ViT loses recall at every clearing size and becomes unstable: 2 of 3 seeds predicted no loss on validation until the learning-rate decay phase (epochs ~75–88 of 100). Even the best seed (`0.474` validation Dice at the default cutoff) stays below the scratch model with raw bands (`0.528`).
- **Implication:** the raw-band skip props up the scratch baseline, not the pretrained model. Without it, the pretraining gain widens from `+0.055` to `+0.127` pooled Dice, so the headline comparison is, if anything, conservative.

---

## 3. Where Prithvi Wins—and Where Every Model Struggles

### 3.1 Biome and Dry-Forest Season

![Figure 3a. Test Dice by biome and dry-forest season](fig3a_biome_season.png)

Pretraining delivers consistent gains in moist forest (`0.610` vs. `0.580` U-TAE and `0.550` scratch; 440 tiles), savannas (`+0.04` over U-TAE, `+0.06` over scratch), flooded savannas (`+0.05` / `+0.10`; only 16 tiles), and wet-season dry forest (`0.437` vs. `0.388` U-TAE and `0.265` scratch). In **dry-season deciduous dry forest** (Chiquitano, R5; 46 tiles), however, every model collapses (`0.21–0.30`), and pretraining's advantage disappears (`0.213` vs. `0.244` U-TAE and `0.298` scratch). The pretrained-minus-scratch gap thus swings by `−0.26` from wet to dry season in dry forest (`+0.172` → `−0.085`; seed-mean point estimates on small strata).

*Season is the season of the `after` date (Section 7); 37% of test tiles span a season change between `before` and `after`.*

### 3.2 Seasonal Background Browning

![Figure 3b. Test Dice by background browning](fig3b_browning.png)

Measuring background browning as the `before → after` NDVI drop on clear pixels `>2 px` from loss explains both the dry-forest failure and Prithvi's robustness. Under **moderate browning (`10–30%` of background browned `>0.1` NDVI; 77 tiles)**, Prithvi's lead widens to **`+0.103`** over scratch (`0.608` vs. `0.505`) and `+0.050` over U-TAE (`0.558`). At equal browning, Prithvi raises the fewest false alarms on browned background: per 1,000 background pixels with a `0.1–0.2` NDVI drop, `16` (moist forest, dry season) and `35` (dry forest, dry season), vs. `26` and `104` for U-TAE, `46` and `121` for scratch, and `143` and `196` for LightGBM. Under **extreme browning (`>50%`; 59 tiles, 85% of their loss pixels in dry forest)**, every model drops to `0.27–0.29`: in dry-season dry forest, `62%` of clear background pixels brown by `>0.1` NDVI, nearly as many as true clearing pixels (`76%`), which camouflages clearings. (The 105 `Cloudy` tiles have fewer than 1,000 clear background pixels, too few to measure NDVI browning.)

### 3.3 Cloud Contamination

![Figure 3c. Test Dice stratified by 4-date cloud cover in moist forest](fig3c_clouds.png)

Cloud cover is pervasive across the test set: tiles average **`34.3%` Fmask cloud/shadow contamination** across the four dates, **`34.5%` of tiles average `>50%` cloud**, and **`61.7%` have at least one date `>50%` cloudy**. Because clear (`<10%`) tiles across the whole test set are heavily skewed toward dry-season Chiquitano dry forest, Figure 3c stratifies **moist-forest tiles** (440 of 603 test tiles) to isolate the cloud effect cleanly. Under clear skies (`<10%`), `U-TAE` (`0.659`) slightly outperforms `Prithvi-300M (PN)` (`0.646`); once cloud cover exceeds 30%, `U-TAE` and `scratch` drop (`−0.08` and `−0.06` at `30–50%` cloud, `−0.12` and `−0.09` above `50%`), while `Prithvi-300M (PN)` holds steady (`0.636` at `30–50%` cloud, `+0.056` over U-TAE) and remains strong even above `50%` cloud (`0.579` vs. `0.541` U-TAE, where `dNBR` collapses to `0.109`). Pretraining's advantage over the best CNN is therefore a cloud-robustness advantage: it vanishes on clear moist-forest scenes.

*Neural models receive unmasked imagery (clouds included), whereas LightGBM and the spectral baselines mask Fmask cloud/shadow pixels (Section 7).*

### 3.4 Event Recall by Clearing Size

![Figure 3d. Event recall by clearing size at equal 50% pixel precision](fig3d_clearing_size.png)

Evaluated at a common 50% pixel precision, `Prithvi-300M (PN)` detects substantially more clearings (≥50% covered) in every size bin—from small `10–24 px` clearings (`31%` vs. `25%` for U-TAE and `21%` for scratch) to large `500+ px` clearings (`64%` vs. `55%` U-TAE and `45%` scratch). Randomly initialized Prithvi stays at or below CNN level across all sizes, and small `10–24 px` clearings (~58% of all events) remain the main detection bottleneck for every method.

### 3.5 Alert-Confidence Recall

![Figure 3e. Pixel recall by alert confidence](fig3e_alert_confidence.png)

All models recall high-confidence alerts (`conf 4`) substantially better than lower-confidence alerts (`conf 2–3`): `0.65` vs. `0.46` for `Prithvi-300M (PN)` (`0.64` vs. `0.40` for `U-TAE`, `0.63` vs. `0.40` for `scratch`). Part of the remaining omission error tracks label uncertainty in lower-confidence alerts, where `Prithvi-300M (PN)` still holds a `+0.06–0.07` recall edge.

### 3.6 Error Decomposition: Boundaries vs. Missed Clearings

![Figure 3f. Spatial error decomposition into boundary FPs and missed-event FNs](fig3f_error_decomposition.png)

Compared with `U-TAE` and `Prithvi-300M (scratch)`, a larger share of `Prithvi-300M (PN)`'s false positives sit directly along clearing edges (`45%` within 2 pixels of true loss vs. `40%` U-TAE and `34%` scratch), while fewer of its false negatives belong to entirely missed clearings (`35%` vs. `43%` U-TAE). In other words, more of Prithvi's remaining errors are delineation disagreements rather than missed events.

### 3.7 TSViT and Dates Crossing New Year

TSViT encodes acquisition time as day of year only, so it cannot order dates that cross New Year (68 of 603 test tiles). This does not explain its weak overall score: on year-crossing tiles TSViT loses only `0.017` Dice (`0.413` vs. `0.430`), less than any other trained model (`Prithvi-300M (PN)` `0.499` vs. `0.536`, `U-TAE` `0.461` vs. `0.508`, `scratch` `0.429` vs. `0.482`; spectral differencing collapses to `0.01–0.05`). Year-crossing tiles are simply harder for every model; TSViT is weaker everywhere.

---

## 4. Label Efficiency

We trained models on nested `10%`, `20%`, and `50%` training subsets and evaluated all of them on the full test set. Subsets sample tiles within the training clusters, so they reduce **label density**, not geographic coverage. At each fraction, every model keeps its 100% learning rate and we select the epoch budget from `{10, 25, 50, 100}` with the same two-stage protocol as at 100% (seed 0 screens all budgets, the top 3 get seeds 1–2; 1 warmup epoch). LightGBM is retrained on each subset with its 100% tree size (3 seeds).

| Model | 10% Labels | 20% Labels | 50% Labels | 100% Labels |
|---|---:|---:|---:|---:|
| **Prithvi-300M (PN)** | **`0.441 ± 0.048`** | **`0.498 ± 0.002`** | **`0.516 ± 0.001`** | **`0.531 ± 0.001`** |
| U-TAE | `0.421 ± 0.009` | `0.444 ± 0.001` | `0.485 ± 0.004` | `0.502 ± 0.005` |
| Prithvi-300M (scratch) | `0.404 ± 0.003` | `0.422 ± 0.004` | `0.456 ± 0.001` | `0.476 ± 0.001` |
| LightGBM (per pixel) | `0.371 ± 0.003` | `0.387 ± 0.002` | `0.387 ± 0.001` | `0.387 ± 0.002` |

*Test pooled Dice. Selected epochs (10 / 20 / 50 / 100%): PN `50 / 50 / 25 / 25`; U-TAE `50 / 25 / 25 / 25`; scratch `100` at every fraction. Region-averaged Dice: PN `0.452 / 0.504 / 0.527 / 0.546`, U-TAE `0.424 / 0.436 / 0.471 / 0.504`, scratch `0.389 / 0.404 / 0.433 / 0.443`.*

![Figure 4. Label efficiency from 10% to 100% training data](fig4_label_efficiency.png)

`Prithvi-300M (PN)` leads at every fraction. With **50% of the training data** it outperforms `U-TAE` trained on **100%** (`0.516` vs. `0.502` pooled; `0.527` vs. `0.504` region-averaged), and with **20%** it already matches it (`0.498` vs. `0.502` pooled; `0.504` vs. `0.504` region-averaged). The pretrained model's lead over U-TAE grows as labels shrink from 100% to 20% (`+0.029` → `+0.054` pooled). At 10%, PN becomes seed-sensitive (`±0.048`: one seed is low at every epoch budget), so its `+0.020` lead over U-TAE there is within seed noise. The scratch ViT selected the largest budget (100 epochs) at every fraction, as at 100%; the earlier equal-step schedules (up to 1,000 epochs at 10%) scored lower on validation, so longer training would not have changed its selection.

**Note on total area estimation:** Default `argmax` underestimates test loss area (`0.86×` reference for `300M PN`), whereas the Dice-optimal cutoff overestimates it (`1.22×`). Selecting an **area-matched cutoff on validation** restores nearly unbiased test area (**`0.95×`** for `300M PN`, **`1.00×`** for `100M PN`, vs. `1.05×` for `U-TAE`) while keeping `0.521` test Dice for `300M PN`.

---

## 5. Visual Examples

Twelve representative `6.7 × 6.7 km` test chips (three per regime, separated by horizontal dividers) in HLS false color (`SWIR1–NIR–Red`: forest = green, bare/clearing = pink, cloud = white), with seed-0 predictions at validation-tuned cutoffs:

![Figure 5. Qualitative comparison across four test regimes (three chips per regime)](fig5_qualitative_gallery.png)

1. **Clear moist forest (`r219_c303`, `r253_c371`, `r139_c204`):** `Prithvi-300M (PN)` (`Dice 0.73–0.97`) delineates clearings cleanly across R0, R3, and R5, whereas `U-TAE` (`0.65–0.88`) and `scratch` (`0.62–0.82`) scatter more false alarms across nearby pastures and roads (`330–1,840` and `830–1,850` false-positive pixels per chip vs. `50–700` for Prithvi).
2. **Heavy wet-season cloud (`r196_c143`, `r431_c305`, `r292_c435`; 59–67% mean cloud):** `Prithvi-300M (PN)` (`0.82–0.84`) reliably recovers clearings adjacent to or under dense clouds. `U-TAE` matches it on `r431_c305` (88% cloud on `after`; `0.83`) but drops to `0.54` and `0.62` on the other two chips, while `scratch` (`0.05–0.47`) largely misses them.
3. **Moderate seasonal browning (`r217_c311`, `r221_c310`, `r142_c068`; 23–32% browned):** As surrounding pasture dries in `After`, `Prithvi-300M (PN)` (`0.65–0.84`) isolates true clearings. `U-TAE` (`0.58–0.76`) raises about as many false alarms but misses clearing cores; `scratch` (`0.43–0.59`) produces 3–7× more browning false alarms.
4. **Dry-season dry forest (`r032_c342`, `r030_c325`, `r031_c334`; Chiquitano, 71–98% browned):** Uniform dry-season canopy browning defeats every model (`Dice 0.00–0.11`). `U-TAE` and `scratch` can flood large parts of the chip with browning false alarms (both on `r032_c342`; `scratch` on `r030_c325`), whereas `Prithvi-300M (PN)` avoids widespread hallucination but still misses camouflaged clearings.

---

## 6. Takeaways

- **Simple fine-tuning with pretraining normalization works best:** Matching Prithvi's pretraining band statistics and calibrating the cutoff on validation (for Dice or for area) captures essentially all of the gain—and makes the lighter `Prithvi-100M (PN)` a strong practical alternative to 300M.
- **Pretraining buys robustness and label efficiency:** The biggest gains appear in cloudy scenes (on clear moist-forest scenes the best CNN catches up), moderately browning landscapes, and low-label regimes (50% labels beating, and 20% matching, the best fully trained CNN).
- **Pretraining, not the architecture's raw-band shortcut, carries the result:** removing the raw-band skip leaves pretrained Prithvi unchanged but breaks the scratch ViT.
- **Two physical limits remain at 30 m optical resolution:** dry-season deciduous / fire-season browning in dry forests, and sub-hectare (`10–24 px`) clearings.

---

## 7. Methods Notes & Limitations

Changes and caveats from the 2026-12-07 codebase audit ([`codebase_audit_2026-12-07`](../../audits/codebase_audit_2026-12-07.md), [`decisions_2026-12-07`](../../audits/decisions_2026-12-07.md)):

- **U-TAE output head (C1).** The reference U-TAE ends in `BatchNorm2d → ReLU` on the class logits, designed for many-class argmax; with two classes it clamped 12% of test loss pixels to a tied score, incompatible with a tuned cutoff. We replaced it with a plain final convolution and reran the full U-TAE sweep and label-efficiency curve. U-TAE improved from `0.490` to `0.502` test Dice; its selected setting changed from `1e-3 @ 10` to `3e-4 @ 25` epochs (the top two learning rates at 100% were within seed noise, `0.566` vs. `0.564` validation Dice).
- **Duplicate `during` dates (M2).** 579 tiles (~10%) have both `during` images from the same overpass. The sample lists, with file order, are exported to `split/` as the source of truth.
- **Two-stage selection (M3).** Hyperparameters are selected at the default cutoff; all reported thresholded results use the validation-tuned cutoff of the selected runs. Exceptions by design: threshold-free AP and PR curves, the equal-precision clearing-size comparison (Section 3.4), and the area-matched cutoff (Section 4).
- **3D U-Net (M5).** Dropout is applied to the per-class logits, as in the reference architecture; kept unchanged.
- **TSViT (M6).** Kept as published: day-of-year time encoding (13% of validation/test tiles cross New Year; Section 3.7) and `16 × 16` patches.
- **Label efficiency (M7).** Replaces the earlier equal-optimizer-step schedule with the per-fraction epoch selection of Section 4. Subsets vary label density within training clusters, not geographic coverage.
- **Ignored small clearings (M8).** Components `<10 px` are treated as label noise (excluded from scoring); "near loss" in the error decomposition is measured relative to clearings `≥ 10 px`.
- **Clouds (M11a).** Neural models receive the six HLS bands without a cloud mask (normalization statistics include cloudy pixels; nodata is set to the band mean); LightGBM and spectral baselines mask Fmask cloud/shadow pixels.
- **Season (M11c).** Season is assigned from the `after` date; 37% of test tiles (46% of test loss pixels) span a season change between `before` and `after`.
- **Ecoregions (M11b).** Tiles whose centroid falls outside every RESOLVE polygon (11 coastal tiles) now take the nearest ecoregion.
- **Reflectance (M1).** Pixels with a negative reflectance in any band are left unscored by spectral differencing and given missing features in LightGBM; both baselines were rerun (`≤ 0.002` Dice change).
- **Uncertainty (M10).** Bootstrap intervals and *p*-values were dropped; `±` is the seed standard deviation throughout.
- **Split gap.** The splits are separated by at least three empty grid cells (`≥ 25.4 km` centre to centre; east–west cell size shrinks from `6.7 km` at the equator to `6.3 km` at 20° S).
