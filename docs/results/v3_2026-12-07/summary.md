# Short-Window Tropical Forest-Loss Mapping with Earth-Observation Foundation Models

*`v3` benchmark report (2026-12-07; updated 2026-12-08 after the codebase audit, see the [audit response](../../audits/response_2026-12-08.md)) · South America (`spatial_gap3_v2`) · 3 seeds per model*

---

## 1. Setup & Spatial Split

We benchmark 30-day tropical forest-loss delineation on `224 × 224` pixel chips (`6.7 × 6.7 km` at 30 m) from 6-band **Harmonized Landsat Sentinel-2 (HLS)** imagery across South America (5,871 chips, 2019–2026). Each chip contains four ordered dates—`before`, two `during`, and `after` a 30-day alert window—paired with a binary alert-derived forest-loss mask (~6.2% positive pixels; components smaller than 10 pixels are ignored).

To prevent spatial leakage, nearby chips (within ~20 km) are clustered and assigned whole to training (4,682 tiles / 752 clusters), validation (586 / 157), and test (603 / 161), balanced across six ecological regions named from **RESOLVE 2017 ecoregions**. Every validation and test chip is at least **25 km** from the nearest training chip (median 51–55 km).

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

**Training and uncertainty.** Each model's learning rate and number of epochs are selected on validation. `±` is the standard deviation over 3 training seeds.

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

![Figure 2. Test PR curves and pooled Dice by model](fig2_benchmark_pr_ci.png)

- **Pretraining is the entire advantage:** From scratch, Prithvi (`0.475–0.476`) matches a 2D U-Net (`0.473`) with no difference between 100M and 300M. Earth-observation pretraining adds `+0.055` (300M) and `+0.046` (100M) pooled Dice—and `+0.10` region-averaged Dice.
- **Pretraining normalization (`PN`) helps both sizes:** Tropical forest chips are much darker than global HLS averages, so dataset z-scoring distorts inputs relative to pretraining. Switching to Prithvi's native band statistics stabilizes 300M (`±0.001` vs. `±0.007`) and lifts 100M by `+0.029` region-averaged Dice (`0.542` vs. `0.513`). With `PN`, **Prithvi-100M (`0.521` / `0.542`) is nearly as strong as 300M (`0.531` / `0.546`)** and still beats U-TAE.
- **Best CNN:** `Prithvi-300M (PN)` leads `U-TAE` by `+0.029` pooled and `+0.042` region-averaged Dice.
- **Standard fine-tuning suffices:** Across 11 validation-only follow-ups on top of `Prithvi-300M (PN)` (LoRA, temporal change adapters, layer-wise LR decay, cloud attention, acquisition dates), nothing beat simple `PN` fine-tuning beyond seed noise (`±0.003`; see [`prithvi_iter_2026-12-05`](../prithvi_iter_2026-12-05/summary.md)).

### 2.1 Ablation: Raw-Band Skip Connection

Prithvi's segmentation head concatenates the raw input bands with the encoder features. We retrained `Prithvi-300M` (PN and scratch) without them.

| Model | Test Pooled Dice | Recall of `10–24 px` clearings | Recall of `500+ px` clearings |
|---|---:|---:|---:|
| Prithvi-300M (PN) | 0.531 ± 0.001 | 0.432 | 0.902 |
| Prithvi-300M (PN), no raw bands | 0.530 ± 0.001 | 0.402 | 0.894 |
| Prithvi-300M (scratch) | 0.476 ± 0.001 | 0.508 | 0.919 |
| Prithvi-300M (scratch), no raw bands | 0.403 ± 0.042 | 0.295 | 0.778 |

- **Pretrained:** the encoder features carry nearly all the information. Without raw bands, Dice is unchanged; only the smallest clearings lose some recall, as the full-resolution bands add detail below Prithvi's `16 × 16` patches. We keep the raw bands.
- **Scratch:** without raw bands, the randomly initialized ViT loses recall at every clearing size and trains unstably (2 of 3 seeds predicted no loss for most of training).
- **Implication:** the raw-band skip props up the scratch baseline, not the pretrained model. Without it, the pretraining gain widens from `+0.055` to `+0.127` pooled Dice, so the headline comparison is, if anything, conservative.

---

## 3. Where Prithvi Wins—and Where Every Model Struggles

### 3.1 Biome and Dry-Forest Season

![Figure 3a. Test Dice by biome and dry-forest season](fig3a_biome_season.png)

Pretraining delivers consistent gains in moist forest (`0.610` vs. `0.580` U-TAE and `0.550` scratch), savannas (`+0.04` over U-TAE, `+0.06` over scratch), flooded savannas (`+0.05` / `+0.10`), and wet-season dry forest (`0.437` vs. `0.388` U-TAE and `0.265` scratch). In **dry-season deciduous dry forest** (Chiquitano, R5), however, every model collapses (`0.21–0.30`), and pretraining's advantage disappears (`0.213` vs. `0.244` U-TAE and `0.298` scratch).

### 3.2 Seasonal Background Browning

![Figure 3b. Test Dice by background browning](fig3b_browning.png)

Measuring background browning as the `before → after` NDVI drop on uncleared pixels explains both the dry-forest failure and Prithvi's robustness. Under **moderate browning (`10–30%` of background browned `>0.1` NDVI)**, Prithvi's lead widens to **`+0.103`** over scratch (`0.608` vs. `0.505`) and `+0.050` over U-TAE (`0.558`). At equal browning, Prithvi raises the fewest false alarms on browned background: `16` and `35` per 1,000 browned pixels in moist and dry forest (dry season), vs. `26` and `104` for U-TAE, `46` and `121` for scratch, and `143` and `196` for LightGBM. Under **extreme browning (`>50%`, mostly dry forest)**, every model drops to `0.27–0.29`: in dry-season dry forest, `62%` of uncleared background browns—nearly as much as true clearings (`76%`)—which camouflages clearings. (`Cloudy` tiles are too cloudy to measure browning.)

### 3.3 Cloud Contamination

![Figure 3c. Test Dice stratified by 4-date cloud cover in moist forest](fig3c_clouds.png)

Cloud cover is pervasive: test tiles average **`34%` cloud/shadow** across the four dates. Because clear tiles are dominated by dry-season Chiquitano dry forest, Figure 3c is restricted to **moist-forest tiles**. Under clear skies (`<10%`), `U-TAE` (`0.659`) slightly outperforms `Prithvi-300M (PN)` (`0.646`); once cloud cover exceeds 30%, `U-TAE` and `scratch` drop by `0.06–0.12`, while `Prithvi-300M (PN)` holds steady (`0.636` at `30–50%` cloud) and remains strong above `50%` cloud (`0.579` vs. `0.541` U-TAE, where `dNBR` collapses to `0.109`). Pretraining's advantage over the best CNN is therefore a cloud-robustness advantage: it vanishes on clear moist-forest scenes.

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

TSViT encodes acquisition time as day of year only, so it cannot order dates that cross New Year (11% of test tiles). This does not explain its weak score: on those tiles TSViT loses only `0.017` Dice, less than any other trained model (`0.04–0.06`). TSViT is weaker everywhere.

---

## 4. Label Efficiency

We retrained models on `10%`, `20%`, and `50%` of the training tiles (fewer labels within the same regions, not fewer regions), re-selecting the number of epochs at each fraction, and evaluated all of them on the full test set.

| Model | 10% Labels | 20% Labels | 50% Labels | 100% Labels |
|---|---:|---:|---:|---:|
| **Prithvi-300M (PN)** | **`0.441 ± 0.048`** | **`0.498 ± 0.002`** | **`0.516 ± 0.001`** | **`0.531 ± 0.001`** |
| U-TAE | `0.421 ± 0.009` | `0.444 ± 0.001` | `0.485 ± 0.004` | `0.502 ± 0.005` |
| Prithvi-300M (scratch) | `0.404 ± 0.003` | `0.422 ± 0.004` | `0.456 ± 0.001` | `0.476 ± 0.001` |
| LightGBM (per pixel) | `0.371 ± 0.003` | `0.387 ± 0.002` | `0.387 ± 0.001` | `0.387 ± 0.002` |

![Figure 4. Label efficiency from 10% to 100% training data](fig4_label_efficiency.png)

`Prithvi-300M (PN)` leads at every fraction. With **50% of the training data** it outperforms `U-TAE` trained on **100%** (`0.516` vs. `0.502`), and with **20%** it already matches it (`0.498` vs. `0.502`). Its lead over U-TAE grows as labels shrink from 100% to 20% (`+0.029` → `+0.054`). At 10%, PN becomes seed-sensitive (`±0.048`), so its lead there is within seed noise.

**Note on total area estimation:** Default `argmax` underestimates test loss area (`0.86×` reference for `300M PN`), whereas the Dice-optimal cutoff overestimates it (`1.22×`). Selecting an **area-matched cutoff on validation** restores nearly unbiased test area (**`0.95×`** for `300M PN`, **`1.00×`** for `100M PN`, vs. `1.05×` for `U-TAE`) while keeping `0.521` test Dice for `300M PN`.

---

## 5. Visual Examples

Twelve representative `6.7 × 6.7 km` test chips (three per regime) in HLS false color (`SWIR1–NIR–Red`: forest = green, bare/clearing = pink, cloud = white), with predictions at validation-tuned cutoffs:

![Figure 5. Qualitative comparison across four test regimes (three chips per regime)](fig5_qualitative_gallery.png)

1. **Clear moist forest:** `Prithvi-300M (PN)` (`Dice 0.73–0.97`) delineates clearings cleanly, whereas `U-TAE` (`0.65–0.88`) and `scratch` (`0.62–0.82`) scatter more false alarms across nearby pastures and roads.
2. **Heavy wet-season cloud:** `Prithvi-300M (PN)` (`0.82–0.84`) reliably recovers clearings adjacent to or under dense clouds. `U-TAE` matches it on one chip (`0.83`) but drops to `0.54–0.62` on the others, while `scratch` (`0.05–0.47`) largely misses them.
3. **Moderate seasonal browning:** As surrounding pasture dries, `Prithvi-300M (PN)` (`0.65–0.84`) isolates true clearings. `U-TAE` (`0.58–0.76`) misses clearing cores; `scratch` (`0.43–0.59`) produces several times more browning false alarms.
4. **Dry-season dry forest (Chiquitano):** Uniform canopy browning defeats every model (`Dice 0.00–0.11`). `U-TAE` and `scratch` can flood large parts of the chip with false alarms, whereas `Prithvi-300M (PN)` avoids widespread hallucination but still misses camouflaged clearings.

---

## 6. Takeaways

- **Simple fine-tuning with pretraining normalization works best:** Matching Prithvi's pretraining band statistics and calibrating the cutoff on validation (for Dice or for area) captures essentially all of the gain—and makes the lighter `Prithvi-100M (PN)` a strong practical alternative to 300M.
- **Pretraining buys robustness and label efficiency:** The biggest gains appear in cloudy scenes (on clear moist-forest scenes the best CNN catches up), moderately browning landscapes, and low-label regimes (50% labels beating, and 20% matching, the best fully trained CNN).
- **Pretraining, not the architecture's raw-band shortcut, carries the result:** removing the raw-band skip leaves pretrained Prithvi unchanged but breaks the scratch ViT.
- **Two physical limits remain at 30 m optical resolution:** dry-season deciduous / fire-season browning in dry forests, and sub-hectare (`10–24 px`) clearings.
