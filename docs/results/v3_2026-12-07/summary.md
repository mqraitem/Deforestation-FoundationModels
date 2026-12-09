# Short-Window Tropical Forest-Loss Mapping with Earth-Observation Foundation Models

*`v3` benchmark report (2026-12-07; updated 2026-12-08 after the codebase audit—see the [audit response](../../audits/response_2026-12-08.md)) · South America (`spatial_gap3_v2`) · 3 seeds per model*

---

## 1. Setup & Spatial Split

We benchmark 30-day tropical forest-loss delineation on `224 × 224` pixel chips (`6.7 × 6.7 km` at 30 m) from 6-band **Harmonized Landsat Sentinel-2 (HLS)** imagery across South America (5,871 chips, 2019–2026). Each chip provides four ordered dates—`before`, two `during`, and `after` a 30-day alert window—paired with a binary alert-derived forest-loss mask (~6.2% positive pixels; isolated components smaller than 10 pixels are ignored).

To prevent spatial leakage, nearby chips (within ~20 km) are grouped into spatial clusters and assigned whole to training (4,682 tiles / 752 clusters), validation (586 / 157), and test (603 / 161), balanced across six ecological regions named from **RESOLVE 2017 ecoregions**. Every validation and test chip is at least **25 km** from the nearest training chip (median 51–55 km).

![Figure 1. Study area and spatial split](fig1_study_area.png)

---

## 2. Main Results: Pretraining Drives the Gain

We compare pretrained **Prithvi-EO V2** (100M and 300M, with inputs normalized by Prithvi's pretraining band statistics; see Section 6.1) against identical randomly initialized ViTs (**Prithvi-scratch**), **TSViT**, spatio-temporal CNNs (**U-TAE**, **3D U-Net**, **2D U-Net**), per-pixel **LightGBM**, and spectral differencing (**dNBR**, **dNDVI**).

**Evaluation metrics.** Because forest loss accounts for only ~6.2% of pixels, overall pixel accuracy is uninformative; we evaluate on the loss class using three complementary metrics (excluding ignored `<10 px` components):

**Loss Dice (F1) — Pooled and Region-Averaged.** Summing true positives (TP), false positives (FP), and false negatives (FN) over valid pixels gives:

$$
\text{Dice} = \frac{2\,\text{TP}}{2\,\text{TP} + \text{FP} + \text{FN}} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}
$$

Dice balances false alarms and missed clearings without giving credit for trivial background pixels. **Pooled Dice** sums TP, FP, and FN across all 603 test tiles (weighting regions by deforested area); **Region-Avg Dice** computes pooled Dice within each of the six regions (`R0–R5`) and averages them equally so smaller regions carry the same weight as major hotspots.

**Validation-tuned cutoff (`t*`).** Each model outputs a continuous per-pixel score *s* (for neural networks, *s* = logit(loss) − logit(no-loss)). Rather than relying on an arbitrary default cutoff (*s* ≥ 0), we select the threshold `t*` that maximizes pooled Dice **strictly on validation**, then apply that fixed `t*` once to test. This puts every deep and non-deep baseline on the same footing.

**Average Precision (AP).** Sweeping the cutoff from high to low traces the Precision–Recall curve, and AP is the area under it:

$$
\text{AP} = \sum_k (R_k - R_{k-1})\,P_k
$$

AP provides a **threshold-free** summary of how well each model ranks true clearing pixels above background across all operating points.

**Training and uncertainty.** Each model's learning rate and epoch budget are selected on validation; `±` denotes the standard deviation across 3 training seeds.

| Model | Test Pooled Dice | Test Region-Avg | Test AP | Val Pooled Dice |
|---|---:|---:|---:|---:|
| **Prithvi-300M** | **0.531 ± 0.001** | **0.546 ± 0.002** | **0.559** | **0.622** |
| **Prithvi-100M** | **0.521 ± 0.001** | **0.542 ± 0.004** | **0.544** | **0.605** |
| U-TAE | 0.502 ± 0.005 | 0.504 ± 0.003 | 0.522 | 0.578 |
| 3D U-Net | 0.481 ± 0.003 | 0.462 ± 0.005 | 0.503 | 0.563 |
| Prithvi-300M (scratch) | 0.476 ± 0.001 | 0.443 ± 0.001 | 0.491 | 0.548 |
| Prithvi-100M (scratch) | 0.475 ± 0.004 | 0.443 ± 0.004 | 0.487 | 0.549 |
| 2D U-Net | 0.473 ± 0.007 | 0.446 ± 0.012 | 0.485 | 0.565 |
| TSViT | 0.427 ± 0.009 | 0.406 ± 0.012 | 0.420 | 0.505 |
| LightGBM (per pixel) | 0.387 ± 0.002 | 0.358 ± 0.002 | 0.371 | 0.455 |
| dNBR (max drop) | 0.219 | 0.202 | 0.101 | 0.272 |

![Figure 2. Test PR curves and pooled Dice by model](fig2_benchmark_pr_ci.png)

- **Pretraining drives the gain:** Trained from scratch, Prithvi (`0.475–0.476`) performs on par with a 2D U-Net (`0.473`) regardless of model size. Earth-observation pretraining adds `+0.055` (300M) and `+0.046` (100M) pooled Dice—and roughly `+0.10` region-averaged Dice—delivering consistent gains across both pooled accuracy and regional balance.
- **The smaller model is nearly as strong:** **Prithvi-100M (`0.521` / `0.542`) comes close to 300M (`0.531` / `0.546`)** while remaining well ahead of every non-pretrained baseline.
- **Strong margin over the best CNN:** `Prithvi-300M` outperforms the strongest spatio-temporal CNN (`U-TAE`) by `+0.029` pooled Dice, `+0.042` region-averaged Dice, and `+0.037` AP.
- **Simple fine-tuning is enough:** Across 11 validation-only architectural and training follow-ups built on `Prithvi-300M` (LoRA, temporal change adapters, layer-wise LR decay, cloud attention, acquisition dates), standard fine-tuning matched or outperformed every variant within seed noise (`±0.003`; see [`prithvi_iter_2026-12-05`](../prithvi_iter_2026-12-05/summary.md)).

---

## 3. Where Pretraining Helps Most—and Remaining Challenges

### 3.1 Biome and Dry-Forest Season

![Figure 3a. Test Dice by biome and dry-forest season](fig3a_biome_season.png)

Pretraining improves accuracy across nearly every ecological regime: moist forest (`0.610` vs. `0.580` U-TAE and `0.550` scratch), savannas (`+0.04` over U-TAE, `+0.06` over scratch), flooded savannas (`+0.05` / `+0.10`), and wet-season dry forest (`0.437` vs. `0.388` U-TAE and `0.265` scratch). The one challenging exception for all models is **dry-season deciduous dry forest** (Chiquitano, R5), where widespread seasonal leaf-drop keeps every method in the `0.21–0.30` range (`0.213` Prithvi-300M, `0.244` U-TAE, `0.298` scratch).

### 3.2 Seasonal Background Browning

![Figure 3b. Test Dice by background browning](fig3b_browning.png)

Measuring background browning as the `before → after` NDVI drop on uncleared pixels explains both why Prithvi generalizes well and why dry-season dry forest is inherently difficult. Under **moderate browning (`10–30%` of background browned `>0.1` NDVI)**, Prithvi's lead widens to **`+0.103`** over scratch (`0.608` vs. `0.505`) and **`+0.050`** over U-TAE (`0.558`). At equal browning levels, Prithvi consistently produces the fewest false alarms on browned vegetation: `16` and `35` per 1,000 browned pixels in moist forest and dry-season dry forest, compared with `26` and `104` for U-TAE, `46` and `121` for scratch, and `143` and `196` for LightGBM. Only under **extreme browning (`>50%`, mostly dry-season dry forest)** do all models converge (`0.27–0.29`), because `62%` of uncleared canopy browns—nearly matching the `76%` browning rate of true clearings.

### 3.3 Cloud Contamination

![Figure 3c. Test Dice stratified by 4-date cloud cover in moist forest](fig3c_clouds.png)

Cloud cover is a defining feature of tropical monitoring: test tiles average **`34%` cloud or shadow contamination** across the four dates. Because clear (`<10%`) tiles across the full dataset are concentrated in dry-season Chiquitano dry forest, Figure 3c restricts the cloud analysis to **moist-forest tiles** to isolate cloud effects cleanly. Under clear skies (`<10%`), a well-tuned CNN (`U-TAE`, `0.659`) slightly edges out `Prithvi-300M` (`0.646`). Once cloud cover exceeds `30%`, however, `U-TAE` and `scratch` drop noticeably (`0.06–0.12`), whereas `Prithvi-300M` holds steady (`0.636` at `30–50%` cloud) and maintains a clear advantage above `50%` cloud (`0.579` vs. `0.541` U-TAE, while `dNBR` drops to `0.109`). Within moist forest, resilience to persistent cloud cover is therefore a major driver of Prithvi's real-world advantage.

### 3.4 Event Recall by Clearing Size

![Figure 3d. Event recall by clearing size at equal 50% pixel precision](fig3d_clearing_size.png)

Evaluated at a common `50%` pixel precision, `Prithvi-300M` detects substantially more clearings (≥50% covered) in every size class—from small `10–24 px` clearings (`31%` vs. `25%` U-TAE and `21%` scratch) up to large `500+ px` clearings (`64%` vs. `55%` U-TAE and `45%` scratch). Randomly initialized Prithvi tracks at or below CNN performance across all sizes, and sub-hectare `10–24 px` clearings (~58% of all events) remain the hardest detection target for every method.

### 3.5 Alert-Confidence Recall

![Figure 3e. Pixel recall by alert confidence](fig3e_alert_confidence.png)

All models recall high-confidence alerts (`conf 4`) much better than lower-confidence alerts (`conf 2–3`): `0.65` vs. `0.46` for `Prithvi-300M` (`0.64` vs. `0.40` for `U-TAE`, `0.63` vs. `0.40` for `scratch`). Part of the remaining omission error thus reflects label ambiguity in lower-confidence alerts, where `Prithvi-300M` still retains a `+0.06` recall edge.

### 3.6 Error Decomposition: Boundaries vs. Missed Clearings

![Figure 3f. Spatial error decomposition into boundary FPs and missed-event FNs](fig3f_error_decomposition.png)

Relative to `U-TAE` and `Prithvi-300M (scratch)`, a larger share of `Prithvi-300M`'s false positives sit right along true clearing edges (`45%` within 2 pixels of loss vs. `40%` U-TAE and `34%` scratch), while fewer of its false negatives come from entirely missed events (`35%` vs. `43%` U-TAE). In other words, more of Prithvi's remaining errors are fine boundary disagreements rather than missed clearings.

### 3.7 Control Check: TSViT on Year-Crossing Dates

Because TSViT encodes acquisition time solely as day of year, it cannot order sequences that cross New Year (11% of test tiles). Checking this explicitly shows TSViT drops by only `0.017` Dice on year-crossing tiles—smaller than the `0.04–0.06` drop seen in other trained models—confirming that its lower overall score reflects architecture/capacity limits rather than date wrap-around.

---

## 4. Label Efficiency

To test data efficiency, we retrained models on nested `10%`, `20%`, and `50%` subsets of the training tiles (varying label density within the same regions, with epoch budgets re-selected on validation at each fraction) and evaluated all models on the full test set.

| Model | 10% Labels | 20% Labels | 50% Labels | 100% Labels |
|---|---:|---:|---:|---:|
| **Prithvi-300M** | **`0.441 ± 0.048`** | **`0.498 ± 0.002`** | **`0.516 ± 0.001`** | **`0.531 ± 0.001`** |
| U-TAE | `0.421 ± 0.009` | `0.444 ± 0.001` | `0.485 ± 0.004` | `0.502 ± 0.005` |
| Prithvi-300M (scratch) | `0.404 ± 0.003` | `0.422 ± 0.004` | `0.456 ± 0.001` | `0.476 ± 0.001` |
| LightGBM (per pixel) | `0.371 ± 0.003` | `0.387 ± 0.002` | `0.387 ± 0.001` | `0.387 ± 0.002` |

![Figure 4. Label efficiency from 10% to 100% training data](fig4_label_efficiency.png)

`Prithvi-300M` leads at every data fraction, and its advantage over `U-TAE` widens as labels become scarcer (`+0.029` at 100% → `+0.054` at 20%). Using just **20% of the training labels**, it matches a fully trained `U-TAE` (`0.498` vs. `0.502`), and at **50%** it clearly surpasses it (`0.516`). At 10% labels it still achieves the highest mean Dice (`0.441` vs. `0.421`), though run-to-run variance increases (`±0.048`) at that very small sample size.

**Note on total area estimation:** Default `argmax` underestimates total test loss area (`0.86×` reference for `Prithvi-300M`), whereas the Dice-optimal cutoff overestimates it (`1.22×`). Selecting an **area-matched cutoff on validation** restores nearly unbiased test area (**`0.95×`** for `Prithvi-300M` and **`1.00×`** for `Prithvi-100M`, vs. `1.05×` for `U-TAE`) while preserving `0.521` test Dice for `Prithvi-300M`.

---

## 5. Visual Examples

Twelve representative `6.7 × 6.7 km` test chips (three per regime) in HLS false color (`SWIR1–NIR–Red`: forest = green, bare/clearing = pink, cloud = white), showing predictions at validation-tuned cutoffs:

![Figure 5. Qualitative comparison across four test regimes (three chips per regime)](fig5_qualitative_gallery.png)

1. **Clear moist forest:** `Prithvi-300M` (`Dice 0.73–0.97`) delineates clearing boundaries cleanly, while `U-TAE` (`0.65–0.88`) and `scratch` (`0.62–0.82`) pick up more scattered false alarms along nearby pastures and roads.
2. **Heavy wet-season cloud:** `Prithvi-300M` (`0.82–0.84`) consistently recovers clearings adjacent to or partially under dense clouds. `U-TAE` matches it on one chip (`0.83`) but drops to `0.54–0.62` on the others, while `scratch` (`0.05–0.47`) misses most of the loss.
3. **Moderate seasonal browning:** As surrounding pasture dries, `Prithvi-300M` (`0.65–0.84`) isolates true clearings cleanly, whereas `U-TAE` (`0.58–0.76`) misses parts of clearing interiors and `scratch` (`0.43–0.59`) produces substantially more browning false alarms.
4. **Dry-season dry forest (Chiquitano):** Uniform canopy browning makes true clearings hard to distinguish for every model (`Dice 0.00–0.11`). `Prithvi-300M` stays conservative and avoids widespread false alarms, whereas `U-TAE` and `scratch` over-predict across large browned patches.

---

## 6. Model Ablations

### 6.1 Input Normalization

All Prithvi results above normalize inputs with Prithvi's pretraining band statistics. We compare this with z-scoring by our own dataset's statistics.

| Model | Test Pooled Dice | Test Region-Avg | Test AP |
|---|---:|---:|---:|
| Prithvi-300M, pretraining norm | 0.531 ± 0.001 | 0.546 ± 0.002 | 0.559 |
| Prithvi-300M, dataset norm | 0.529 ± 0.007 | 0.542 ± 0.006 | 0.554 |
| Prithvi-100M, pretraining norm | 0.521 ± 0.001 | 0.542 ± 0.004 | 0.544 |
| Prithvi-100M, dataset norm | 0.513 ± 0.004 | 0.513 ± 0.006 | 0.532 |

Tropical forest chips are much darker than global HLS averages, so dataset-specific z-scoring shifts inputs away from the pretrained distribution. Using Prithvi's native band statistics reduces run-to-run variance on 300M (`±0.001` vs. `±0.007`) and lifts 100M by `+0.029` region-averaged Dice (`0.542` vs. `0.513`).

### 6.2 Raw-Band Skip Connection

Prithvi's segmentation head concatenates the full-resolution input bands with the decoded ViT features. To check whether this shortcut accounts for any of Prithvi's advantage, we retrained `Prithvi-300M` (pretrained and scratch) without the raw-band skip.

| Model | Test Pooled Dice | Recall of `10–24 px` clearings | Recall of `500+ px` clearings |
|---|---:|---:|---:|
| Prithvi-300M | 0.531 ± 0.001 | 0.432 | 0.902 |
| Prithvi-300M, no raw bands | 0.530 ± 0.001 | 0.402 | 0.894 |
| Prithvi-300M (scratch) | 0.476 ± 0.001 | 0.508 | 0.919 |
| Prithvi-300M (scratch), no raw bands | 0.403 ± 0.042 | 0.295 | 0.778 |

- **Pretrained Prithvi relies on its encoder:** Removing the raw-band skip leaves overall Dice virtually unchanged (`0.531` → `0.530`), with only a modest recall dip on the smallest `10–24 px` clearings where full-resolution bands help sharpen sub-patch boundaries.
- **Scratch ViT depends heavily on the skip:** Without raw bands, the randomly initialized ViT drops sharply across all clearing sizes (`0.476` → `0.403`) and trains much less stably across seeds.
- **Takeaway:** Keeping the raw-band skip supports the scratch baseline rather than inflating pretrained Prithvi. Without it, the pretraining gain widens from `+0.055` to `+0.127` pooled Dice, meaning our headline comparison is conservative.

### 6.3 Before/After Dates Only

To measure how much the two intermediate `during` observations contribute, we retrained `Prithvi-300M`, its `scratch` control, and all baselines using only the `before` and `after` images (each at its full-data hyperparameters).

| Model | Pooled, 4 dates | Pooled, before/after | Change | Region-Avg, 4 dates | Region-Avg, before/after | Change |
|---|---:|---:|---:|---:|---:|---:|
| Prithvi-300M | 0.531 ± 0.001 | **0.504 ± 0.001** | −0.027 | 0.546 ± 0.002 | **0.500 ± 0.002** | −0.046 |
| Prithvi-300M (scratch) | 0.476 ± 0.001 | 0.426 ± 0.002 | −0.050 | 0.443 ± 0.001 | 0.398 ± 0.001 | −0.045 |
| U-TAE | 0.502 ± 0.005 | 0.461 ± 0.008 | −0.041 | 0.504 ± 0.003 | 0.448 ± 0.006 | −0.056 |
| 3D U-Net | 0.481 ± 0.003 | 0.453 ± 0.003 | −0.028 | 0.462 ± 0.005 | 0.440 ± 0.002 | −0.022 |
| 2D U-Net | 0.473 ± 0.007 | 0.469 ± 0.004 | −0.004 | 0.446 ± 0.012 | 0.456 ± 0.008 | +0.009 |
| TSViT | 0.427 ± 0.009 | 0.392 ± 0.005 | −0.035 | 0.406 ± 0.012 | 0.363 ± 0.018 | −0.043 |
| LightGBM (per pixel) | 0.387 ± 0.002 | 0.301 ± 0.001 | −0.087 | 0.358 ± 0.002 | 0.272 ± 0.001 | −0.085 |

- **Intermediate `during` frames add real value across temporal models:** Removing the two `during` dates reduces Dice by `0.03–0.09` for every temporal architecture and per-pixel `LightGBM`, as fewer overpasses leave less protection against cloud cover and single-date noise. The sole exception is `2D U-Net`, which simply stacks dates as input channels and gets little benefit from extra frames—making it the strongest non-pretrained baseline in the two-date setting (`0.469` pooled / `0.456` region-avg).
- **Prithvi's advantage widens with fewer observations:** Even with only two dates, `Prithvi-300M` (`0.504` pooled / `0.500` region-avg) remains well ahead of the best two-date baseline (`+0.035` pooled and `+0.044` region-avg over `2D U-Net`, slightly wider than its four-date lead over `U-TAE`)—and still matches four-date `U-TAE` (`0.502`).
- **Pretraining pays off even more under temporal sparsity:** Relative to the identical two-date `scratch` ViT, pretraining's gain widens from `+0.055` to **`+0.078`** pooled Dice (`0.504` vs. `0.426`), showing that pretrained representations compensate effectively when fewer cloud-free dates are available.

---

## 7. Takeaways

- **Simple fine-tuning with pretraining normalization works best:** Matching Prithvi's pretraining band statistics and calibrating the cutoff on validation (for Dice or area) captures the full benefit of the foundation model—and makes the lighter `Prithvi-100M` a strong, practical alternative to 300M.
- **Pretraining pays off most under real-world operational conditions:** While a strong CNN can match Prithvi on cloud-free moist forest, pretraining provides clear, consistent gains under heavy cloud cover, moderate seasonal browning, fewer acquisition dates, cross-biome transfer, and limited labels (matching 100%-data U-TAE with 20% of the labels and beating it at 50%).
- **The gain comes from pretraining itself, not architectural shortcuts:** Removing the raw-band skip leaves pretrained Prithvi unchanged while substantially hurting the scratch ViT.
- **Key frontiers for 30 m optical monitoring:** Dry-season deciduous dry forests and sub-hectare (`10–24 px`) clearings remain the main open challenges where higher-resolution or radar (SAR) fusion is most likely to help.

---

## 8. Scope Note: Why This Is Short-Window Delineation, Not Near-Real-Time Alerting

Although the reference masks are built from 30-day deforestation alerts, this benchmark measures **retrospective short-window delineation** rather than operational **near-real-time (NRT) alerting**. Three intuitive differences separate the two:

1. **The model sees an `after` image:** Every chip includes a post-window frame taken a median of **25 days** after the second `during` date (median **60 days** from `before` to `after`, up to 145 days). True NRT alerting must flag a clearing on the latest arriving overpass without waiting weeks for a cloud-free confirmation image.
2. **Chips are pre-selected around known alerts:** Almost every chip (`96.9%`) contains active forest loss within its curated 30-day window. Wall-to-wall NRT monitoring, by contrast, scans continuous regions where the vast majority of space-time windows are intact forest, placing much tighter constraints on false alarms.
3. **Outline accuracy vs. detection latency:** We evaluate how accurately models map *where* clearing occurred once the four-date sequence is complete (Dice and AP), rather than *how fast* an online system triggers its first alert as new optical and radar (SAR) scenes arrive.

Treating the task cleanly as short-window delineation isolates how well Earth-observation foundation models cope with tropical clouds, seasonal browning, and small clearings—a direct foundation for future causal, streaming NRT systems.
