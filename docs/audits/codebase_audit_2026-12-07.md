# Codebase & Methodological Audit (`deforest_bench`)

- **Date:** 2026-12-07
- **Repository commit:** `8c29fdf` (`main`)
- **Scope:** All 41 Python source files (`5,430` LOC) spanning data loading, spatial splitting, training, model architectures, baselines, evaluation, statistical testing, and error/phenology analysis.
- **Verification:** Every finding was verified directly against source lines and cross-checked empirically against `split/tiles_spatial_gap3_v2.csv`, `data/NRT/`, `artifacts/runs/spatial_gap3_v2/`, `artifacts/tables/spatial_gap3_v2/datapct-1/`, `artifacts/analysis/`, and `docs/results/v3_2026-12-07/summary.md`.

---

## Executive Summary

The core benchmark protocol—spatial train/val/test separation (`>= 4` grid cells / `>= 25.4 km` Haversine across all split pairs), train-only band normalization (`band_stats`), validation-only model selection and cutoff transfer, HLS band/nodata/Fmask decoding, loss masking (`ignore_index = -1`), and AMP/optimizer parameter grouping—is **sound with zero test-set leakage**.

However, the audit identified **4 critical bugs** (one architectural bug in U-TAE and three analysis/reporting bugs affecting published tables or `v3` text) and **12 moderate methodological or software issues**:

| ID | Severity | Component | Summary | Verified Impact | Fix Effort |
|---|---|---|---|---|---|
| **C1** | Critical | `forestloss/models/utae.py` | `BatchNorm2d(2) -> ReLU()` applied to final output logits | **12.45% of test loss pixels** clamped to exact `(0, 0)` logit; distorts U-TAE Dice/AP | Code fix + GPU rerun (U-TAE) |
| **C2** | Critical | `analysis.py` | `r2_vs_identity` divides SSE by `SST_y` instead of `SST_x` | **Reverses tuned vs. default `R²`** in `summary.md` (`+0.53 > +0.40` is actually `+0.26 < +0.42`) | 1-line fix + CPU rerun |
| **C3** | Critical | `report.py` | `cl_region` assigns multi-region clusters to 1 majority region | Misassigns 7 val / 6 test tiles (R0 → R3); shifts per-region Dice up to `0.015` val / `0.004` test | Small fix + CPU rerun |
| **C4** | Critical | `phenology.py` | Sums `loss_px` across 3 seeds before filtering `loss >= 50` | Effectively filters `>= 17` px (+25 test tiles); shifts `ρ(browning, recall)` by `0.02–0.06` | Small fix + CPU rerun |
| **M1** | Moderate | `forestloss/spectral.py`, `pixels.py` | Negative HLS reflectances produce `|NDVI|, |NBR| > 1` | ~2,400–3,100 pure FP pixels pile into top bin `+2.0`, corrupting spectral PR/AP tail | Small fix + CPU rerun |
| **M2** | Moderate | `forestloss/data.py` | `during1`/`during2` tie-break depends on `os.listdir()` order | **579 / 5,871 tiles (9.9%)** share identical `during` timestamps (same-overpass MGRS overlap) | 1-line fix + document |
| **M3** | Moderate | `select_runs.py`, `selection.py` | Hyperparameter selection uses `@argmax` while reporting uses tuned `t*` | Picks suboptimal config on `prithvi_300m` (`ep=10` `0.6073` vs `ep=25` `0.6112` val tuned) | Document or align |
| **M4** | Moderate | `event_metrics.py` | `events_by_size.csv` uses `@argmax` for neural vs `@tuned` for baselines | Mismatched operating points (`0.81–0.86×` vs `1.74–2.71×` area) in `events_by_size.csv` | Small fix + CPU rerun |
| **M5** | Moderate | `forestloss/models/unet3d.py` | `Dropout(0.1)` applied independently per class/pixel to final logits | Injects per-class random timestep masks directly into `logit_1 - logit_0` | Code fix + optional GPU rerun |
| **M6** | Moderate | `forestloss/models/tsvit.py` | No frame-index `(0..3)` or year embedding; `dim=128 -> 256` head | Ambiguous Dec–Jan wrap-around & unseen DOYs; rank-limited `16×16` patch projection | Document or GPU rerun |
| **M7** | Moderate | `forestloss/protocol.py`, `optim.py` | Fixed `WARMUP_EPOCHS = 1` shrinks warmup 10× at `datapct = 0.1` | Only ~30 warmup steps at 10% data (vs 293 at 100%); likely cause of `±0.030` SD for 300M | Fix + optional GPU rerun |
| **M8** | Moderate | `analysis.py`, `phenology.py` | `< 10 px` ignored clearings (`gt == -1`) not excluded from `fp_far` | Pixels adjacent to real `< 10 px` clearings count as far/background false alarms | Small fix + CPU rerun |

---

## 1. Critical Findings

### C1. U-TAE applies `BatchNorm2d(2)` and `ReLU()` directly to its final output logits

- **Files & lines:**
  - [`forestloss/models/utae.py:226-258`](../../forestloss/models/utae.py#L226-L258) (`ConvLayer` and `ConvBlock`)
  - [`forestloss/models/utae.py:381`](../../forestloss/models/utae.py#L381), [`437`](../../forestloss/models/utae.py#L437), [`464`](../../forestloss/models/utae.py#L464) (`UTAE.__init__` and `forward`)
- **Root cause:** `UTAE.__init__` builds its classification head via:
  ```python
  self.out_conv = ConvBlock(nkernels=[self.decoder_widths[0]] + out_conv, padding_mode=padding_mode)
  ```
  with `nkernels = [32, 32, 2]`. `ConvBlock` defaults to `norm="batch", last_relu=True`, and `ConvLayer` appends both `BatchNorm2d(nkernels[i + 1])` and `nn.ReLU()` to **every** conv layer—including the final `i = len(nkernels) - 2` output layer. Thus U-TAE's returned "logits" pass through `Conv2d(32, 2, 3) -> BatchNorm2d(2) -> ReLU()`, clamping both class logits to `[0, +inf)` and coupling them to batch statistics.
- **Verified impact (`scores_testing.npz`, seed 0):**
  - **12.45% of all test forest-loss pixels** and **2.89% of all test background pixels** are dead-clamped at exact `z_1 == z_0 == 0` (mapped to `-1e-6` in the `[-0.01, 0)` histogram bin), compared to `0.02%–0.06%` for every other neural architecture (`3D U-Net`, `2D U-Net`, `TSViT`, `Prithvi-300M (PN)`).
  - Negative-side gradients are zeroed during training (`d ReLU / dz = 0`), `BatchNorm2d(2)` induces train/eval distribution shift on class-imbalanced batches, and the collapsed `0.0` mass degrades score ordering right around the decision threshold—directly depressing U-TAE's tuned Dice (`0.490`) and AP (`0.503`).
- **Fix:** Remove `BatchNorm2d` and `ReLU` from the final classification convolution of `self.out_conv` (e.g., apply `ConvBlock([32, 32], norm="batch", last_relu=True)` followed by a raw `nn.Conv2d(32, n_classes, kernel_size=3, padding=1, padding_mode=padding_mode)`), remove the now-unnecessary `score[score == 0] = -1e-6` workaround (or keep as harmless guard), and re-run U-TAE (100% sweep + 10%/20%/50% label-efficiency runs).
- **Related performance note (`utae.py:185-196`):** `TemporallySharedBlock.smart_forward` executes `self.forward(torch.zeros(input.shape))` with autograd enabled on every batch just to read `self.out_shape`, roughly doubling U-TAE's encoder FLOPs and activation memory. Fixing this at the same time will make the U-TAE rerun ~1.5–2× faster.

---

### C2. Inverted `R²` denominator in `analysis.py` reverses the area-estimation conclusion

- **Files & lines:**
  - [`analysis.py:133-138`](../../analysis.py#L133-L138)
  - Cited in [`docs/results/v3_2026-12-07/summary.md:123`](../results/v3_2026-12-07/summary.md#L123)
- **Root cause:** With `x = ref_ha` (reference loss area) and `y = pred_ha` (predicted loss area), line 135 computes:
  ```python
  r2 = 1 - ((y - x) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9)
  ```
  Dividing SSE by prediction variance `SST_y = sum((y - y.mean())**2)` instead of reference variance `SST_x = sum((x - x.mean())**2)` artificially inflates `R²` whenever a model over-predicts area (larger `y` variance) and crushes `R²` when a model under-predicts.
- **Verified impact on `analysis_area.csv` (testing split):**

| Model | Cutoff | Reported `R²` (`SST_y`, buggy) | True `R²` (`SST_x`) | `mae_ha_per_tile` |
|---|---|---:|---:|---:|
| `Prithvi-300M (PN)` | default (`argmax`) | `+0.3951` | **`+0.4236`** | `156.8` |
| `Prithvi-300M (PN)` | tuned (`t*`) | `+0.5274` | **`+0.2585`** | `189.5` |
| `Prithvi-300M` | tuned (`t*`) | `+0.4944` | **`+0.1170`** | — |
| `Prithvi-100M` | tuned (`t*`) | `+0.4746` | **`-0.0170`** | — |
| `U-TAE` | tuned (`t*`) | `+0.4304` | **`-0.3528`** | — |
| `3D U-Net` | tuned (`t*`) | `+0.4696` | **`-0.0219`** | — |
| `2D U-Net` | tuned (`t*`) | `+0.4227` | **`-0.3550`** | — |
| `TSViT` | tuned (`t*`) | `+0.3328` | **`-1.3228`** | — |
| `LightGBM (per pixel)` | tuned (`t*`) | `+0.2273` | **`-0.1940`** | — |
| `dNBR` | tuned (`t*`) | `-0.1177` | **`-6.0690`** | — |

  In `docs/results/v3_2026-12-07/summary.md` line 123, the claim that the Dice-optimal cutoff "improves per-tile fit (`R² = 0.53` vs. `0.40` default)" is **reversed**—default `argmax` actually achieves better per-tile area fit (`R² = +0.42`, `MAE = 156.8 ha/tile`) than the Dice-optimal cutoff (`R² = +0.26`, `MAE = 189.5 ha/tile`).
- **Fix:** Replace `((y - y.mean()) ** 2).sum()` with `((x - x.mean()) ** 2).sum()`, re-run `analysis.py` (CPU), and update `summary.md`.

---

### C3. Cluster-mode region assignment (`cl_region`) misassigns tiles across Regions 0 and 3 in `report.py`

- **Files & lines:** [`report.py:69`](../../report.py#L69), [`71`](../../report.py#L71), [`81-83`](../../report.py#L81-L83)
- **Root cause:** Line 69 assigns each spatial cluster to a single majority region:
  ```python
  cl_region = pd.Series(regions).groupby(ci).agg(lambda r: r.mode().iloc[0]).to_numpy()
  ```
  However, in `split/tiles_spatial_gap3_v2.csv`, 10 spatial clusters span a K-Means region boundary—including:
  - **Validation cluster `176`:** 24 tiles in Region 3, **7 tiles in Region 0**.
  - **Testing cluster `102`:** 15 tiles in Region 3, **6 tiles in Region 0**.
  `report.py` silently moves those 7 val / 6 test tiles from Region 0 into Region 3 when computing `per_reg`, `region_avg`, and bootstrap CIs, while `loss_share` (line 71) uses the true tile-level `region`.
- **Verified impact:**
  - **Validation:** Per-region Dice differs from `analysis_strata.csv` by up to **`0.0148`** (`dNBR` R0: `0.2573` vs `0.2425`; `dNBR max drop` R3: `0.2624` vs `0.2766`; `LightGBM` R3: `0.4557` vs `0.4648`; `Prithvi-300M (scratch)` R3: `0.5671` vs `0.5738`).
  - **Testing:** Per-region Dice shifts by up to **`0.0040`** (`dNDVI` R3: `0.1762` vs `0.1802`; neural models: `0.0003–0.0013` on R0/R3). Net shift on testing `region_avg` is `±0.0002–0.0003` (rankings unaffected, e.g., `Prithvi-300M (PN)` `0.5460 → 0.5458`), but `report_regions.csv` is inconsistent with `analysis_strata.csv`.
- **Fix:** Aggregate counts to shape `(seeds, clusters, regions, 3)` before cluster resampling so multiplying by cluster weights `w` (`(B, clusters)`) preserves exact tile-to-region membership during whole-cluster bootstrapping. Re-run `report.py` (CPU).

---

### C4. 3-seed summation breaks the `loss >= 50` filter in `phenology.py` (and mismatches docstring seed averaging)

- **Files & lines:** [`phenology.py:14`](../../phenology.py#L14), [`142-157`](../../phenology.py#L142-L157)
- **Root cause:** Line 143 sums `loss_px` across the 3 seeds:
  ```python
  t = t.groupby(["model", "sample_id"], sort=False).agg(
      fa=("false_alarms", "sum"), bg=("bg_px", "sum"), hits=("hits", "sum"), loss=("loss_px", "sum"), ...)
  ```
  so `t.loss` equals `3 × actual_loss_px` for every 3-seed model. Line 152 then filters `gl = g[g.loss >= 50]`, which admits tiles with **`actual_loss_px >= 17`** (instead of `>= 50`) for 3-seed models, while any 1-seed model would be filtered at `>= 50`. Additionally, computing Spearman `ρ` on the seed-pooled tile rates contradicts line 14 ("mean over seeds").
- **Verified impact:**
  - Admits **+23 extra validation tiles** (444 vs. 421) and **+25 extra testing tiles** (459 vs. 434).
  - Shifts test `ρ(browning, recall)` by **`0.02–0.06`** (`Prithvi-300M (PN)`: `-0.2024` vs true `-0.2366`; `Prithvi-300M`: `-0.2361` vs `-0.2690`; `TSViT`: `-0.1866` vs `-0.2458`).
  - Pooling across seeds before `spearmanr` shifts test `ρ(browning, fa_rate)` by up to **`0.037`** (`Prithvi-100M (PN)`: `-0.1189` pooled vs `-0.1559` mean over seeds; `Prithvi-300M (PN)`: `-0.0328` vs `-0.0669`).
  - Note: Pixel-level browning tables (`phenology_pixels.csv`) and `fig3b_browning.png` are **unaffected**.
- **Fix:** Compute Spearman `ρ` per `(model, run)` with `loss_px >= 50` and `bg_clear_px >= 1000`, then average across seeds. Re-run `phenology.py` (CPU).

---

## 2. Moderate Findings

### M1. Negative clear-sky HLS reflectances produce unphysical `|NDVI| > 1` / `|NBR| > 1` outliers
- **Location:** [`forestloss/spectral.py:36-41`](../../forestloss/spectral.py#L36-L41), [`forestloss/pixels.py:21-24`](../../forestloss/pixels.py#L21-L24)
- **Details:** Valid clear-sky HLS LaSRC surface reflectances occasionally go slightly negative due to atmospheric over-correction (`0.014%` of clear pixels across 25 sampled HLS tiles; range `[-2063, 12595]`).
  - `spectral.py:_index()` only masks `nir + other <= 0`, allowing `(nir > 0, other < 0)` with small `nir + other` to produce indices far outside `[-1, 1]` and drops far outside `[-2, 2]`, which `baselines.py:21` clips into the extreme bins.
  - Verified in saved `scores_{validation,testing}.npz`: thousands of pure false-positive pixels pile into the top bin `edges[-1] = +2.0` (`dnbr` val: `2,361 FP / 0 TP`; `dnbr_multi` test: `3,107 FP / 3 TP`; `dndvi_multi` test: `2,852 FP / 0 TP`), corrupting the high-precision tail and AP of all 4 spectral baselines.
  - `pixels.py:_nd(a, b)` only masks `~np.isfinite(r)` (`a + b == 0`), not `a + b <= 0`, permitting negative denominators to flip index signs and inject extreme spikes into LightGBM features.
- **Fix:** Clamp clear-sky reflectances to `>= 0` (or mask pixels where either band `< 0` / `|index| > 1`) consistently in both `spectral.py` and `pixels.py`, then re-run `spectral_baseline.py` and (optionally) `lightgbm_baseline.py`.

### M2. Non-deterministic `during1`/`during2` ordering & same-overpass MGRS duplicates on 9.9% of tiles
- **Location:** [`forestloss/data.py:41-48`](../../forestloss/data.py#L41-L48), [`62-64`](../../forestloss/data.py#L62-L64)
- **Details:** `discover_samples()` iterates over unordered `os.listdir(hls_dir)`, and `_ordered_dates()` sorts `during` files strictly by `key=lambda r: r["timestamp"]` with no tie-breaker.
- **Verified impact on `data/NRT`:**
  - **579 / 5,871 tiles (9.9%)** have **identical exact timestamps** (`YYYYMMDDTHHMMSS`) for `during1` and `during2`—they are two overlapping MGRS granules from the **same satellite overpass** (e.g., `r005_c393` has `T21KYT` and `T21KYU` at `20191220T135111`; `r007_c240` has `T20KMD` and `T20KLD` with 49,576 / 50,176 exact-identical pixels).
  - **989 / 5,871 tiles (16.8%)** have fewer than 4 unique calendar days.
  - Any fresh cache build on another filesystem can silently swap `during1` and `during2` on those 579 tiles, affecting temporal models, `pixels.py`, and `tile_attributes.py`.
- **Fix:** Sort by `key=lambda r: (r["timestamp"], r["path"])` and document the ~10% same-overpass granule overlap in the dataset description.

### M3. Model-selection objective mismatch (`@argmax` vs. tuned cutoff `t*`)
- **Location:** [`forestloss/selection.py:26`](../../forestloss/selection.py#L26), [`select_runs.py:31`](../../select_runs.py#L31) vs. [`report.py:47`](../../report.py#L47), [`lightgbm_baseline.py:77`](../../lightgbm_baseline.py#L77)
- **Details:** Neural configs are selected on validation `@argmax` (`threshold = 0.0`), while headline reporting uses validation-tuned cutoffs `t*` (which lie in `[-1.4, -3.2]` and drift more negative with longer training). Meanwhile, LightGBM selects `num_leaves` on tuned-cutoff validation Dice (seed 0 only).
- **Verified impact:** On `prithvi_300m`, argmax selects `lr=1e-3, ep=10` (3-seed val tuned `0.6073`), whereas tuned-cutoff selection picks **`lr=1e-3, ep=25` (`0.6112`, `+0.0039` higher)**; top-1 also flips on `prithvi_300m_focal`.
- **Recommendation:** Either explicitly document the two-stage protocol ("hyperparameters selected at default `argmax`, operating cutoff then calibrated on validation") or align selection with tuned validation Dice.

### M4. Operating-point mismatch in `events_by_size.csv`
- **Location:** [`event_metrics.py:64`](../../event_metrics.py#L64), [`68`](../../event_metrics.py#L68), [`89`](../../event_metrics.py#L89)
- **Details:** `events_by_size.csv` evaluates neural models at hardcoded threshold `0.0` (`argmax`, area ratio `0.81–0.86×`) while evaluating spectral baselines and LightGBM at `record["threshold"]` (validation-tuned cutoff, area ratio `1.74–2.71×`). Note that Figure 3d (`fig3d_clearing_size.png`) uses `pr_curves.py` at equal 50% pixel precision and is **unaffected**, but `events_by_size.csv` itself mixes operating points.
- **Fix:** Evaluate all models at their validation-tuned cutoff (from `cutoff.json`) when generating `events_by_size.csv`, or save both `@argmax` and `@tuned`.

### M5. 3D U-Net applies independent per-class, per-pixel dropout directly to final pre-aggregation logits
- **Location:** [`forestloss/models/unet3d.py:85-87`](../../forestloss/models/unet3d.py#L85-L87), [`101-108`](../../forestloss/models/unet3d.py#L101-L108)
- **Details:** `final` of shape `(B, 2, T=4, H, W)` is reshaped to `(B*2*H*W, 4)` before `self.dropout(p=0.1, inplace=True)` and `nn.Linear(4, 1)`. Flattening class `C` into the batch dimension applies **different random timestep dropout masks to class 0 and class 1 at the same pixel**, injecting noise directly into `logit_1 - logit_0` during training. The shared bias of `nn.Linear(4, 1)` also cancels identically in softmax.

### M6. TSViT lacks frame-order (`t = 0..3`) / year positional encoding and uses a rank-limited `128 -> 256` head
- **Location:** [`forestloss/models/tsvit.py:127-135`](../../forestloss/models/tsvit.py#L127-L135), [`152-168`](../../forestloss/models/tsvit.py#L152-L168), [`179-208`](../../forestloss/models/tsvit.py#L179-L208); [`forestloss/models/__init__.py:46-50`](../../forestloss/models/__init__.py#L46-L50), [`113-117`](../../forestloss/models/__init__.py#L113-L117)
- **Details:**
  - `TSViT` encodes time solely via a 366-way independent one-hot DOY lookup (`nn.Linear(366, dim)`) with no frame-index `(0..3)` or year input. Across Dec–Jan year boundaries or unseen DOYs, the permutation-equivariant temporal transformer cannot reliably distinguish `before` from `after`.
  - Input metadata asymmetry: `models/__init__.py:115` passes `doys` only to TSViT, while `UTAE` (which supports `batch_positions`) receives `None` (defaulting to `[0, 1, 2, 3]`).
  - `patch_size=16, dim=128` projects each 128-d token linearly to `256` pixels with no upsampling convolutions or skip connections (unlike original TSViT's `patch_size=2`), capping spatial detail.

### M7. Label-efficiency (`data_percentage < 1.0`) shrinks LR warmup 10× and uses tile-level (not cluster-level) subsampling
- **Location:** [`forestloss/protocol.py:19`](../../forestloss/protocol.py#L19), [`forestloss/optim.py:26-43`](../../forestloss/optim.py#L26-L43), [`train.py:56`](../../train.py#L56), [`forestloss/data.py:102-106`](../../forestloss/data.py#L102-L106)
- **Details:**
  - Scaling epochs by `1 / data_percentage` keeps total optimizer steps constant, but `WARMUP_EPOCHS = 1` shrinks warmup from **293 steps** (`100%`) to **30 steps** (`10%`), explaining `Prithvi-300M (PN)`'s high seed variance (`±0.030`) at 10%. `drop_last=False` also produces small tail batches (4–10 tiles) every epoch.
  - `get_samples()` subsamples individual tiles uniformly across training clusters, so `10%` data (468 tiles) still spans **197 of 752 clusters** (including all 4 giant fronts)—measuring reduced *sampling density* within the same spatial footprint rather than fewer geographic regions.

### M8. Ignored `< 10 px` clearings (`gt == -1`) leak into `fp_far` and phenology background false alarms
- **Location:** [`analysis.py:64`](../../analysis.py#L64), [`75`](../../analysis.py#L75); [`phenology.py:47`](../../phenology.py#L47), [`49`](../../phenology.py#L49)
- **Details:** `near = binary_dilation(gt == 1, structure=_EIGHT, iterations=2)` dilates only kept clearings (`gt == 1`), omitting ignored `< 10 px` clearings (`gt == -1`). Thus `gt == 0` pixels 1–2 px from a real `< 10 px` clearing are counted as far false alarms (`fp_far`) and phenology background false alarms (unlike `forestloss/events.py:48-50`, which checks `on_ignored`). Note also that 2 iterations of `_EIGHT` is a `5×5` Chebyshev `<= 2 px` box (max Euclidean `2.83 px = 85 m`).

### M9. Latent empty-bin precision bug in `pr_curves.py` (`pr_matched.csv`)
- **Location:** [`pr_curves.py:42`](../../pr_curves.py#L42), [`129-145`](../../pr_curves.py#L129-L145)
- **Details:** Line 42 assigns `precision = 1.0` wherever `tp + fp == 0` (bins above `max_score`). Consequently, `np.flatnonzero(prec >= target)` matches empty bins `(prec=1.0, rec=0.0)` whenever a model fails to reach `target` precision on any non-empty bin. Currently masked on 100%-data models only because all neural models + LightGBM reach `0.7` precision and spectral baselines are saved by the M1 outlier spike at `+2.0`; will trigger once M1 is fixed or on weaker runs.
- **Fix:** Restrict `ok` to `(tp + fp > 0) & (prec >= target)` and record seed count in `pr_matched.csv`.

### M10. Bootstrap p-value zero-flooring and asymmetric `NaN` vs. `0.0` handling in `report.py`
- **Location:** [`report.py:36-37`](../../report.py#L36-L37), [`81-85`](../../report.py#L81-L85), [`101`](../../report.py#L101)
- **Details:**
  - Line 101 omits the Phipson–Smyth `(k + 1) / (B + 1)` adjustment, producing exact `p = 0.0` on **266 / 420** rows of `report_gaps.csv` instead of `p < 2.5e-4`.
  - `dice()` does not guard `0 / 0`: in an unstratified bootstrap draw where a region gets 0 loss pixels, a model with `fp == 0` yields `NaN` (excluded by `nanmean`) while a model with `fp > 0` yields `0.0` (included). Currently `0` NaNs occur on `spatial_gap3_v2` (smallest test region has 14/161 clusters), but latent for smaller strata.
  - Seed variance is held fixed inside the bootstrap (`mean(1)`), so CIs capture spatial-cluster uncertainty conditioned on the 3 trained seeds.

### M11. Unmasked clouds in neural inputs & `band_stats` vs. Fmask-masked baselines; ecoregion drops & single-date season
- **Location:** [`forestloss/data.py:128,166-194`](../../forestloss/data.py#L128), [`ecoregions.py:30-35`](../../ecoregions.py#L30-L35), [`tile_attributes.py:44-62`](../../tile_attributes.py#L44-L62)
- **Details:**
  - Neural models load only bands 1–6 (no Fmask band 7), `band_stats` averages over cloudy pixels (~32% mean contamination, making visible-band stds exceed means), and `-32768` nodata is mapped to `0.0` (mean reflectance) with no mask channel. Meanwhile, LightGBM and spectral baselines receive explicit Fmask masking—an asymmetry to state explicitly when interpreting cloud-stratified curves.
  - `ecoregions.py` joins tile centroids with `predicate="within"` (no nearest-polygon fallback), dropping **11 coastal/estuarine tiles** (`17,999` loss px) as `"unknown"`.
  - `tile_attributes.py` classifies season solely from `doy_after` with a hard flip at `lat = 0°`, even though `before -> after` spans 31–145 days (median 60) and **39.2% of chips (2,303 tiles)** span opposite seasons across `before` vs. `after`.

### M12. WSD branching / Slurm resume RNG drift, Prithvi `2x` crop bias, and giant-cluster split shift
- **Location:** [`train.py:58`](../../train.py#L58), [`forestloss/checkpoint.py:32-63`](../../forestloss/checkpoint.py#L32-L63), [`forestloss/data.py:231-234`](../../forestloss/data.py#L231-L234), [`forestloss/models/prithvi.py:123,136-163`](../../forestloss/models/prithvi.py#L123), [`split/make_split.py:55`](../../split/make_split.py#L55)
- **Details:**
  - `save_state()`/`load_state()` restore main-process RNGs, AdamW moments, and LR schedule cleanly, but not the 6 `persistent_workers` RNGs; WSD branches and resumed Slurm jobs therefore diverge in shuffle/augmentation stream from an uninterrupted run (statistically valid WSD, not bitwise identical).
  - In `PrithviTemporalSeg2x` (`crop=112`), random cropping exposes the model to **4× fewer pixels/epoch** and covers center pixel `(111, 111)` `12,544×` more often than corner `(0, 0)`, while eval tiles 4 non-overlapping quadrants with hard seams at row/col 112.
  - Both `PrithviTemporalSeg` and `PrithviMSDiff` concatenate full-resolution `224×224` raw-band CNN bypasses around the ViT backbone (benefiting `prithvi_*_scratch` as well), and `Prithvi_EO_V2_100M_TL.pt` drops its pretrained time/location scale parameters (`coords_encoding=[]`).
  - The 4 giant clusters (`> 150` tiles; **47.9% of training loss pixels**) are pinned exclusively to training (`0%` in val/test), which should be explicitly noted in the split methodology.

---

## 3. Minor Findings & Code Hygiene

- **`train_loss` vs. `val_loss` mismatch** ([`train.py:150-151`](../../train.py#L150-L151), [`forestloss/metrics.py:94`](../../forestloss/metrics.py#L94)): Training logs `CE + 2*Dice` (or Focal+Dice), whereas `evaluate()` logs plain unweighted `CE` (and runs fp32 without `autocast`, weighting batch CE by `inputs.size(0)` rather than valid pixel count).
- **`sweep/launch.py` job-name collisions** ([`sweep/launch.py:84,103-116`](../../sweep/launch.py#L84)): Job names omit `split` and `data_percentage`, causing collisions across overlapping `datapct` sweeps; `main_state == "todo"` deletes snapshots even if a dependent branch job is already queued.
- **`stage1_complete()` uses count equality** ([`forestloss/selection.py:40-41`](../../forestloss/selection.py#L40-L41)): `len(...) == 16` breaks if any extra `(lr, epochs)` run is added outside the standard grid.
- **Duplicate rows in `metrics.csv` on non-Slurm restart** ([`forestloss/runs.py:49-55`](../../forestloss/runs.py#L49-L55)); `read_tile_counts()` drops `tn` while `write_tile_counts()` writes 4 columns ([`runs.py:85-87`](../../forestloss/runs.py#L85-L87)).
- **Non-atomic pickle cache writes & no staleness check** ([`forestloss/data.py:89-92,162-179`](../../forestloss/data.py#L89-L92)).
- **`make_candidate()` giant-cluster target bug** ([`split/make_split.py:76-85`](../../split/make_split.py#L76-L85)): Excludes giant clusters from `cnt[0]` while keeping them in `region_tiles[r]` (harmless for the committed split because the 150k-step local search optimizes `imbalance()` globally).
- **Split gap phrasing** ([`split/make_split.py:4,151-153`](../../split/make_split.py#L4)): `min_cheb = 4` leaves **exactly 3** empty cells (not `> 3`), and east-west spacing shrinks from `6.72 km` at `0°` to `6.32 km` at `-20° S` (true minimum Haversine center-to-center distances: `25.58 km` val→train, `25.42 km` test→train, `26.33 km` val→test).
- **Latent padding / device / overflow edge cases:**
  - `load_label()` pads smaller rasters with `0` instead of `-1` ([`forestloss/data.py:137-141`](../../forestloss/data.py#L137-L141); untriggered since all 6,196 labels are `224×224`).
  - `_interpolate_pos_encoding()` creates `new_pos_embed` on CPU without `.to(pos_embed.device)` ([`prithvi_mae_temporal.py:150`](../../forestloss/models/prithvi_mae_temporal.py#L150); untriggered when `T == 4`).
  - `event_metrics.py:97` stores histograms in `uint16` (safe for `224×224 = 50,176 <= 65,535`, overflows at `>= 256×256`).
  - `metrics.py:45-48`: focal CE evaluates `(1 - exp(-ce)) ** gamma` before indexing `[valid]` (safe for `gamma = 2.0`, would NaN for `0 < gamma < 1`).
  - `pixels.py:44` slices `sample_id[1:4]` and `sample_id[6:9]` with fixed offsets.
  - `phenology.py:106-109` vs `54-59`: `phenology_tiles.csv` computes tile rates over all pixels (including cloudy), whereas `browning_median` and `phenology_pixels.csv` use clear pixels only.
  - `float16` quantization in `save_maps.py`: verified impact vs `float32` histograms on unaffected regions `{1, 2, 4, 5}` is negligible (`<= 6.2e-5` Dice, `<= 5.4e-5` AP).

---

## 4. Verified Clean

- **Zero train/val/test leakage:** All 5,871 complete samples appear uniquely across splits (4,682 train / 586 val / 603 test) with `>= 4` grid cells (`>= 25.4 km` Haversine) separating train–val, train–test, and val–test.
- **Train-only normalization & validation-only tuning:** `band_stats()` uses strictly `"training"` samples and is cached separately per `data_percentage`. All model selection (`select_runs.py`), baseline fitting (`lightgbm_baseline.py`, `spectral_baseline.py`), and cutoff tuning (`pr_curves.py:61-64`) use `"validation"` only and transfer once to `"testing"`.
- **HLS GeoTIFF decoding:** Verified across 509 headers and 25 decoded files—bands 1–7 are `Blue, Green, Red, NIR, SWIR1, SWIR2, Fmask` (`int16`, scale `0.0001`, nodata `-32768`, zero `-9999`), matching `PRITHVI_MEANS/STDS` units and order. HLS v2.0 Fmask bits `0–4` (`0b11111`) plus `-32768` trap are exact.
- **Loss, Dice, AMP, optimizer grouping, and WSD schedule:** `dice_loss` excludes `ignore_index = -1` cleanly; `GradScaler` + `unscale_()` + `clip_grad_norm_` ordering is canonical; BatchNorm models train in fp32; pretrained Prithvi models cleanly assign `lr / 30` to `backbone.*` and `lr` to head/decoder (verified against logs); WSD snapshot alignment (`8, 20, 40, 80`) and atomic `.tmp` checkpoint writes are exact.
- **Spatial & event geometry:** 8-connectivity is consistent across `data.py`, `build_tile_table.py`, `events.py`, and `analysis.py`; `< 10 px` filtering runs before `crop`; upper-median event scoring (`val[start + n // 2]`) matches `>= 50%` coverage exactly; D4 augmentation samples all 8 symmetries uniformly; `UNet2D`, `Prithvi` token ordering, and `TSViT` patch-rearrange indexing are exact.

---

## 5. Prioritized Remediation Plan

1. **Phase 1 — Immediate CPU-only fixes (minutes, zero GPU):**
   - Fix **C2** (`analysis.py:135` `SST_x` denominator), **C3** (`report.py:69` `(seeds, clusters, regions, 3)` + **M10** `(k+1)/(B+1)` p-values), **C4** (`phenology.py:142-155` per-seed `loss_px >= 50`), **M1** (`spectral.py` / `pixels.py` negative reflectance guard), **M2** (`data.py:44` deterministic sort tie-breaker), **M4** (`event_metrics.py` consistent tuned cutoff), **M8** (`analysis.py` / `phenology.py` include `gt == -1` in `near`), and **M9** (`pr_curves.py:129` non-empty bin guard).
   - Re-run CPU evaluation/analysis scripts (`spectral_baseline.py`, `report.py`, `pr_curves.py`, `analysis.py`, `phenology.py`) and sync `docs/results/v3_2026-12-07/summary.md`.
2. **Phase 2 — Essential GPU rerun:**
   - Fix **C1** (`utae.py:437` raw final `Conv2d` without `BatchNorm2d`/`ReLU`, plus `smart_forward` dummy-pass cleanup).
   - Re-run U-TAE (100% hyperparameter sweep + 3-seed finalists + 10%/20%/50% label-efficiency runs) and refresh tables/figures.
3. **Phase 3 — Optional GPU follow-ups & manuscript documentation:**
   - Optionally fix **M5** (`unet3d.py` logit dropout), **M6** (`tsvit.py` frame-index embedding), and **M7** (step-based warmup at `datapct = 0.1`).
   - Document **M2** (9.9% same-overpass MGRS duplicates), **M3** (two-stage argmax selection + validation cutoff calibration), **M7** (tile-level label subsampling), **M11** (Fmask asymmetry & coastal ecoregions), and **M12** (giant clusters in training only) explicitly in the Methods/Limitations sections.
