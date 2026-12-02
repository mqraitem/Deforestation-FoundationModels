# Next Steps — `deforest_bench`

**Date:** 2026-11-30  
**Status updated:** 2026-12-02  
**Baseline snapshot:** [`results/v1_2026-11-30/summary.md`](results/v1_2026-11-30/summary.md) (`spatial_gap3_v2`, 100% data, 5 completed models: `Prithvi-300M`, `Prithvi-100M`, `U-TAE`, `3D U-Net`, `2D U-Net`)

---

## 1. Final Model Lineup & Repo Cleanup

Focus the benchmark on a clean, well-motivated comparison across model families—**pretrained geospatial ViTs**, **from-scratch ViTs**, **spatio-temporal CNNs**, and **non-DL spectral & tree baselines**:

- **Keep & complete:**
  - Pretrained foundation models: `prithvi_300m`, `prithvi_100m` *(done at 100%)*
  - Pretraining controls: `prithvi_300m_scratch`, `prithvi_100m_scratch` *(random init, uniform LR — stage 1 running)*
  - From-scratch spatio-temporal Transformer: `tsvit` *(stage 1 running)*
  - Spatio-temporal CNNs: `utae`, `unet3d`, `unet2d` *(done at 100%)*
  - Non-DL baselines: spectral indices (`dnbr`, `dndvi`) and pixel-wise tree model (`lightgbm` / `random_forest` on 4-date bands + spectral indices + temporal differences) *(spectral done; LightGBM written, CPU job next)*
- **Remove from repo to keep scope tight:** *(done 2026-11-30)*
  - Drop unused planned models (`prithvi_tiny`, `local_unet`, `liteta_noprithvi`, `fc_siam_diff`, `tinycd`, `bit`), their source files (`local_cnn.py`, `change_detection/`, `configs/prithvi_tiny.yaml`), and their entries in `forestloss/models/__init__.py` and `sweep/launch.py`.
  - *(Optional sanity check before deleting: `liteta_noprithvi` was a strong lightweight CNN on earlier splits; only drop it if you are comfortable having `U-TAE`, `3D U-Net`, and `2D U-Net` represent the CNN baselines.)*

### Quick Code Fixes Before Launching Next Runs *(all done 2026-11-30; `prithvi_*_scratch` keep the Prithvi size and use a `pretrained=False` flag instead of `prithvi=None`)*
1. **Conda env consistency:** Align the default env name (`forestloss` vs. `mining-lcc`) across `README.md`, `environment.yml`, and `sweep/job.sh`.
2. **Low-data validation split:** Update `forestloss/data.py` so `data_percentage < 1.0` subsamples **training only** (keeping all 586 validation tiles intact for reliable selection and regional reporting).
3. **Add `prithvi_300m_scratch`:** Register in `forestloss/models/__init__.py` with `pretrained=False` and `prithvi=None` (so it trains with uniform LR rather than the pretrained `1/30` backbone LR multiplier). Guard `autocast` in `train.py` when `--device cpu`.
4. **Selection hygiene:** In `forestloss/selection.py`, require `stage1_complete()` before emitting a selection; in `select_runs.py`, merge rather than overwrite `grid.csv` when `--models` filters a subset.

---

## 2. Ordered Experimental Roadmap

### Step 1 — Non-DL Baselines (`dNBR`, `dNDVI`, and `LightGBM` / `Random Forest`, CPU)
- **Goal:** Establish both a simple index-threshold floor and a strong operational remote-sensing ML baseline (separating nonlinear per-pixel spectral classification from deep spatio-temporal context).
- **Spectral indices (`dNBR` & `dNDVI`):** Compute pixel-wise `dNBR` (NIR/SWIR-2) and `dNDVI` (NIR/Red) between `before` and `after` (plus optional multi-date summary across `during`/`after`), masking cloudy/nodata pixels using corrected HLS v2 Fmask bits `0–4`. Tune the scalar threshold on `spatial_gap3_v2` validation micro Dice.
- **Result (spectral, test pooled / region-avg Dice):** dNBR 0.192 / 0.163, dNDVI 0.173 / 0.146, dNBR max drop over later clear dates 0.218 / 0.200, dNDVI max drop 0.199 / 0.183 (trained models 0.47–0.52).
- **Pixel-wise tree baseline (`LightGBM` only; a random forest adds little):** Train on sampled valid training pixels using all 4 dates × 6 spectral bands (24 features), temporal differences (`after − before`, `during − before`), and spectral indices (`NDVI`, `NBR`, `NDMI` + their deltas), ignoring `<10 px` components. Tune hyperparameters and probability threshold on `spatial_gap3_v2` validation.
- **Evaluation:** Export per-tile counts for all non-DL baselines and evaluate once on `spatial_gap3_v2` test through the exact same `report.py` cluster-bootstrap pipeline.

### Step 2 — From-Scratch Spatio-Temporal Transformer (`TSViT`, 100% Data)
- **Goal:** Compare pretrained `Prithvi-300M` against a domain-specific **Transformer** trained from scratch (not just CNNs).
- **Method:** Run the exact Stage 1 → Stage 2 WSD sweep (`{3e-3, 1e-3, 3e-4, 1e-4}` × `{10, 25, 50, 100}` epochs, D4 aug, seed 0 screen → top-3 finalists across seeds 0–2) and evaluate the selected setting once on `spatial_gap3_v2` test.

### Step 3 — Randomly Initialized `Prithvi-300M` and `Prithvi-100M` (`prithvi_300m_scratch`, `prithvi_100m_scratch`, 100% Data)
- **Goal:** Isolate the contribution of Earth-observation pretraining from model scale, ViT architecture, and the raw-band skip + 3D fusion head.
- **Method:** Same Stage 1 → Stage 2 WSD protocol on `spatial_gap3_v2` with uniform LR (no `1/30` backbone reduction since weights are randomly initialized), 3 seeds for finalists, one-shot test evaluation.

### Step 4 — Token-Zero Inference Ablation on `Prithvi-300M` (GPU, ~5 min)
- **Goal:** Directly verify that the winning `spatial_gap3_v2` `Prithvi-300M` (and `Prithvi-100M`) checkpoints actively rely on ViT backbone tokens (rather than bypassing the backbone through the raw-band skip connection).
- **Method:** Run inference on validation/test with ViT tokens zeroed (and set to per-sample mean) across all 3 seeds and record the Dice drop.
- **Caveat:** zeroed tokens are out of distribution, so a drop shows the backbone is used, not how much it helps; the from-scratch runs (Step 3) measure that.

### Step 5 — Label-Efficiency Sweep (10% and 20% Training Data)
- **Goal:** Test whether pretrained `Prithvi-300M` widens its spatial-generalization advantage when labeled training data are scarce.
- **Method:** Re-run the finalized lineup (`prithvi_300m`, `prithvi_100m`, `prithvi_300m_scratch`, `prithvi_100m_scratch`, `tsvit`, `utae`, `unet3d`, `unet2d`) at `--data_percentage 0.1` and `0.2` (with 100% validation & test).
- **Decide first:** epoch budgets are in epochs, so at 10% data each budget has 10x fewer optimizer steps. Scale the budgets (e.g. x10 at 10%, x5 at 20%) so models are not under-trained. This is the largest compute item (~8 models x 2 sizes x full sweep).

### Step 6 — Region 5 Error Analysis & Secondary Metrics
- **Region 5 diagnostic:** Inspect validation errors in southern Bolivia/Chiquitano (`R5`, 52.7% of test loss pixels) to explain why all models drop to `~0.40–0.43` there (e.g., dry-forest seasonality, fire scars, clouds, or alert noise).
- **Note:** the spectral baselines do not drop in R5 (dNBR ~0.21, near its average), so the drop is specific to the trained models.
- **Broader metrics:** (AP needs per-pixel probabilities; `evaluate.py` saves only per-tile counts today.) Supplement micro Dice with threshold-free logit-ranked Average Precision (AP) and object/event-level recall & precision by clearing size (`10–24`, `25–99`, `100–499`, `500+` px).

---

## 3. Reporting Milestone
Once Steps 1–4 finish (including stage 2, seeds 1–2, for TSViT and both scratch models), regenerate `report_{summary,regions,gaps}.csv` and publish **`docs/results/v2_<date>/summary.md`** with the full 100%-data comparison (including `TSViT`, `Prithvi-300M/100M-scratch`, spectral + tree non-DL baselines, and the token-zero check).
