# Next Steps — Improving Prithvi & Closing Phase 1

**Date:** 2026-12-03  
**Current results snapshot:** [`results/v2_2026-12-03/summary.md`](results/v2_2026-12-03/summary.md)  
**Prior roadmap / design notes:** [`next_steps_2026-11-30.md`](next_steps_2026-11-30.md), [`prithvi_architectures_2026-12-02.md`](prithvi_architectures_2026-12-02.md)

---

## 1. What `v2` Changed About Our Priorities

The `v2` evaluation (validation-chosen cutoffs `t*`, threshold-free AP, per-region AP, and precision-matched event recall) showed that **`Prithvi-300M` already beats every evaluated baseline across all 6 regions (AP & calibrated Dice) and all 4 clearing-size bins (even `10–24 px`)**.

This shifts our priority away from complex parallel Prithvi+CNN fusion (`LiteTA`-style) and toward **improving Prithvi itself**, targeting the exact bottlenecks exposed by `v2`:
- **Small-clearing detection cliff:** At 50% pixel precision, `65%` of `10–24 px` clearings are completely untouched (`35.2%` touched, `27.1%` ≥50%-covered)—a `15 px` clearing is `<6%` of a `16×16` Prithvi token.
- **Boundary/coverage gap on detected events:** Even for `500+ px` clearings, recall drops from `82.4%` touched to `62.7%` ≥50%-covered (single-layer block-24 decoder with un-residualized `ConvTranspose3d + ReLU`).
- **Regional domain shift & 10-epoch OOD overfitting:** Full fine-tuning peaks at `10` epochs (`~2,900` steps) and degrades `-0.027` val Dice by epoch 100, leaving the decoder/head under-trained while `R1/R2/R4/R5` AP sits at `0.45–0.49` vs. `0.77` in `R0`.
- **Calibration / class-prior dominance:** Optimal validation cutoffs (`-2.50` for `300M`, `-2.81` for `100M`) match the raw positive-pixel prior log-odds (`log(0.062/0.938) = -2.72`), indicating CE dominates short 10-epoch fine-tuning.

---

## 2. Finish In-Flight Phase 1 Controls (Before `v3` Baseline Freeze)

1. **Complete Stage 1 + Stage 2 & one-shot test evaluation** for `tsvit`, `prithvi_100m_scratch`, and `prithvi_300m_scratch` (using the exact same validation-chosen cutoff `t*` + AP + event-size protocol).
2. **Token-zero inference ablation** on the 3 winning `Prithvi-300M` and `Prithvi-100M` checkpoints (~5 min GPU) to verify active backbone usage.
3. **Update `pr_curves.py`** so test-set calibrated Dice (`dice_val_threshold` at each seed's validation-chosen `t*`) is computed and saved natively alongside threshold-free AP and precision-matched PR slices.
4. **Qualitative Region 5 error inspection:** Visualize a sample of `spatial_gap3_v2` validation failures in Region 5 (false positives vs. false negatives) to confirm whether dry-forest seasonality, fire scars, clouds, or small clearings dominate the remaining error.

---

## 3. Phase 2: Improving Prithvi (Ordered by ROI)

**Screening rule:** Screen every single change on **`spatial_gap3_v2` validation only** (seed 0, checking **val AP**, **val Dice at `t*`**, **per-region AP**, and **val precision-matched `10–24 px` recall**). Only promote clear validation winners to 3 seeds and one-shot test evaluation.

### Track A — Fast Input / Conditioning / Loss Screens (Minimal Code Change)
Run as 1-seed validation screens on `Prithvi-300M` first:
1. **2× Effective Resolution (`112×112 → 224×224` crops):**
   - Train on random `112×112` crops upsampled 2× to `224×224`; evaluate with 4-quadrant tiling.
   - Shrinks effective token footprint from `16×16 px` (~480 m) to **`8×8 px` (~240 m)** at identical GPU memory/FLOPs per sample—directly targeting the `65%` untouched `10–24 px` clearings.
2. **Time-Only Conditioning (`coords_encoding = ["time"]`, NO location):**
   - Load `Prithvi_EO_V2_300M_TL.pt` (already on disk) with **Year + Day-of-Year enabled and location disabled**.
   - Zero spatial leakage while giving Prithvi explicit seasonality awareness (directly relevant to dry-forest phenology and fire in Region 5).
3. **Prithvi Pretraining Normalization:**
   - Screen Prithvi's native pretraining band means/stds (`configs/prithvi_300m.yaml`) vs. dataset standardization (which currently stretches visible bands ~2× relative to pretraining).
4. **Hard-Positive Loss Weighting (Focal + Dice / Pos-Weighted CE):**
   - Test whether replacing unweighted CE + 2× Dice with Focal + Dice (or positive-weighted CE) improves **val AP** on small clearings and eliminates the `-2.50` logit-bias shift.

### Track B — Architecture & Adaptation (`Prithvi-MSDiff` + PEFT)
1. **Multi-Level Temporal-Difference Decoder (`Prithvi-MSDiff`):**
   - Extract tokens from **4 ViT depths** `{6, 12, 18, 24}` (`PrithviMAE.forward_features_multilevel`).
   - Form explicit **temporal-change features anchored to `before`** (`F_after − F_before`, `|F_after − F_before|`, `F_during − F_before`) to strip static biome reflectance.
   - Decode with a **residual GELU FPN / UNETR** head (bilinear upsampling + residual Conv + LayerNorm + GELU, replacing un-residualized `ConvTranspose3d + ReLU`) and concatenate **raw spectral differences** (`I_t − I_before`) at full resolution.
2. **Parameter-Efficient Adaptation (`Rein` / `LoRA` / LLRD):**
   - Compare low-LR full fine-tuning against **frozen Prithvi + `Rein`-style layer-wise tokens or LoRA** (plus layer-wise LR decay) so the decoder can train for 30–50 epochs to sharpen boundaries without the 304M backbone memorizing training regions.

### Track C — Combine Winners, Scale & Low-Data Verification
1. **Compose validated winners** (e.g., `Prithvi-MSDiff` + winning PEFT + 2× crops / time-only / pretraining norm), promote to **3 seeds**, and evaluate once on `spatial_gap3_v2` test.
2. **Optional scale check (`Prithvi-600M`):** Since `100M → 300M` added `+0.022 AP` / `+0.029` region-avg Dice, test `Prithvi-600M` (especially under frozen/LoRA PEFT so it fits comfortably in GPU memory).
3. **Label-efficiency sweep (10% and 20% training data):** Compare the best Prithvi model against `Prithvi-300M` (baseline), `Prithvi-300M (scratch)`, `U-TAE`, `3D U-Net`, `2D U-Net`, and `TSViT` with 100% validation & test (scaling epoch budgets to match optimizer steps).

### De-Prioritized (Only Revisit If Needed)
- **Parallel Prithvi + CNN fusion (`LiteTA`-style):** Since calibrated `Prithvi-300M` already beats `U-TAE` in all 6 regions and all 4 event-size bins, only revisit a Prithvi-gated high-res spectral-difference detail refiner (`prithvi_architectures_2026-12-02.md` Option 2) if `Prithvi-MSDiff` + 2× crops still leaves substantial boundary coverage on the table.
