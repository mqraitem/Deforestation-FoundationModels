# Prithvi-300M Adaptation & Diagnostic Study (Validation Only)

**Report:** `prithvi_iter_2026-12-05` *(validation-only iteration study; test split untouched)*  
**Evaluation split:** `spatial_gap3_v2` validation set (586 chips, 157 spatial clusters, ≥ 27 km from training)  
**Reference baseline:** [`v2_2026-12-03/summary.md`](../v2_2026-12-03/summary.md) (`Prithvi-300M` with dataset band normalization)  
**Source worktrees:** `deforest_bench` (main, Track A/B screens) and `deforest_bench_prithvi` (branch `prithvi-iter`, rounds 1–6)

---

## Executive Summary

Following the `v2` benchmark—which showed that `Prithvi-300M` already outperforms all CNN, tree, and spectral baselines across all 6 regions and all 4 clearing-size bins—we ran a systematic **validation-only** campaign to test whether input normalization, loss design, resolution scaling, multi-scale change decoders, fine-tuning schedules, cloud-aware attention, temporal/date conditioning, task-specific augmentations, or parameter-efficient adapters can push `Prithvi-300M` further.

Across **15 variants (~80 training runs)** evaluated with both **threshold-free Average Precision (AP)** and **validation-tuned Dice (`Dice@t*`)**, three clear conclusions emerge:

1. **Pretraining band normalization (`prinorm`) is the single real lever:** Switching from training-split band statistics to Prithvi-EO V2's native pretraining statistics lifts 3-seed validation performance from **`0.6073` → `0.6224 ± 0.0029`** tuned Dice (**`+0.015`**) and **`0.6299` → `0.6458`** AP (**`+0.016`**), while raising small-clearing (`10–24 px`) detection recall by **`+5.5` percentage points** at matched 50% pixel precision.
2. **Once inputs match pretraining, `Prithvi-300M (prinorm)` sits on a flat plateau (~`0.622` tuned val Dice / `0.646` val AP):** Eleven follow-up variants built directly on `prinorm`—spanning layer-wise LR decay, LoRA, temporal change adapters (TCA), soft/hard cloud attention, date dropout, time-reversal negatives, and year/DOY conditioning—either **tie within seed noise (`±0.003`)** or **degrade** performance. Light adaptation (`LoRA r16 + TCA` over 3 seeds) matches full fine-tuning (`0.6236 ± 0.0055` vs. `0.6224 ± 0.0029`; AP `0.6447` vs. `0.6458`), confirming that Prithvi's pretrained features—not heavy downstream adaptation—carry the task.
3. **Diagnostics confirm active backbone reliance and explain cloud behavior:** Zeroing or mean-pooling Prithvi tokens collapses `prinorm` AP from `0.646` to `0.219` / `0.397` (even steeper than baseline's `0.630 → 0.310 / 0.402`), proving the segmentation head depends strongly on Prithvi's spatio-temporal representations. Meanwhile, `24–30%` of pixels per date are Fmask-flagged (`54%` of validation tiles have a date >50% flagged), explaining why **hard cloud masking hurts** (`-0.015` AP) by discarding usable signal under thin haze.

**Recommendation:** Promote **`Prithvi-300M (prinorm)` (`lr=3e-4, 25 ep`, 3 seeds)** as the improved Prithvi model for the upcoming `v3` test-set report—it captures the entire gain with zero architectural complexity and half the seed variance of `LoRA + TCA`.

---

## 1. Evaluation Protocol (Validation Only)

- **Zero test peeking:** All screening, threshold selection, and diagnostics were run strictly on `spatial_gap3_v2` validation.
- **Metrics:** Because Prithvi variants consistently drift toward high precision / low recall at the default `argmax` cutoff (`logit > 0`), every model is evaluated on:
  - **Val AP** (threshold-free pixel Average Precision for the loss class),
  - **Val `Dice@t*`** (pooled validation Dice at each run's optimal logit cutoff `t*`), alongside default **`Dice@argmax`**, and
  - **Precision-matched event recall** (share of `10–24`, `25–99`, `100–499`, and `500+ px` clearings touched / ≥50%-covered at `50%` pixel precision).
- **Screening grid:** Each variant was screened over `lr ∈ {3e-4, 1e-3} × {10, 25}` epochs on seed 0 (full 16-config grid for `msdiff`; `50` epochs also checked for `LoRA`), with top contenders expanded to **3 seeds** (`0, 1, 2`).

---

## 2. Stage 1 — Initial Track A & B Screens (`deforest_bench`)

Four single-change hypotheses from [`next_steps_2026-12-03.md`](../../next_steps_2026-12-03.md) were tested on `Prithvi-300M`:

| Model | Best Config | Seeds | Val `Dice@argmax` | Val `Dice@t*` | `t*` | Val AP | `10–24 px` Recall (`@P50`, touched / ≥50%) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`prithvi_300m_prinorm`** | `lr=3e-4, ep=25` | 3 | **`0.6025 ± 0.0032`** | **`0.6224 ± 0.0029`** | `-2.99` | **`0.6458`** | **`61.4% / 50.2%`** |
| `prithvi_300m` *(v2 selected)* | `lr=1e-3, ep=10` | 3 | `0.5887 ± 0.0067` | `0.6073` | `-2.50` | `0.6299` | `55.9% / 44.4%` *(s0)* |
| `prithvi_300m` *(25 ep ref)* | `lr=1e-3, ep=25` | 3 | `0.5856 ± 0.0068` | `0.6112 ± 0.0051` | `-3.24` | `0.6334` | — |
| `prithvi_300m_focal` (`γ=2`) | `lr=3e-4, ep=10` | 1 (s0) | `0.5920` | `0.6099` | `-2.39` | `0.6294` | — |
| `prithvi_300m_msdiff` | `lr=1e-3, ep=25` | 1 (s0) | `0.5819` | `0.6076` | `-3.49` | `0.6353` | `57.9% / 45.4%` |
| `prithvi_300m_2x` (`112→224`) | `lr=1e-3, ep=25` | 1 (s0) | `0.5854` | `0.6048` | `-2.83` | `0.6326` | `56.9% / 44.9%` |

### Why `prinorm` Worked
Comparing the training-split band statistics (`band_stats.pkl`) against Prithvi-EO V2's global pretraining statistics (`PRITHVI_MEANS` / `PRITHVI_STDS`) reveals a large input distribution shift:

| Band (HLS × 10,000) | Blue | Green | Red | NIR | SWIR1 | SWIR2 |
|---|---:|---:|---:|---:|---:|---:|
| **Dataset mean (tropical forest)** | `526` | `768` | `678` | `3,151` | `1,937` | `1,010` |
| **Prithvi-EO V2 pretraining mean** | `1,087` | `1,342` | `1,433` | `2,734` | `1,958` | `1,363` |
| **Dataset std** | `1,085` | `1,081` | `1,115` | `1,067` | `921` | `785` |
| **Prithvi-EO V2 pretraining std** | `2,248` | `2,179` | `2,178` | `1,850` | `1,242` | `1,049` |

Standardizing dark tropical forest chips with dataset statistics shifted visible bands by `~0.5–0.7σ` and stretched RGB/NIR contrast by `~2×` relative to Prithvi's pretrained patch embedding. Fixing this improved both precision and recall simultaneously across all 3 seeds (`0.6256`, `0.6215`, `0.6199` tuned Dice) and boosted event recall across every clearing size (`500+ px` ≥50%-covered rose from `83.1%` to `87.1%`).

### Why the Other Three Screens Stalled
- **`prithvi_300m_focal`:** Marginally raised `@argmax` at `lr=3e-4` (`0.592`), but did not improve AP (`0.6294` at 10 ep; `0.6344` at 25 ep) and failed to converge at `lr=1e-3` (`0.508–0.520`).
- **`prithvi_300m_msdiff`:** Multi-level `{6, 12, 18, 24}` temporal-difference UNETR decoder peaked mid-run (`0.6030` at ep 13 on `ep=100`) before overfitting (`val_loss → 0.251`) and finished with `0.6353` AP / `0.6076` tuned Dice—effectively tied with baseline.
- **`prithvi_300m_2x`:** Training on one random `112×112` crop per tile (upsampled 2×) gave only ~6.25 full-tile passes in 25 epochs (still under-converged, peaking at ep 24) and did not improve `10–24 px` recall (`56.9% / 44.9%`, with pixel recall at P50 dropping `76.7% → 74.2%`).

---

## 3. Stage 2 — Six-Round `prithvi-iter` Sweep on Top of `prinorm` (`deforest_bench_prithvi`)

Using **`Prithvi-300M (prinorm)`** as the new base, 11 additional variants were screened across six rounds (all validation-only):

| Round & Category | Variant | Best Config | Seeds | Val `Dice@argmax` | Val `Dice@t*` | Val AP | Verdict vs. `prinorm` |
|---|---|---|---:|---:|---:|---:|---|
| **Ref** | **`prinorm` (full FT)** | `3e-4, 25 ep` | 3 | `0.6025 ± 0.0032` | **`0.6224 ± 0.0029`** | **`0.6458`** | **Reference** |
| **R6 · Adapters** | **Frozen + LoRA r16 + TCA** *(per-loc temporal attn: roles, DOY, soft cloud bias, before-anchored)* | `3e-4, 25 ep` | 3 | `0.6049 ± 0.0076` | `0.6236 ± 0.0055` | `0.6447` | **Tie** (2× higher SD; diverges at `1e-3`) |
| **R5 · Clouds** | **Soft cloud attention** *(learned `-β·cloud_frac` key bias)* | `3e-4, 25 ep` | 1 (s0) | `0.6045` | `0.6250` | `0.6472` | **Tie** (Region 4 AP `0.575` vs `0.552`) |
| **R4 · Aug** | **During-date dropout** *(drop a during date from attention)* | `3e-4, 25 ep` | 1 (s0) | `0.6016` | `0.6211` | `0.6486` | **Tie** (Region 4 AP `0.579`) |
| **R3 · Dates** | **300M TL + dates** *(year + DOY temporal encoding)* | `3e-4, 25 ep` | 1 (s0) | `0.5990` | `0.6210` | `0.6446` | **Tie** (matches TL w/o dates `0.6199` → dates add ~0) |
| **R3 · Dates** | **300M TL (no dates)** *(control for TL checkpoint)* | `3e-4, 25 ep` | 1 (s0) | `0.5948` | `0.6199` | `0.6481` | **Tie** |
| **R1 · Optim** | **Layer-wise LR decay (0.9)** | `1e-3, 25 ep` | 1 (s0) | `0.5959` | `0.6200` | `0.6452` | **Tie** (stabilizes `1e-3`) |
| **R1 · PEFT** | **Frozen + LoRA r16** *(also tested 50 ep)* | `1e-3, 50 ep` | 1 (s0) | `0.5986` | `0.6193` | `0.6381` | Slightly worse (robust to LR; 50 ep no gain) |
| **R4 · Aug** | **Time-reversal negatives** *(reversed clips labeled no-loss)* | `3e-4, 25 ep` | 1 (s0) | `0.5973` | `0.6187` | `0.6424` | Slightly worse |
| **R6 · Adapters** | **TCA + full fine-tuning** *(80 GB GPU)* | `3e-4, 25 ep` | 1 (s0) | `0.5901` | `0.6171` | `0.6407` | Worse (diverges at `1e-3`) |
| **R2 · Clouds** | **Hard cloud masking** *(zero Fmask pixels & mask attn)* | `3e-4, 25 ep` | 1 (s0) | `0.5774` | `0.6137` | `0.6307` | **Worse** (discards signal under thin haze) |
| **R1 · Optim** | **Backbone LR / 10** *(higher backbone LR ratio)* | `3e-4, 10 ep` | 1 (s0) | `0.6006` | `0.6123` | `0.6283` | **Worse** (collapses at `1e-3`) |
| **R1 · Reg** | **Drop path 0.1** | `3e-4, 25 ep` | 1 (s0) | `0.5837` | `0.6077` | `0.6182` | **Worse** |

### 3-Seed Clearing-Size Check (`prinorm` vs. `LoRA r16 + TCA`, Validation at 50% Pixel Precision)

| Model (`lr=3e-4, 25 ep`, 3-seed mean) | Pixel Recall `@P50` | `10–24 px` (touched / ≥50%) | `25–99 px` (touched / ≥50%) | `100–499 px` (touched / ≥50%) | `500+ px` (touched / ≥50%) |
|---|---:|---:|---:|---:|---:|
| **`prithvi_300m_prinorm`** | `78.6%` | `61.4% / 50.2%` | `77.7% / 63.1%` | `91.1% / 76.6%` | `98.2% / 87.1%` |
| **`prithvi_300m_pn_lora_tca`** | `78.9%` | `62.3% / 50.4%` | `78.2% / 62.7%` | `91.4% / 75.7%` | `99.0% / 86.3%` |

Both models are statistically indistinguishable across every clearing-size bin as well as pooled AP and tuned Dice; `prinorm` is simpler, faster, stable across learning rates, and half the variance across seeds.

---

## 4. Diagnostic Findings

### 4.1 Token-Zero / Mean-Token Backbone Ablation (3 Seeds, Validation)
Replacing Prithvi's ViT output tokens with zeros or their spatial-temporal mean (while keeping the raw 4-date band skip connection intact) confirms that performance comes overwhelmingly from Prithvi's learned representations—and even more so under `prinorm`:

| Model (3-seed mean) | Normal Tokens (AP / `Dice@t*`) | Mean Token (AP / `Dice@t*`) | Zero Tokens (AP / `Dice@t*`) |
|---|---:|---:|---:|
| **`prithvi_300m`** | `0.6299` / `0.6073` | `0.4018` / `0.4195` | `0.3097` / `0.3644` |
| **`prithvi_300m_prinorm`** | **`0.6457`** / **`0.6223`** | `0.3967` / `0.4121` | **`0.2192`** / **`0.3017`** |

With backbone tokens collapsed to their mean, the segmentation head falls back to roughly per-pixel LightGBM quality (`~0.40` AP).

### 4.2 Zero-Shot Prithvi MAE Change Detection (`mae_change.py`)
Using the pretrained Prithvi-300M MAE reconstruction error directly as a zero-shot forest-loss score (masking the `after` date or all post-`before` dates) is not competitive:

| Zero-Shot Score | Val AP | Best Val Dice |
|---|---:|---:|
| `dNBR` baseline (reference) | `0.1132` | `0.2019` |
| MAE `nbr_gap_later` *(predict later dates from `before` only)* | `0.1221` | `0.1963` |
| MAE `nbr_gap_after` *(predict `after` from `before` + `during`)* | `0.0604` | `0.1200` |
| MAE `l2_after` / `l2_later` | `0.0563` / `0.0473` | `0.1218` / `0.1187` |

Whole-date masking lies outside MAE pretraining (random 3D tube masking), and the `during` frames already show partial clearing, suppressing the `after` reconstruction residual.

### 4.3 Cloud Prevalence Audit
Across `spatial_gap3_v2`, **`24–30%` of pixels per date** carry an Fmask cloud/shadow flag, and **`54%` of validation tiles** have at least one date >50% contaminated. Hard-masking those tokens drops AP from `0.646` to `0.631` (with Region 2 dropping sharply), showing that thin haze and cloud margins still carry informative spectral change cues that Prithvi's pretrained attention already handles well.

---

## 5. Concurrent Phase-1 Pretraining Controls (Completed on Validation)

All 3 Stage-2 seeds of the Phase-1 pretraining controls also finished overnight on `spatial_gap3_v2` validation (`@argmax`):
- **`prithvi_300m_scratch`** (`lr=1e-4, ep=100`, 3 seeds): **`0.5279 ± 0.0052`** (`0.5338`, `0.5239`, `0.5262`) — **`-0.061`** below pretrained `Prithvi-300M` (`0.5887`) and **`-0.075`** below `prinorm` (`0.6025`).
- **`prithvi_100m_scratch`** (`lr=3e-4, ep=100`, 3 seeds): **`0.5269 ± 0.0027`** — virtually identical to `300M (scratch)` and **`-0.042`** below pretrained `Prithvi-100M` (`0.5687`).
- **`tsvit`** (`lr=3e-4, ep=100`, 3 seeds): **`0.4668 ± 0.0091`**.

---

## 6. Takeaways & Next Action

1. **Promote `prithvi_300m_prinorm` (`lr=3e-4, 25 ep`, 3 seeds)** alongside `prithvi_300m_scratch`, `prithvi_100m_scratch`, and `tsvit` to a single one-shot test evaluation (`v3` benchmark report, using each seed's validation-chosen cutoff `t*`).
2. **Stop iterating on 300M fine-tuning recipes for 30 m 4-date HLS:** Eleven targeted variants confirmed a hard `~0.622` tuned val Dice / `0.646` val AP ceiling for `Prithvi-300M (prinorm)` on this input representation. Meaningfully breaking past this ceiling likely requires **larger foundation-model scale (`Prithvi-600M`)** or **richer inputs** (higher spatial resolution, radar/SAR fusion, or longer temporal context) rather than additional adapter or loss complexity.
