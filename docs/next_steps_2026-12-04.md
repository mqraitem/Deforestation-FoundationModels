# Next Steps — Post-Screen Readout & Validation-Calibrated Selection

**Date:** 2026-12-04  
**Current results snapshot:** [`results/v2_2026-12-03/summary.md`](results/v2_2026-12-03/summary.md)  
**Prior roadmap:** [`next_steps_2026-12-03.md`](next_steps_2026-12-03.md)

---

## 1. What the Dec 3–4 Runs Showed (Validation `@def`, `t = 0`)

### Track A & B Screens on `Prithvi-300M`

| Model | Best Config | Seeds | Val Dice (`@def`) | Val P / R | Peak Val Dice | Δ vs. `Prithvi-300M` |
|---|---|---:|---:|---:|---:|---:|
| **`prithvi_300m_prinorm`** | `lr=3e-4, ep=25` | 3 | **`0.6025 ± 0.0032`** | `0.634 / 0.574` | **`0.6171`** | **`+0.0138`** |
| `prithvi_300m_prinorm` | `lr=3e-4, ep=10` | 3 | `0.5994 ± 0.0052` | `0.617 / 0.583` | `0.6011` | `+0.0107` |
| `prithvi_300m_focal` | `lr=3e-4, ep=25` | 1 (s0) | `0.5925` | `0.621 / 0.566` | `0.5965` | `+0.0038` *(+0.0071 vs s0 same cfg)* |
| `prithvi_300m` (baseline) | `lr=1e-3, ep=10` | 3 | `0.5887 ± 0.0067` | `0.619 / 0.561` | — | `0.0000` |
| `prithvi_300m_2x` | `lr=1e-3, ep=25` | 1 (s0) | `0.5854` | `0.635 / 0.543` | `0.6002` *(ep 24)* | `-0.0033` *(-0.0088 vs s0 best)* |
| `prithvi_300m_msdiff` | `lr=1e-3, ep=25` | 1 (s0) | `0.5819` | `0.632 / 0.539` | `0.5937` *(0.6030@13 on ep=100)* | `-0.0068` *(-0.0123 vs s0 best)* |

- **`prithvi_300m_prinorm` is an unambiguous win.** Every seed (`0.6058`, `0.6022`, `0.5994`) beats every baseline seed (`0.5942`, `0.5812`, `0.5907`), seed SD is cut in half (`0.0032` vs `0.0067`), and both precision (`0.634` vs `0.619`) and recall (`0.574` vs `0.561`) rise together. Physically, our dark-forest dataset stats (`means [526, 768, 678, 3151, 1937, 1010]`, `stds [1085, 1081, 1115, 1067, 921, 785]`) shifted RGB by ~0.5–0.7σ and stretched RGB/NIR contrast ~2× relative to Prithvi-EO V2 pretraining stats (`means [1087, 1342, 1433, 2734, 1958, 1363]`, `stds [2248, 2179, 2178, 1850, 1242, 1049]`).
- **`prithvi_300m_2x` is under-trained at 25 epochs.** One random `112×112` crop per tile sees only `1/4` of the pixels per epoch (`ep=25` ≈ `6.25` full-tile passes; train loss is still `0.738` vs `0.612` for `prinorm`, peaking at ep 24 of 25). Its goal is small-clearing recall (`10–24 px`), which barely moves pooled pixel Dice.
- **`prithvi_300m_focal` (`gamma=2`)** slightly improved seed 0 at `lr=3e-4` (`0.5925` vs `0.5854`), while `lr=1e-3` stalled (`0.508–0.520`, train loss stuck at `1.04`).
- **`prithvi_300m_msdiff`** peaked mid-run (`0.6030` at ep 13, `val_loss=0.1645`, `P=0.601 / R=0.605` on `lr=1e-3, ep=100`) before overfitting hard (`val_loss → 0.251`) and finished `ep=25` precision-skewed (`P=0.632 / R=0.539`).

### Phase 1 Pretraining Controls (Nearly Complete)
- **`prithvi_100m_scratch` (3 seeds done):** `0.5269 ± 0.0027` (`lr=3e-4, ep=100`) → **`+0.042`** val Dice from pretraining alone (`0.5687` pretrained).
- **`prithvi_300m_scratch` (2 seeds of `lr=1e-4, ep=100` still running at ep 62/57):** completed 3-seed finalists are `0.5254 ± 0.0037` (`1e-4, 50`) and `0.5253 ± 0.0014` (`3e-4, 100`); `1e-4, 100` seed 0 is `0.5338` → **`+0.055–0.063`** from pretraining alone (up to **`+0.070–0.077`** with `prinorm`).
- **`tsvit` (3 seeds done):** `0.4668 ± 0.0091` (`lr=3e-4, ep=100`; tied with `1e-4, 50/100` at `0.466`; `lr=3e-3` diverged to `0.0`).
- **Takeaway:** Both scratch ViTs trail every CNN (`2D U-Net 0.552`, `3D U-Net 0.554`, `U-TAE 0.573`) and show zero `300M > 100M` scaling without pretraining. The entire Prithvi advantage comes from Earth-observation pretraining.

---

## 2. Immediate Step — Validation-Only AP & Threshold-Tuned Evaluation (No Retraining)

**Do this before launching any new training runs or discarding any Track A/B screen:**

Run `event_metrics.py` + `pr_curves.py` **strictly on `spatial_gap3_v2` validation** (do not touch test) for the existing checkpoints of:
- `prithvi_300m_prinorm` (`lr=3e-4, ep=25`, all 3 seeds)
- `prithvi_300m_focal` (`lr=3e-4, ep=25`, seed 0)
- `prithvi_300m_2x` (`lr=1e-3, ep=25`, seed 0)
- `prithvi_300m_msdiff` (`lr=1e-3, ep=25`, seed 0)

Compare each against baseline `Prithvi-300M` (`val AP = 0.630`, `val Dice@t* = 0.6073`, plus per-region val AP and precision-matched val `10–24 px` event recall).

**Why this matters:** Comparing models at the default cutoff (`logit > 0`) mixes two separate things—how well the model separates forest loss from background, and where its default `0`-cutoff drifted by the end of training. Both `2x` and `msdiff` ended much more conservative (`P ~0.63 / R ~0.54`) than baseline (`0.62 / 0.56`), and `prinorm` itself drifted from `0.617` mid-run (`P ~0.60 / R ~0.63`) to `0.603` at ep 25 (`P=0.634 / R=0.574`). Checking **val AP**, **val `Dice@t*`**, and **val small-clearing recall** separates true ranking/delineation gains from calibration drift in a few minutes of inference.

---

## 3. Close Phase 1 Controls (`v3` Baseline Table Freeze)

Once the two running `prithvi_300m_scratch` (`lr=1e-4, ep=100`, seeds 1–2) jobs finish:
1. Run the standard selection + one-shot test evaluation (`select`, `evaluate`, `event_metrics`, `pr_curves`) for `prithvi_300m_scratch`, `prithvi_100m_scratch`, and `tsvit` using each seed's validation-chosen cutoff `t*`.
2. Update `pr_curves.py` so `dice_val_threshold` (test Dice at each seed's validation-chosen `t*`) is computed and saved directly alongside AP and precision-matched PR slices.
3. Run the quick (~5 min) token-zero inference ablation on the winning `Prithvi-300M` / `Prithvi-100M` checkpoints to confirm active backbone use.

---

## 4. Phase 2 Follow-Ups — Build Everything on Top of `prinorm`

Make **`norm="prithvi"` the new default base** for all subsequent Prithvi-300M runs (do not spend more GPU hours on dataset-norm screens). Gate each follow-up on Step 2's validation readout:

1. **`prinorm + 2x` with matched pixel exposure (`ep=50` and `ep=100`, or 4 crops/tile):** Run if Step 2 shows `2x` lifting validation small-clearing (`10–24 px`) recall or val AP even after only ~6.25 tile passes.
2. **`prinorm + time-only 300M_TL` (`coords_encoding=["time"]`, no location):** Still unscreened from Track A; zero spatial leakage and directly tests dry-forest seasonality (Region 5).
3. **`prinorm + msdiff` (and/or PEFT: `Rein` / LoRA / LLRD):** Run `prinorm + msdiff` only if Step 2 shows `msdiff` improving val AP or large-clearing boundary coverage once its `P=0.63/R=0.54` cutoff bias is removed; pair with PEFT or shorter budget (`15 ep`) if backbone overfitting persists after ep 13–16.
4. **`prinorm + focal`:** Only test if Step 2 shows `focal` improving val AP (not just shifting the default operating point) over baseline.

---

## 5. Final Promotion & Scaling (Only After Validation Winner Is Locked)

1. Promote the winning `prinorm`-based combination to **3 seeds** and run a **single one-shot test evaluation** (using validation-chosen `t*`, cluster-bootstrapped CIs, AP, per-region AP, and precision-matched event recall).
2. Optional follow-ups from [`next_steps_2026-12-03.md`](next_steps_2026-12-03.md): `Prithvi-600M` scale check (with `prinorm` + PEFT) and `10%` / `20%` low-data sweeps.
