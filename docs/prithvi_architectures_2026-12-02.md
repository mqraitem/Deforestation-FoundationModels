# Candidate Architectures on Top of Prithvi-EO V2

**Date:** 2026-12-02  
**Context:** Grounded in [`results/v1_2026-11-30/summary.md`](results/v1_2026-11-30/summary.md) and [`next_steps_2026-11-30.md`](next_steps_2026-11-30.md)

---

## 1. Empirical Bottlenecks of the Current Prithvi Architecture

On `spatial_gap3_v2` (100% data), `Prithvi-300M` already leads all evaluated models (`0.518` pooled / `0.520` region-averaged test Dice), cleanly beating `Prithvi-100M`, `3D U-Net`, and `2D U-Net` and outperforming `U-TAE` in all five northern/Amazonian regions (`R0–R4`). However, four concrete structural bottlenecks remain in the current wrapper (`forestloss/models/prithvi.py`):

1. **Single-layer, un-residualized decoder:** Only the *final* ViT block (layer 24 of 24) is decoded, via four un-residualized `ConvTranspose3d → LayerNorm → GELU → Conv3d → LayerNorm → ReLU` blocks. Intermediate ViT blocks retain sharper spatial/spectral cues, and un-residualized ReLU upsampling stacks are prone to dead units and checkerboard artifacts.
2. **Coarse token resolution vs. small clearings:** Prithvi operates on `16×16 px` patches (~480 m), whereas ~58% of forest-loss events span `10–24 px`. Prithvi excels at event-level localization, but pixel boundaries remain coarse/fragmented.
3. **No explicit temporal-change inductive bias:** All 4 dates `(before, during1, during2, after)` are processed and collapsed only at the final `Conv3d(kernel=(4, 1, 1))` layer. Static biome reflectance is never explicitly differenced out.
4. **Rapid spatial-OOD overfitting:** Full fine-tuning of 304M parameters peaks at **10 epochs** and drops `~0.027` validation Dice by epoch 100 as the network memorizes regional characteristics of training clusters. Notably, the non-learned spectral baselines (`dNBR`/`dNDVI`) do **not** drop in Region 5 (southern Bolivia/Chiquitano), whereas all trained deep models drop sharply there—suggesting learned models over-rely on biome-specific appearance cues that fail under geographic shift.

---

## 2. Relevant Related Works

Four recent lines of work directly address these bottlenecks:

- **Multi-level ViT decoders (`UPerNet` / `UNETR` for Prithvi-EO-2.0)** — *Szwarcman et al., 2024 (IBM/NASA TerraTorch)*; *Hatamizadeh et al., 2022*: Extract features from multiple ViT depths (e.g., blocks `{6, 12, 18, 24}`) into a residual FPN/UPerNet decoder so shallow layers contribute spatial detail while deep layers contribute global context.
- **`ChangeViT` & `ViT-Adapter`** — *Zhu et al., 2024 ("Unleashing Plain Vision Transformers for Change Detection", arXiv:2406.12847)*; *Chen et al., ICLR 2023*: Specifically target plain non-hierarchical ViTs in dense prediction and remote-sensing change detection by pairing the ViT with a lightweight high-resolution **Detail-Capture / Spatial Prior** branch and a **Feature Injector** to recover crisp boundaries on small objects without suppressing the ViT.
- **`Rein` (PEFT for Domain-Generalized Semantic Segmentation)** — *Wei et al., CVPR 2024 ("Stronger, Fewer, & Superior: Harnessing Vision Foundation Models for Domain Generalized Semantic Segmentation", arXiv:2312.04265)*: Directly addresses **out-of-domain overfitting** in segmentation foundation models. Freezing the ViT backbone and adapting it via lightweight layer-wise learnable tokens (or LoRA) preserves pretrained cross-domain representations and frequently outperforms full fine-tuning on unseen domains.
- **Temporal-Difference ViT Decoders (`ChangeFormer` / `SAM-MSCD` / `ChangeVFM`)** — *Bandara & Patel, IGARSS 2022* and 2024–2026 VFM change-detection adaptations: Explicitly compute multi-scale feature differences (`F_t − F_before`, `|F_t − F_before|`) before decoding so the decoder focuses on **relative change** rather than static background appearance.

---

## 3. Candidate Architectures

### Option 1 (First Priority, Single-Stream): `Prithvi-MSDiff` — Multi-Level Temporal-Difference Decoder + PEFT
A clean, single-stream replacement for the current decoder with **zero modality/shortcut-collapse risk**:

1. **Multi-level feature extraction:** Read tokens from 4 ViT blocks `{6, 12, 18, 24}` (`PrithviMAE.forward_features_multilevel` is already implemented in `forestloss/models/prithvi_mae_temporal.py`).
2. **Explicit temporal-difference features anchored to `before`:** At each level, construct relative change representations:
   - `[F_after − F_before, |F_after − F_before|, F_during1 − F_before, F_during2 − F_before]` (optionally pooling the three post-`before` deltas with lightweight temporal attention, plus a projected `F_before` context cue).
3. **Residual FPN / UNETR GELU decoder:** Replace the 4-block un-residualized `ConvTranspose3d + ReLU` stack with bilinear upsampling + residual `Conv + LayerNorm + GELU` blocks fusing the 4 depths top-down.
4. **Raw spectral-difference skip:** At full `224×224` resolution, concatenate explicit temporal spectral deltas (`I_after − I_before`, `I_during − I_before`) alongside (or instead of) raw static bands to strip out static biome reflectance.
5. **Backbone adaptation (`Rein` / `LoRA` ablation):** Compare low-LR full fine-tuning against a **frozen Prithvi backbone + Rein tokens or LoRA** to directly test whether parameter-efficient adaptation prevents the 10-epoch spatial-OOD overfitting and improves Region 5 generalization.

*Why try this first:* Low implementation complexity, zero shortcut-collapse risk, directly addresses 3 of the 4 bottlenecks (single-layer decoder, static biome shift, and OOD overfitting).

---

### Option 2 (Hybrid Architecture): Prithvi-Gated High-Resolution Spectral-Difference Refiner
A principled, collapse-proof **Prithvi + CNN** hybrid following the design principle **"Prithvi decides *where* change is semantically real; the local CNN decides *which pixels* changed"** (inspired by `ChangeViT` + `Rein`):

1. **Prithvi Semantic Change Stream with Auxiliary Coarse Loss:**
   - Multi-level temporal-difference features from `Prithvi-300M` (frozen + LoRA/Rein, or low-LR) with an **auxiliary patch-level supervision head directly on the `14×14` token grid** (*"does this 16×16 patch contain forest loss?"*).
   - *Purpose:* Guarantees strong gradients directly into Prithvi from Step 1 and prevents the high-resolution CNN from turning the ViT into dead weight.
2. **High-Resolution Spectral-Difference Detail Branch:**
   - A compact 3-scale 2D CNN (`224`, `112`, `56`) operating **strictly on temporal spectral differences** (`I_after − I_before`, `I_during − I_before`).
   - *Purpose:* Recovers crisp 30 m edges for `10–24 px` clearings while preventing the CNN from memorizing static regional landscapes.
3. **One-Way Prithvi-to-CNN Conditioning (FiLM / Spatial Gating) + Path Dropout:**
   - Rather than naive additive fusion (`Prithvi + γ·CNN`), Prithvi's decoded change map generates **per-scale spatial gates and FiLM `(γ, β)` parameters** that modulate the high-resolution detail branch.
   - Regularize with **detail-branch dropout (`p = 0.3`)** during training—or use **two-stage decoupled training** (train and freeze `Prithvi-MSDiff` first, then train the lightweight high-res detail refiner on top of its frozen features).

*Hard promotion gate:* Any hybrid must beat both the best standalone Prithvi model (`Option 1`) and the best CNN baseline on 3-seed `spatial_gap3_v2` validation **and** show a large Dice drop under the token-zero inference ablation.

---

### Orthogonal Resolution Option (No Architecture Change): 2× Upsampled Crops (`112×112 → 224×224`)
- Train on random `112×112` crops upsampled 2× to `224×224` (and evaluate with 4-quadrant tiling at inference).
- Shrinks each Prithvi token's effective footprint from `16×16 px` (~480 m) to **`8×8 px` (~240 m)** at identical GPU memory and FLOPs per sample—directly targeting the 58% of events that are `10–24 px`.
- Composes cleanly with either the baseline `Prithvi-300M`, Option 1, or Option 2.

---

## 4. Decision Gate (Wait for Current Controls & Region 5 Analysis First)

Before implementing Option 1 or Option 2, use the ongoing Phase 1 runs (`TSViT`, `Prithvi-300M/100M-scratch`, `LightGBM`, token-zero check) and the **Region 5 error analysis** to pinpoint where Prithvi-300M loses the most Dice:

- **If errors are dominated by domain/biome shift in Region 5** (false positives from dry-forest seasonality, fire scars, or regional overfitting — consistent with `dNBR` not dropping in R5) → prioritize **Option 1 (`Prithvi-MSDiff` + Rein/LoRA PEFT)** first.
- **If errors are dominated by coarse boundaries and missed small (`10–24 px`) clearings** → prioritize **Option 2 (Prithvi-gated spectral-difference refiner)** and/or **2× upsampled crops**.
