"""The shared training and model-selection protocol (summary section 3), in one place.

Every model trains with exactly these settings; only the learning rate, the epoch budget and the seed
vary, and those are chosen on validation by select_runs.py.
"""

SPLIT_SCHEME = "spatial_gap3_v2"   # split/nrt_spatial_gap3_v2.json
MIN_CC_SIZE = 10                   # loss components smaller than this are ignored (label -1)
D4_AUG = True                      # random flips + 90-degree rotations, same for all dates and the label

# Loss: CE + DICE_WEIGHT x soft Dice on the loss class.
CE_WEIGHT = 1.0
DICE_WEIGHT = 2.0

# Optimizer: AdamW, global gradient-norm clipping, 1-epoch linear warmup.
BATCH_SIZE = 16
WEIGHT_DECAY = 1e-4
MAX_GRAD_NORM = 1.0
WARMUP_EPOCHS = 1
# Prithvi: the grid LR is the decoder/head LR; the pretrained ViT backbone trains at 1/30 of it.
BACKBONE_LR_RATIO = 1.0 / 30.0

# Grid (identical for every model).
LEARNING_RATES = (3e-3, 1e-3, 3e-4, 1e-4)
EPOCH_BUDGETS = (10, 25, 50, 100)

# Warmup-stable-decay: constant LR, then linear decay to LR_MIN_FACTOR x LR over the last
# WSD_DECAY_FRAC of the budget. One MAIN_BUDGET run per (model, lr, seed) saves stable-phase
# snapshots; each shorter budget branches from its snapshot and runs only its own decay.
WSD_DECAY_FRAC = 0.2
LR_MIN_FACTOR = 0.001
MAIN_BUDGET = max(EPOCH_BUDGETS)

# Two-stage selection on validation (select_runs.py): stage 1 screens every (lr, budget) with seed 0;
# the top N_FINALISTS get seeds 1 and 2; the finalist with the best 3-seed mean is tested once.
STAGE1_SEEDS = (0,)
STAGE2_SEEDS = (1, 2)
N_FINALISTS = 3

# Precision: BatchNorm models train in fp32. With fp16, one overflowing batch put inf/NaN into U-Net's
# and 3D U-Net's BatchNorm running statistics, and every later evaluation was NaN (Dice 0). Models
# without BatchNorm (Prithvi, TSViT) train with fp16 mixed precision.


def use_amp(model_spec):
    return not model_spec["batchnorm"]


def wsd_decay_start(n_epochs):
    """First epoch of the decay phase: the last round(WSD_DECAY_FRAC * n_epochs) epochs decay."""
    return n_epochs - max(1, int(round(WSD_DECAY_FRAC * n_epochs)))
