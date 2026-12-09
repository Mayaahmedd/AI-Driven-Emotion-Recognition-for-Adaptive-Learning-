
# ─── Ablation Study Configuration ───────────────────────────────────────────
# Modify only this file to switch between ablation variants.
# All other scripts read from these settings.

# ─── Variant Flags ──────────────────────────────────────────────────────────
USE_SE = True                  # Whether to include SE block after ResNet50 features
USE_TEMPORAL_ATTENTION = True  # Whether to use Temporal Attention pooling (vs mean pooling)
BILSTM_LAYERS = 2              # Number of BiLSTM layers (1 or 2)
SEQUENCE_LENGTH = 24           # Number of frames per clip (16 or 24)

# ─── Quick Presets ──────────────────────────────────────────────────────────
# Uncomment ONE block below, or set flags manually above.
#
# --- A1: ResNet50 + BiLSTM (no SE, no Temporal Attention) ---
# USE_SE = False
# USE_TEMPORAL_ATTENTION = False
# BILSTM_LAYERS = 2
# SEQUENCE_LENGTH = 24
#
# --- A2: ResNet50 + SE + BiLSTM (no Temporal Attention) ---
# USE_SE = True
# USE_TEMPORAL_ATTENTION = False
# BILSTM_LAYERS = 2
# SEQUENCE_LENGTH = 24
#
# --- A3: ResNet50 + BiLSTM + Temporal Attention (no SE) ---
# USE_SE = False
# USE_TEMPORAL_ATTENTION = True
# BILSTM_LAYERS = 2
# SEQUENCE_LENGTH = 24
#
# --- A4: Full Model (ResNet50 + SE + BiLSTM + Temporal Attention) ---
# USE_SE = True
# USE_TEMPORAL_ATTENTION = True
# BILSTM_LAYERS = 2
# SEQUENCE_LENGTH = 24
#
# --- A5: Full Model with 1-layer BiLSTM ---
# USE_SE = True
# USE_TEMPORAL_ATTENTION = True
# BILSTM_LAYERS = 1
# SEQUENCE_LENGTH = 24
#
# --- A6: Full Model with 16 frames ---
# USE_SE = True
# USE_TEMPORAL_ATTENTION = True
# BILSTM_LAYERS = 2
# SEQUENCE_LENGTH = 16

# ─── Training Hyperparameters ───────────────────────────────────────────────
IMAGE_SIZE = 224
BATCH_SIZE = 4
EPOCHS = 12
LR = 5e-5
NUM_WORKERS = 2
HIDDEN_SIZE = 256
DROPOUT = 0.5
NUM_LABELS = 4
FREEZE_BACKBONE = False
PATIENCE = 4
GRAD_CLIP = 5.0
WEIGHT_DECAY = 1e-5

# ─── Paths (Kaggle) ────────────────────────────────────────────────────────
BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"

TRAIN_CSV_RAW = f"{BASE_INPUT}/train_multilabel.csv"
VAL_CSV = f"{BASE_INPUT}/val_multilabel.csv"
TEST_CSV = f"{BASE_INPUT}/test_multilabel.csv"

WORKING_DIR = "/kaggle/working/ablation_study"

# ─── Derived Names ──────────────────────────────────────────────────────────

def get_variant_name():
    parts = ["resnet50"]
    if USE_SE:
        parts.append("se")
    parts.append(f"bilstm{BILSTM_LAYERS}")
    if USE_TEMPORAL_ATTENTION:
        parts.append("attn")
    parts.append(f"{SEQUENCE_LENGTH}f")
    return "_".join(parts)


def get_checkpoint_dir():
    from pathlib import Path
    d = Path(WORKING_DIR) / "checkpoints" / get_variant_name()
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


def get_processed_dir():
    from pathlib import Path
    d = Path(WORKING_DIR) / "processed"
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


def get_train_csv():
    import os
    processed = get_processed_dir()
    path = os.path.join(processed, "train_multilabel_oversampled.csv")
    return path
