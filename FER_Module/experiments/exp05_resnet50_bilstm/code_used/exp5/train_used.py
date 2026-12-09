import os
import sys
import shutil
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# =========================
# Make local imports work
# =========================
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from dataset import DAISEEMultilabelDataset
from model import ResNet50BiLSTM

# =========================
# Kaggle paths
# =========================
BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
BASE_WORK = "/kaggle/working/FER_Project"

FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"
TRAIN_CSV = f"{BASE_INPUT}/train_multilabel.csv"
VAL_CSV = f"{BASE_INPUT}/val_multilabel.csv"
TEST_CSV = f"{BASE_INPUT}/test_multilabel.csv"

CHECKPOINT_DIR = f"{BASE_WORK}/checkpoints/exp5"
LOG_DIR = f"{BASE_WORK}/logs"

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

print("FRAMES_ROOT:", FRAMES_ROOT)
print("TRAIN_CSV exists:", os.path.exists(TRAIN_CSV))
print("VAL_CSV exists:", os.path.exists(VAL_CSV))
print("TEST_CSV exists:", os.path.exists(TEST_CSV))
print("CHECKPOINT_DIR:", CHECKPOINT_DIR)

# =========================
# Hyperparameters - Exp 5
# =========================
NUM_CLASSES = 4
NUM_FRAMES = 16
BATCH_SIZE = 8
NUM_EPOCHS = 5
LEARNING_RATE = 5e-5
NUM_WORKERS = 0
THRESHOLD = 0.5

POS_WEIGHTS = torch.tensor([3.3596, 0.0483, 9.7807, 21.8974], dtype=torch.float32)

# =========================
# Device
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# =========================
# Metrics
# =========================
def multilabel_accuracy_from_logits(logits, labels, threshold=0.5):
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()
    correct = (preds == labels).float().mean().item()
    return correct

# =========================
# Save script snapshots
# =========================
def save_code_snapshots():
    src_dataset = CURRENT_DIR / "dataset.py"
    src_model = CURRENT_DIR / "model.py"
    src_train = CURRENT_DIR / "train_exp5.py"

    shutil.copy2(src_dataset, Path(CHECKPOINT_DIR) / "dataset_used.py")
    shutil.copy2(src_model, Path(CHECKPOINT_DIR) / "model_used.py")
    shutil.copy2(src_train, Path(CHECKPOINT_DIR) / "train_used.py")
    print("Saved code snapshots to checkpoint folder.")

# =========================
# Train / Validate
# =========================
def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    running_loss = 0.0
    running_acc = 0.0

    pbar = tqdm(loader, desc="Training", leave=False)

    for batch in pbar:
        frames = batch["frames"].to(device)   # [B, T, C, H, W]
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        logits = model(frames)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        acc = multilabel_accuracy_from_logits(logits, labels, threshold=THRESHOLD)

        running_loss += loss.item()
        running_acc += acc

        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc:.4f}")

    epoch_loss = running_loss / len(loader)
    epoch_acc = running_acc / len(loader)
    return epoch_loss, epoch_acc

@torch.no_grad()
def validate_one_epoch(model, loader, criterion):
    model.eval()
    running_loss = 0.0
    running_acc = 0.0

    pbar = tqdm(loader, desc="Validation", leave=False)

    for batch in pbar:
        frames = batch["frames"].to(device)
        labels = batch["labels"].to(device)

        logits = model(frames)
        loss = criterion(logits, labels)
        acc = multilabel_accuracy_from_logits(logits, labels, threshold=THRESHOLD)

        running_loss += loss.item()
        running_acc += acc

        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{acc:.4f}")

    epoch_loss = running_loss / len(loader)
    epoch_acc = running_acc / len(loader)
    return epoch_loss, epoch_acc

# =========================
# Main
# =========================
def main():
    save_code_snapshots()

    train_df = pd.read_csv(TRAIN_CSV)
    val_df = pd.read_csv(VAL_CSV)

    print("Train samples:", len(train_df))
    print("Val samples:", len(val_df))

    train_dataset = DAISEEMultilabelDataset(
        csv_path=TRAIN_CSV,
        frames_root=FRAMES_ROOT,
        image_size=224,
        num_frames=NUM_FRAMES,
        train=True
    )

    val_dataset = DAISEEMultilabelDataset(
        csv_path=VAL_CSV,
        frames_root=FRAMES_ROOT,
        image_size=224,
        num_frames=NUM_FRAMES,
        train=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    model = ResNet50BiLSTM(num_classes=NUM_CLASSES, pretrained=True)
    model = model.to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=POS_WEIGHTS.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    best_model_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
    metrics_path = os.path.join(LOG_DIR, "exp5_metrics.txt")

    with open(metrics_path, "w") as log_file:
        log_file.write("Exp 5 Training Log\n")
        log_file.write("=" * 50 + "\n")

        for epoch in range(NUM_EPOCHS):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer)
            val_loss, val_acc = validate_one_epoch(model, val_loader, criterion)

            msg = (
                f"Epoch [{epoch+1}/{NUM_EPOCHS}] | "
                f"Train Loss: {train_loss:.4f} | "
                f"Train Label Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Val Label Acc: {val_acc:.4f}"
            )
            print(msg)
            log_file.write(msg + "\n")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), best_model_path)
                print(f"Saved best model to: {best_model_path}")
                log_file.write(f"Saved best model to: {best_model_path}\n")

    print("Training finished.")
    print("Best model path:", best_model_path)

if __name__ == "__main__":
    main()
