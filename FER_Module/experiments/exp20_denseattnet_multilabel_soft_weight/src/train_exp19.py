import os
import sys
import json
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score

sys.path.append("/kaggle/working/FER_Project/src")

from dataset_exp19 import DAiSEEMultiLabelDataset, LABEL_COLS
from model_exp19 import DenseAttNetLite


BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"
TRAIN_CSV = f"{BASE_INPUT}/train_multilabel.csv"
VAL_CSV = f"{BASE_INPUT}/val_multilabel.csv"

BASE_WORK = "/kaggle/working/FER_Project"
CHECKPOINT_DIR = f"{BASE_WORK}/checkpoints/exp20_denseattnet_multilabel_soft_weight"
Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_FRAMES = 16
IMAGE_SIZE = 112
BATCH_SIZE = 4
EPOCHS = 15
LR = 1e-4
NUM_WORKERS = 2


class FocalLossMultiLabel(nn.Module):
    def __init__(self, gamma=2.0, pos_weight=None):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight,
            reduction="none",
        )

        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)

        focal = ((1 - pt) ** self.gamma) * bce
        return focal.mean()


def compute_pos_weight(csv_path):
    df = pd.read_csv(csv_path)
    y = df[LABEL_COLS].values.astype(np.float32)

    pos = y.sum(axis=0)
    neg = len(y) - pos

    raw_pos_weight = neg / np.maximum(pos, 1)

    # Softer weighting to avoid over-predicting rare labels
    soft_pos_weight = np.sqrt(raw_pos_weight)
    soft_pos_weight = np.clip(soft_pos_weight, 0.5, 5.0)

    return torch.tensor(soft_pos_weight, dtype=torch.float32)


@torch.no_grad()
def evaluate_val(model, loader):
    model.eval()

    all_probs = []
    all_targets = []

    for batch in tqdm(loader, desc="Validation", leave=False):
        x = batch["video"].to(DEVICE)
        y = batch["labels"].to(DEVICE)

        logits = model(x)
        probs = torch.sigmoid(logits)

        all_probs.append(probs.cpu().numpy())
        all_targets.append(y.cpu().numpy())

    probs = np.concatenate(all_probs)
    targets = np.concatenate(all_targets).astype(int)
    preds = (probs >= 0.5).astype(int)

    per_label_acc = (preds == targets).mean(axis=0)

    macro_f1 = f1_score(targets, preds, average="macro", zero_division=0)
    micro_f1 = f1_score(targets, preds, average="micro", zero_division=0)
    samples_f1 = f1_score(targets, preds, average="samples", zero_division=0)

    return {
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "samples_f1": float(samples_f1),
        "per_label_accuracy": {
            LABEL_COLS[i]: float(per_label_acc[i]) for i in range(len(LABEL_COLS))
        },
    }


def main():
    print("Using device:", DEVICE)
    print("FRAMES_ROOT:", FRAMES_ROOT)
    print("TRAIN_CSV exists:", os.path.exists(TRAIN_CSV))
    print("VAL_CSV exists:", os.path.exists(VAL_CSV))

    train_ds = DAiSEEMultiLabelDataset(
        TRAIN_CSV,
        FRAMES_ROOT,
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE,
        train=True,
    )

    val_ds = DAiSEEMultiLabelDataset(
        VAL_CSV,
        FRAMES_ROOT,
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE,
        train=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    model = DenseAttNetLite(num_labels=4).to(DEVICE)

    pos_weight = compute_pos_weight(TRAIN_CSV).to(DEVICE)
    print("SOFT pos_weight:", pos_weight.detach().cpu().numpy())

    criterion = FocalLossMultiLabel(
        gamma=2.0,
        pos_weight=pos_weight,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-5,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    best_macro_f1 = -1
    log_rows = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

        for batch in pbar:
            x = batch["video"].to(DEVICE)
            y = batch["labels"].to(DEVICE)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_loader)

        val_metrics = evaluate_val(model, val_loader)
        scheduler.step(val_metrics["macro_f1"])

        row = {
            "epoch": epoch,
            "train_loss": avg_loss,
            **val_metrics,
        }
        log_rows.append(row)

        print(f"\nEpoch {epoch}")
        print(f"Train Loss: {avg_loss:.4f}")
        print(f"Val Macro F1: {val_metrics['macro_f1']:.4f}")
        print(f"Val Micro F1: {val_metrics['micro_f1']:.4f}")
        print(f"Val Samples F1: {val_metrics['samples_f1']:.4f}")
        print("Per-label accuracy:", val_metrics["per_label_accuracy"])

        with open(f"{CHECKPOINT_DIR}/train_log.json", "w") as f:
            json.dump(log_rows, f, indent=2)

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]

            ckpt_path = f"{CHECKPOINT_DIR}/best_model.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_macro_f1": best_macro_f1,
                    "num_frames": NUM_FRAMES,
                    "image_size": IMAGE_SIZE,
                    "label_cols": LABEL_COLS,
                    "pos_weight": pos_weight.detach().cpu().numpy().tolist(),
                    "loss": "soft_class_balanced_focal_loss_gamma_2",
                },
                ckpt_path,
            )

            print("Saved best checkpoint:", ckpt_path)

    print("Training complete. Best Macro F1:", best_macro_f1)


if __name__ == "__main__":
    main()
