import os
import sys
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

sys.path.append("/kaggle/working/FER_Project/src_exp30")

from dataset_exp30 import DAiSEESingleLabelDataset, CLASS_NAMES
from model_exp30 import ResNet50CBAM3DCNN_AGTO


BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"

TRAIN_CSV = f"{BASE_INPUT}/train_singlelabel_all.csv"
VAL_CSV = f"{BASE_INPUT}/val_singlelabel_all.csv"

BASE_WORK = "/kaggle/working/FER_Project"
CHECKPOINT_DIR = f"{BASE_WORK}/checkpoints/exp30_resnet_cbam_3dcnn_agto"
Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)

BEST_CONFIG_PATH = f"{CHECKPOINT_DIR}/best_agto_config.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_FRAMES = 16
IMAGE_SIZE = 224
BATCH_SIZE = 6
EPOCHS = 12
NUM_WORKERS = 2


DEFAULT_CONFIG = {
    "lr": 1e-4,
    "dropout": 0.4,
    "temporal_channels": 256,
    "gamma": 2.0,
    "weight_decay": 1e-5,
}


class FocalLossSingleLabel(nn.Module):
    def __init__(self, gamma=2.0, class_weights=None):
        super().__init__()
        self.gamma = gamma
        self.class_weights = class_weights

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            reduction="none",
        )

        probs = torch.softmax(logits, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


def load_best_config():
    if os.path.exists(BEST_CONFIG_PATH):
        with open(BEST_CONFIG_PATH, "r") as f:
            result = json.load(f)
        config = result["config"]
        print("Loaded best AGTO config:")
        print(json.dumps(config, indent=2))
        return config

    print("No AGTO config found. Using default config.")
    return DEFAULT_CONFIG


def compute_class_weights(csv_path):
    df = pd.read_csv(csv_path)
    labels = df["Label"].values

    class_counts = np.bincount(labels, minlength=4)

    weights = 1.0 / np.maximum(class_counts, 1)
    weights = weights / weights.sum() * 4
    weights = np.sqrt(weights)
    weights = np.clip(weights, 0.5, 2.5)

    print("Class counts:", class_counts)
    print("Class weights:", weights)

    return torch.tensor(weights, dtype=torch.float32)


def make_weighted_sampler(csv_path):
    df = pd.read_csv(csv_path)
    labels = df["Label"].values

    class_counts = np.bincount(labels, minlength=4)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[labels]

    return WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


@torch.no_grad()
def evaluate(model, loader):
    model.eval()

    all_preds = []
    all_labels = []

    for batch in tqdm(loader, desc="Validation", leave=False):
        x = batch["frames"].to(DEVICE)
        y = batch["label"].to(DEVICE)

        logits = model(x)
        preds = torch.argmax(logits, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

    report_dict = classification_report(
        all_labels,
        all_preds,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(all_labels, all_preds).tolist()

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": report_dict,
        "confusion_matrix": cm,
    }


def main():
    print("Using device:", DEVICE)
    print("TRAIN_CSV exists:", os.path.exists(TRAIN_CSV))
    print("VAL_CSV exists:", os.path.exists(VAL_CSV))
    print("FRAMES_ROOT:", FRAMES_ROOT)

    config = load_best_config()

    train_ds = DAiSEESingleLabelDataset(
        TRAIN_CSV,
        FRAMES_ROOT,
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE,
        train=True,
    )

    val_ds = DAiSEESingleLabelDataset(
        VAL_CSV,
        FRAMES_ROOT,
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE,
        train=False,
    )

    sampler = make_weighted_sampler(TRAIN_CSV)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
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

    model = ResNet50CBAM3DCNN_AGTO(
        num_classes=4,
        pretrained=True,
        temporal_channels=int(config["temporal_channels"]),
        dropout=float(config["dropout"]),
        freeze_backbone=False,
    ).to(DEVICE)

    class_weights = compute_class_weights(TRAIN_CSV).to(DEVICE)

    criterion = FocalLossSingleLabel(
        gamma=float(config["gamma"]),
        class_weights=class_weights,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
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
            x = batch["frames"].to(DEVICE)
            y = batch["label"].to(DEVICE)

            optimizer.zero_grad()

            logits = model(x)
            loss = criterion(logits, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_loader)

        val_metrics = evaluate(model, val_loader)
        scheduler.step(val_metrics["macro_f1"])

        row = {
            "epoch": epoch,
            "train_loss": float(avg_loss),
            "accuracy": val_metrics["accuracy"],
            "macro_f1": val_metrics["macro_f1"],
            "weighted_f1": val_metrics["weighted_f1"],
        }
        log_rows.append(row)

        print(f"\nEpoch {epoch}")
        print(f"Train Loss: {avg_loss:.4f}")
        print(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Val Macro F1: {val_metrics['macro_f1']:.4f}")
        print(f"Val Weighted F1: {val_metrics['weighted_f1']:.4f}")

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
                    "class_names": CLASS_NAMES,
                    "model": "ResNet50CBAM3DCNN_AGTO",
                    "config": config,
                    "note": "Exp30: ResNet50 + CBAM + 3D CNN + practical AGTO-style hyperparameter optimization.",
                },
                ckpt_path,
            )

            with open(f"{CHECKPOINT_DIR}/best_val_report.json", "w") as f:
                json.dump(val_metrics, f, indent=2)

            print("Saved best checkpoint:", ckpt_path)

    print("Training complete. Best Macro F1:", best_macro_f1)


if __name__ == "__main__":
    main()
