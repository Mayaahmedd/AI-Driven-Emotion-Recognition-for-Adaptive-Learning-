import os
import sys
import json
import random
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import accuracy_score, f1_score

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

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_FRAMES = 16
IMAGE_SIZE = 224
BATCH_SIZE = 6
NUM_WORKERS = 2

AGTO_TRIALS = 6
EPOCHS_PER_TRIAL = 3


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

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
    }


def sample_config():
    """
    Practical AGTO-style search.
    Ant/GA idea is approximated by exploring candidate configurations,
    then selecting the best based on validation Macro F1.
    """
    config = {
        "lr": random.choice([1e-4, 5e-5, 3e-5]),
        "dropout": random.choice([0.3, 0.4, 0.5]),
        "temporal_channels": random.choice([128, 256]),
        "gamma": random.choice([1.5, 2.0, 2.5]),
        "weight_decay": random.choice([1e-5, 5e-5]),
    }
    return config


def train_one_trial(config, trial_id, train_loader, val_loader, class_weights):
    print("\n" + "=" * 80)
    print(f"AGTO Trial {trial_id}")
    print(config)
    print("=" * 80)

    model = ResNet50CBAM3DCNN_AGTO(
        num_classes=4,
        pretrained=True,
        temporal_channels=config["temporal_channels"],
        dropout=config["dropout"],
        freeze_backbone=False,
    ).to(DEVICE)

    criterion = FocalLossSingleLabel(
        gamma=config["gamma"],
        class_weights=class_weights,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )

    best_macro_f1 = -1.0
    best_metrics = None

    for epoch in range(1, EPOCHS_PER_TRIAL + 1):
        model.train()
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Trial {trial_id} Epoch {epoch}/{EPOCHS_PER_TRIAL}")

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

        print(f"Trial {trial_id} Epoch {epoch}")
        print(f"Train Loss: {avg_loss:.4f}")
        print(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Val Macro F1: {val_metrics['macro_f1']:.4f}")
        print(f"Val Weighted F1: {val_metrics['weighted_f1']:.4f}")

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            best_metrics = val_metrics

    return {
        "trial_id": trial_id,
        "config": config,
        "best_macro_f1": float(best_macro_f1),
        "best_metrics": best_metrics,
    }


def main():
    print("Using device:", DEVICE)
    print("TRAIN_CSV exists:", os.path.exists(TRAIN_CSV))
    print("VAL_CSV exists:", os.path.exists(VAL_CSV))
    print("FRAMES_ROOT:", FRAMES_ROOT)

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

    class_weights = compute_class_weights(TRAIN_CSV).to(DEVICE)

    all_results = []
    best_result = None

    for trial_id in range(1, AGTO_TRIALS + 1):
        config = sample_config()

        result = train_one_trial(
            config=config,
            trial_id=trial_id,
            train_loader=train_loader,
            val_loader=val_loader,
            class_weights=class_weights,
        )

        all_results.append(result)

        if best_result is None or result["best_macro_f1"] > best_result["best_macro_f1"]:
            best_result = result

        with open(f"{CHECKPOINT_DIR}/agto_search_results.json", "w") as f:
            json.dump(all_results, f, indent=2)

        with open(f"{CHECKPOINT_DIR}/best_agto_config.json", "w") as f:
            json.dump(best_result, f, indent=2)

    print("\n===== AGTO SEARCH COMPLETE =====")
    print("Best result:")
    print(json.dumps(best_result, indent=2))

    print("\nSaved:")
    print(f"{CHECKPOINT_DIR}/agto_search_results.json")
    print(f"{CHECKPOINT_DIR}/best_agto_config.json")


if __name__ == "__main__":
    main()
