import os
import sys
import json
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import accuracy_score, f1_score, classification_report

sys.path.append("/kaggle/working/FER_Project/src_exp26")

from dataset_exp26 import DAiSEESingleLabelDataset, CLASS_NAMES
from model_exp26 import FaceNetBiLSTM


BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"

TRAIN_CSV = f"{BASE_INPUT}/train_singlelabel_all.csv"
VAL_CSV = f"{BASE_INPUT}/val_singlelabel_all.csv"

BASE_WORK = "/kaggle/working/FER_Project"
CHECKPOINT_DIR = f"{BASE_WORK}/checkpoints/exp26_facenet_bilstm_singlelabel"
Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_FRAMES = 16
IMAGE_SIZE = 160
BATCH_SIZE = 8
EPOCHS = 12
LR = 1e-4
NUM_WORKERS = 2


def make_weighted_sampler(csv_path):
    df = pd.read_csv(csv_path)
    labels = df["Label"].values

    class_counts = np.bincount(labels, minlength=4)
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = class_weights[labels]

    print("Class counts:", class_counts)
    print("Class weights:", class_weights)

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

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": report_dict,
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

    model = FaceNetBiLSTM(
        num_classes=4,
        hidden_size=256,
        num_layers=1,
        dropout=0.4,
        freeze_facenet=True,
    ).to(DEVICE)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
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

        # keep frozen FaceNet in eval mode
        model.facenet.eval()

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
            "train_loss": avg_loss,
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
                    "model": "FaceNetBiLSTM",
                    "note": "Inspired by FaceNet embeddings + LSTM academic emotion paper, adapted to 4-class DAiSEE dominant-label task.",
                },
                ckpt_path,
            )

            with open(f"{CHECKPOINT_DIR}/best_val_report.json", "w") as f:
                json.dump(val_metrics, f, indent=2)

            print("Saved best checkpoint:", ckpt_path)

    print("Training complete. Best Macro F1:", best_macro_f1)


if __name__ == "__main__":
    main()
