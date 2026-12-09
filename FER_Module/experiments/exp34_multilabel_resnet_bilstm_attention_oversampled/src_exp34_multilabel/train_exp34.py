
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
from sklearn.metrics import f1_score, accuracy_score, classification_report

sys.path.append("/kaggle/working/FER_Project/src_exp34_multilabel")

from dataset_exp34 import DAiSEEMultilabelDataset, LABEL_COLS
from model_exp34 import ResNet50BiLSTMAttentionMultilabel


BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"

TRAIN_CSV = "/kaggle/working/FER_Project/processed_exp34/train_multilabel_exp34_oversampled.csv"
VAL_CSV = f"{BASE_INPUT}/val_multilabel.csv"

CHECKPOINT_DIR = "/kaggle/working/FER_Project/checkpoints/exp34_multilabel_resnet_bilstm_attention_oversampled"
Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_FRAMES = 16
IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 10
LR = 1e-4
NUM_WORKERS = 2


@torch.no_grad()
def evaluate(model, loader, threshold=0.5):
    model.eval()

    all_probs = []
    all_labels = []

    for batch in tqdm(loader, desc="Validation", leave=False):
        x = batch["frames"].to(DEVICE)
        y = batch["labels"].to(DEVICE)

        logits = model(x)
        probs = torch.sigmoid(logits)

        all_probs.append(probs.cpu().numpy())
        all_labels.append(y.cpu().numpy())

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    preds = (all_probs >= threshold).astype(int)

    label_acc = (preds == all_labels).mean(axis=0)
    exact_match = accuracy_score(all_labels, preds)

    macro_f1 = f1_score(all_labels, preds, average="macro", zero_division=0)
    micro_f1 = f1_score(all_labels, preds, average="micro", zero_division=0)
    samples_f1 = f1_score(all_labels, preds, average="samples", zero_division=0)
    weighted_f1 = f1_score(all_labels, preds, average="weighted", zero_division=0)

    report = classification_report(
        all_labels,
        preds,
        target_names=LABEL_COLS,
        output_dict=True,
        zero_division=0
    )

    return {
        "exact_match_accuracy": float(exact_match),
        "per_label_accuracy": {LABEL_COLS[i]: float(label_acc[i]) for i in range(len(LABEL_COLS))},
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "samples_f1": float(samples_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": report
    }


def main():
    print("Using device:", DEVICE)
    print("TRAIN_CSV exists:", os.path.exists(TRAIN_CSV))
    print("VAL_CSV exists:", os.path.exists(VAL_CSV))

    train_df = pd.read_csv(TRAIN_CSV)
    print("\nTraining positive counts:")
    print(train_df[LABEL_COLS].sum())

    train_ds = DAiSEEMultilabelDataset(
        TRAIN_CSV,
        FRAMES_ROOT,
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE,
        train=True
    )

    val_ds = DAiSEEMultilabelDataset(
        VAL_CSV,
        FRAMES_ROOT,
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE,
        train=False
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    model = ResNet50BiLSTMAttentionMultilabel(
        num_labels=4,
        pretrained=True,
        hidden_size=256,
        dropout=0.4
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-5
    )

    best_macro_f1 = -1
    logs = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

        for batch in pbar:
            x = batch["frames"].to(DEVICE)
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
        val_metrics = evaluate(model, val_loader)

        row = {
            "epoch": epoch,
            "train_loss": float(avg_loss),
            "macro_f1": val_metrics["macro_f1"],
            "micro_f1": val_metrics["micro_f1"],
            "samples_f1": val_metrics["samples_f1"],
            "weighted_f1": val_metrics["weighted_f1"],
            "exact_match_accuracy": val_metrics["exact_match_accuracy"],
            "per_label_accuracy": val_metrics["per_label_accuracy"]
        }

        logs.append(row)

        print(f"\nEpoch {epoch}")
        print("Train Loss:", avg_loss)
        print("Val Macro F1:", val_metrics["macro_f1"])
        print("Val Micro F1:", val_metrics["micro_f1"])
        print("Val Samples F1:", val_metrics["samples_f1"])
        print("Val Exact Match Accuracy:", val_metrics["exact_match_accuracy"])
        print("Val Per-label Accuracy:", val_metrics["per_label_accuracy"])

        with open(f"{CHECKPOINT_DIR}/train_log.json", "w") as f:
            json.dump(logs, f, indent=2)

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_macro_f1": best_macro_f1,
                    "num_frames": NUM_FRAMES,
                    "image_size": IMAGE_SIZE,
                    "label_cols": LABEL_COLS,
                    "model": "Exp34_Multilabel_ResNet50_BiLSTM_Attention_Oversampled"
                },
                f"{CHECKPOINT_DIR}/best_model.pt"
            )

            with open(f"{CHECKPOINT_DIR}/best_val_report.json", "w") as f:
                json.dump(val_metrics, f, indent=2)

            print("Saved best checkpoint.")

    print("Training complete. Best Macro F1:", best_macro_f1)


if __name__ == "__main__":
    main()
