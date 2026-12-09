
import os
import json
from pathlib import Path

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, classification_report

from config import (
    USE_SE, USE_TEMPORAL_ATTENTION, BILSTM_LAYERS, SEQUENCE_LENGTH,
    IMAGE_SIZE, BATCH_SIZE, EPOCHS, LR, NUM_WORKERS,
    HIDDEN_SIZE, DROPOUT, NUM_LABELS, FREEZE_BACKBONE,
    PATIENCE, GRAD_CLIP, WEIGHT_DECAY,
    FRAMES_ROOT, VAL_CSV,
    get_variant_name, get_checkpoint_dir, get_train_csv,
)
from dataset import DAiSEEMultilabelDataset, LABEL_COLS
from model import AblationModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def compute_pos_weight(csv_path):
    df = pd.read_csv(csv_path)
    positives = df[LABEL_COLS].sum().values.astype(np.float32)
    negatives = len(df) - positives

    pos_weight = negatives / np.maximum(positives, 1.0)
    pos_weight = np.clip(pos_weight, 0.5, 6.0)

    return torch.tensor(pos_weight, dtype=torch.float32)


@torch.no_grad()
def collect_probs_labels(model, loader):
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

    return all_probs, all_labels


def metrics_from_probs(all_probs, all_labels, thresholds):
    thresholds = np.array(thresholds).reshape(1, -1)
    preds = (all_probs >= thresholds).astype(int)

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
        "classification_report": report,
        "thresholds": {LABEL_COLS[i]: float(thresholds[0, i]) for i in range(len(LABEL_COLS))}
    }


def tune_thresholds(all_probs, all_labels):
    best_thresholds = []

    grid = np.arange(0.10, 0.71, 0.05)

    for i, label in enumerate(LABEL_COLS):
        best_t = 0.5
        best_f1 = -1

        y_true = all_labels[:, i]

        for t in grid:
            y_pred = (all_probs[:, i] >= t).astype(int)
            f1 = f1_score(y_true, y_pred, zero_division=0)

            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)

        best_thresholds.append(best_t)

    return best_thresholds


def main():
    variant = get_variant_name()
    checkpoint_dir = get_checkpoint_dir()
    train_csv = get_train_csv()

    print("=" * 60)
    print(f"ABLATION VARIANT: {variant}")
    print(f"  USE_SE = {USE_SE}")
    print(f"  USE_TEMPORAL_ATTENTION = {USE_TEMPORAL_ATTENTION}")
    print(f"  BILSTM_LAYERS = {BILSTM_LAYERS}")
    print(f"  SEQUENCE_LENGTH = {SEQUENCE_LENGTH}")
    print("=" * 60)
    print("Using device:", DEVICE)
    print("TRAIN_CSV:", train_csv, "exists:", os.path.exists(train_csv))
    print("VAL_CSV:", VAL_CSV, "exists:", os.path.exists(VAL_CSV))

    train_df = pd.read_csv(train_csv)
    print("\nTraining positive counts:")
    print(train_df[LABEL_COLS].sum())

    pos_weight = compute_pos_weight(train_csv).to(DEVICE)
    print("\npos_weight:")
    for name, weight in zip(LABEL_COLS, pos_weight.detach().cpu().numpy()):
        print(name, weight)

    train_ds = DAiSEEMultilabelDataset(
        train_csv,
        FRAMES_ROOT,
        num_frames=SEQUENCE_LENGTH,
        image_size=IMAGE_SIZE,
        train=True
    )

    val_ds = DAiSEEMultilabelDataset(
        VAL_CSV,
        FRAMES_ROOT,
        num_frames=SEQUENCE_LENGTH,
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

    model = AblationModel(
        num_labels=NUM_LABELS,
        pretrained=True,
        hidden_size=HIDDEN_SIZE,
        num_layers=BILSTM_LAYERS,
        dropout=DROPOUT,
        freeze_backbone=FREEZE_BACKBONE,
        use_se=USE_SE,
        use_temporal_attention=USE_TEMPORAL_ATTENTION,
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2
    )

    best_macro_f1 = -1
    logs = []
    patience_counter = 0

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
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP)
            optimizer.step()

            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(train_loader)

        val_probs, val_labels = collect_probs_labels(model, val_loader)

        tuned_thresholds = tune_thresholds(val_probs, val_labels)
        val_metrics = metrics_from_probs(val_probs, val_labels, tuned_thresholds)

        scheduler.step(val_metrics["macro_f1"])

        row = {
            "epoch": epoch,
            "train_loss": float(avg_loss),
            "macro_f1": val_metrics["macro_f1"],
            "micro_f1": val_metrics["micro_f1"],
            "samples_f1": val_metrics["samples_f1"],
            "weighted_f1": val_metrics["weighted_f1"],
            "exact_match_accuracy": val_metrics["exact_match_accuracy"],
            "thresholds": val_metrics["thresholds"],
            "per_label_accuracy": val_metrics["per_label_accuracy"]
        }

        logs.append(row)

        print(f"\nEpoch {epoch}")
        print("Train Loss:", avg_loss)
        print("Val Macro F1:", val_metrics["macro_f1"])
        print("Val Micro F1:", val_metrics["micro_f1"])
        print("Val Samples F1:", val_metrics["samples_f1"])
        print("Val Exact Match Accuracy:", val_metrics["exact_match_accuracy"])
        print("Val Thresholds:", val_metrics["thresholds"])
        print("Val Per-label Accuracy:", val_metrics["per_label_accuracy"])

        with open(f"{checkpoint_dir}/train_log.json", "w") as f:
            json.dump(logs, f, indent=2)

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            patience_counter = 0

            ckpt_path = f"{checkpoint_dir}/best_model.pt"

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_macro_f1": best_macro_f1,
                    "num_frames": SEQUENCE_LENGTH,
                    "image_size": IMAGE_SIZE,
                    "label_cols": LABEL_COLS,
                    "thresholds": tuned_thresholds,
                    "pos_weight": pos_weight.detach().cpu(),
                    "variant": variant,
                    "use_se": USE_SE,
                    "use_temporal_attention": USE_TEMPORAL_ATTENTION,
                    "bilstm_layers": BILSTM_LAYERS,
                    "hidden_size": HIDDEN_SIZE,
                },
                ckpt_path
            )

            with open(f"{checkpoint_dir}/best_val_report.json", "w") as f:
                json.dump(val_metrics, f, indent=2)

            print("Saved best checkpoint:", ckpt_path)

        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{PATIENCE}")

            if patience_counter >= PATIENCE:
                print("Early stopping triggered.")
                break

    print(f"\nTraining complete for variant [{variant}]. Best Macro F1: {best_macro_f1}")


if __name__ == "__main__":
    main()
