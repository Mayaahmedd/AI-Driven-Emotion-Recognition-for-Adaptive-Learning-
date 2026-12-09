import os
import sys
import json
import random

PROJECT_ROOT = "/kaggle/working/FER_Project"
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score
from tqdm import tqdm

from src.data.dataset_exp16 import DAISEEMultilabelDataset
from src.models.model_exp16 import ShuffleNetV2SEBiLSTM


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def label_accuracy(y_true, y_pred):
    return (y_true == y_pred).mean()


def compute_metrics(y_true, y_pred):
    metrics = {
        "label_accuracy": float(label_accuracy(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "per_class_f1": f1_score(y_true, y_pred, average=None, zero_division=0).tolist(),
    }
    return metrics


def evaluate(model, loader, criterion, device, threshold=0.5):
    model.eval()

    total_loss = 0.0
    all_targets = []
    all_preds = []

    with torch.no_grad():
        for _, frames, labels in tqdm(loader, desc="Valid/Test", leave=False):
            frames = frames.to(device)
            labels = labels.to(device)

            logits = model(frames)
            loss = criterion(logits, labels)

            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).float()

            total_loss += loss.item() * frames.size(0)
            all_targets.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    metrics = compute_metrics(y_true, y_pred)

    return avg_loss, metrics


def build_sample_weights(dataset):
    weights = []
    for i in range(len(dataset)):
        b, e, c, f = dataset.get_labels(i)

        weight = 1.0
        if c == 1:
            weight += 2.0
        if f == 1:
            weight += 2.5
        if b == 1:
            weight += 1.2

        minority_count = int(b) + int(c) + int(f)
        if minority_count >= 2:
            weight += 0.8

        weights.append(weight)

    return torch.DoubleTensor(weights)


def save_code_snapshot(save_dir):
    os.makedirs(save_dir, exist_ok=True)

    files_to_copy = [
        "/kaggle/working/FER_Project/src/data/dataset_exp16.py",
        "/kaggle/working/FER_Project/src/models/model_exp16.py",
        "/kaggle/working/FER_Project/src/training/train_exp16.py",
        "/kaggle/working/FER_Project/src/training/tune_thresholds_exp16.py",
        "/kaggle/working/FER_Project/src/training/evaluate_exp16.py",
    ]

    for src in files_to_copy:
        if os.path.exists(src):
            dst = os.path.join(save_dir, os.path.basename(src))
            with open(src, "r", encoding="utf-8") as fsrc, open(dst, "w", encoding="utf-8") as fdst:
                fdst.write(fsrc.read())


def main():
    set_seed(42)

    BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
    FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"
    TRAIN_CSV = f"{BASE_INPUT}/train_multilabel.csv"
    VAL_CSV = f"{BASE_INPUT}/val_multilabel.csv"

    BASE_WORK = "/kaggle/working/FER_Project"
    CHECKPOINT_DIR = f"{BASE_WORK}/checkpoints/exp16"
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_FRAMES = 24
    IMAGE_SIZE = 224
    BATCH_SIZE = 4
    NUM_EPOCHS = 5
    LR = 1e-4
    THRESHOLD = 0.5
    NUM_WORKERS = 2

    POS_WEIGHTS = torch.tensor([1.83, 0.22, 3.13, 4.68], dtype=torch.float32)

    print("Using device:", DEVICE)
    print("FRAMES_ROOT:", FRAMES_ROOT)
    print("TRAIN_CSV exists:", os.path.exists(TRAIN_CSV))
    print("VAL_CSV exists:", os.path.exists(VAL_CSV))
    print("CHECKPOINT_DIR:", CHECKPOINT_DIR)

    save_code_snapshot(CHECKPOINT_DIR)
    print("Saved code snapshots.")

    train_dataset = DAISEEMultilabelDataset(
        csv_path=TRAIN_CSV,
        frames_root=FRAMES_ROOT,
        image_size=IMAGE_SIZE,
        num_frames=NUM_FRAMES,
        train=True,
    )

    val_dataset = DAISEEMultilabelDataset(
        csv_path=VAL_CSV,
        frames_root=FRAMES_ROOT,
        image_size=IMAGE_SIZE,
        num_frames=NUM_FRAMES,
        train=False,
    )

    print("Train samples:", len(train_dataset))
    print("Val samples:", len(val_dataset))

    sample_weights = build_sample_weights(train_dataset)
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_dataset),
        replacement=True
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    model = ShuffleNetV2SEBiLSTM(
        num_classes=4,
        pretrained=True,
        hidden_size=256,
        num_layers=2,
        dropout=0.3,
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss(pos_weight=POS_WEIGHTS.to(DEVICE))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_val_macro_f1 = -1.0
    best_val_loss = float("inf")
    history = []

    for epoch in range(NUM_EPOCHS):
        model.train()

        running_loss = 0.0
        train_targets = []
        train_preds = []

        progress = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")

        for _, frames, labels in progress:
            frames = frames.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            logits = model(frames)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            probs = torch.sigmoid(logits)
            preds = (probs >= THRESHOLD).float()

            running_loss += loss.item() * frames.size(0)
            train_targets.append(labels.detach().cpu().numpy())
            train_preds.append(preds.detach().cpu().numpy())

            progress.set_postfix(loss=f"{loss.item():.4f}")

        train_loss = running_loss / len(train_loader.dataset)
        train_y_true = np.concatenate(train_targets, axis=0)
        train_y_pred = np.concatenate(train_preds, axis=0)
        train_metrics = compute_metrics(train_y_true, train_y_pred)

        val_loss, val_metrics = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=DEVICE,
            threshold=THRESHOLD,
        )

        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_label_accuracy": train_metrics["label_accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "train_micro_f1": train_metrics["micro_f1"],
            "val_loss": val_loss,
            "val_label_accuracy": val_metrics["label_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_micro_f1": val_metrics["micro_f1"],
            "val_samples_f1": val_metrics["samples_f1"],
            "val_per_class_f1": val_metrics["per_class_f1"],
        }
        history.append(epoch_record)

        print(
            f"Epoch [{epoch+1}/{NUM_EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Label Acc: {train_metrics['label_accuracy']:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Label Acc: {val_metrics['label_accuracy']:.4f} | "
            f"Val Macro F1: {val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["macro_f1"] > best_val_macro_f1:
            best_val_macro_f1 = val_metrics["macro_f1"]
            best_val_loss = val_loss

            ckpt_path = os.path.join(CHECKPOINT_DIR, "best_model.pt")
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_macro_f1": best_val_macro_f1,
                "best_val_loss": best_val_loss,
                "settings": {
                    "num_frames": NUM_FRAMES,
                    "image_size": IMAGE_SIZE,
                    "batch_size": BATCH_SIZE,
                    "num_epochs": NUM_EPOCHS,
                    "lr": LR,
                    "threshold": THRESHOLD,
                    "pos_weights": POS_WEIGHTS.tolist(),
                    "model_name": "ShuffleNetV2SEBiLSTM",
                    "selection_metric": "val_macro_f1",
                }
            }, ckpt_path)

            print(f"Saved best model by val Macro F1 to: {ckpt_path}")

        with open(os.path.join(CHECKPOINT_DIR, "train_log.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    print("Training finished.")
    print("Best val Macro F1:", best_val_macro_f1)
    print("Best val Loss:", best_val_loss)


if __name__ == "__main__":
    main()
