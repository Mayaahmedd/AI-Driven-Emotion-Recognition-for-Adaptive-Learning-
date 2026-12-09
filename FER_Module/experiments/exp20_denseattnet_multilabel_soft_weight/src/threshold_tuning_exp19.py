import os
import sys
import json
from pathlib import Path

import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, precision_recall_fscore_support

sys.path.append("/kaggle/working/FER_Project/src")

from dataset_exp19 import DAiSEEMultiLabelDataset, LABEL_COLS
from model_exp19 import DenseAttNetLite


BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"
VAL_CSV = f"{BASE_INPUT}/val_multilabel.csv"
TEST_CSV = f"{BASE_INPUT}/test_multilabel.csv"

BASE_WORK = "/kaggle/working/FER_Project"
CHECKPOINT_DIR = f"{BASE_WORK}/checkpoints/exp19_denseattnet_multilabel"
CKPT_PATH = f"{CHECKPOINT_DIR}/best_model.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4
NUM_WORKERS = 2


@torch.no_grad()
def get_probs_targets(csv_path, model, num_frames, image_size):
    ds = DAiSEEMultiLabelDataset(
        csv_path,
        FRAMES_ROOT,
        num_frames=num_frames,
        image_size=image_size,
        train=False,
    )

    loader = DataLoader(
        ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    all_probs, all_targets = [], []

    for batch in tqdm(loader, desc=f"Predicting {Path(csv_path).name}"):
        x = batch["video"].to(DEVICE)
        y = batch["labels"].to(DEVICE)

        logits = model(x)
        probs = torch.sigmoid(logits)

        all_probs.append(probs.cpu().numpy())
        all_targets.append(y.cpu().numpy())

    return np.concatenate(all_probs), np.concatenate(all_targets).astype(int)


def tune_thresholds(probs, targets):
    thresholds = np.arange(0.05, 0.96, 0.05)
    best_thresholds = []

    for i, label in enumerate(LABEL_COLS):
        best_t = 0.5
        best_f1 = -1

        for t in thresholds:
            pred = (probs[:, i] >= t).astype(int)
            f1 = f1_score(targets[:, i], pred, zero_division=0)

            if f1 > best_f1:
                best_f1 = f1
                best_t = float(t)

        best_thresholds.append(best_t)
        print(f"{label}: best threshold={best_t:.2f}, val F1={best_f1:.4f}")

    return np.array(best_thresholds)


def compute_report(probs, targets, thresholds):
    preds = (probs >= thresholds.reshape(1, -1)).astype(int)

    per_label_acc = (preds == targets).mean(axis=0)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        preds,
        average=None,
        zero_division=0,
    )

    return {
        "thresholds": {
            LABEL_COLS[i]: float(thresholds[i]) for i in range(4)
        },
        "macro_f1": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(targets, preds, average="micro", zero_division=0)),
        "samples_f1": float(f1_score(targets, preds, average="samples", zero_division=0)),
        "per_label_accuracy": {
            LABEL_COLS[i]: float(per_label_acc[i]) for i in range(4)
        },
        "per_class": {
            LABEL_COLS[i]: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(4)
        },
    }


def main():
    print("Using device:", DEVICE)

    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    num_frames = ckpt.get("num_frames", 16)
    image_size = ckpt.get("image_size", 112)

    model = DenseAttNetLite(num_labels=4).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    val_probs, val_targets = get_probs_targets(VAL_CSV, model, num_frames, image_size)
    best_thresholds = tune_thresholds(val_probs, val_targets)

    test_probs, test_targets = get_probs_targets(TEST_CSV, model, num_frames, image_size)
    report = compute_report(test_probs, test_targets, best_thresholds)

    print("\n===== THRESHOLD-TUNED TEST RESULTS =====")
    print(json.dumps(report, indent=2))

    with open(f"{CHECKPOINT_DIR}/threshold_tuned_test_report.json", "w") as f:
        json.dump(report, f, indent=2)

    with open(f"{CHECKPOINT_DIR}/best_thresholds.json", "w") as f:
        json.dump(report["thresholds"], f, indent=2)

    print("\nSaved:")
    print(f"{CHECKPOINT_DIR}/threshold_tuned_test_report.json")
    print(f"{CHECKPOINT_DIR}/best_thresholds.json")


if __name__ == "__main__":
    main()
