import os
import sys
import json
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import (
    f1_score,
    precision_recall_fscore_support,
    classification_report,
)

sys.path.append("/kaggle/working/FER_Project/src")

from dataset_exp19 import DAiSEEMultiLabelDataset, LABEL_COLS
from model_exp19 import DenseAttNetLite


BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"
TEST_CSV = f"{BASE_INPUT}/test_multilabel.csv"

BASE_WORK = "/kaggle/working/FER_Project"
CHECKPOINT_DIR = f"{BASE_WORK}/checkpoints/exp19_denseattnet_multilabel"
CKPT_PATH = f"{CHECKPOINT_DIR}/best_model.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 4
NUM_WORKERS = 2


@torch.no_grad()
def main():
    print("Using device:", DEVICE)
    print("Checkpoint:", CKPT_PATH)

    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)
    num_frames = ckpt.get("num_frames", 16)
    image_size = ckpt.get("image_size", 112)

    ds = DAiSEEMultiLabelDataset(
        TEST_CSV,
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

    model = DenseAttNetLite(num_labels=4).to(DEVICE)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_probs = []
    all_targets = []
    all_clip_ids = []

    for batch in tqdm(loader, desc="Testing"):
        x = batch["video"].to(DEVICE)
        y = batch["labels"].to(DEVICE)

        logits = model(x)
        probs = torch.sigmoid(logits)

        all_probs.append(probs.cpu().numpy())
        all_targets.append(y.cpu().numpy())
        all_clip_ids.extend(batch["clip_id"])

    probs = np.concatenate(all_probs)
    targets = np.concatenate(all_targets).astype(int)
    preds = (probs >= 0.5).astype(int)

    per_label_acc = (preds == targets).mean(axis=0)

    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        preds,
        average=None,
        zero_division=0,
    )

    macro_f1 = f1_score(targets, preds, average="macro", zero_division=0)
    micro_f1 = f1_score(targets, preds, average="micro", zero_division=0)
    samples_f1 = f1_score(targets, preds, average="samples", zero_division=0)

    report = {
        "threshold": 0.5,
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "samples_f1": float(samples_f1),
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

    print("\n===== EXP19 TEST RESULTS =====")
    print("Macro F1:", macro_f1)
    print("Micro F1:", micro_f1)
    print("Samples F1:", samples_f1)

    print("\nPer-label accuracy:")
    for label, acc in report["per_label_accuracy"].items():
        print(f"{label}: {acc:.4f}")

    print("\nPer-class precision / recall / F1:")
    for label, vals in report["per_class"].items():
        print(label, vals)

    Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)

    with open(f"{CHECKPOINT_DIR}/test_report.json", "w") as f:
        json.dump(report, f, indent=2)

    with open(f"{CHECKPOINT_DIR}/test_report.txt", "w") as f:
        f.write("EXP19 DenseAttNet-style Multi-label DAiSEE Test Report\n")
        f.write("=" * 60 + "\n")
        f.write(f"Threshold: 0.5\n")
        f.write(f"Macro F1: {macro_f1:.6f}\n")
        f.write(f"Micro F1: {micro_f1:.6f}\n")
        f.write(f"Samples F1: {samples_f1:.6f}\n\n")

        f.write("Per-label accuracy:\n")
        for label, acc in report["per_label_accuracy"].items():
            f.write(f"{label}: {acc:.6f}\n")

        f.write("\nPer-class precision/recall/F1:\n")
        for label, vals in report["per_class"].items():
            f.write(f"{label}: {vals}\n")

    pred_df = pd.DataFrame({"ClipID": all_clip_ids})
    for i, label in enumerate(LABEL_COLS):
        pred_df[f"{label}_prob"] = probs[:, i]
        pred_df[f"{label}_pred"] = preds[:, i]
        pred_df[f"{label}_true"] = targets[:, i]

    pred_df.to_csv(f"{CHECKPOINT_DIR}/test_predictions.csv", index=False)

    print("\nSaved:")
    print(f"{CHECKPOINT_DIR}/test_report.json")
    print(f"{CHECKPOINT_DIR}/test_report.txt")
    print(f"{CHECKPOINT_DIR}/test_predictions.csv")


if __name__ == "__main__":
    main()
