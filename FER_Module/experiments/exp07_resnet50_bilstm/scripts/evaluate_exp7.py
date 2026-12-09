import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import classification_report, f1_score

CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.append(str(CURRENT_DIR))

from dataset import DAISEEMultilabelDataset
from model import ResNet50BiLSTM

BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
BASE_WORK = "/kaggle/working/FER_Project"

FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"
TEST_CSV = f"{BASE_INPUT}/test_multilabel.csv"

CHECKPOINT_PATH = f"{BASE_WORK}/checkpoints/exp7/best_model.pt"
LOG_DIR = f"{BASE_WORK}/logs"

NUM_CLASSES = 4
NUM_FRAMES = 16
BATCH_SIZE = 8
NUM_WORKERS = 0
THRESHOLD = 0.5
LABEL_NAMES = ["Boredom", "Engagement", "Confusion", "Frustration"]

device = torch.device("cpu")

@torch.no_grad()
def main():
    print("FRAMES_ROOT:", FRAMES_ROOT)
    print("TEST_CSV exists:", os.path.exists(TEST_CSV))
    print("CHECKPOINT_PATH exists:", os.path.exists(CHECKPOINT_PATH))

    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")

    test_dataset = DAISEEMultilabelDataset(
        csv_path=TEST_CSV,
        frames_root=FRAMES_ROOT,
        image_size=224,
        num_frames=NUM_FRAMES,
        train=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS
    )

    model = ResNet50BiLSTM(num_classes=NUM_CLASSES, pretrained=False)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    model.to(device)
    model.eval()

    all_targets = []
    all_preds = []

    for batch in tqdm(test_loader, desc="Evaluating"):
        frames = batch["frames"].to(device)
        labels = batch["labels"].to(device)

        logits = model(frames)
        probs = torch.sigmoid(logits)
        preds = (probs >= THRESHOLD).float()

        all_targets.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)

    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)
    samples_f1 = f1_score(y_true, y_pred, average="samples", zero_division=0)

    report = classification_report(
        y_true,
        y_pred,
        target_names=LABEL_NAMES,
        zero_division=0
    )

    print("\n===== EXP 7 TEST RESULTS =====")
    print(f"Macro F1   : {macro_f1:.4f}")
    print(f"Micro F1   : {micro_f1:.4f}")
    print(f"Samples F1 : {samples_f1:.4f}")
    print("\nClassification Report:\n")
    print(report)

    report_path = os.path.join(LOG_DIR, "exp7_test_report.txt")
    with open(report_path, "w") as f:
        f.write("===== EXP 7 TEST RESULTS =====\n")
        f.write(f"Macro F1   : {macro_f1:.4f}\n")
        f.write(f"Micro F1   : {micro_f1:.4f}\n")
        f.write(f"Samples F1 : {samples_f1:.4f}\n\n")
        f.write(report)

    print("Saved report to:", report_path)

if __name__ == "__main__":
    main()
