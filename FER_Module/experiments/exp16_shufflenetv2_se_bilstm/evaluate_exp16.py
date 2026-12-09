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
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, classification_report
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


def main():
    set_seed(42)

    BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
    FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"
    TEST_CSV = f"{BASE_INPUT}/test_multilabel.csv"

    CHECKPOINT_PATH = "/kaggle/working/FER_Project/checkpoints/exp16/best_model.pt"
    THRESHOLDS_PATH = "/kaggle/working/FER_Project/checkpoints/exp16/best_thresholds.json"
    SAVE_DIR = "/kaggle/working/FER_Project/checkpoints/exp16"
    os.makedirs(SAVE_DIR, exist_ok=True)

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_FRAMES = 24
    IMAGE_SIZE = 224
    BATCH_SIZE = 4
    NUM_WORKERS = 2

    print("Using device:", DEVICE)
    print("FRAMES_ROOT:", FRAMES_ROOT)
    print("TEST_CSV exists:", os.path.exists(TEST_CSV))
    print("CHECKPOINT_PATH exists:", os.path.exists(CHECKPOINT_PATH))
    print("THRESHOLDS_PATH exists:", os.path.exists(THRESHOLDS_PATH))

    test_dataset = DAISEEMultilabelDataset(
        csv_path=TEST_CSV,
        frames_root=FRAMES_ROOT,
        image_size=IMAGE_SIZE,
        num_frames=NUM_FRAMES,
        train=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    model = ShuffleNetV2SEBiLSTM(
        num_classes=4,
        pretrained=False,
        hidden_size=256,
        num_layers=2,
        dropout=0.3,
    ).to(DEVICE)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    label_names = ["Boredom", "Engagement", "Confusion", "Frustration"]

    if os.path.exists(THRESHOLDS_PATH):
        with open(THRESHOLDS_PATH, "r", encoding="utf-8") as f:
            threshold_data = json.load(f)
        thresholds = [
            threshold_data["best_thresholds"]["Boredom"],
            threshold_data["best_thresholds"]["Engagement"],
            threshold_data["best_thresholds"]["Confusion"],
            threshold_data["best_thresholds"]["Frustration"],
        ]
    else:
        thresholds = [0.5, 0.5, 0.5, 0.5]

    thresholds = np.array(thresholds, dtype=np.float32)

    criterion = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    all_targets = []
    all_preds = []

    with torch.no_grad():
        for _, frames, labels in tqdm(test_loader, desc="Testing"):
            frames = frames.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(frames)
            loss = criterion(logits, labels)

            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs >= thresholds[None, :]).astype(np.float32)

            total_loss += loss.item() * frames.size(0)
            all_targets.append(labels.cpu().numpy())
            all_preds.append(preds)

    avg_loss = total_loss / len(test_loader.dataset)
    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)

    metrics = compute_metrics(y_true, y_pred)

    report_per_class = {}
    for i, name in enumerate(label_names):
        rep = classification_report(
            y_true[:, i],
            y_pred[:, i],
            output_dict=True,
            zero_division=0
        )
        report_per_class[name] = rep

    print("\n===== EXP 16 TEST RESULTS =====")
    print(f"Test Loss      : {avg_loss:.4f}")
    print(f"Label Accuracy : {metrics['label_accuracy']:.4f}")
    print(f"Macro F1       : {metrics['macro_f1']:.4f}")
    print(f"Micro F1       : {metrics['micro_f1']:.4f}")
    print(f"Samples F1     : {metrics['samples_f1']:.4f}")

    print("\nPer-class F1:")
    for i, name in enumerate(label_names):
        print(f"{name}: {metrics['per_class_f1'][i]:.4f}")

    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred, target_names=label_names, zero_division=0))

    results = {
        "test_loss": avg_loss,
        "label_accuracy": metrics["label_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "micro_f1": metrics["micro_f1"],
        "samples_f1": metrics["samples_f1"],
        "per_class_f1": {
            label_names[i]: metrics["per_class_f1"][i]
            for i in range(len(label_names))
        },
        "thresholds_used": {
            label_names[i]: float(thresholds[i]) for i in range(len(label_names))
        },
        "classification_report_per_class": report_per_class,
    }

    with open(os.path.join(SAVE_DIR, "test_results_exp16.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    with open(os.path.join(SAVE_DIR, "test_report_exp16.txt"), "w", encoding="utf-8") as f:
        f.write("===== EXP 16 TEST RESULTS =====\n")
        f.write(f"Test Loss      : {avg_loss:.4f}\n")
        f.write(f"Label Accuracy : {metrics['label_accuracy']:.4f}\n")
        f.write(f"Macro F1       : {metrics['macro_f1']:.4f}\n")
        f.write(f"Micro F1       : {metrics['micro_f1']:.4f}\n")
        f.write(f"Samples F1     : {metrics['samples_f1']:.4f}\n\n")
        f.write("Per-class F1:\n")
        for i, name in enumerate(label_names):
            f.write(f"{name}: {metrics['per_class_f1'][i]:.4f}\n")
        f.write("\nThresholds used:\n")
        for i, name in enumerate(label_names):
            f.write(f"{name}: {float(thresholds[i])}\n")

    print(f"\nSaved results to: {SAVE_DIR}")


if __name__ == "__main__":
    main()
