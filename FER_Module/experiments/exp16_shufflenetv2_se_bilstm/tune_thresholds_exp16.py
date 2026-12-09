import os
import sys
import json
import random

PROJECT_ROOT = "/kaggle/working/FER_Project"
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from tqdm import tqdm

from src.data.dataset_exp16 import DAISEEMultilabelDataset
from src.models.model_exp16 import ShuffleNetV2SEBiLSTM


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    set_seed(42)

    BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
    FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"
    VAL_CSV = f"{BASE_INPUT}/val_multilabel.csv"

    CHECKPOINT_PATH = "/kaggle/working/FER_Project/checkpoints/exp16/best_model.pt"
    SAVE_DIR = "/kaggle/working/FER_Project/checkpoints/exp16"
    os.makedirs(SAVE_DIR, exist_ok=True)

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    NUM_FRAMES = 24
    IMAGE_SIZE = 224
    BATCH_SIZE = 4
    NUM_WORKERS = 2

    print("Using device:", DEVICE)
    print("VAL_CSV exists:", os.path.exists(VAL_CSV))
    print("CHECKPOINT_PATH exists:", os.path.exists(CHECKPOINT_PATH))

    val_dataset = DAISEEMultilabelDataset(
        csv_path=VAL_CSV,
        frames_root=FRAMES_ROOT,
        image_size=IMAGE_SIZE,
        num_frames=NUM_FRAMES,
        train=False,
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
        pretrained=False,
        hidden_size=256,
        num_layers=2,
        dropout=0.3,
    ).to(DEVICE)

    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_targets = []
    all_probs = []

    with torch.no_grad():
        for _, frames, labels in tqdm(val_loader, desc="Collecting validation probs"):
            frames = frames.to(DEVICE)
            logits = model(frames)
            probs = torch.sigmoid(logits)

            all_targets.append(labels.numpy())
            all_probs.append(probs.cpu().numpy())

    y_true = np.concatenate(all_targets, axis=0)
    y_prob = np.concatenate(all_probs, axis=0)

    label_names = ["Boredom", "Engagement", "Confusion", "Frustration"]
    search_space = np.arange(0.10, 0.91, 0.05)

    best_thresholds = []
    per_class_best_f1 = {}

    for i, name in enumerate(label_names):
        best_t = 0.5
        best_f1 = -1.0

        for t in search_space:
            preds = (y_prob[:, i] >= t).astype(np.float32)
            score = f1_score(y_true[:, i], preds, zero_division=0)

            if score > best_f1:
                best_f1 = score
                best_t = float(round(t, 2))

        best_thresholds.append(best_t)
        per_class_best_f1[name] = float(best_f1)

    tuned_preds = np.zeros_like(y_true)
    for i in range(4):
        tuned_preds[:, i] = (y_prob[:, i] >= best_thresholds[i]).astype(np.float32)

    tuned_macro_f1 = float(f1_score(y_true, tuned_preds, average="macro", zero_division=0))
    tuned_micro_f1 = float(f1_score(y_true, tuned_preds, average="micro", zero_division=0))
    tuned_samples_f1 = float(f1_score(y_true, tuned_preds, average="samples", zero_division=0))

    result = {
        "best_thresholds": {
            label_names[i]: best_thresholds[i] for i in range(4)
        },
        "per_class_best_f1_on_val": per_class_best_f1,
        "val_macro_f1_with_tuned_thresholds": tuned_macro_f1,
        "val_micro_f1_with_tuned_thresholds": tuned_micro_f1,
        "val_samples_f1_with_tuned_thresholds": tuned_samples_f1,
    }

    with open(os.path.join(SAVE_DIR, "best_thresholds.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print("\nBest thresholds found:")
    for name in label_names:
        print(f"{name}: {result['best_thresholds'][name]}")

    print("\nValidation scores with tuned thresholds:")
    print(f"Macro F1  : {tuned_macro_f1:.4f}")
    print(f"Micro F1  : {tuned_micro_f1:.4f}")
    print(f"Samples F1: {tuned_samples_f1:.4f}")

    print(f"\nSaved thresholds to: {os.path.join(SAVE_DIR, 'best_thresholds.json')}")


if __name__ == "__main__":
    main()
