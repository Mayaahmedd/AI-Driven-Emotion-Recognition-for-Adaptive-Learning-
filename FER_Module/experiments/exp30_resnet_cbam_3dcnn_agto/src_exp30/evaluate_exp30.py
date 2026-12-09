import os
import sys
import json
from pathlib import Path

import torch
import pandas as pd
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

sys.path.append("/kaggle/working/FER_Project/src_exp30")

from dataset_exp30 import DAiSEESingleLabelDataset, CLASS_NAMES
from model_exp30 import ResNet50CBAM3DCNN_AGTO


BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"
TEST_CSV = f"{BASE_INPUT}/test_singlelabel_all.csv"

BASE_WORK = "/kaggle/working/FER_Project"
CHECKPOINT_DIR = f"{BASE_WORK}/checkpoints/exp30_resnet_cbam_3dcnn_agto"
CKPT_PATH = f"{CHECKPOINT_DIR}/best_model.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 6
NUM_WORKERS = 2


@torch.no_grad()
def main():
    print("Using device:", DEVICE)
    print("Checkpoint:", CKPT_PATH)

    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)

    num_frames = ckpt.get("num_frames", 16)
    image_size = ckpt.get("image_size", 224)
    config = ckpt.get("config", {
        "temporal_channels": 256,
        "dropout": 0.4,
    })

    test_ds = DAiSEESingleLabelDataset(
        TEST_CSV,
        FRAMES_ROOT,
        num_frames=num_frames,
        image_size=image_size,
        train=False,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    model = ResNet50CBAM3DCNN_AGTO(
        num_classes=4,
        pretrained=False,
        temporal_channels=int(config["temporal_channels"]),
        dropout=float(config["dropout"]),
        freeze_backbone=False,
    ).to(DEVICE)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []
    all_clip_ids = []

    for batch in tqdm(test_loader, desc="Testing"):
        x = batch["frames"].to(DEVICE)
        y = batch["label"].to(DEVICE)

        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(logits, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
        all_clip_ids.extend(batch["clip_id"])

    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)

    report = classification_report(
        all_labels,
        all_preds,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(all_labels, all_preds).tolist()

    final_report = {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": report,
        "confusion_matrix": cm,
        "class_names": CLASS_NAMES,
        "config": config,
    }

    print("\n===== EXP30 TEST RESULTS =====")
    print("Accuracy:", acc)
    print("Macro F1:", macro_f1)
    print("Weighted F1:", weighted_f1)

    print("\nClassification report:")
    print(classification_report(all_labels, all_preds, target_names=CLASS_NAMES, zero_division=0))

    print("\nConfusion matrix:")
    print(np.array(cm))

    Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)

    with open(f"{CHECKPOINT_DIR}/test_report.json", "w") as f:
        json.dump(final_report, f, indent=2)

    with open(f"{CHECKPOINT_DIR}/test_report.txt", "w") as f:
        f.write("EXP30 ResNet50 + CBAM + 3D CNN + AGTO-style Search Test Report\n")
        f.write("=" * 80 + "\n")
        f.write(f"Accuracy: {acc:.6f}\n")
        f.write(f"Macro F1: {macro_f1:.6f}\n")
        f.write(f"Weighted F1: {weighted_f1:.6f}\n\n")
        f.write("Best config:\n")
        f.write(json.dumps(config, indent=2))
        f.write("\n\n")
        f.write(classification_report(all_labels, all_preds, target_names=CLASS_NAMES, zero_division=0))
        f.write("\nConfusion matrix:\n")
        f.write(str(np.array(cm)))

    probs = np.array(all_probs)

    pred_df = pd.DataFrame({
        "ClipID": all_clip_ids,
        "true_label": all_labels,
        "pred_label": all_preds,
        "true_name": [CLASS_NAMES[i] for i in all_labels],
        "pred_name": [CLASS_NAMES[i] for i in all_preds],
    })

    for i, name in enumerate(CLASS_NAMES):
        pred_df[f"prob_{name}"] = probs[:, i]

    pred_df.to_csv(f"{CHECKPOINT_DIR}/test_predictions.csv", index=False)

    print("\nSaved:")
    print(f"{CHECKPOINT_DIR}/test_report.json")
    print(f"{CHECKPOINT_DIR}/test_report.txt")
    print(f"{CHECKPOINT_DIR}/test_predictions.csv")


if __name__ == "__main__":
    main()
