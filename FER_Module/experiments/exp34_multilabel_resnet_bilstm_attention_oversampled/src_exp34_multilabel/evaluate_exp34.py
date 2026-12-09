
import sys
import json
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, classification_report

sys.path.append("/kaggle/working/FER_Project/src_exp34_multilabel")

from dataset_exp34 import DAiSEEMultilabelDataset, LABEL_COLS
from model_exp34 import ResNet50BiLSTMAttentionMultilabel


BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"
TEST_CSV = f"{BASE_INPUT}/test_multilabel.csv"

CHECKPOINT_DIR = "/kaggle/working/FER_Project/checkpoints/exp34_multilabel_resnet_bilstm_attention_oversampled"
CKPT_PATH = f"{CHECKPOINT_DIR}/best_model.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
NUM_WORKERS = 2
THRESHOLD = 0.5


@torch.no_grad()
def main():
    print("Using device:", DEVICE)

    ckpt = torch.load(CKPT_PATH, map_location=DEVICE)

    num_frames = ckpt.get("num_frames", 16)
    image_size = ckpt.get("image_size", 224)

    test_ds = DAiSEEMultilabelDataset(
        TEST_CSV,
        FRAMES_ROOT,
        num_frames=num_frames,
        image_size=image_size,
        train=False
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    model = ResNet50BiLSTMAttentionMultilabel(
        num_labels=4,
        pretrained=False,
        hidden_size=256,
        dropout=0.4
    ).to(DEVICE)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_probs = []
    all_labels = []
    all_clip_ids = []

    for batch in tqdm(test_loader, desc="Testing"):
        x = batch["frames"].to(DEVICE)
        y = batch["labels"].to(DEVICE)

        logits = model(x)
        probs = torch.sigmoid(logits)

        all_probs.append(probs.cpu().numpy())
        all_labels.append(y.cpu().numpy())
        all_clip_ids.extend(batch["clip_id"])

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    preds = (all_probs >= THRESHOLD).astype(int)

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

    final_report = {
        "model": "Exp34 Multilabel ResNet50 + BiLSTM + Attention + Oversampling",
        "threshold": THRESHOLD,
        "exact_match_accuracy": float(exact_match),
        "per_label_accuracy": {LABEL_COLS[i]: float(label_acc[i]) for i in range(len(LABEL_COLS))},
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "samples_f1": float(samples_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": report,
        "label_cols": LABEL_COLS
    }

    print("\n===== EXP34 MULTILABEL TEST RESULTS =====")
    print("Exact Match Accuracy:", exact_match)
    print("Per-label Accuracy:", final_report["per_label_accuracy"])
    print("Macro F1:", macro_f1)
    print("Micro F1:", micro_f1)
    print("Samples F1:", samples_f1)
    print("Weighted F1:", weighted_f1)

    print("\nClassification report:")
    print(classification_report(all_labels, preds, target_names=LABEL_COLS, zero_division=0))

    with open(f"{CHECKPOINT_DIR}/test_report.json", "w") as f:
        json.dump(final_report, f, indent=2)

    pred_df = pd.DataFrame({
        "ClipID": all_clip_ids
    })

    for i, name in enumerate(LABEL_COLS):
        pred_df[f"true_{name}"] = all_labels[:, i].astype(int)
        pred_df[f"pred_{name}"] = preds[:, i].astype(int)
        pred_df[f"prob_{name}"] = all_probs[:, i]

    pred_df.to_csv(f"{CHECKPOINT_DIR}/test_predictions.csv", index=False)

    print("\nSaved Exp34 reports.")


if __name__ == "__main__":
    main()
