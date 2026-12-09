
import os
import sys
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

sys.path.append("/kaggle/working/FER_Project/src_exp37")

from dataset_exp37 import DAiSEESingleLabelDataset, CLASS_NAMES
from model_exp37 import ShuffleNetV2SEBiLSTM2Attention


BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"

TRAIN_CSV = "/kaggle/working/FER_Project/processed_exp37/train_singlelabel_exp37_balanced.csv"
VAL_CSV = f"{BASE_INPUT}/val_singlelabel_all.csv"

CHECKPOINT_DIR = "/kaggle/working/FER_Project/checkpoints/exp37_shufflenet_se_bilstm2_attention_24frames"
Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_FRAMES = 24
IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 12
LR = 1e-4
NUM_WORKERS = 2


class FocalLossSingleLabel(nn.Module):
    def __init__(self, gamma=2.0, class_weights=None):
        super().__init__()
        self.gamma = gamma
        self.class_weights = class_weights

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            reduction="none",
        )

        probs = torch.softmax(logits, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)

        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        return focal_loss.mean()


@torch.no_grad()
def evaluate(model, loader):
    model.eval()

    all_preds = []
    all_labels = []

    for batch in tqdm(loader, desc="Validation", leave=False):
        x = batch["frames"].to(DEVICE)
        y = batch["label"].to(DEVICE)

        logits = model(x)
        preds = torch.argmax(logits, dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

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

    return {
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": report,
        "confusion_matrix": cm,
    }


def main():
    print("Using device:", DEVICE)
    print("TRAIN_CSV:", TRAIN_CSV)
    print("TRAIN_CSV exists:", os.path.exists(TRAIN_CSV))
    print("VAL_CSV exists:", os.path.exists(VAL_CSV))
    print("FRAMES_ROOT:", FRAMES_ROOT)
    print("CHECKPOINT_DIR:", CHECKPOINT_DIR)

    if not os.path.exists(TRAIN_CSV):
        raise FileNotFoundError("Run make_balanced_csv_exp37.py first.")

    train_df = pd.read_csv(TRAIN_CSV)
    print("\nTraining class counts:")
    print(train_df["Label"].value_counts().sort_index())

    train_ds = DAiSEESingleLabelDataset(
        TRAIN_CSV,
        FRAMES_ROOT,
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE,
        train=True,
    )

    val_ds = DAiSEESingleLabelDataset(
        VAL_CSV,
        FRAMES_ROOT,
        num_frames=NUM_FRAMES,
        image_size=IMAGE_SIZE,
        train=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    model = ShuffleNetV2SEBiLSTM2Attention(
        num_classes=4,
        pretrained=True,
        hidden_size=256,
        num_layers=2,
        dropout=0.5,
        freeze_backbone=False,
    ).to(DEVICE)

    criterion = FocalLossSingleLabel(gamma=2.0, class_weights=None)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-5,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    best_macro_f1 = -1
    logs = []

    patience = 4
    patience_counter = 0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS}")

        for batch in pbar:
            x = batch["frames"].to(DEVICE)
            y = batch["label"].to(DEVICE)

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
        scheduler.step(val_metrics["macro_f1"])

        row = {
            "epoch": epoch,
            "train_loss": float(avg_loss),
            "accuracy": val_metrics["accuracy"],
            "macro_f1": val_metrics["macro_f1"],
            "weighted_f1": val_metrics["weighted_f1"],
        }

        logs.append(row)

        print(f"\nEpoch {epoch}")
        print(f"Train Loss: {avg_loss:.4f}")
        print(f"Val Accuracy: {val_metrics['accuracy']:.4f}")
        print(f"Val Macro F1: {val_metrics['macro_f1']:.4f}")
        print(f"Val Weighted F1: {val_metrics['weighted_f1']:.4f}")

        with open(f"{CHECKPOINT_DIR}/train_log.json", "w") as f:
            json.dump(logs, f, indent=2)

        if val_metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_metrics["macro_f1"]
            patience_counter = 0

            ckpt_path = f"{CHECKPOINT_DIR}/best_model.pt"

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "best_macro_f1": best_macro_f1,
                    "num_frames": NUM_FRAMES,
                    "image_size": IMAGE_SIZE,
                    "class_names": CLASS_NAMES,
                    "model": "Exp37_ShuffleNetV2_SE_2LayerBiLSTM_TemporalAttention_24Frames",
                    "note": "Exp37 adapts Exp16 multilabel architecture to single-label dominant affect classification.",
                },
                ckpt_path,
            )

            with open(f"{CHECKPOINT_DIR}/best_val_report.json", "w") as f:
                json.dump(val_metrics, f, indent=2)

            print("Saved best checkpoint:", ckpt_path)

        else:
            patience_counter += 1
            print(f"No improvement. Patience: {patience_counter}/{patience}")

            if patience_counter >= patience:
                print("Early stopping triggered.")
                break

    print("Training complete. Best Macro F1:", best_macro_f1)


if __name__ == "__main__":
    main()
