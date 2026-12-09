import os, sys, json
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np

from pathlib import Path
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.append("/kaggle/working/FER_Project/src_exp29")

from dataset_exp29 import DAiSEESingleLabelDataset
from model_exp29 import ResNet50BiLSTMMultihead

BASE = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"

TRAIN_CSV = f"{BASE}/train_singlelabel_all.csv"
VAL_CSV   = f"{BASE}/val_singlelabel_all.csv"
FRAMES_ROOT = f"{BASE}/frames/frames"

CHECKPOINT_DIR = "/kaggle/working/FER_Project/checkpoints/exp29_resnet_bilstm_multihead"
Path(CHECKPOINT_DIR).mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_FRAMES = 16
IMAGE_SIZE = 224
BATCH_SIZE = 8
EPOCHS = 12
LR = 1e-4


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.softmax(logits, dim=1).gather(1, targets.unsqueeze(1)).squeeze()
        loss = ((1-pt)**self.gamma) * ce
        return loss.mean()


def make_sampler(csv):
    df = pd.read_csv(csv)
    labels = df["Label"].values
    counts = np.bincount(labels, minlength=4)

    weights = 1.0 / counts
    sample_w = weights[labels]

    return WeightedRandomSampler(
        torch.DoubleTensor(sample_w),
        len(sample_w),
        replacement=True
    )


def evaluate(model, loader):
    model.eval()

    preds_all = []
    labels_all = []

    with torch.no_grad():
        for batch in loader:
            x = batch["frames"].to(DEVICE)
            y = batch["label"].to(DEVICE)

            logits = model(x)
            preds = torch.argmax(logits, dim=1)

            preds_all.extend(preds.cpu().numpy())
            labels_all.extend(y.cpu().numpy())

    acc = accuracy_score(labels_all, preds_all)
    macro = f1_score(labels_all, preds_all, average="macro")
    weighted = f1_score(labels_all, preds_all, average="weighted")

    return acc, macro, weighted


def main():

    train_ds = DAiSEESingleLabelDataset(TRAIN_CSV, FRAMES_ROOT, NUM_FRAMES, IMAGE_SIZE, True)
    val_ds   = DAiSEESingleLabelDataset(VAL_CSV, FRAMES_ROOT, NUM_FRAMES, IMAGE_SIZE, False)

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=make_sampler(TRAIN_CSV),
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )

    model = ResNet50BiLSTMMultihead().to(DEVICE)

    weights = torch.tensor([1.2,0.8,1.5,2.0], dtype=torch.float32).to(DEVICE)

    criterion = FocalLoss(gamma=2.0, weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-5)

    best_macro = -1

    for epoch in range(1, EPOCHS+1):
        model.train()

        total_loss = 0

        pbar = tqdm(train_loader)

        for batch in pbar:
            x = batch["frames"].to(DEVICE)
            y = batch["label"].to(DEVICE)

            optimizer.zero_grad()

            logits = model(x)
            loss = criterion(logits, y)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

            total_loss += loss.item()

        acc, macro, weighted = evaluate(model, val_loader)

        print(f"Epoch {epoch}")
        print("Loss:", total_loss/len(train_loader))
        print("Val Acc:", acc)
        print("Val Macro F1:", macro)
        print("Val Weighted F1:", weighted)

        if macro > best_macro:
            best_macro = macro

            torch.save({
                "model_state_dict": model.state_dict(),
                "best_macro_f1": macro
            }, f"{CHECKPOINT_DIR}/best_model.pt")

            print("Saved best model")


if __name__ == "__main__":
    main()
