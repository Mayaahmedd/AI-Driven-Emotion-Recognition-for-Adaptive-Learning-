import sys, torch
import pandas as pd
from sklearn.metrics import classification_report, accuracy_score, f1_score
from torch.utils.data import DataLoader

sys.path.append("/kaggle/working/FER_Project/src_exp29")

from dataset_exp29 import DAiSEESingleLabelDataset, CLASS_NAMES
from model_exp29 import ResNet50BiLSTMMultihead

BASE = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"

TEST_CSV = f"{BASE}/test_singlelabel_all.csv"
FRAMES_ROOT = f"{BASE}/frames/frames"

CKPT = "/kaggle/working/FER_Project/checkpoints/exp29_resnet_bilstm_multihead/best_model.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ds = DAiSEESingleLabelDataset(TEST_CSV, FRAMES_ROOT, 16, 224, False)
loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=2)

model = ResNet50BiLSTMMultihead(pretrained=False).to(DEVICE)

ckpt = torch.load(CKPT, map_location=DEVICE)
model.load_state_dict(ckpt["model_state_dict"])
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

print("Accuracy:", accuracy_score(labels_all, preds_all))
print("Macro F1:", f1_score(labels_all, preds_all, average="macro"))
print("Weighted F1:", f1_score(labels_all, preds_all, average="weighted"))

print(classification_report(labels_all, preds_all, target_names=CLASS_NAMES))
