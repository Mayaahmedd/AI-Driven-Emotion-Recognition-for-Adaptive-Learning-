import importlib.util
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import precision_recall_fscore_support, classification_report

dataset_file = "/kaggle/working/FER_Project/scripts/dataset.py"
dataset_spec = importlib.util.spec_from_file_location("my_dataset", dataset_file)
dataset_module = importlib.util.module_from_spec(dataset_spec)
dataset_spec.loader.exec_module(dataset_module)
DAISEEMultilabelDataset = dataset_module.DAISEEMultilabelDataset

model_file = "/kaggle/working/FER_Project/scripts/model.py"
model_spec = importlib.util.spec_from_file_location("my_model", model_file)
model_module = importlib.util.module_from_spec(model_spec)
model_spec.loader.exec_module(model_module)
ResNet50BiLSTM = model_module.ResNet50BiLSTM

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
BASE_WORK = "/kaggle/working/FER_Project"

TEST_CSV = f"{BASE_INPUT}/test_multilabel.csv"
FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"
CHECKPOINT_PATH = f"{BASE_WORK}/checkpoints/exp4/best_model.pt"

IMAGE_SIZE = 224
NUM_FRAMES = 16
BATCH_SIZE = 4
NUM_WORKERS = 0
THRESHOLD = 0.5
LABEL_NAMES = ["Boredom", "Engagement", "Confusion", "Frustration"]

test_dataset = DAISEEMultilabelDataset(
    csv_path=TEST_CSV,
    frames_root=FRAMES_ROOT,
    image_size=IMAGE_SIZE,
    num_frames=NUM_FRAMES,
    train=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

model = ResNet50BiLSTM(num_classes=4, pretrained=False).to(device)
model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
model.eval()

criterion = nn.BCEWithLogitsLoss()

all_targets = []
all_preds = []

test_loss = 0.0
total_samples = 0
total_correct_labels = 0
total_labels = 0

with torch.no_grad():
    for batch_idx, batch in enumerate(test_loader):
        frames = batch["frames"].to(device)
        labels = batch["labels"].to(device)

        logits = model(frames)
        loss = criterion(logits, labels)

        test_loss += loss.item() * frames.size(0)
        total_samples += frames.size(0)

        probs = torch.sigmoid(logits)
        preds = (probs >= THRESHOLD).float()

        total_correct_labels += (preds == labels).sum().item()
        total_labels += labels.numel()

        all_targets.append(labels.cpu().numpy())
        all_preds.append(preds.cpu().numpy())

        if (batch_idx + 1) % 50 == 0:
            print(f"Processed {batch_idx + 1}/{len(test_loader)} batches")

avg_test_loss = test_loss / total_samples
test_label_accuracy = total_correct_labels / total_labels

all_targets = np.vstack(all_targets)
all_preds = np.vstack(all_preds)

precision, recall, f1, support = precision_recall_fscore_support(
    all_targets, all_preds, average=None, zero_division=0
)

macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
    all_targets, all_preds, average="macro", zero_division=0
)

micro_precision, micro_recall, micro_f1, _ = precision_recall_fscore_support(
    all_targets, all_preds, average="micro", zero_division=0
)

print("\n===== TEST RESULTS =====")
print(f"Test Loss: {avg_test_loss:.4f}")
print(f"Test Label Accuracy: {test_label_accuracy:.4f}")

print("\n===== PER LABEL METRICS =====")
for i, label_name in enumerate(LABEL_NAMES):
    print(f"{label_name}:")
    print(f"  Precision: {precision[i]:.4f}")
    print(f"  Recall:    {recall[i]:.4f}")
    print(f"  F1-score:  {f1[i]:.4f}")
    print(f"  Support:   {support[i]}")

print("\n===== OVERALL METRICS =====")
print(f"Macro Precision: {macro_precision:.4f}")
print(f"Macro Recall:    {macro_recall:.4f}")
print(f"Macro F1-score:  {macro_f1:.4f}")
print(f"Micro Precision: {micro_precision:.4f}")
print(f"Micro Recall:    {micro_recall:.4f}")
print(f"Micro F1-score:  {micro_f1:.4f}")

print("\n===== CLASSIFICATION REPORT =====")
print(classification_report(
    all_targets,
    all_preds,
    target_names=LABEL_NAMES,
    zero_division=0
))
