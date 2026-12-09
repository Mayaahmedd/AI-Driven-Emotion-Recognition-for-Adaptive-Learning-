from pathlib import Path
import importlib.util
import shutil
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ----------------------------
# Load dataset class from file
# ----------------------------
dataset_file = "/kaggle/working/FER_Project/scripts/dataset.py"
dataset_spec = importlib.util.spec_from_file_location("my_dataset", dataset_file)
dataset_module = importlib.util.module_from_spec(dataset_spec)
dataset_spec.loader.exec_module(dataset_module)
DAISEEMultilabelDataset = dataset_module.DAISEEMultilabelDataset

# ----------------------------
# Load model class from file
# ----------------------------
model_file = "/kaggle/working/FER_Project/scripts/model.py"
model_spec = importlib.util.spec_from_file_location("my_model", model_file)
model_module = importlib.util.module_from_spec(model_spec)
model_spec.loader.exec_module(model_module)
ResNet50BiLSTM = model_module.ResNet50BiLSTM

# ----------------------------
# Device
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# ----------------------------
# Paths
# ----------------------------
BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
BASE_WORK = "/kaggle/working/FER_Project"

TRAIN_CSV = f"{BASE_INPUT}/train_multilabel.csv"
VAL_CSV = f"{BASE_INPUT}/val_multilabel.csv"
FRAMES_ROOT = f"{BASE_INPUT}/frames/frames"

CHECKPOINT_DIR = Path(f"{BASE_WORK}/checkpoints/exp4")
LOG_DIR = Path(f"{BASE_WORK}/logs")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

print("FRAMES_ROOT:", FRAMES_ROOT)
print("TRAIN_CSV exists:", Path(TRAIN_CSV).exists())
print("VAL_CSV exists:", Path(VAL_CSV).exists())
print("CHECKPOINT_DIR:", CHECKPOINT_DIR)

# save code snapshot for reproducibility
shutil.copy(dataset_file, CHECKPOINT_DIR / "dataset_used.py")
shutil.copy(model_file, CHECKPOINT_DIR / "model_used.py")
shutil.copy(__file__, CHECKPOINT_DIR / "train_used.py")

# ----------------------------
# Settings
# ----------------------------
IMAGE_SIZE = 224
NUM_FRAMES = 16
BATCH_SIZE = 4
NUM_EPOCHS = 5
LEARNING_RATE = 1e-4
NUM_WORKERS = 0

# ----------------------------
# Data
# ----------------------------
train_dataset = DAISEEMultilabelDataset(
    csv_path=TRAIN_CSV,
    frames_root=FRAMES_ROOT,
    image_size=IMAGE_SIZE,
    num_frames=NUM_FRAMES,
    train=True
)

val_dataset = DAISEEMultilabelDataset(
    csv_path=VAL_CSV,
    frames_root=FRAMES_ROOT,
    image_size=IMAGE_SIZE,
    num_frames=NUM_FRAMES,
    train=False
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=torch.cuda.is_available()
)

# ----------------------------
# Model
# ----------------------------
model = ResNet50BiLSTM(num_classes=4, pretrained=True).to(device)

pos_weights = torch.tensor([3.3596, 0.0483, 9.7807, 21.8974], dtype=torch.float32).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ----------------------------
# Validation
# ----------------------------
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    total_correct_labels = 0
    total_labels = 0

    with torch.no_grad():
        for batch in loader:
            frames = batch["frames"].to(device)
            labels = batch["labels"].to(device)

            logits = model(frames)
            loss = criterion(logits, labels)

            total_loss += loss.item() * frames.size(0)
            total_samples += frames.size(0)

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()

            total_correct_labels += (preds == labels).sum().item()
            total_labels += labels.numel()

    avg_loss = total_loss / total_samples
    label_accuracy = total_correct_labels / total_labels
    return avg_loss, label_accuracy

# ----------------------------
# Train loop
# ----------------------------
best_val_loss = float("inf")
metrics_path = LOG_DIR / "exp4_metrics.txt"

with open(metrics_path, "w") as log_file:
    for epoch in range(NUM_EPOCHS):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for batch in train_loader:
            frames = batch["frames"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            logits = model(frames)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * frames.size(0)
            total_samples += frames.size(0)

        train_loss = running_loss / total_samples
        val_loss, val_label_acc = evaluate(model, val_loader, criterion, device)

        msg = (
            f"Epoch [{epoch+1}/{NUM_EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Label Acc: {val_label_acc:.4f}"
        )

        print(msg)
        log_file.write(msg + "\n")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = CHECKPOINT_DIR / "best_model.pt"
            torch.save(model.state_dict(), checkpoint_path)
            print(f"Saved best model to: {checkpoint_path}")
            log_file.write(f"Saved best model to: {checkpoint_path}\n")
