
import os
import cv2
import json
import torch
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import torchvision.models as models
import torchvision.transforms as transforms


BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
FRAMES_ROOT = Path(f"{BASE_INPUT}/frames/frames")

TRAIN_CSV = f"{BASE_INPUT}/train_singlelabel_all.csv"
VAL_CSV = f"{BASE_INPUT}/val_singlelabel_all.csv"
TEST_CSV = f"{BASE_INPUT}/test_singlelabel_all.csv"

OUT_DIR = Path("/kaggle/working/FER_Project/processed_resnet_svm")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Boredom", "Engagement", "Confusion", "Frustration"]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

NUM_FRAMES = 16
IMAGE_SIZE = 224
BATCH_SIZE = 32


def build_resnet50_feature_extractor():
    weights = models.ResNet50_Weights.DEFAULT
    model = models.resnet50(weights=weights)

    # Remove final classification layer
    feature_extractor = torch.nn.Sequential(*list(model.children())[:-1])
    feature_extractor.eval()
    feature_extractor.to(DEVICE)

    return feature_extractor


transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def find_clip_dir(clip_id):
    clip_id = str(clip_id)
    clip_stem = Path(clip_id).stem

    candidates = [
        FRAMES_ROOT / clip_id,
        FRAMES_ROOT / clip_stem,
    ]

    for c in candidates:
        if c.exists() and c.is_dir():
            return c

    matches = [m for m in FRAMES_ROOT.rglob(clip_stem) if m.is_dir()]
    if matches:
        return matches[0]

    raise FileNotFoundError(f"Could not find frames folder for ClipID={clip_id}")


def load_clip_frames(clip_id):
    clip_dir = find_clip_dir(clip_id)

    frame_paths = sorted(
        list(clip_dir.glob("*.jpg")) +
        list(clip_dir.glob("*.png")) +
        list(clip_dir.glob("*.jpeg"))
    )

    if len(frame_paths) == 0:
        raise FileNotFoundError(f"No frames found in {clip_dir}")

    indices = np.linspace(0, len(frame_paths) - 1, NUM_FRAMES).astype(int)

    frames = []

    for idx in indices:
        img = cv2.imread(str(frame_paths[idx]))

        if img is None:
            img = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        img = transform(img)
        frames.append(img)

    frames = torch.stack(frames)

    return frames


@torch.no_grad()
def extract_clip_feature(model, clip_id):
    frames = load_clip_frames(clip_id)
    frames = frames.to(DEVICE)

    features = []

    for i in range(0, len(frames), BATCH_SIZE):
        batch = frames[i:i+BATCH_SIZE]

        feat = model(batch)          # [B, 2048, 1, 1]
        feat = feat.flatten(1)       # [B, 2048]

        features.append(feat.cpu().numpy())

    features = np.concatenate(features, axis=0)

    # Average frame features into one video-level feature
    video_feature = features.mean(axis=0)

    return video_feature.astype(np.float32)


def process_split(model, csv_path, split_name):
    df = pd.read_csv(csv_path)

    X = []
    y = []
    clip_ids = []

    print(f"\nProcessing {split_name} split...")
    print("CSV:", csv_path)
    print("Rows:", len(df))

    for _, row in tqdm(df.iterrows(), total=len(df)):
        clip_id = row["ClipID"]
        label = int(row["Label"])

        try:
            feat = extract_clip_feature(model, clip_id)
            X.append(feat)
            y.append(label)
            clip_ids.append(str(clip_id))
        except Exception as e:
            print(f"Skipping {clip_id}: {e}")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    np.save(OUT_DIR / f"X_{split_name}.npy", X)
    np.save(OUT_DIR / f"y_{split_name}.npy", y)

    pd.DataFrame({
        "ClipID": clip_ids,
        "Label": y
    }).to_csv(OUT_DIR / f"{split_name}_metadata.csv", index=False)

    print(f"\nSaved {split_name}:")
    print("X shape:", X.shape)
    print("y shape:", y.shape)


def main():
    print("Using device:", DEVICE)
    print("Frames root:", FRAMES_ROOT)

    model = build_resnet50_feature_extractor()

    process_split(model, TRAIN_CSV, "train")
    process_split(model, VAL_CSV, "val")
    process_split(model, TEST_CSV, "test")

    config = {
        "experiment": "Hybrid ResNet50 Features + SVM",
        "feature_extractor": "ImageNet pretrained ResNet50 without final FC layer",
        "classifier": "SVM",
        "num_frames": NUM_FRAMES,
        "image_size": IMAGE_SIZE,
        "feature_dim": 2048,
        "aggregation": "mean pooling across sampled frames",
        "class_names": CLASS_NAMES,
    }

    with open(OUT_DIR / "feature_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\nFeature extraction complete.")


if __name__ == "__main__":
    main()
