
import os
import cv2
import json
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

from skimage.feature import hog, local_binary_pattern


BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
FRAMES_ROOT = Path(f"{BASE_INPUT}/frames/frames")

TRAIN_CSV = f"{BASE_INPUT}/train_singlelabel_all.csv"
VAL_CSV = f"{BASE_INPUT}/val_singlelabel_all.csv"
TEST_CSV = f"{BASE_INPUT}/test_singlelabel_all.csv"

OUT_DIR = Path("/kaggle/working/FER_Project/processed_traditional_ml")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Boredom", "Engagement", "Confusion", "Frustration"]

NUM_FRAMES = 8
IMAGE_SIZE = 128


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


def extract_hog(gray):
    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    )
    return features.astype(np.float32)


def extract_lbp(gray):
    radius = 2
    n_points = 8 * radius

    lbp = local_binary_pattern(
        gray,
        P=n_points,
        R=radius,
        method="uniform"
    )

    n_bins = n_points + 2

    hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, n_bins + 1),
        range=(0, n_bins),
        density=True
    )

    return hist.astype(np.float32)


def extract_frame_features(frame_path):
    img = cv2.imread(str(frame_path))

    if img is None:
        gray = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    else:
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    hog_feat = extract_hog(gray)
    lbp_feat = extract_lbp(gray)

    return np.concatenate([hog_feat, lbp_feat])


def extract_clip_features(clip_id):
    clip_dir = find_clip_dir(clip_id)

    frame_paths = sorted(
        list(clip_dir.glob("*.jpg")) +
        list(clip_dir.glob("*.png")) +
        list(clip_dir.glob("*.jpeg"))
    )

    if len(frame_paths) == 0:
        raise FileNotFoundError(f"No frames found in {clip_dir}")

    indices = np.linspace(0, len(frame_paths) - 1, NUM_FRAMES).astype(int)

    clip_features = []

    for idx in indices:
        feat = extract_frame_features(frame_paths[idx])
        clip_features.append(feat)

    clip_features = np.stack(clip_features)

    # Average frame-level features to get one video-level feature vector
    video_feature = clip_features.mean(axis=0)

    return video_feature


def process_split(csv_path, split_name):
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
            feat = extract_clip_features(clip_id)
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

    print(f"Saved {split_name}:")
    print("X shape:", X.shape)
    print("y shape:", y.shape)


def main():
    process_split(TRAIN_CSV, "train")
    process_split(VAL_CSV, "val")
    process_split(TEST_CSV, "test")

    config = {
        "method": "Traditional ML baseline",
        "features": "HOG + LBP",
        "classifier": "SVM",
        "num_frames": NUM_FRAMES,
        "image_size": IMAGE_SIZE,
        "class_names": CLASS_NAMES,
        "note": "Frame-level HOG and LBP features are averaged across sampled frames to create one video-level feature vector."
    }

    with open(OUT_DIR / "feature_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\nFeature extraction complete.")


if __name__ == "__main__":
    main()
