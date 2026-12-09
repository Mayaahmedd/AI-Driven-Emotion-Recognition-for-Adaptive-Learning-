import os
from pathlib import Path

import cv2
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset


LABEL_COLS = ["Boredom", "Engagement", "Confusion", "Frustration"]


class DAiSEEMultiLabelDataset(Dataset):
    def __init__(self, csv_path, frames_root, num_frames=16, image_size=112, train=True):
        self.df = pd.read_csv(csv_path)
        self.frames_root = Path(frames_root)
        self.num_frames = num_frames
        self.image_size = image_size
        self.train = train

        assert "ClipID" in self.df.columns, "CSV must contain ClipID column"
        for col in LABEL_COLS:
            assert col in self.df.columns, f"Missing label column: {col}"

    def __len__(self):
        return len(self.df)

    def _find_clip_dir(self, clip_id):
        clip_id = str(clip_id)
        clip_stem = Path(clip_id).stem  # removes .avi / .mp4

        candidates = [
            self.frames_root / clip_id,
            self.frames_root / clip_stem,

            self.frames_root / "Train" / clip_id,
            self.frames_root / "Train" / clip_stem,
            self.frames_root / "Validation" / clip_id,
            self.frames_root / "Validation" / clip_stem,
            self.frames_root / "Test" / clip_id,
            self.frames_root / "Test" / clip_stem,

            self.frames_root / "train" / clip_id,
            self.frames_root / "train" / clip_stem,
            self.frames_root / "val" / clip_id,
            self.frames_root / "val" / clip_stem,
            self.frames_root / "test" / clip_id,
            self.frames_root / "test" / clip_stem,
        ]

        for c in candidates:
            if c.exists() and c.is_dir():
                return c

        matches = list(self.frames_root.rglob(clip_stem))
        matches = [m for m in matches if m.is_dir()]
        if matches:
            return matches[0]

        raise FileNotFoundError(f"Could not find frames folder for ClipID={clip_id}, stem={clip_stem}")

    def _load_frames(self, clip_dir):
        frame_paths = sorted(
            list(clip_dir.glob("*.jpg")) +
            list(clip_dir.glob("*.png")) +
            list(clip_dir.glob("*.jpeg"))
        )

        if len(frame_paths) == 0:
            raise FileNotFoundError(f"No frames found in {clip_dir}")

        total = len(frame_paths)
        indices = np.linspace(0, total - 1, self.num_frames).astype(int)

        frames = []
        for idx in indices:
            img = cv2.imread(str(frame_paths[idx]))
            if img is None:
                img = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (self.image_size, self.image_size))

            img = img.astype(np.float32) / 255.0

            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            img = (img - mean) / std

            frames.append(img)

        frames = np.stack(frames)
        frames = torch.tensor(frames).permute(3, 0, 1, 2).float()
        return frames

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        clip_id = row["ClipID"]

        clip_dir = self._find_clip_dir(clip_id)
        x = self._load_frames(clip_dir)

        y = torch.tensor(row[LABEL_COLS].values.astype(np.float32))

        return {
            "video": x,
            "labels": y,
            "clip_id": str(clip_id),
        }
