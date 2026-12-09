from pathlib import Path
import cv2
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset

CLASS_NAMES = ["Boredom", "Engagement", "Confusion", "Frustration"]

class DAiSEESingleLabelDataset(Dataset):
    def __init__(self, csv_path, frames_root, num_frames=16, image_size=224, train=True):
        self.df = pd.read_csv(csv_path)
        self.frames_root = Path(frames_root)
        self.num_frames = num_frames
        self.image_size = image_size
        self.train = train

    def __len__(self):
        return len(self.df)

    def _find_clip_dir(self, clip_id):
        clip_id = str(clip_id)
        stem = Path(clip_id).stem

        for c in [self.frames_root / clip_id, self.frames_root / stem]:
            if c.exists():
                return c

        matches = list(self.frames_root.rglob(stem))
        if matches:
            return matches[0]

        raise FileNotFoundError(clip_id)

    def _augment(self, img):
        if np.random.rand() < 0.5:
            img = cv2.flip(img, 1)

        if np.random.rand() < 0.4:
            alpha = np.random.uniform(0.9, 1.1)
            beta = np.random.uniform(-10, 10)
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        if np.random.rand() < 0.25:
            h, w = img.shape[:2]
            angle = np.random.uniform(-6, 6)
            M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1.0)
            img = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        return img

    def _load_frames(self, clip_dir):
        frame_paths = sorted(list(clip_dir.glob("*.jpg")) +
                             list(clip_dir.glob("*.png")) +
                             list(clip_dir.glob("*.jpeg")))

        total = len(frame_paths)
        idxs = np.linspace(0, total - 1, self.num_frames).astype(int)

        frames = []

        for i in idxs:
            img = cv2.imread(str(frame_paths[i]))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (self.image_size, self.image_size))

            if self.train:
                img = self._augment(img)

            img = img.astype(np.float32) / 255.0

            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

            img = (img - mean) / std

            frames.append(img)

        frames = np.stack(frames)
        frames = torch.tensor(frames).permute(0,3,1,2).float()
        return frames

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        clip_id = row["ClipID"]
        label = int(row["Label"])

        frames = self._load_frames(self._find_clip_dir(clip_id))

        return {
            "frames": frames,
            "label": torch.tensor(label, dtype=torch.long),
            "clip_id": str(clip_id)
        }
