import os
import random
from typing import List

import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image

import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode


class DAISEEMultilabelDataset(Dataset):
    LABEL_COLUMNS = ["Boredom", "Engagement", "Confusion", "Frustration"]

    def __init__(
        self,
        csv_path,
        frames_root,
        image_size=224,
        num_frames=24,
        train=False,
    ):
        self.csv_path = csv_path
        self.frames_root = frames_root
        self.image_size = image_size
        self.num_frames = num_frames
        self.train = train

        self.df = pd.read_csv(csv_path)

        required_cols = ["ClipID"] + self.LABEL_COLUMNS
        missing = [c for c in required_cols if c not in self.df.columns]
        if missing:
            raise ValueError(f"Missing columns in CSV: {missing}")

        existing_folders = {}
        if os.path.isdir(self.frames_root):
            for folder_name in os.listdir(self.frames_root):
                folder_path = os.path.join(self.frames_root, folder_name)
                if os.path.isdir(folder_path):
                    existing_folders[folder_name] = folder_path

        self.samples = []
        skipped = 0

        for _, row in self.df.iterrows():
            raw_clip_id = str(row["ClipID"]).strip()
            labels = [int(row[c]) for c in self.LABEL_COLUMNS]

            candidates = [
                raw_clip_id,
                os.path.splitext(raw_clip_id)[0],
                raw_clip_id.replace(".mp4", ""),
                raw_clip_id.replace(".avi", ""),
                raw_clip_id.replace(".MP4", ""),
                raw_clip_id.replace(".AVI", ""),
            ]

            clip_dir = None
            resolved_clip_id = None

            for cand in candidates:
                cand = cand.strip()
                if cand in existing_folders:
                    clip_dir = existing_folders[cand]
                    resolved_clip_id = cand
                    break

            if clip_dir is None:
                skipped += 1
                continue

            frame_files = sorted([
                f for f in os.listdir(clip_dir)
                if f.lower().endswith((".jpg", ".jpeg", ".png"))
            ])

            if len(frame_files) == 0:
                skipped += 1
                continue

            self.samples.append({
                "clip_id": resolved_clip_id,
                "clip_dir": clip_dir,
                "frame_files": frame_files,
                "labels": labels,
            })

        print(f"[Dataset] CSV rows: {len(self.df)}")
        print(f"[Dataset] Valid clips loaded: {len(self.samples)}")
        print(f"[Dataset] Skipped rows: {skipped}")

        if len(self.samples) == 0:
            raise RuntimeError(f"No valid samples found for: {csv_path}")

    def __len__(self):
        return len(self.samples)

    def get_labels(self, idx):
        return self.samples[idx]["labels"]

    def _sample_frame_indices(self, n_frames: int) -> List[int]:
        if n_frames >= self.num_frames:
            indices = torch.linspace(0, n_frames - 1, steps=self.num_frames).long().tolist()
        else:
            indices = list(range(n_frames))
            while len(indices) < self.num_frames:
                indices.append(n_frames - 1)
        return indices

    def _get_aug_strength(self, labels: List[int]) -> str:
        boredom, engagement, confusion, frustration = labels

        if confusion == 1 or frustration == 1:
            return "strong"
        elif boredom == 1:
            return "mild"
        else:
            return "light"

    def _sample_clip_aug_params(self, strength: str):
        params = {
            "do_hflip": False,
            "angle": 0.0,
            "brightness": 1.0,
            "contrast": 1.0,
            "crop_scale": 1.0,
            "blur_sigma": 0.0,
        }

        if not self.train:
            return params

        if strength == "light":
            params["do_hflip"] = random.random() < 0.15

        elif strength == "mild":
            params["do_hflip"] = random.random() < 0.40
            params["angle"] = random.uniform(-6, 6)
            params["brightness"] = random.uniform(0.90, 1.10)
            params["contrast"] = random.uniform(0.90, 1.10)
            params["crop_scale"] = random.uniform(0.92, 1.00)

        elif strength == "strong":
            params["do_hflip"] = random.random() < 0.50
            params["angle"] = random.uniform(-8, 8)
            params["brightness"] = random.uniform(0.85, 1.15)
            params["contrast"] = random.uniform(0.85, 1.15)
            params["crop_scale"] = random.uniform(0.88, 1.00)
            params["blur_sigma"] = random.uniform(0.0, 0.4) if random.random() < 0.25 else 0.0

        return params

    def _apply_clip_consistent_transform(self, img: Image.Image, params):
        resize_size = int(self.image_size * 1.10)
        img = TF.resize(img, [resize_size, resize_size], interpolation=InterpolationMode.BILINEAR)

        crop_size = int(resize_size * params["crop_scale"])
        crop_size = max(crop_size, self.image_size)

        max_offset = max(resize_size - crop_size, 0)
        left = max_offset // 2 if max_offset > 0 else 0
        top = max_offset // 2 if max_offset > 0 else 0

        img = TF.crop(img, top, left, crop_size, crop_size)

        if abs(params["angle"]) > 1e-6:
            img = TF.rotate(img, params["angle"], interpolation=InterpolationMode.BILINEAR)

        if params["do_hflip"]:
            img = TF.hflip(img)

        if abs(params["brightness"] - 1.0) > 1e-6:
            img = TF.adjust_brightness(img, params["brightness"])

        if abs(params["contrast"] - 1.0) > 1e-6:
            img = TF.adjust_contrast(img, params["contrast"])

        if params["blur_sigma"] > 0:
            img = TF.gaussian_blur(img, kernel_size=3, sigma=params["blur_sigma"])

        img = TF.resize(img, [self.image_size, self.image_size], interpolation=InterpolationMode.BILINEAR)
        img = TF.to_tensor(img)
        img = TF.normalize(
            img,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        return img

    def _apply_eval_transform(self, img: Image.Image):
        img = TF.resize(img, [self.image_size, self.image_size], interpolation=InterpolationMode.BILINEAR)
        img = TF.to_tensor(img)
        img = TF.normalize(
            img,
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        return img

    def __getitem__(self, idx):
        sample = self.samples[idx]
        clip_id = sample["clip_id"]
        clip_dir = sample["clip_dir"]
        frame_files = sample["frame_files"]
        labels = sample["labels"]

        indices = self._sample_frame_indices(len(frame_files))

        aug_params = None
        if self.train:
            strength = self._get_aug_strength(labels)
            aug_params = self._sample_clip_aug_params(strength)

        frames = []
        for i in indices:
            frame_name = frame_files[i]
            frame_path = os.path.join(clip_dir, frame_name)

            img = Image.open(frame_path).convert("RGB")

            if self.train:
                img = self._apply_clip_consistent_transform(img, aug_params)
            else:
                img = self._apply_eval_transform(img)

            frames.append(img)

        frames_tensor = torch.stack(frames, dim=0)  # [T, 3, H, W]
        labels_tensor = torch.tensor(labels, dtype=torch.float32)

        return clip_id, frames_tensor, labels_tensor
