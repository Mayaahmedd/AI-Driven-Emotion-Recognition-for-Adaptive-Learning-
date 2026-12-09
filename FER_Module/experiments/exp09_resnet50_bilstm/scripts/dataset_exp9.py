from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms


class DAISEEMultilabelDataset(Dataset):
    def __init__(self, csv_path, frames_root, image_size=224, num_frames=16, train=False):
        df = pd.read_csv(csv_path)

        if train:
            # keep all minority-containing samples
            minority_mask = (
                (df["Boredom"] == 1) |
                (df["Confusion"] == 1) |
                (df["Frustration"] == 1)
            )

            minority_df = df[minority_mask].copy()

            # engagement-only dominant samples: 0100
            engagement_only_mask = (
                (df["Boredom"] == 0) &
                (df["Engagement"] == 1) &
                (df["Confusion"] == 0) &
                (df["Frustration"] == 0)
            )

            engagement_only_df = df[engagement_only_mask].copy()

            # keep only 35% of engagement-only samples
            engagement_only_df = engagement_only_df.sample(frac=0.35, random_state=42)

            # keep also the rest that are not pure engagement-only and not already in minority_df
            other_mask = ~engagement_only_mask & ~minority_mask
            other_df = df[other_mask].copy()

            df = pd.concat([minority_df, engagement_only_df, other_df], ignore_index=True)
            df = df.sample(frac=1.0, random_state=42).reset_index(drop=True)

        self.data = df
        self.frames_root = Path(frames_root)
        self.image_size = image_size
        self.num_frames = num_frames
        self.train = train

        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        clip_id = str(row["ClipID"])
        clip_folder_name = Path(clip_id).stem
        clip_folder = self.frames_root / clip_folder_name

        if not clip_folder.exists():
            raise ValueError(f"Clip folder does not exist for clip: {clip_id} | looked in: {clip_folder}")

        frame_paths = sorted([
            p for p in clip_folder.iterdir()
            if p.is_file() and p.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])

        if len(frame_paths) == 0:
            raise ValueError(f"No frames found for clip: {clip_id} | looked in: {clip_folder}")

        if len(frame_paths) >= self.num_frames:
            indices = torch.linspace(0, len(frame_paths) - 1, steps=self.num_frames).long()
            selected_paths = [frame_paths[i] for i in indices]
        else:
            selected_paths = frame_paths[:]
            while len(selected_paths) < self.num_frames:
                selected_paths.append(frame_paths[-1])

        frames = []
        for frame_path in selected_paths:
            image = Image.open(frame_path).convert("RGB")
            image = self.transform(image)
            frames.append(image)

        frames = torch.stack(frames)

        labels = torch.tensor([
            row["Boredom"],
            row["Engagement"],
            row["Confusion"],
            row["Frustration"]
        ], dtype=torch.float32)

        return {
            "clip_id": clip_id,
            "frames": frames,
            "labels": labels
        }
