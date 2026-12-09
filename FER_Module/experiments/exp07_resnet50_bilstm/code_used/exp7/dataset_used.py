from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms


class DAISEEMultilabelDataset(Dataset):
    def __init__(self, csv_path, frames_root, image_size=224, num_frames=16, train=False):
        self.data = pd.read_csv(csv_path)
        self.frames_root = Path(frames_root)
        self.image_size = image_size
        self.num_frames = num_frames
        self.train = train

        self.base_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])

        self.aug_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(8),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.data)

    def should_augment(self, row):
        # Exp 7: target minority labels
        return (
            row["Frustration"] == 1 or
            row["Confusion"] == 1 or
            row["Boredom"] == 1
        )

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
            raise ValueError(
                f"No frames found for clip: {clip_id} | looked in: {clip_folder}"
            )

        if len(frame_paths) >= self.num_frames:
            indices = torch.linspace(0, len(frame_paths) - 1, steps=self.num_frames).long()
            selected_paths = [frame_paths[i] for i in indices]
        else:
            selected_paths = frame_paths[:]
            while len(selected_paths) < self.num_frames:
                selected_paths.append(frame_paths[-1])

        use_aug = self.train and self.should_augment(row)

        frames = []
        for frame_path in selected_paths:
            image = Image.open(frame_path).convert("RGB")
            if use_aug:
                image = self.aug_transform(image)
            else:
                image = self.base_transform(image)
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
