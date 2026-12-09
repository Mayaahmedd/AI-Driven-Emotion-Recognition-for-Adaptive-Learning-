import os
import pandas as pd
from pathlib import Path

BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
TRAIN_CSV = f"{BASE_INPUT}/train_singlelabel_all.csv"

BASE_WORK = "/kaggle/working/FER_Project"
OUT_DIR = f"{BASE_WORK}/processed_exp31"
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

OUT_CSV = f"{OUT_DIR}/train_singlelabel_exp31_balanced.csv"

CLASS_NAMES = ["Boredom", "Engagement", "Confusion", "Frustration"]

# Controlled oversampling
# 0 = Boredom, 1 = Engagement, 2 = Confusion, 3 = Frustration
MULTIPLIERS = {
    0: 2,
    1: 1,
    2: 3,
    3: 4,
}

def main():
    df = pd.read_csv(TRAIN_CSV)

    print("Original class counts:")
    print(df["Label"].value_counts().sort_index())

    balanced_parts = []

    for label, multiplier in MULTIPLIERS.items():
        part = df[df["Label"] == label].copy()

        if len(part) == 0:
            print(f"Warning: no samples for label {label}")
            continue

        duplicated = pd.concat([part] * multiplier, ignore_index=True)
        balanced_parts.append(duplicated)

        print(
            f"Class {label} ({CLASS_NAMES[label]}): "
            f"{len(part)} -> {len(duplicated)}"
        )

    balanced_df = pd.concat(balanced_parts, ignore_index=True)

    # shuffle rows
    balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

    balanced_df.to_csv(OUT_CSV, index=False)

    print("\nBalanced class counts:")
    print(balanced_df["Label"].value_counts().sort_index())

    print("\nSaved balanced CSV:")
    print(OUT_CSV)

if __name__ == "__main__":
    main()
