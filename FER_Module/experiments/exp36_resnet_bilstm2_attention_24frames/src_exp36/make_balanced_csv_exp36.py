
import pandas as pd
from pathlib import Path

BASE_INPUT = "/kaggle/input/datasets/mayaahmedd59/daisee-farmes"
TRAIN_CSV = f"{BASE_INPUT}/train_singlelabel_all.csv"

OUT_DIR = Path("/kaggle/working/FER_Project/processed_exp36")
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_CSV = OUT_DIR / "train_singlelabel_exp36_balanced.csv"

CLASS_NAMES = ["Boredom", "Engagement", "Confusion", "Frustration"]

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

    parts = []

    for label, multiplier in MULTIPLIERS.items():
        part = df[df["Label"] == label].copy()
        duplicated = pd.concat([part] * multiplier, ignore_index=True)
        parts.append(duplicated)

        print(f"Class {label} ({CLASS_NAMES[label]}): {len(part)} -> {len(duplicated)}")

    balanced_df = pd.concat(parts, ignore_index=True)
    balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

    balanced_df.to_csv(OUT_CSV, index=False)

    print("\nBalanced class counts:")
    print(balanced_df["Label"].value_counts().sort_index())

    print("\nSaved:")
    print(OUT_CSV)


if __name__ == "__main__":
    main()
