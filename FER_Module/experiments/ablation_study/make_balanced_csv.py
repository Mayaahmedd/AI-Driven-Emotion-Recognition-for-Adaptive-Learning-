
import pandas as pd
from config import TRAIN_CSV_RAW, get_processed_dir, get_train_csv

LABEL_COLS = ["Boredom", "Engagement", "Confusion", "Frustration"]

MULTIPLIERS = {
    "Engagement": 1,
    "Boredom": 2,
    "Confusion": 3,
    "Frustration": 4,
    "None": 1,
}


def dominant_group(row):
    if row["Frustration"] == 1:
        return "Frustration"
    if row["Confusion"] == 1:
        return "Confusion"
    if row["Boredom"] == 1:
        return "Boredom"
    if row["Engagement"] == 1:
        return "Engagement"
    return "None"


def main():
    df = pd.read_csv(TRAIN_CSV_RAW)

    print("Original multilabel positive counts:")
    print(df[LABEL_COLS].sum())

    df["group"] = df.apply(dominant_group, axis=1)

    print("\nOriginal group counts:")
    print(df["group"].value_counts())

    parts = []

    for group, multiplier in MULTIPLIERS.items():
        part = df[df["group"] == group].copy()

        if len(part) == 0:
            continue

        duplicated = pd.concat([part] * multiplier, ignore_index=True)
        parts.append(duplicated)

        print(f"{group}: {len(part)} -> {len(duplicated)}")

    balanced = pd.concat(parts, ignore_index=True)
    balanced = balanced.sample(frac=1, random_state=42).reset_index(drop=True)
    balanced = balanced.drop(columns=["group"])

    out_path = get_train_csv()
    balanced.to_csv(out_path, index=False)

    print("\nBalanced multilabel positive counts:")
    print(balanced[LABEL_COLS].sum())

    print("\nSaved:", out_path)


if __name__ == "__main__":
    main()
