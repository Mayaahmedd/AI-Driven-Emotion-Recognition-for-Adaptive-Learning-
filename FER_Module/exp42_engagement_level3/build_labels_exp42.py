"""Build exp42 multi-label CSVs from the official DAiSEE label files.

Identical to the exp38 labels except Engagement: positive only at the
highest intensity (level 3). Under the {0,1}->0 / {2,3}->1 rule, 95% of
test clips are 'engaged', so a constant classifier matches any model.
Boredom, Confusion and Frustration keep the {2,3}->1 rule.

Run from the repository root:
    python FER_Module/exp42_engagement_level3/build_labels_exp42.py
"""
from pathlib import Path
import pandas as pd

META = Path("FER_Module/data/metadata")
OUT = Path("FER_Module/exp42_engagement_level3/labels")
SPLITS = {"train": "TrainLabels.csv", "val": "ValidationLabels.csv", "test": "TestLabels.csv"}
COLS = ["Boredom", "Engagement", "Confusion", "Frustration"]

OUT.mkdir(parents=True, exist_ok=True)
for split, fname in SPLITS.items():
    df = pd.read_csv(META / fname)
    df.columns = df.columns.str.strip()
    out = df[["ClipID"]].copy()
    for c in COLS:
        out[c] = (df[c] >= 3).astype(int) if c == "Engagement" else (df[c] >= 2).astype(int)
    out.to_csv(OUT / f"{split}_multilabel_exp42.csv", index=False)
    print(split, len(out), out[COLS].sum().to_dict())
