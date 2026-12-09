
import json
from pathlib import Path

import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score, classification_report

from config import (
    BATCH_SIZE, NUM_WORKERS, IMAGE_SIZE,
    HIDDEN_SIZE, DROPOUT, NUM_LABELS,
    FRAMES_ROOT, TEST_CSV,
    get_variant_name, get_checkpoint_dir,
)
from dataset import DAiSEEMultilabelDataset, LABEL_COLS
from model import AblationModel

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def main():
    variant = get_variant_name()
    checkpoint_dir = get_checkpoint_dir()
    ckpt_path = f"{checkpoint_dir}/best_model.pt"

    print("=" * 60)
    print(f"EVALUATING VARIANT: {variant}")
    print("=" * 60)
    print("Using device:", DEVICE)
    print("Checkpoint:", ckpt_path)

    ckpt = torch.load(ckpt_path, map_location=DEVICE)

    num_frames = ckpt.get("num_frames", 24)
    image_size = ckpt.get("image_size", 224)
    thresholds = ckpt.get("thresholds", [0.5, 0.5, 0.5, 0.5])
    use_se = ckpt.get("use_se", True)
    use_temporal_attention = ckpt.get("use_temporal_attention", True)
    bilstm_layers = ckpt.get("bilstm_layers", 2)
    hidden_size = ckpt.get("hidden_size", HIDDEN_SIZE)

    print(f"Loaded config: SE={use_se}, Attn={use_temporal_attention}, "
          f"LSTM layers={bilstm_layers}, frames={num_frames}")
    print("Using thresholds:", thresholds)

    test_ds = DAiSEEMultilabelDataset(
        TEST_CSV,
        FRAMES_ROOT,
        num_frames=num_frames,
        image_size=image_size,
        train=False
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    model = AblationModel(
        num_labels=NUM_LABELS,
        pretrained=False,
        hidden_size=hidden_size,
        num_layers=bilstm_layers,
        dropout=DROPOUT,
        freeze_backbone=False,
        use_se=use_se,
        use_temporal_attention=use_temporal_attention,
    ).to(DEVICE)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    all_probs = []
    all_labels = []
    all_clip_ids = []

    for batch in tqdm(test_loader, desc="Testing"):
        x = batch["frames"].to(DEVICE)
        y = batch["labels"].to(DEVICE)

        logits = model(x)
        probs = torch.sigmoid(logits)

        all_probs.append(probs.cpu().numpy())
        all_labels.append(y.cpu().numpy())
        all_clip_ids.extend(batch["clip_id"])

    all_probs = np.concatenate(all_probs, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    thresholds_np = np.array(thresholds).reshape(1, -1)
    preds = (all_probs >= thresholds_np).astype(int)

    label_acc = (preds == all_labels).mean(axis=0)

    exact_match = accuracy_score(all_labels, preds)
    macro_f1 = f1_score(all_labels, preds, average="macro", zero_division=0)
    micro_f1 = f1_score(all_labels, preds, average="micro", zero_division=0)
    samples_f1 = f1_score(all_labels, preds, average="samples", zero_division=0)
    weighted_f1 = f1_score(all_labels, preds, average="weighted", zero_division=0)

    report = classification_report(
        all_labels,
        preds,
        target_names=LABEL_COLS,
        output_dict=True,
        zero_division=0
    )

    final_report = {
        "variant": variant,
        "use_se": use_se,
        "use_temporal_attention": use_temporal_attention,
        "bilstm_layers": bilstm_layers,
        "sequence_length": num_frames,
        "thresholds": {LABEL_COLS[i]: float(thresholds[i]) for i in range(len(LABEL_COLS))},
        "exact_match_accuracy": float(exact_match),
        "per_label_accuracy": {LABEL_COLS[i]: float(label_acc[i]) for i in range(len(LABEL_COLS))},
        "macro_f1": float(macro_f1),
        "micro_f1": float(micro_f1),
        "samples_f1": float(samples_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": report,
        "label_cols": LABEL_COLS
    }

    print(f"\n===== {variant} TEST RESULTS =====")
    print("Exact Match Accuracy:", exact_match)
    print("Per-label Accuracy:", final_report["per_label_accuracy"])
    print("Macro F1:", macro_f1)
    print("Micro F1:", micro_f1)
    print("Samples F1:", samples_f1)
    print("Weighted F1:", weighted_f1)
    print("Thresholds:", final_report["thresholds"])

    print("\nClassification report:")
    print(classification_report(all_labels, preds, target_names=LABEL_COLS, zero_division=0))

    with open(f"{checkpoint_dir}/test_report.json", "w") as f:
        json.dump(final_report, f, indent=2)

    with open(f"{checkpoint_dir}/test_report.txt", "w") as f:
        f.write(f"Ablation Variant: {variant}\n")
        f.write(f"SE={use_se}, Attn={use_temporal_attention}, LSTM={bilstm_layers}, Frames={num_frames}\n")
        f.write("=" * 80 + "\n")
        f.write(f"Exact Match Accuracy: {exact_match:.6f}\n")
        f.write(f"Macro F1: {macro_f1:.6f}\n")
        f.write(f"Micro F1: {micro_f1:.6f}\n")
        f.write(f"Samples F1: {samples_f1:.6f}\n")
        f.write(f"Weighted F1: {weighted_f1:.6f}\n")
        f.write(f"Thresholds: {final_report['thresholds']}\n\n")
        f.write(classification_report(all_labels, preds, target_names=LABEL_COLS, zero_division=0))

    pred_df = pd.DataFrame({
        "ClipID": all_clip_ids
    })

    for i, name in enumerate(LABEL_COLS):
        pred_df[f"true_{name}"] = all_labels[:, i].astype(int)
        pred_df[f"pred_{name}"] = preds[:, i].astype(int)
        pred_df[f"prob_{name}"] = all_probs[:, i]

    pred_df.to_csv(f"{checkpoint_dir}/test_predictions.csv", index=False)

    print("\nSaved:")
    print(f"  {checkpoint_dir}/test_report.json")
    print(f"  {checkpoint_dir}/test_report.txt")
    print(f"  {checkpoint_dir}/test_predictions.csv")


if __name__ == "__main__":
    main()
