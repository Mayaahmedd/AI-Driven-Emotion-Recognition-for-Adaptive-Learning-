
"""
Automated ablation study runner.
Trains and evaluates all variants sequentially by patching config at runtime.

Usage on Kaggle:
    python run_ablation.py              # Run all variants (A1-A6)
    python run_ablation.py A1 A3        # Run specific variants
    python run_ablation.py --eval-only  # Evaluate only (skip training)
"""

import sys
import json
import importlib
from pathlib import Path

VARIANTS = {
    "A1": {
        "name": "ResNet50 + BiLSTM (no SE, no Attn)",
        "USE_SE": False,
        "USE_TEMPORAL_ATTENTION": False,
        "BILSTM_LAYERS": 2,
        "SEQUENCE_LENGTH": 24,
    },
    "A2": {
        "name": "ResNet50 + SE + BiLSTM (no Attn)",
        "USE_SE": True,
        "USE_TEMPORAL_ATTENTION": False,
        "BILSTM_LAYERS": 2,
        "SEQUENCE_LENGTH": 24,
    },
    "A3": {
        "name": "ResNet50 + BiLSTM + Attn (no SE)",
        "USE_SE": False,
        "USE_TEMPORAL_ATTENTION": True,
        "BILSTM_LAYERS": 2,
        "SEQUENCE_LENGTH": 24,
    },
    "A4": {
        "name": "Full Model (ResNet50 + SE + BiLSTM + Attn)",
        "USE_SE": True,
        "USE_TEMPORAL_ATTENTION": True,
        "BILSTM_LAYERS": 2,
        "SEQUENCE_LENGTH": 24,
    },
    "A5": {
        "name": "Full Model, 1-layer BiLSTM",
        "USE_SE": True,
        "USE_TEMPORAL_ATTENTION": True,
        "BILSTM_LAYERS": 1,
        "SEQUENCE_LENGTH": 24,
    },
    "A6": {
        "name": "Full Model, 16 frames",
        "USE_SE": True,
        "USE_TEMPORAL_ATTENTION": True,
        "BILSTM_LAYERS": 2,
        "SEQUENCE_LENGTH": 16,
    },
}


def patch_config(variant_cfg):
    import config
    config.USE_SE = variant_cfg["USE_SE"]
    config.USE_TEMPORAL_ATTENTION = variant_cfg["USE_TEMPORAL_ATTENTION"]
    config.BILSTM_LAYERS = variant_cfg["BILSTM_LAYERS"]
    config.SEQUENCE_LENGTH = variant_cfg["SEQUENCE_LENGTH"]


def run_variant(variant_id, eval_only=False):
    cfg = VARIANTS[variant_id]
    print("\n" + "=" * 70)
    print(f"  VARIANT {variant_id}: {cfg['name']}")
    print(f"  SE={cfg['USE_SE']}  Attn={cfg['USE_TEMPORAL_ATTENTION']}  "
          f"LSTM={cfg['BILSTM_LAYERS']}  Frames={cfg['SEQUENCE_LENGTH']}")
    print("=" * 70)

    patch_config(cfg)

    import config
    importlib.reload(config)
    patch_config(cfg)

    if not eval_only:
        import make_balanced_csv
        importlib.reload(make_balanced_csv)

        import os
        if not os.path.exists(config.get_train_csv()):
            make_balanced_csv.main()

        import train
        importlib.reload(train)
        train.main()

    import evaluate
    importlib.reload(evaluate)
    evaluate.main()


def collect_summary():
    import config
    results = []
    base_dir = Path(config.WORKING_DIR) / "checkpoints"

    if not base_dir.exists():
        return

    for variant_dir in sorted(base_dir.iterdir()):
        report_path = variant_dir / "test_report.json"
        if report_path.exists():
            with open(report_path) as f:
                report = json.load(f)
            results.append({
                "variant": report.get("variant", variant_dir.name),
                "macro_f1": report["macro_f1"],
                "micro_f1": report["micro_f1"],
                "samples_f1": report["samples_f1"],
                "weighted_f1": report["weighted_f1"],
                "exact_match_accuracy": report["exact_match_accuracy"],
            })

    if results:
        print("\n" + "=" * 80)
        print("  ABLATION STUDY SUMMARY")
        print("=" * 80)
        print(f"{'Variant':<35} {'Macro F1':>10} {'Micro F1':>10} {'Weighted F1':>12} {'Exact Match':>12}")
        print("-" * 80)
        for r in results:
            print(f"{r['variant']:<35} {r['macro_f1']:>10.4f} {r['micro_f1']:>10.4f} "
                  f"{r['weighted_f1']:>12.4f} {r['exact_match_accuracy']:>12.4f}")

        summary_path = base_dir.parent / "ablation_summary.json"
        with open(summary_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved summary to: {summary_path}")


def main():
    args = sys.argv[1:]
    eval_only = "--eval-only" in args
    args = [a for a in args if not a.startswith("--")]

    if args:
        to_run = [a.upper() for a in args if a.upper() in VARIANTS]
    else:
        to_run = list(VARIANTS.keys())

    print(f"Running variants: {to_run}")
    if eval_only:
        print("(eval-only mode)")

    for variant_id in to_run:
        run_variant(variant_id, eval_only=eval_only)

    collect_summary()


if __name__ == "__main__":
    main()
