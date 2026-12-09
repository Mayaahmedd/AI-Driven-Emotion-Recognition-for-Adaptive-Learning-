
import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


PROCESSED_DIR = Path("/kaggle/working/FER_Project/processed_resnet_svm")
CHECKPOINT_DIR = Path("/kaggle/working/FER_Project/checkpoints/resnet50_features_svm")

CLASS_NAMES = ["Boredom", "Engagement", "Confusion", "Frustration"]


def main():
    model_path = CHECKPOINT_DIR / "resnet50_svm_model.joblib"

    print("Loading model:")
    print(model_path)

    model = joblib.load(model_path)

    X_test = np.load(PROCESSED_DIR / "X_test.npy")
    y_test = np.load(PROCESSED_DIR / "y_test.npy")

    metadata = pd.read_csv(PROCESSED_DIR / "test_metadata.csv")

    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)

    acc = accuracy_score(y_test, preds)
    macro_f1 = f1_score(y_test, preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_test, preds, average="weighted", zero_division=0)

    report = classification_report(
        y_test,
        preds,
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True
    )

    cm = confusion_matrix(y_test, preds).tolist()

    final_report = {
        "model": "ResNet50 Features + SVM",
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": report,
        "confusion_matrix": cm,
        "class_names": CLASS_NAMES
    }

    print("\n===== RESNET50 FEATURES + SVM TEST RESULTS =====")
    print("Accuracy:", acc)
    print("Macro F1:", macro_f1)
    print("Weighted F1:", weighted_f1)

    print("\nClassification report:")
    print(classification_report(y_test, preds, target_names=CLASS_NAMES, zero_division=0))

    print("\nConfusion matrix:")
    print(np.array(cm))

    with open(CHECKPOINT_DIR / "test_report.json", "w") as f:
        json.dump(final_report, f, indent=2)

    with open(CHECKPOINT_DIR / "test_report.txt", "w") as f:
        f.write("Hybrid Baseline: ResNet50 Features + SVM\n")
        f.write("=" * 80 + "\n")
        f.write(f"Accuracy: {acc:.6f}\n")
        f.write(f"Macro F1: {macro_f1:.6f}\n")
        f.write(f"Weighted F1: {weighted_f1:.6f}\n\n")
        f.write(classification_report(y_test, preds, target_names=CLASS_NAMES, zero_division=0))
        f.write("\nConfusion matrix:\n")
        f.write(str(np.array(cm)))

    pred_df = metadata.copy()
    pred_df["true_label"] = y_test
    pred_df["pred_label"] = preds
    pred_df["true_name"] = [CLASS_NAMES[i] for i in y_test]
    pred_df["pred_name"] = [CLASS_NAMES[i] for i in preds]

    for i, name in enumerate(CLASS_NAMES):
        pred_df[f"prob_{name}"] = probs[:, i]

    pred_df.to_csv(CHECKPOINT_DIR / "test_predictions.csv", index=False)

    print("\nSaved:")
    print(CHECKPOINT_DIR / "test_report.json")
    print(CHECKPOINT_DIR / "test_report.txt")
    print(CHECKPOINT_DIR / "test_predictions.csv")


if __name__ == "__main__":
    main()
