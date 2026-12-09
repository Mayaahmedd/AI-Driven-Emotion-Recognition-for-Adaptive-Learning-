
import json
import joblib
import numpy as np
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


PROCESSED_DIR = Path("/kaggle/working/FER_Project/processed_resnet_svm")
CHECKPOINT_DIR = Path("/kaggle/working/FER_Project/checkpoints/resnet50_features_svm")
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_NAMES = ["Boredom", "Engagement", "Confusion", "Frustration"]


def evaluate(model, X, y, split_name):
    preds = model.predict(X)

    acc = accuracy_score(y, preds)
    macro_f1 = f1_score(y, preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(y, preds, average="weighted", zero_division=0)

    report = classification_report(
        y,
        preds,
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True
    )

    cm = confusion_matrix(y, preds).tolist()

    print(f"\n===== {split_name.upper()} RESULTS =====")
    print("Accuracy:", acc)
    print("Macro F1:", macro_f1)
    print("Weighted F1:", weighted_f1)

    print("\nClassification report:")
    print(classification_report(y, preds, target_names=CLASS_NAMES, zero_division=0))

    print("\nConfusion matrix:")
    print(np.array(cm))

    return {
        "split": split_name,
        "accuracy": float(acc),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "classification_report": report,
        "confusion_matrix": cm
    }


def main():
    X_train = np.load(PROCESSED_DIR / "X_train.npy")
    y_train = np.load(PROCESSED_DIR / "y_train.npy")

    X_val = np.load(PROCESSED_DIR / "X_val.npy")
    y_val = np.load(PROCESSED_DIR / "y_val.npy")

    print("Train features:", X_train.shape)
    print("Val features:", X_val.shape)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            class_weight="balanced",
            probability=True,
            random_state=42
        ))
    ])

    print("\nTraining ResNet50 features + SVM...")
    model.fit(X_train, y_train)

    val_metrics = evaluate(model, X_val, y_val, "val")

    joblib.dump(model, CHECKPOINT_DIR / "resnet50_svm_model.joblib")

    with open(CHECKPOINT_DIR / "val_report.json", "w") as f:
        json.dump(val_metrics, f, indent=2)

    print("\nSaved model:")
    print(CHECKPOINT_DIR / "resnet50_svm_model.joblib")


if __name__ == "__main__":
    main()
