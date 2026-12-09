import argparse
import json
import os
from pathlib import Path

import lightgbm as lgb
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed_v2"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "ooc_classifier_lightgbm.txt"
METADATA_PATH = MODEL_DIR / "ooc_lightgbm_metadata.json"


def load_split(split):
    features = np.load(DATA_DIR / f"X_{split}.npy")
    labels = np.load(DATA_DIR / f"y_{split}.npy")

    if features.ndim != 2 or len(features) != len(labels):
        raise ValueError(
            f"Invalid {split} feature/label shapes: {features.shape}, {labels.shape}"
        )
    if not np.isfinite(features).all():
        raise ValueError(f"Non-finite values found in {split} features")

    return features, labels


def get_metrics(labels, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(np.int64)

    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision_ooc": float(precision_score(labels, predictions, zero_division=0)),
        "recall_ooc": float(recall_score(labels, predictions, zero_division=0)),
        "f1_ooc": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "confusion_matrix": confusion_matrix(labels, predictions).tolist(),
    }


def find_accuracy_threshold(labels, probabilities):
    thresholds = np.linspace(0.1, 0.9, 161)
    scores = [
        accuracy_score(labels, probabilities >= threshold)
        for threshold in thresholds
    ]
    best_score = max(scores)

    return float(
        min(
            (
                threshold
                for threshold, score in zip(thresholds, scores)
                if score == best_score
            ),
            key=lambda threshold: abs(threshold - 0.5),
        )
    )


def print_metrics(title, metrics):
    print(f"\n{title}")
    print("-" * len(title))
    print(f"Threshold         : {metrics['threshold']:.3f}")
    print(f"Accuracy          : {metrics['accuracy']:.4f}")
    print(f"Balanced accuracy : {metrics['balanced_accuracy']:.4f}")
    print(f"OOC precision     : {metrics['precision_ooc']:.4f}")
    print(f"OOC recall        : {metrics['recall_ooc']:.4f}")
    print(f"OOC F1            : {metrics['f1_ooc']:.4f}")
    print(f"ROC-AUC           : {metrics['roc_auc']:.4f}")
    print(f"PR-AUC            : {metrics['pr_auc']:.4f}")
    print(f"Confusion matrix  : {metrics['confusion_matrix']}")


def main():
    parser = argparse.ArgumentParser(
        description="Train a validation-selected LightGBM OOC classifier."
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate the final candidate on the test split after validation selection.",
    )
    args = parser.parse_args()

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    print(f"Train: {X_train.shape}; validation: {X_val.shape}")

    model = LGBMClassifier(
        objective="binary",
        n_estimators=1200,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=0.1,
        reg_lambda=5.0,
        max_bin=127,
        force_col_wise=True,
        n_jobs=min(8, os.cpu_count() or 1),
        random_state=42,
        verbosity=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_X=X_val,
        eval_y=y_val,
        eval_metric="binary_logloss",
        callbacks=[
            lgb.early_stopping(stopping_rounds=50),
            lgb.log_evaluation(period=50),
        ],
    )

    val_probabilities = model.predict_proba(X_val)[:, 1]
    selected_threshold = find_accuracy_threshold(y_val, val_probabilities)
    val_default_metrics = get_metrics(y_val, val_probabilities, 0.5)
    val_selected_metrics = get_metrics(
        y_val,
        val_probabilities,
        selected_threshold,
    )

    print_metrics("Validation at default threshold", val_default_metrics)
    print_metrics("Validation at accuracy-selected threshold", val_selected_metrics)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(MODEL_PATH))
    metadata = {
        "model": "LGBMClassifier",
        "best_iteration": int(model.best_iteration_),
        "selected_threshold": selected_threshold,
        "selection_metric": "validation_accuracy",
        "validation_default_threshold": val_default_metrics,
        "validation_selected_threshold": val_selected_metrics,
        "parameters": model.get_params(),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved metadata: {METADATA_PATH}")

    if args.evaluate_test:
        X_test, y_test = load_split("test")
        test_probabilities = model.predict_proba(X_test)[:, 1]
        test_metrics = get_metrics(y_test, test_probabilities, selected_threshold)
        print_metrics("Final test evaluation", test_metrics)


if __name__ == "__main__":
    main()