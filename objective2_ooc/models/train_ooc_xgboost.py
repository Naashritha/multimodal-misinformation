import argparse
import json
import os
from pathlib import Path

import numpy as np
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
from xgboost import XGBClassifier


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed_v2"
MODEL_DIR = BASE_DIR / "models"


def load_split(split):
    features = np.load(DATA_DIR / f"X_{split}.npy")
    labels = np.load(DATA_DIR / f"y_{split}.npy")

    if features.ndim != 2 or len(features) != len(labels):
        raise ValueError(f"Invalid {split} feature/label shapes: {features.shape}, {labels.shape}")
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

    # Prefer the standard 0.5 threshold when validation accuracy ties.
    return float(min(
        (
            threshold
            for threshold, score in zip(thresholds, scores)
            if score == best_score
        ),
        key=lambda threshold: abs(threshold - 0.5),
    ))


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
        description="Train an OOC XGBoost candidate using validation-only selection."
    )
    parser.add_argument(
        "--feature-set",
        choices=("full", "text", "image", "text-image"),
        default="full",
        help="Feature block to train on; text uses only the 512-D CLIP text embedding.",
    )
    parser.add_argument(
        "--evaluate-test",
        action="store_true",
        help="Evaluate the trained candidate on the test split after validation selection.",
    )
    args = parser.parse_args()

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")

    feature_slices = {
        "full": slice(None),
        "text": slice(512, 1024),
        "image": slice(0, 512),
        "text-image": slice(0, 1024),
    }
    selected_features = feature_slices[args.feature_set]
    X_train = X_train[:, selected_features]
    X_val = X_val[:, selected_features]

    suffix = "" if args.feature_set == "full" else f"_{args.feature_set.replace('-', '_')}"
    model_path = MODEL_DIR / f"ooc_classifier_xgboost{suffix}.json"
    metadata_path = MODEL_DIR / f"ooc_xgboost_metadata{suffix}.json"

    print(
        f"Feature set: {args.feature_set}; "
        f"train: {X_train.shape}; validation: {X_val.shape}"
    )
    model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_estimators=1200,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_alpha=0.1,
        reg_lambda=5.0,
        max_bin=128,
        early_stopping_rounds=50,
        n_jobs=min(8, os.cpu_count() or 1),
        random_state=42,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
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
    model.save_model(model_path)
    metadata = {
        "model": "XGBClassifier",
        "feature_set": args.feature_set,
        "best_iteration": int(model.best_iteration),
        "selected_threshold": selected_threshold,
        "selection_metric": "validation_accuracy",
        "validation_default_threshold": val_default_metrics,
        "validation_selected_threshold": val_selected_metrics,
        "parameters": model.get_params(),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nSaved model: {model_path}")
    print(f"Saved metadata: {metadata_path}")

    if args.evaluate_test:
        X_test, y_test = load_split("test")
        X_test = X_test[:, selected_features]
        test_probabilities = model.predict_proba(X_test)[:, 1]
        test_metrics = get_metrics(y_test, test_probabilities, selected_threshold)
        print_metrics("Final test evaluation", test_metrics)


if __name__ == "__main__":
    main()