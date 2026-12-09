import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier


PROJECT_DIR = Path(__file__).resolve().parents[2]
OOC_DIR = PROJECT_DIR / "objective2_ooc"
DATA_DIR = OOC_DIR / "data" / "processed_v2"
MODEL_DIR = OOC_DIR / "models"
OUTPUT_DIR = OOC_DIR / "evaluation"


def get_positive_probabilities(model, features):
    classes = np.asarray(model.classes_)
    positive_indices = np.flatnonzero(classes == 1)
    if len(positive_indices) != 1:
        raise ValueError(f"Expected one positive class labeled 1, got {classes.tolist()}")
    return model.predict_proba(features)[:, positive_indices[0]]


def load_predictions(split):
    features = np.load(DATA_DIR / f"X_{split}.npy")
    labels = np.load(DATA_DIR / f"y_{split}.npy")
    if features.ndim != 2 or len(features) != len(labels):
        raise ValueError(f"Invalid {split} data shapes: {features.shape}, {labels.shape}")

    mlp = joblib.load(MODEL_DIR / "ooc_classifier_v2.pkl")
    mlp_scaler = joblib.load(MODEL_DIR / "ooc_scaler_v2.pkl")
    logistic = joblib.load(MODEL_DIR / "ooc_classifier_lr.pkl")
    logistic_scaler = joblib.load(MODEL_DIR / "ooc_scaler_lr.pkl")
    xgboost = XGBClassifier()
    xgboost.load_model(MODEL_DIR / "ooc_classifier_xgboost.json")

    mlp_probabilities = get_positive_probabilities(
        mlp,
        mlp_scaler.transform(features),
    )
    logistic_probabilities = get_positive_probabilities(
        logistic,
        logistic_scaler.transform(features),
    )
    xgboost_probabilities = get_positive_probabilities(xgboost, features)

    return labels, {
        "MLP": mlp_probabilities,
        "Logistic Regression": logistic_probabilities,
        "XGBoost": xgboost_probabilities,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Plot ROC curves for saved OOC Logistic Regression, MLP, and XGBoost models."
    )
    parser.add_argument(
        "--split",
        choices=("val", "test"),
        default="test",
        help="Evaluation split used for the curves (default: test).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional output image path; defaults to the OOC evaluation folder.",
    )
    args = parser.parse_args()

    labels, predictions = load_predictions(args.split)
    figure, axis = plt.subplots(figsize=(8, 7))
    colors = {
        "MLP": "#2878B5",
        "Logistic Regression": "#F28E2B",
        "XGBoost": "#2E8B57",
    }

    print(f"OOC ROC comparison on {args.split} split ({len(labels)} examples)")
    for model_name, probabilities in predictions.items():
        false_positive_rate, true_positive_rate, _ = roc_curve(
            labels,
            probabilities,
            pos_label=1,
        )
        auc = roc_auc_score(labels, probabilities)
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            color=colors[model_name],
            linewidth=2.2,
            label=f"{model_name} (AUC = {auc:.4f})",
        )
        print(f"{model_name:22s} ROC-AUC: {auc:.4f}")

    axis.plot(
        [0, 1],
        [0, 1],
        color="#666666",
        linestyle="--",
        linewidth=1.2,
        label="Random classifier (AUC = 0.5000)",
    )
    axis.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title=f"OOC Detection ROC Curves ({args.split.title()} Split)",
    )
    axis.grid(True, alpha=0.25)
    axis.legend(loc="lower right")
    figure.tight_layout()

    output_path = args.output or OUTPUT_DIR / f"roc_curve_logistic_mlp_xgboost_{args.split}.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved ROC plot: {output_path}")


if __name__ == "__main__":
    main()