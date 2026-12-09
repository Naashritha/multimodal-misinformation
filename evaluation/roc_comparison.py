import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score


# --------------------------------------------------
# Paths
# --------------------------------------------------

FEATURE_DIR = Path("feature_extraction/features")
DATA_DIR = Path("data/processed")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("evaluation")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Load features
# --------------------------------------------------

X_train_text = np.load(
    FEATURE_DIR / "train_text_embeddings.npy"
)

X_train_image = np.load(
    FEATURE_DIR / "train_image_embeddings.npy"
)

X_train_consistency = np.load(
    FEATURE_DIR / "train_clip_similarity.npy"
).reshape(-1, 1)


X_test_text = np.load(
    FEATURE_DIR / "test_text_embeddings.npy"
)

X_test_image = np.load(
    FEATURE_DIR / "test_image_embeddings.npy"
)

X_test_consistency = np.load(
    FEATURE_DIR / "test_clip_similarity.npy"
).reshape(-1, 1)


# --------------------------------------------------
# Create 897-dimensional features
# --------------------------------------------------

X_train = np.concatenate(
    [
        X_train_text,
        X_train_image,
        X_train_consistency
    ],
    axis=1
)

X_test = np.concatenate(
    [
        X_test_text,
        X_test_image,
        X_test_consistency
    ],
    axis=1
)


print("Train feature shape:", X_train.shape)
print("Test feature shape :", X_test.shape)


# --------------------------------------------------
# Load labels
# --------------------------------------------------

train_df = pd.read_csv(
    DATA_DIR / "train_final.csv"
)

test_df = pd.read_csv(
    DATA_DIR / "test_final.csv"
)

y_train = train_df["label"].to_numpy()
y_test = test_df["label"].to_numpy()


# --------------------------------------------------
# Load proposed MLP model + scaler
# --------------------------------------------------

mlp_model = joblib.load(
    MODEL_DIR / "multimodal_fusion_model.pkl"
)

scaler = joblib.load(
    MODEL_DIR / "multimodal_scaler.pkl"
)


# Scale features for MLP
X_test_scaled = scaler.transform(X_test)


# --------------------------------------------------
# MLP predictions
# --------------------------------------------------

mlp_prob = mlp_model.predict_proba(
    X_test_scaled
)[:, 1]

mlp_auc = roc_auc_score(
    y_test,
    mlp_prob
)

mlp_fpr, mlp_tpr, _ = roc_curve(
    y_test,
    mlp_prob
)


# --------------------------------------------------
# Logistic Regression
# --------------------------------------------------

print("\nTraining Logistic Regression...")

logistic_model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

logistic_model.fit(
    X_train,
    y_train
)

logistic_prob = logistic_model.predict_proba(
    X_test
)[:, 1]

logistic_auc = roc_auc_score(
    y_test,
    logistic_prob
)

logistic_fpr, logistic_tpr, _ = roc_curve(
    y_test,
    logistic_prob
)


# --------------------------------------------------
# Print results
# --------------------------------------------------

print("\n" + "=" * 50)
print("ROC-AUC RESULTS")
print("=" * 50)

print(f"MLP ROC-AUC              : {mlp_auc:.4f}")
print(f"Logistic Regression AUC  : {logistic_auc:.4f}")


# --------------------------------------------------
# Plot ROC curves
# --------------------------------------------------

plt.figure(figsize=(7, 6))

plt.plot(
    mlp_fpr,
    mlp_tpr,
    label=f"MLP (AUC = {mlp_auc:.4f})",
    linewidth=2
)

plt.plot(
    logistic_fpr,
    logistic_tpr,
    label=f"Logistic Regression (AUC = {logistic_auc:.4f})",
    linewidth=2
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")

plt.legend(loc="lower right")

plt.grid(True, alpha=0.3)

plt.tight_layout()

output_path = OUTPUT_DIR / "roc_curve_mlp_vs_logistic.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nROC curve saved to:")
print(output_path)