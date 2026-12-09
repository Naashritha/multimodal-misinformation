
import numpy as np
import joblib
import gc
import sys

from pathlib import Path
from collections import Counter

from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "processed_v2"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD DATASETS
# ==========================================

print("Loading datasets...")

X_train = np.load(DATA_DIR / "X_train.npy", mmap_mode="r")
y_train = np.load(DATA_DIR / "y_train.npy")

X_val = np.load(DATA_DIR / "X_val.npy", mmap_mode="r")
y_val = np.load(DATA_DIR / "y_val.npy")

X_test = np.load(DATA_DIR / "X_test.npy", mmap_mode="r")
y_test = np.load(DATA_DIR / "y_test.npy")

print("\nDataset shapes:")
print("Train:", X_train.shape, y_train.shape)
print("Validation:", X_val.shape, y_val.shape)
print("Test:", X_test.shape, y_test.shape)


# ==========================================
# CLASS DISTRIBUTION
# ==========================================

print("\n========== CLASS DISTRIBUTION ==========")

print("Train:", Counter(y_train))
print("Validation:", Counter(y_val))
print("Test:", Counter(y_test))


# ==========================================
# MEMORY-EFFICIENT SCALING
# ==========================================

print("\nCalculating scaling statistics...")

scaler = StandardScaler()

BATCH_SIZE = 2048

for start in range(0, len(X_train), BATCH_SIZE):

    end = min(start + BATCH_SIZE, len(X_train))

    batch = np.asarray(
        X_train[start:end],
        dtype=np.float32
    )

    scaler.partial_fit(batch)

    del batch

print("Scaling statistics calculated.")


def scale_in_batches(X, name):

    print(f"Scaling {name}...")

    scaled = np.empty(X.shape, dtype=np.float32)

    for start in range(0, len(X), BATCH_SIZE):

        end = min(start + BATCH_SIZE, len(X))

        batch = np.asarray(
            X[start:end],
            dtype=np.float32
        )

        scaled[start:end] = scaler.transform(batch)

        del batch

    return scaled


X_train_scaled = scale_in_batches(X_train, "training data")
X_val_scaled = scale_in_batches(X_val, "validation data")
X_test_scaled = scale_in_batches(X_test, "test data")

del X_train, X_val, X_test
gc.collect()

print("\nScaling completed.")


# ==========================================
# TRAIN MLP MODEL
# ==========================================

print("\nTraining optimized OOC classifier...")

model = MLPClassifier(
    hidden_layer_sizes=(128, 64),
    activation="relu",
    solver="adam",
    batch_size=256,
    learning_rate_init=0.0005,
    max_iter=30,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=5,
    random_state=42,
    verbose=True
)


try:

    model.fit(X_train_scaled, y_train)

except KeyboardInterrupt:

    print("\nTraining was manually interrupted.")
    print("No evaluation or model saving will be performed.")
    sys.exit(1)


# ==========================================
# TRAINING DIAGNOSTICS
# ==========================================

print("\n========== TRAINING DETAILS ==========")

print("Iterations completed:", model.n_iter_)
print("Best internal validation score:", model.best_validation_score_)

if hasattr(model, "loss_"):
    print("Final training loss:", model.loss_)
else:
    print("Final training loss: Not available")


# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate(name, X, y):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    accuracy = accuracy_score(y, predictions)

    precision = precision_score(
        y, predictions, zero_division=0
    )

    recall = recall_score(
        y, predictions, zero_division=0
    )

    f1 = f1_score(
        y, predictions, zero_division=0
    )

    print(f"\n========== {name} RESULTS ==========")

    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")

    print("\nClassification Report:")

    print(classification_report(
        y,
        predictions,
        zero_division=0
    ))

    print("Confusion Matrix:")

    print(confusion_matrix(y, predictions))

    print("\nActual distribution:")
    print(Counter(y))

    print("Predicted distribution:")
    print(Counter(predictions))

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predictions": predictions,
        "probabilities": probabilities
    }


# ==========================================
# EVALUATE ALL DATASETS
# ==========================================

train_results = evaluate(
    "TRAIN",
    X_train_scaled,
    y_train
)

val_results = evaluate(
    "VALIDATION",
    X_val_scaled,
    y_val
)

test_results = evaluate(
    "TEST",
    X_test_scaled,
    y_test
)


# ==========================================
# SAVE MODEL AND SCALER
# ==========================================

print("\nSaving model and scaler...")

joblib.dump(
    model,
    MODEL_DIR / "ooc_classifier_v2.pkl"
)

joblib.dump(
    scaler,
    MODEL_DIR / "ooc_scaler_v2.pkl"
)


# ==========================================
# SAVE METRICS
# ==========================================

with open(
    MODEL_DIR / "ooc_metrics_v2.csv",
    "w"
) as f:

    f.write("split,accuracy,precision,recall,f1\n")

    for split, results in [
        ("train", train_results),
        ("validation", val_results),
        ("test", test_results)
    ]:

        f.write(
            f"{split},"
            f"{results['accuracy']},"
            f"{results['precision']},"
            f"{results['recall']},"
            f"{results['f1']}\n"
        )


# ==========================================
# SAVE TEST PREDICTIONS
# ==========================================

np.save(
    MODEL_DIR / "ooc_test_predictions_v2.npy",
    test_results["predictions"]
)

np.save(
    MODEL_DIR / "ooc_test_probabilities_v2.npy",
    test_results["probabilities"]
)


# ==========================================
# COMPLETION
# ==========================================

print("\n======================================")
print("TRAINING AND EVALUATION COMPLETED")
print("======================================")

print("Model saved successfully.")
print("Scaler saved successfully.")
print("Metrics saved successfully.")
print("Test predictions saved successfully.")
print("Test probabilities saved successfully.")
