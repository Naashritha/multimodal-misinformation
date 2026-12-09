import os
import sys
import numpy as np
import pandas as pd
import joblib
import torch

from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sentence_transformers import SentenceTransformer
from transformers import CLIPProcessor, CLIPModel


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)

# Integrated V2 test dataset
CSV_PATH = os.path.join(
    PROJECT_ROOT,
    "integration",
    "integrated_test_v2.csv"
)

IMAGE_DIR = os.path.join(
    PROJECT_ROOT,
    "integration",
    "images"
)

# Objective 1
OBJ1_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "multimodal_fusion_model.pkl"
)

OBJ1_SCALER_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "multimodal_scaler.pkl"
)

# Objective 2
OBJ2_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "objective2_ooc",
    "models",
    "ooc_classifier_v2.pkl"
)

OBJ2_SCALER_PATH = os.path.join(
    PROJECT_ROOT,
    "objective2_ooc",
    "models",
    "ooc_scaler_v2.pkl"
)

# ============================================================
# DEVICE
# ============================================================

DEVICE = torch.device("cpu")

print("=" * 70)
print("INTEGRATED MULTIMODAL MISINFORMATION EVALUATION")
print("=" * 70)

print("\nDevice:", DEVICE)


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading integrated test dataset...")

df = pd.read_csv(CSV_PATH)

print("Total samples:", len(df))

print("\nLabel distribution:")
print(
    df.groupby(
        ["general_label", "ooc_label"]
    ).size()
)


# ============================================================
# LOAD OBJECTIVE 1 MODELS
# ============================================================

print("\nLoading Objective 1 model...")

obj1_model = joblib.load(OBJ1_MODEL_PATH)
obj1_scaler = joblib.load(OBJ1_SCALER_PATH)

print("Objective 1 model loaded.")


# ============================================================
# LOAD OBJECTIVE 2 MODELS
# ============================================================

print("\nLoading Objective 2 model...")

obj2_model = joblib.load(OBJ2_MODEL_PATH)
obj2_scaler = joblib.load(OBJ2_SCALER_PATH)

print("Objective 2 model loaded.")


# ============================================================
# LOAD TEXT MODEL
# ============================================================

print("\nLoading MiniLM text model...")

text_model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2",
    device="cpu"
)

print("MiniLM loaded.")


# ============================================================
# LOAD CLIP
# ============================================================

print("\nLoading CLIP model...")

clip_processor = CLIPProcessor.from_pretrained(
    "openai/clip-vit-base-patch32"
)

clip_model = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32"
).to(DEVICE)

clip_model.eval()

print("CLIP loaded.")


# ============================================================
# CLIP IMAGE FEATURE
# ============================================================

def get_image_features(image_path):

    image = Image.open(image_path).convert("RGB")

    inputs = clip_processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        output = clip_model.vision_model(
            pixel_values=inputs["pixel_values"]
        )

        features = clip_model.visual_projection(
            output.pooler_output
        )

    features = features.cpu().numpy()[0]

    norm = np.linalg.norm(features)

    if norm > 0:
        features = features / norm

    return features


# ============================================================
# CLIP TEXT FEATURE
# ============================================================

def get_clip_text_features(text):

    inputs = clip_processor(
        text=[text],
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        output = clip_model.text_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        )

        features = clip_model.text_projection(
            output.pooler_output
        )

    features = features.cpu().numpy()[0]

    norm = np.linalg.norm(features)

    if norm > 0:
        features = features / norm

    return features


# ============================================================
# COSINE SIMILARITY
# ============================================================

def cosine_similarity(a, b):

    denominator = (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(a, b) / denominator
    )


# ============================================================
# RESULTS
# ============================================================

results = []


# ============================================================
# PROCESS EACH SAMPLE
# ============================================================

print("\nProcessing samples...\n")

for index, row in df.iterrows():

    sample_id = row["sample_id"]

    text = str(row["text"])

    image_filename = os.path.basename(
        row["image_path"]
    )

    image_path = os.path.join(
        IMAGE_DIR,
        image_filename
    )

    print(
        f"[{index + 1}/{len(df)}] "
        f"Processing {sample_id}"
    )

    if not os.path.exists(image_path):

        print(
            "WARNING: Image not found:",
            image_path
        )

        continue


    # --------------------------------------------------------
    # TEXT FEATURES
    # --------------------------------------------------------

    text_embedding = text_model.encode(
        text,
        normalize_embeddings=True
    )


    # --------------------------------------------------------
    # IMAGE FEATURES
    # --------------------------------------------------------

    image_embedding = get_image_features(
        image_path
    )


    # --------------------------------------------------------
    # CLIP TEXT FEATURES
    # --------------------------------------------------------

    clip_text_embedding = get_clip_text_features(
        text
    )


    # --------------------------------------------------------
    # CONSISTENCY
    # --------------------------------------------------------

    consistency = cosine_similarity(
        image_embedding,
        clip_text_embedding
    )


    # ========================================================
    # OBJECTIVE 1
    # ========================================================

    obj1_features = np.concatenate([
        text_embedding,
        image_embedding,
        [consistency]
    ]).reshape(1, -1)

    obj1_features = obj1_scaler.transform(
        obj1_features
    )

    obj1_prediction = int(
        obj1_model.predict(
            obj1_features
        )[0]
    )

    obj1_probability = obj1_model.predict_proba(
        obj1_features
    )[0]

    obj1_confidence = float(
        np.max(obj1_probability)
    )


    # ========================================================
    # OBJECTIVE 2
    # ========================================================

    difference = (
        image_embedding -
        clip_text_embedding
    )

    product = (
        image_embedding *
        clip_text_embedding
    )

    obj2_features = np.concatenate([
        image_embedding,
        clip_text_embedding,
        difference,
        product,
        [consistency]
    ]).reshape(1, -1)

    obj2_features = obj2_scaler.transform(
        obj2_features
    )

    obj2_prediction = int(
        obj2_model.predict(
            obj2_features
        )[0]
    )

    obj2_probability = obj2_model.predict_proba(
        obj2_features
    )[0]

    obj2_confidence = float(
        np.max(obj2_probability
    ))


    # ========================================================
    # STORE RESULT
    # ========================================================

    results.append({

        "sample_id": sample_id,

        "text": text,

        "general_true": int(
            row["general_label"]
        ),

        "general_pred": obj1_prediction,

        "general_confidence": round(
            obj1_confidence * 100,
            2
        ),

        "ooc_true": int(
            row["ooc_label"]
        ),

        "ooc_pred": obj2_prediction,

        "ooc_confidence": round(
            obj2_confidence * 100,
            2
        ),

        "consistency": round(
            consistency,
            4
        )
    })


# ============================================================
# RESULTS DATAFRAME
# ============================================================

results_df = pd.DataFrame(results)


# ============================================================
# OBJECTIVE 1 METRICS
# ============================================================

general_true = results_df["general_true"]

general_pred = results_df["general_pred"]

general_accuracy = accuracy_score(
    general_true,
    general_pred
)

general_precision = precision_score(
    general_true,
    general_pred,
    zero_division=0
)

general_recall = recall_score(
    general_true,
    general_pred,
    zero_division=0
)

general_f1 = f1_score(
    general_true,
    general_pred,
    zero_division=0
)


# ============================================================
# OBJECTIVE 2 METRICS
# ============================================================

ooc_true = results_df["ooc_true"]

ooc_pred = results_df["ooc_pred"]

ooc_accuracy = accuracy_score(
    ooc_true,
    ooc_pred
)

ooc_precision = precision_score(
    ooc_true,
    ooc_pred,
    zero_division=0
)

ooc_recall = recall_score(
    ooc_true,
    ooc_pred,
    zero_division=0
)

ooc_f1 = f1_score(
    ooc_true,
    ooc_pred,
    zero_division=0
)


# ============================================================
# JOINT ACCURACY
# ============================================================

joint_correct = (
    (general_true == general_pred) &
    (ooc_true == ooc_pred)
)

joint_accuracy = joint_correct.mean()


# ============================================================
# FOUR-STATE INTEGRATED CATEGORIES
# ============================================================

def category(general, ooc):

    if general == 0 and ooc == 0:
        return 0

    if general == 1 and ooc == 0:
        return 1

    if general == 0 and ooc == 1:
        return 2

    return 3


true_categories = [
    category(g, o)
    for g, o in zip(
        general_true,
        ooc_true
    )
]

pred_categories = [
    category(g, o)
    for g, o in zip(
        general_pred,
        ooc_pred
    )
]

category_names = [
    "Non-Misinformation + In-Context",
    "Misinformation + In-Context",
    "Non-Misinformation + OOC",
    "Misinformation + OOC"
]

category_matrix = confusion_matrix(
    true_categories,
    pred_categories,
    labels=[0, 1, 2, 3]
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n")
print("=" * 70)
print("INTEGRATED EVALUATION RESULTS")
print("=" * 70)

print("\nOBJECTIVE 1 - GENERAL MISINFORMATION")
print("--------------------------------------")

print(
    f"Accuracy : {general_accuracy:.4f}"
)

print(
    f"Precision: {general_precision:.4f}"
)

print(
    f"Recall   : {general_recall:.4f}"
)

print(
    f"F1 Score : {general_f1:.4f}"
)


print("\nObjective 1 Confusion Matrix:")

print(
    confusion_matrix(
        general_true,
        general_pred
    )
)


print("\nOBJECTIVE 2 - OOC")
print("--------------------------------------")

print(
    f"Accuracy : {ooc_accuracy:.4f}"
)

print(
    f"Precision: {ooc_precision:.4f}"
)

print(
    f"Recall   : {ooc_recall:.4f}"
)

print(
    f"F1 Score : {ooc_f1:.4f}"
)


print("\nObjective 2 Confusion Matrix:")

print(
    confusion_matrix(
        ooc_true,
        ooc_pred
    )
)


print("\nJOINT INTEGRATION")
print("--------------------------------------")

print(
    f"Joint Accuracy: {joint_accuracy:.4f}"
)


print("\nFOUR-STATE INTEGRATED CONFUSION MATRIX")
print("--------------------------------------")

print(category_names)

print(category_matrix)


# ============================================================
# SAVE RESULTS
# ============================================================

results_path = os.path.join(
    PROJECT_ROOT,
    "integration",
    "integrated_results.csv"
)

results_df.to_csv(
    results_path,
    index=False
)


metrics = pd.DataFrame({

    "metric": [
        "general_accuracy",
        "general_precision",
        "general_recall",
        "general_f1",
        "ooc_accuracy",
        "ooc_precision",
        "ooc_recall",
        "ooc_f1",
        "joint_accuracy"
    ],

    "value": [
        general_accuracy,
        general_precision,
        general_recall,
        general_f1,
        ooc_accuracy,
        ooc_precision,
        ooc_recall,
        ooc_f1,
        joint_accuracy
    ]
})


metrics_path = os.path.join(
    PROJECT_ROOT,
    "integration",
    "integrated_metrics.csv"
)

metrics.to_csv(
    metrics_path,
    index=False
)


print("\nResults saved:")
print(
    "  ",
    results_path
)

print(
    "  ",
    metrics_path
)

print("\nEvaluation completed.")