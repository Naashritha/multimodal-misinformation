import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPProcessor


PROJECT_DIR = Path(__file__).resolve().parents[2]
OOC_DIR = PROJECT_DIR / "objective2_ooc"
ANNOTATION_DIR = OOC_DIR / "data" / "merged_balanced"
VISUAL_NEWS_JSON = PROJECT_DIR / "news_clippings" / "visual_news" / "origin" / "data.json"
IMAGE_ROOT = PROJECT_DIR / "news_clippings" / "visual_news"
OUTPUT_PATH = OOC_DIR / "models" / "ooc_clip_matcher.pt"
MODEL_NAME = "openai/clip-vit-base-patch32"


class OOCImageTextDataset(Dataset):
    def __init__(self, samples, processor):
        self.samples = samples
        self.processor = processor

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(sample["image_path"]) as image_file:
            image = image_file.convert("RGB")
        return image, sample["caption"], sample["label"]


class CLIPMatchClassifier(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.clip = CLIPModel.from_pretrained(model_name)
        embedding_size = self.clip.config.projection_dim
        feature_size = embedding_size * 4 + 1
        self.classifier = nn.Sequential(
            nn.Linear(feature_size, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 1),
        )

    def forward(self, pixel_values, input_ids, attention_mask):
        image_output = self.clip.vision_model(pixel_values=pixel_values)
        text_output = self.clip.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        image_embedding = self.clip.visual_projection(image_output.pooler_output)
        text_embedding = self.clip.text_projection(text_output.pooler_output)

        image_embedding = nn.functional.normalize(image_embedding, p=2, dim=1)
        text_embedding = nn.functional.normalize(text_embedding, p=2, dim=1)
        similarity = torch.sum(image_embedding * text_embedding, dim=1, keepdim=True)
        pair_features = torch.cat(
            (
                image_embedding,
                text_embedding,
                torch.abs(image_embedding - text_embedding),
                image_embedding * text_embedding,
                similarity,
            ),
            dim=1,
        )
        return self.classifier(pair_features).squeeze(1)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Fine-tune CLIP for NewsCLIPpings image-caption context classification."
    )
    parser.add_argument("--annotations-dir", type=Path, default=ANNOTATION_DIR)
    parser.add_argument("--visualnews-json", type=Path, default=VISUAL_NEWS_JSON)
    parser.add_argument("--image-root", type=Path, default=IMAGE_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def resolve_image_path(image_path, image_root):
    path = Path(image_path)
    if path.is_absolute():
        return path
    return image_root / path


def load_samples(split, annotations_dir, visualnews_json, image_root):
    annotation_path = annotations_dir / f"{split}.json"
    if not annotation_path.is_file():
        raise FileNotFoundError(f"Missing annotation split: {annotation_path}")
    if not visualnews_json.is_file():
        raise FileNotFoundError(
            "Missing VisualNews metadata file: "
            f"{visualnews_json}. Download VisualNews and provide --visualnews-json."
        )

    with annotation_path.open("r", encoding="utf-8") as file:
        annotations = json.load(file)["annotations"]
    with visualnews_json.open("r", encoding="utf-8") as file:
        visualnews_rows = json.load(file)

    visualnews_by_id = {str(row["id"]): row for row in visualnews_rows}
    samples = []
    missing_metadata = 0
    missing_images = 0

    for annotation in annotations:
        caption_row = visualnews_by_id.get(str(annotation["id"]))
        image_row = visualnews_by_id.get(str(annotation["image_id"]))
        if not caption_row or not image_row or not caption_row.get("caption"):
            missing_metadata += 1
            continue

        image_path = resolve_image_path(image_row["image_path"], image_root)
        if not image_path.is_file():
            missing_images += 1
            continue

        samples.append(
            {
                "caption": caption_row["caption"],
                "image_path": image_path,
                "label": int(annotation["falsified"]),
            }
        )

    print(
        f"{split}: annotations={len(annotations)}, usable={len(samples)}, "
        f"missing_metadata={missing_metadata}, missing_images={missing_images}"
    )
    if not samples:
        raise ValueError(f"No usable samples found for {split}; verify metadata and image root.")
    return samples


def make_collate_fn(processor):
    def collate_batch(batch):
        images, captions, labels = zip(*batch)
        inputs = processor(
            text=list(captions),
            images=list(images),
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        return inputs, torch.tensor(labels, dtype=torch.float32)

    return collate_batch


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    labels_all = []
    probabilities_all = []

    for inputs, labels in loader:
        inputs = {key: value.to(device) for key, value in inputs.items()}
        labels = labels.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=device.type == "cuda",
            ):
                logits = model(
                    pixel_values=inputs["pixel_values"],
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                )
                loss = criterion(logits, labels)

            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        total_loss += loss.item() * labels.size(0)
        probabilities_all.extend(torch.sigmoid(logits).detach().float().cpu().tolist())
        labels_all.extend(labels.detach().cpu().tolist())

    probabilities = np.asarray(probabilities_all)
    labels = np.asarray(labels_all, dtype=np.int64)
    predictions = probabilities >= 0.5
    metrics = {
        "loss": total_loss / len(labels),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision_ooc": float(precision_score(labels, predictions, zero_division=0)),
        "recall_ooc": float(recall_score(labels, predictions, zero_division=0)),
        "f1_ooc": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
    }
    return metrics


def limit_samples(samples, limit, seed):
    if limit is None or limit >= len(samples):
        return samples
    rng = random.Random(seed)
    selected_indices = sorted(rng.sample(range(len(samples)), limit))
    return [samples[index] for index in selected_indices]


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
        raise ValueError("epochs, batch-size, and patience must be positive")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and not args.allow_cpu:
        raise RuntimeError(
            "Full CLIP fine-tuning requires a CUDA GPU for practical runtime. "
            "Use --allow-cpu only for a small smoke run with sample limits."
        )
    if device.type == "cpu" and args.max_train_samples is None:
        raise RuntimeError("CPU runs must set --max-train-samples to limit the smoke run.")

    train_samples = load_samples(
        "train", args.annotations_dir, args.visualnews_json, args.image_root
    )
    val_samples = load_samples(
        "val", args.annotations_dir, args.visualnews_json, args.image_root
    )
    train_samples = limit_samples(train_samples, args.max_train_samples, args.seed)
    val_samples = limit_samples(val_samples, args.max_val_samples, args.seed)

    processor = CLIPProcessor.from_pretrained(args.model_name)
    train_dataset = OOCImageTextDataset(train_samples, processor)
    val_dataset = OOCImageTextDataset(val_samples, processor)
    collate_fn = make_collate_fn(processor)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_fn,
    )

    model = CLIPMatchClassifier(args.model_name).to(device)
    clip_parameters = [
        parameter
        for name, parameter in model.clip.named_parameters()
        if name != "logit_scale"
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": clip_parameters, "lr": 2e-6},
            {"params": model.classifier.parameters(), "lr": 1e-4},
        ],
        weight_decay=0.01,
    )
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_accuracy = -1.0
    best_loss = float("inf")
    epochs_without_improvement = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}; train samples: {len(train_dataset)}; val samples: {len(val_dataset)}")
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            optimizer=optimizer,
            scaler=scaler,
        )
        val_metrics = run_epoch(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch}/{args.epochs} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} "
            f"val_accuracy={val_metrics['accuracy']:.4f} "
            f"val_ooc_f1={val_metrics['f1_ooc']:.4f} "
            f"val_roc_auc={val_metrics['roc_auc']:.4f}"
        )

        improved = val_metrics["accuracy"] > best_accuracy or (
            val_metrics["accuracy"] == best_accuracy
            and val_metrics["loss"] < best_loss
        )
        if improved:
            best_accuracy = val_metrics["accuracy"]
            best_loss = val_metrics["loss"]
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": {
                        key: value.detach().cpu()
                        for key, value in model.state_dict().items()
                    },
                    "model_name": args.model_name,
                    "best_epoch": epoch,
                    "threshold": 0.5,
                    "validation_metrics": val_metrics,
                    "train_sample_count": len(train_dataset),
                    "validation_sample_count": len(val_dataset),
                    "seed": args.seed,
                },
                args.output,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping: validation accuracy did not improve.")
                break

    print(f"Best validation accuracy: {best_accuracy:.4f}")
    print(f"Saved fine-tuned candidate: {args.output}")


if __name__ == "__main__":
    main()