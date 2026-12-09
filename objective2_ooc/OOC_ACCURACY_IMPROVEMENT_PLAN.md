# OOC Detection Accuracy Improvement Plan

## Review Scope

This review follows the OOC path through feature generation, model training, evaluation, and live inference. It focuses on `objective2_ooc` and `agents/misinformation_agent/ooc_tool.py`; it is not a line-by-line audit of unrelated misinformation modules.

## Current Baseline

The saved v2 metrics are the strongest verified baseline in the repository:

| Split | Accuracy | Precision (OOC) | Recall (OOC) | F1 (OOC) |
|---|---:|---:|---:|---:|
| Validation | 69.38% | 73.23% | 61.08% | 66.60% |
| Test | 70.29% | 73.64% | 63.22% | 68.03% |

The v1 saved test baseline is 59.75% accuracy and 53.60% OOC F1. Treat the v2 test score as a final benchmark, not a tuning target.

An XGBoost candidate has now been trained with `train_ooc_xgboost.py`. On validation, its default 0.50 threshold scored 69.43% accuracy and 68.61% OOC F1; selecting a 0.505 threshold for validation accuracy scored 69.56% accuracy and 68.47% OOC F1. The MLP validation baseline is 69.38% accuracy and 66.60% OOC F1. This is a small accuracy gain and a more notable OOC F1 gain, but the test set has not been evaluated for this candidate. The candidate is not connected to live inference.

The LightGBM candidate from `models/train_ooc_lightgbm.py` scored 69.59% validation accuracy and 68.66% OOC F1 at threshold 0.500. At the validation-selected threshold 0.485, it scored 69.72% accuracy and 69.61% OOC F1, a small improvement over XGBoost on validation. Best iteration was 652. Its test set has not been evaluated, and it is not connected to live inference.

The text-only XGBoost variant, trained on the 512-D text embedding block, scored 50.00% validation accuracy and 0.500 ROC-AUC. The class-conditional text-feature means were identical, and early stopping selected iteration 0. This suggests text alone does not distinguish these balanced labels; OOC prediction needs the image-text relationship. The test split was not used.

## Fine-Tuned CLIP Experiment

`models/finetune_clip_ooc.py` implements end-to-end CLIP fine-tuning with a binary image-text matching head. It maps annotation IDs to VisualNews captions and image paths, chooses a checkpoint using validation accuracy, and reports OOC F1 and ROC-AUC. It does not load the test split. The current workspace is missing `news_clippings/visual_news/origin/data.json` and the VisualNews image files, and its PyTorch runtime is CPU-only, so training has not been run and no CLIP accuracy is available yet.

After obtaining the VisualNews source files and a CUDA-enabled PyTorch environment, run:

```powershell
python objective2_ooc/models/finetune_clip_ooc.py --visualnews-json path\to\origin\data.json --image-root path\to\visual_news
```

The script saves the best validation checkpoint to `objective2_ooc/models/ooc_clip_matcher.pt`. For a small CPU smoke run only, set `--allow-cpu --max-train-samples 32 --max-val-samples 32`; this is not a meaningful accuracy evaluation.

## Verified Findings

- The processed v2 feature matrix has 2,049 columns: 512 image embedding values, 512 text embedding values, 512 absolute differences, 512 elementwise products, and one cosine similarity.
- The v2 embeddings have unit norm, matching the normalization performed by live OOC inference.
- Train, validation, and test labels are balanced. The three splits have 71,072, 7,024, and 7,264 samples respectively.
- Text IDs and image IDs do not overlap across the three splits. This does not rule out overlap by event, story, or near-duplicate content.
- The average cosine similarity is 0.307 for in-context examples and 0.274 for OOC examples in each split. Similarity contains signal, but the overlap means it should not be the only decision feature.
- `train_ooc_model.py` and `train_ooc_model_v2.py` both print test metrics during training. `compare_ooc_classifiers.py` also evaluates classifiers on test data and compares logistic regression against a hard-coded MLP result. Repeated comparisons can turn the test set into a tuning set and make the reported score optimistic or inconsistent.

## Recommended Work, In Order

### 1. Protect the evaluation split

Use validation for all model, feature, and threshold decisions. Save the selected pipeline based on validation results, then run `evaluate_ooc_model_v2.py` on the test split once for the final report. Remove test evaluation from training/comparison scripts, or make it an explicit final-evaluation command. Replace the hard-coded MLP numbers in `compare_ooc_classifiers.py` with saved validation metrics; do not rank models using test results.

### 2. Add OOC-focused metrics and inspect errors

For validation and final test results, report confusion matrix, OOC precision/recall/F1, balanced accuracy, ROC-AUC, and PR-AUC. Accuracy alone hides the current 36.78% OOC false-negative rate at the v2 default decision threshold. Save false positives and false negatives with their IDs and cosine scores so the team can inspect recurring failure patterns.

### 3. Tune the decision threshold on validation

The classifier currently uses the default `predict()` threshold. Generate validation probabilities with `predict_proba()`, select a threshold for the project's desired objective (OOC F1, recall at a minimum precision, or balanced accuracy), and freeze it before test evaluation. Report both the default-threshold result and the selected-threshold result. Do not choose a threshold from test labels.

### 4. Run controlled feature ablations

Compare these input groups with the same train/validation split and metrics:

1. Cosine similarity only.
2. Image and text embeddings concatenated.
3. Concatenated embeddings plus cosine similarity.
4. Embeddings plus absolute difference.
5. Embeddings plus elementwise product.
6. The current full feature vector.

This identifies which engineered block adds useful generalization and can reduce noisy or redundant dimensions. Fit every scaler on training data only.

### 5. Compare models fairly

Use the same feature sets and validation protocol to compare the existing MLP and logistic regression with a small set of scikit-learn baselines such as ExtraTrees or HistGradientBoosting. Keep preprocessing and classifier together in a `Pipeline`, and record model settings, random seed, validation metrics, and selected threshold in a results table. Prefer repeated stratified validation or multiple fixed seeds if compute allows; keep the test set untouched during this work.

### 6. Check harder forms of dataset leakage

The current ID checks establish that image and text IDs are disjoint, but not that related examples come from different events or stories. If source/event identifiers are present in the annotations or source metadata, compare group overlap across splits and consider a group-based split. Also check for exact and near-duplicate images/captions across splits before making claims about generalization.

## Suggested Experiment Record

For each run, record:

| Run | Feature set | Model | Seed | Threshold | Val accuracy | Val OOC F1 | Val OOC recall | Val ROC-AUC | Test metrics |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| v2 baseline | Full | MLP (512, 128) | 42 | Default | 69.38% | 66.60% | 61.08% | TBD | Existing baseline only |
| XGBoost candidate | Full | XGBoost (best iteration 938) | 42 | 0.500 | 69.43% | 68.61% | 66.80% | 77.53% | Not evaluated |
| XGBoost candidate | Full | XGBoost (best iteration 938) | 42 | 0.505 | 69.56% | 68.47% | 66.09% | 77.53% | Not evaluated |
| LightGBM candidate | Full | LightGBM (best iteration 652) | 42 | 0.500 | 69.59% | 68.66% | 66.63% | 77.53% | Not evaluated |
| LightGBM candidate | Full | LightGBM (best iteration 652) | 42 | 0.485 | 69.72% | 69.61% | 69.36% | 77.53% | Not evaluated |
| Text-only ablation | Text embedding | XGBoost (best iteration 0) | 42 | 0.500 | 50.00% | 51.34% | 52.76% | 50.00% | Not evaluated |

Only fill in the test column for the final selected run. Keep the existing saved baseline intact so improvements can be compared against it.

## Practical Sequence

1. Update the training/comparison workflow so it selects using validation only.
2. Add probability-based threshold selection and the additional metrics.
3. Run the feature ablations, then compare a few candidate classifiers.
4. Inspect validation false negatives and false positives to guide targeted data or feature improvements.
5. Freeze one candidate and evaluate it once on test.

No accuracy increase is guaranteed by these changes; the purpose is to find genuine improvements without contaminating the final test estimate.