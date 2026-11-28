"""Reproducible CPU/GPU training benchmark for Turkish product review sentiment analysis."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import transformers
from datasets import Dataset, load_dataset
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
DATASET_ID = "boun-tabilab/Turkish-Product-Reviews"
MODELS = {
    "BERTurk": "dbmdz/bert-base-turkish-cased",
    "DistilBERTurk": "dbmdz/distilbert-base-turkish-cased",
    "XLM-RoBERTa": "FacebookAI/xlm-roberta-base",
}
SEED = 42
TRAIN_PER_CLASS = 1000
VALID_PER_CLASS = 200
TEST_PER_CLASS = 200
MAX_LENGTH = 128
EPOCHS = 1
BATCH_SIZE = 8
LEARNING_RATE = 2e-5


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))


def normalize_label(value: object, names: list[str] | None) -> int:
    if isinstance(value, (int, np.integer)) and names:
        label_name = names[int(value)].strip().lower()
    else:
        label_name = str(value).strip().lower()
    if label_name in {"negative", "neg", "olumsuz", "0"}:
        return 0
    if label_name in {"positive", "pos", "olumlu", "1"}:
        return 1
    raise ValueError(f"Etiket tanınmadı: {value!r} (names={names})")


def balanced_sample(frame: pd.DataFrame, per_class: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    groups = []
    n = min(per_class, int((frame.label == 0).sum()), int((frame.label == 1).sum()))
    if n == 0:
        raise ValueError("Bir sınıfta yeterli örnek bulunamadı.")
    for label in (0, 1):
        ids = frame.index[frame.label == label].to_numpy()
        groups.extend(rng.choice(ids, size=n, replace=False).tolist())
    result = frame.loc[groups].sample(frac=1, random_state=seed).reset_index(drop=True)
    return result


def compute_metrics(prediction) -> dict[str, float]:
    logits, labels = prediction
    pred = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, pred, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "macro_f1": float(f1),
    }


def to_dataset(frame: pd.DataFrame, tokenizer) -> Dataset:
    dataset = Dataset.from_pandas(frame[["text", "label"]], preserve_index=False)
    return dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=MAX_LENGTH),
        batched=True,
        remove_columns=["text"],
    )


def main() -> None:
    seed_everything(SEED)
    DATA_DIR.mkdir(exist_ok=True)
    OUTPUT_DIR.mkdir(exist_ok=True)
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    raw = load_dataset(DATASET_ID)
    if not all(split in raw for split in ("train", "validation", "test")):
        raise ValueError(f"Beklenmeyen splitler: {list(raw.keys())}")
    features = raw["train"].features
    text_col = next((c for c in ("text", "review_text", "review") if c in features), None)
    label_col = next((c for c in ("label", "labels", "sentiment", "level") if c in features), None)
    if not text_col or not label_col:
        raise ValueError(f"Metin/etiket alanı bulunamadı: {features}")
    label_feature = features[label_col]
    label_names = getattr(label_feature, "names", None)

    frames: dict[str, pd.DataFrame] = {}
    for split in ("train", "validation", "test"):
        rows = []
        for row in raw[split]:
            text = row.get(text_col)
            if text is None or not str(text).strip():
                continue
            rows.append(
                {
                    "text": str(text).strip(),
                    "label": normalize_label(row[label_col], label_names),
                }
            )
        frames[split] = pd.DataFrame(rows).drop_duplicates("text").reset_index(drop=True)

    # Remove exact text overlap across splits to limit leakage.
    train_texts = set(frames["train"].text)
    valid_before = len(frames["validation"])
    frames["validation"] = frames["validation"][~frames["validation"].text.isin(train_texts)]
    known_texts = train_texts | set(frames["validation"].text)
    test_before = len(frames["test"])
    frames["test"] = frames["test"][~frames["test"].text.isin(known_texts)]
    print("Rows after exact deduplication and overlap removal:")
    for split, frame in frames.items():
        print(f"  {split}: {len(frame):,} {frame.label.value_counts().sort_index().to_dict()}")
    print(f"Removed overlapping rows: validation={valid_before-len(frames['validation'])}, test={test_before-len(frames['test'])}")

    samples = {
        "train": balanced_sample(frames["train"], TRAIN_PER_CLASS, SEED),
        "validation": balanced_sample(frames["validation"], VALID_PER_CLASS, SEED + 1),
        "test": balanced_sample(frames["test"], TEST_PER_CLASS, SEED + 2),
    }
    sample_export = pd.concat(
        [frame.assign(split=split) for split, frame in samples.items()], ignore_index=True
    )
    sample_export.to_csv(DATA_DIR / "experiment_sample.csv", index=False, encoding="utf-8-sig")
    print("Experiment sample counts:", {key: len(value) for key, value in samples.items()})

    results: list[dict] = []
    prediction_export = samples["test"].rename(columns={"label": "true_label"}).copy()
    confusion_data: dict[str, np.ndarray] = {}
    for model_key, model_id in MODELS.items():
        print(f"\n=== {model_key} / {model_id} ===", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        train_ds = to_dataset(samples["train"], tokenizer)
        valid_ds = to_dataset(samples["validation"], tokenizer)
        test_ds = to_dataset(samples["test"], tokenizer)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            num_labels=2,
            id2label={0: "negative", 1: "positive"},
            label2id={"negative": 0, "positive": 1},
        )
        args = TrainingArguments(
            output_dir=str(OUTPUT_DIR / "trainer_tmp" / model_key),
            eval_strategy="epoch",
            save_strategy="no",
            learning_rate=LEARNING_RATE,
            per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE * 2,
            num_train_epochs=EPOCHS,
            weight_decay=0.01,
            seed=SEED,
            data_seed=SEED,
            fp16=False,
            report_to="none",
            logging_strategy="epoch",
            disable_tqdm=False,
            dataloader_num_workers=0,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_ds,
            eval_dataset=valid_ds,
            processing_class=tokenizer,
            data_collator=DataCollatorWithPadding(tokenizer),
            compute_metrics=compute_metrics,
        )
        start = time.perf_counter()
        trainer.train()
        train_minutes = (time.perf_counter() - start) / 60
        predicted = trainer.predict(test_ds)
        y_true = samples["test"].label.to_numpy()
        y_pred = np.argmax(predicted.predictions, axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )
        results.append(
            {
                "model": model_key,
                "model_id": model_id,
                "accuracy": accuracy_score(y_true, y_pred),
                "precision_macro": precision,
                "recall_macro": recall,
                "macro_f1": f1,
                "train_minutes": train_minutes,
                "parameters": sum(p.numel() for p in model.parameters()),
                "train_examples": len(samples["train"]),
                "validation_examples": len(samples["validation"]),
                "test_examples": len(samples["test"]),
            }
        )
        prediction_export[f"{model_key}_prediction"] = y_pred
        confusion_data[model_key] = confusion_matrix(y_true, y_pred, labels=[0, 1])
        print(classification_report(y_true, y_pred, target_names=["Negative", "Positive"], zero_division=0))
        print(f"Training minutes: {train_minutes:.2f}")
        del trainer, model, tokenizer, train_ds, valid_ds, test_ds
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    metrics = pd.DataFrame(results).sort_values("macro_f1", ascending=False)
    metrics.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
    prediction_export.to_csv(OUTPUT_DIR / "test_predictions.csv", index=False, encoding="utf-8-sig")
    with (OUTPUT_DIR / "experiment_config.json").open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "dataset_id": DATASET_ID,
                "dataset_revision": getattr(raw, "_fingerprint", None),
                "label_names": label_names,
                "models": MODELS,
                "seed": SEED,
                "train_per_class": TRAIN_PER_CLASS,
                "validation_per_class": VALID_PER_CLASS,
                "test_per_class": TEST_PER_CLASS,
                "max_length": MAX_LENGTH,
                "epochs": EPOCHS,
                "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE,
                "device": "cuda" if torch.cuda.is_available() else "cpu",
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "torch_version": torch.__version__,
                "transformers_version": transformers.__version__,
            },
            stream,
            ensure_ascii=False,
            indent=2,
        )
    fig, axes = plt.subplots(1, len(confusion_data), figsize=(15, 4))
    for ax, (name, matrix) in zip(axes, confusion_data.items()):
        sns.heatmap(
            matrix,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Negative", "Positive"],
            yticklabels=["Negative", "Positive"],
        )
        ax.set(title=name, xlabel="Predicted", ylabel="True")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "confusion_matrices.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=metrics, x="model", y="macro_f1", color="#4472C4", ax=ax)
    ax.set(ylim=(0, 1), ylabel="Macro F1", xlabel="Model", title="Test-set macro F1 by model")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "macro_f1_comparison.png", dpi=180)
    plt.close(fig)
    print("\nFinal metrics:\n", metrics.to_string(index=False))
    print(f"\nSaved results to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
