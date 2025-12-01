import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd
from datasets import load_dataset
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from transformers import pipeline


RNG = np.random.default_rng(7)


@dataclass
class Metrics:
    accuracy: float
    f1: float


def load_sst2(sample_train: int | None = 12000, seed: int = 13):
    """
    Load SST-2 with an optional subsample of the training split to keep runtime manageable.
    Returns train texts/labels and validation texts/labels.
    """
    ds = load_dataset("sst2")
    train_ds = ds["train"]
    if sample_train is not None:
        # Shuffle deterministically and take the first N examples.
        train_ds = train_ds.shuffle(seed=seed).select(range(sample_train))
    val_ds = ds["validation"]
    return train_ds["sentence"], train_ds["label"], val_ds["sentence"], val_ds["label"]


def train_bow_model(train_texts: Sequence[str], train_labels: Sequence[int]) -> Pipeline:
    """
    Build a simple bag-of-words -> Logistic Regression pipeline.
    """
    vectorizer = TfidfVectorizer(
        max_features=30000,
        ngram_range=(1, 2),
        min_df=2,
        lowercase=True,
        sublinear_tf=True,
    )
    clf = LogisticRegression(
        max_iter=150,
        C=4.0,
        n_jobs=-1,
        class_weight="balanced",
    )
    pipe = Pipeline([("tfidf", vectorizer), ("clf", clf)])
    pipe.fit(train_texts, train_labels)
    return pipe


def evaluate_predictions(labels: Sequence[int], preds: Sequence[int]) -> Metrics:
    return Metrics(
        accuracy=accuracy_score(labels, preds),
        f1=f1_score(labels, preds),
    )


def run_transformer(texts: Sequence[str]) -> List[int]:
    """
    Use a light-weight pretrained DistilBERT sentiment classifier.
    """
    texts_list = list(texts)
    clf = pipeline(
        "text-classification",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        truncation=True,
        device=-1,
    )
    outputs = clf(texts_list, batch_size=16)
    label_to_int = {"NEGATIVE": 0, "POSITIVE": 1}
    return [label_to_int[o["label"]] for o in outputs]


def select_errors(texts: Sequence[str], gold: Sequence[int], preds: Sequence[int], k: int = 20):
    """
    Grab a few mistakes for qualitative inspection.
    """
    errors = [
        {"text": str(t), "gold": int(g), "pred": int(p)}
        for t, g, p in zip(texts, gold, preds)
        if g != p
    ]
    RNG.shuffle(errors)
    return errors[:k]


def save_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="SST-2 sentiment experiments")
    parser.add_argument("--sample-train", type=int, default=12000, help="Training subset size (None for full).")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Where to store results.")
    args = parser.parse_args()

    output_dir: Path = args.output_dir
    output_dir.mkdir(exist_ok=True)

    train_texts, train_labels, val_texts, val_labels = load_sst2(sample_train=args.sample_train)

    bow_model = train_bow_model(train_texts, train_labels)
    bow_preds = bow_model.predict(val_texts)
    bow_metrics = evaluate_predictions(val_labels, bow_preds)
    bow_errors = select_errors(val_texts, val_labels, bow_preds)
    dump(bow_model, output_dir / "bow_model.joblib")

    transformer_preds = run_transformer(val_texts)
    transformer_metrics = evaluate_predictions(val_labels, transformer_preds)
    transformer_errors = select_errors(val_texts, val_labels, transformer_preds)

    save_json(asdict(bow_metrics), output_dir / "bow_metrics.json")
    save_json(asdict(transformer_metrics), output_dir / "transformer_metrics.json")
    save_json(bow_errors, output_dir / "bow_errors.json")
    save_json(transformer_errors, output_dir / "transformer_errors.json")
    save_json(
        {
            "sample_train": args.sample_train,
            "bow": asdict(bow_metrics),
            "transformer": asdict(transformer_metrics),
        },
        output_dir / "summary.json",
    )

    # Save combined predictions for quick inspection in a CSV.
    df = pd.DataFrame(
        {
            "text": val_texts,
            "label": val_labels,
            "bow_pred": bow_preds,
            "transformer_pred": transformer_preds,
        }
    )
    df.to_csv(output_dir / "validation_predictions.csv", index=False)

    print("BOW Metrics", bow_metrics)
    print("Transformer Metrics", transformer_metrics)


if __name__ == "__main__":
    main()
