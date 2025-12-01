import argparse
from pathlib import Path
from typing import List

from joblib import load
from transformers import pipeline


LABEL_MAP = {0: "negative", 1: "positive"}


def load_transformer():
    return pipeline(
        "text-classification",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        truncation=True,
        device=-1,
    )


def load_bow(model_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"Missing {model_path}. Run src/experiments.py first.")
    return load(model_path)


def predict_texts(texts: List[str], model_name: str):
    if model_name == "transformer":
        clf = load_transformer()
        outputs = clf(texts)
        preds = [1 if o["label"] == "POSITIVE" else 0 for o in outputs]
    elif model_name == "bow":
        clf = load_bow(Path("outputs/bow_model.joblib"))
        preds = clf.predict(texts)
    else:
        raise ValueError(f"Unknown model {model_name}")
    return preds


def main():
    parser = argparse.ArgumentParser(description="Quick sentiment demo")
    parser.add_argument("text", nargs="*", help="Texts to classify. If empty, reads --file.")
    parser.add_argument("--file", type=Path, help="Optional file with one text per line.")
    parser.add_argument("--model", choices=["transformer", "bow"], default="transformer")
    args = parser.parse_args()

    texts = args.text
    if not texts and args.file:
        texts = [line.strip() for line in args.file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not texts:
        raise SystemExit("Provide text arguments or a --file to classify.")

    preds = predict_texts(texts, args.model)
    for text, pred in zip(texts, preds):
        print(f"[{LABEL_MAP[int(pred)]}] {text}")


if __name__ == "__main__":
    main()
