# SST-2 Sentiment Analysis – Baseline vs. DistilBERT

Small final-project skeleton that compares a classic bag-of-words Logistic Regression baseline against a pretrained DistilBERT sentiment classifier on SST-2. The repo includes runnable code, saved outputs, qualitative error samples, and a brief CLI demo.

## Setup
- Python 3.10+ recommended.
- Install dependencies:  
  ```bash
  pip install -r requirements.txt
  ```

## Run the experiments
Trains the BoW baseline (subsamples 12k training examples for speed), evaluates both systems on SST-2 validation, and stores artifacts under `outputs/`.
```bash
python src/experiments.py --sample-train 12000
```

Key files produced:
- `outputs/bow_metrics.json`, `outputs/transformer_metrics.json`, `outputs/summary.json`
- `outputs/validation_predictions.csv` (gold labels + both model predictions)
- `outputs/bow_errors.json`, `outputs/transformer_errors.json` (random error samples)
- `outputs/bow_model.joblib` (pickle of the trained Logistic Regression pipeline)

## Minimal interface / demo
Classify raw text with either model (defaults to DistilBERT):
```bash
python src/demo.py "this movie is fantastic!" "the pacing was awful"
python src/demo.py --model bow "simple bag of words demo"  # requires bow_model.joblib
```
You can also pass `--file your_texts.txt` (one text per line).

## Repository layout
- `src/experiments.py` — data loading, BoW training, transformer inference, metric & artifact dumping.
- `src/demo.py` — quick CLI for human-facing demos.
- `outputs/` — cached metrics, predictions, errors, and the saved BoW model.
- `report.md` — short-paper style writeup summarizing the project.
- `requirements.txt` — reproducible dependencies.
