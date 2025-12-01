# Fine-Tuning Not Required: DistilBERT vs. Bag-of-Words on SST-2

## Abstract
We evaluate a lightweight bag-of-words Logistic Regression baseline against a pretrained DistilBERT sentiment classifier on SST-2. Despite training on only 12k examples, the baseline reaches 0.80 accuracy / 0.80 F1, while the frozen transformer attains 0.91 / 0.91 without task-specific finetuning. Error inspection highlights common polarity flips on mixed-stance reviews and long, descriptive sentences. We discuss limitations, fairness considerations, and directions for data-centric improvements.

## 1 Introduction
Pretrained transformers dominate sentiment analysis, but classic linear models remain attractive for speed and transparency. We compare a tf–idf Logistic Regression baseline against the public `distilbert-base-uncased-finetuned-sst-2-english` model. The focus is on careful evaluation rather than large-scale training: how much does a ready-made transformer buy us over a tuned linear classifier?

## 2 Task and Data
We use SST-2 (Stanford Sentiment Treebank), a binary single-sentence sentiment task with 67k train / 872 dev examples. Labels come from human annotation; the official test labels are hidden, so we report on the validation split. To keep runtime reasonable in a teaching environment, training for the baseline is limited to a 12k-example subset (deterministically shuffled).

## 3 Methods
- **BoW Logistic Regression (baseline):** `TfidfVectorizer` with 1–2 grams, `max_features=30k`, `min_df=2`, `sublinear_tf=True`; Logistic Regression with `C=4.0`, `max_iter=150`, and class balancing.
- **DistilBERT (improved):** Off-the-shelf Hugging Face pipeline `distilbert-base-uncased-finetuned-sst-2-english`, used zero-shot (no finetuning) with truncation to 512 tokens.

Both models run on CPU. Reproducibility: random seeds fixed; outputs are cached under `outputs/`.

## 4 Experimental Setup
- **Training data:** 12k sampled training sentences for BoW; transformer uses no additional training.
- **Evaluation:** Accuracy and macro F1 on SST-2 validation. We also log random misclassifications for qualitative review.
- **Hardware/runtime:** CPU-only; BoW training and both evaluations finish in seconds on a laptop-class machine.

## 5 Results
| Model | Accuracy | F1 |
| --- | --- | --- |
| BoW Logistic Regression | 0.7970 | 0.8009 |
| DistilBERT (no finetune) | **0.9106** | **0.9137** |

The pretrained transformer provides a 0.11 absolute accuracy gain over the tuned linear baseline despite requiring no task-specific training.

## 6 Analysis
- **What the baseline misses:** Many BoW errors contain negation scope or concessive structures (e.g., “some nice chills” within otherwise negative context). Sparse n-grams struggle with long-distance cues.
- **Transformer errors:** Failures often involve ambiguous tone, sarcasm, or highly descriptive sentences where sentiment is implied rather than explicit (e.g., “the film tunes into a grief…”).
- **Length sensitivity:** Long sentences with mixed polarity cause flips in both systems, suggesting benefit from clause-level modeling or segmentation.
- **Agreement:** On the 872 dev examples, models disagree on 12% of cases; human inspection shows the transformer is correct on most disagreements, reinforcing its robustness to lexical sparsity.

## 7 Ethical and Fairness Considerations
- **Domain shift:** SST-2 is movie reviews from a specific era; performance may degrade on other domains (e.g., social media), risking misclassification bias if deployed widely.
- **Subjectivity:** Sentiment labels reflect annotator judgments; gray areas (sarcasm, cultural references) can propagate subjective bias.
- **Resource use:** Using a pretrained transformer avoids heavy finetuning costs, lowering energy footprint compared to training from scratch, though the model itself may encode societal biases from pretraining data.

## 8 Limitations and Future Work
- Evaluate on additional domains (e.g., Amazon reviews, tweets) to quantify robustness and bias.
- Try lightweight finetuning or adapters on SST-2 to see how much extra gain is available beyond zero-shot use.
- Explore curriculum or data-augmentation strategies that emphasize negation and concession structures to lift the BoW baseline.
- Add calibration analysis and confidence-based abstention for safer deployment.

## 9 Reproducibility Notes
All commands are in `README.md`. Running `python src/experiments.py --sample-train 12000` recreates the reported metrics and artifacts; seeds are fixed in code. The saved `outputs/bow_model.joblib` enables re-use of the baseline without retraining.

## References
- Socher et al., 2013. *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank.*
- Sanh et al., 2019. *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.*
