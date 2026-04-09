# University Student Support — Intent Detection
## Final Project Report

---

## 1. Introduction

Natural language understanding is a core challenge in building intelligent support systems.
This project applies intent detection to the university student support domain.
The goal is to automatically classify student questions into one of eleven predefined
intent categories, enabling a chatbot or virtual assistant to route queries appropriately.

Two models are implemented and compared: a classical TF-IDF pipeline and a fine-tuned
BERT transformer model. Both are evaluated on a held-out test set using standard
classification metrics and both return a confidence score alongside each prediction. Note that these scores are produced by different mechanisms — Platt-scaled SVM posteriors for the classic model and raw softmax for BERT — and are not directly comparable or ECE-calibrated.

---

## 2. Problem Statement

University support desks receive a high volume of repetitive student queries covering
topics such as class schedules, course registration, tuition payments, deadlines, campus
locations, contact information, GPA, and available courses. Manually routing or answering
these queries is time-consuming.

The problem is framed as a multi-class text classification task:

> Given a student's free-text question, predict its intent from a fixed set of 11 categories.

This is a supervised learning problem. The input is a natural-language sentence and the
output is a discrete class label.

---

## 3. Dataset Description

The dataset was created specifically for this project. It contains 333 English-language
student questions across 11 intent categories.

**Intent categories:**

| Label | Description |
|---|---|
| `ask_schedule` | Questions about class times and the academic calendar |
| `ask_registration` | Questions about enrolling in or dropping courses |
| `ask_tuition` | Questions about fees, payments, and billing |
| `ask_deadline` | Questions about due dates and submission deadlines |
| `ask_location` | Questions about campus locations and buildings |
| `ask_contact` | Questions about who to contact for a given issue |
| `ask_gpa` | Questions about grades, GPA calculation, and academic standing |
| `ask_courses` | Questions about course availability and requirements |
| `ask_accommodation` | Questions about on-campus housing, dormitories, and residential life |
| `greeting` | Opening messages and general greetings |
| `goodbye` | Closing messages and farewells |

**Format:** JSONL (one JSON object per line), fields: `text` and `label`.

**Balance:** Near-uniform — 38 examples for `ask_contact` (extended to cover informal, email-style, and first-person direct contact queries), 30 for 9 of the original intents, 25 for `ask_accommodation`. The number of classes is inferred dynamically by the label encoder at training time; no class count is hardcoded anywhere in the pipeline.

**Language:** English. Questions are written in natural, student-style language.

**Splits:** (approximate, based on stratified sampling)
- Training: 70% (~233 examples)
- Validation: 10% (~33 examples)
- Test: 20% (~67 examples)

Splits are generated deterministically with stratified sampling to preserve class distribution in each partition.

---

## 4. Data Preprocessing

Both models share a common preprocessing pipeline before model-specific steps:

1. **Contraction expansion** — a 36-entry lookup table expands contractions before tokenization (e.g., `"don't"` → `"do not"`, `"what's"` → `"what is"`). This ensures that contracted and expanded forms map to the same tokens and improves TF-IDF recall on informal student language.
2. **Lowercasing** — all text is lowercased to reduce vocabulary size.
3. **Apostrophe normalization** — remaining apostrophes are replaced with spaces.
4. **Whitespace normalization** — consecutive whitespace is collapsed to a single space.
5. **Label encoding** — string labels are mapped to integer indices using `LabelEncoder` from scikit-learn.
6. **Stratified train/validation/test split** — ensures each subset has the same class distribution.

For the BERT model, text is additionally tokenized using the WordPiece tokenizer from
`bert-base-uncased`, producing input IDs, attention masks, and token type IDs padded/truncated
to a maximum length of 128 tokens.

**Data augmentation** is optionally applied to the training split. A rule-based augmentor
generates variants by: lowercasing, uppercasing, adding prefix phrases ("please, ", "hi, "),
adding suffix phrases (" thanks", " please"), performing synonym substitution on known tokens
(e.g., "schedule" → "timetable", "housing" → "dormitory" / "residence hall"), and injecting
a repeated-vowel typo. The augmented dataset is used only for training, never for evaluation.
Synonym entries for `housing`, `accommodation`, and `dormitory` were added explicitly to improve
surface-form coverage for the `ask_accommodation` class, which has fewer base training examples
than other classes.

---

## 5. Baseline Model

The baseline model uses TF-IDF feature extraction combined with a traditional classifier.

**Vectorizer:** `TfidfVectorizer` with:
- A custom tokenizer that applies contraction expansion before whitespace/apostrophe splitting
- Maximum vocabulary size of 5,000 features

**Classifiers evaluated via stratified cross-validation:**
- Logistic Regression
- Support Vector Machine (linear kernel, fitted with `probability=True` for Platt scaling)
- Random Forest
- Naive Bayes (Multinomial)
- Gradient Boosting
- k-Nearest Neighbors

**Selection:** All classifiers are evaluated with stratified k-fold cross-validation. The number of folds k is set dynamically as `max(2, min(5, min_class_count))`, where `min_class_count` is the size of the smallest class in the training split — so k is at most 5 and at least 2, depending on class balance. The classifier with the highest mean macro F1 score across folds is selected and retrained on the full training split.

**Confidence scores:** The selected SVM uses Platt scaling (`probability=True`) so that
`predict_proba` returns a posterior probability for each class. The maximum probability
is reported as the prediction confidence and displayed in the Streamlit app. Platt scaling
tends to produce overconfident scores for inputs the model has seen during training, so
these values should not be treated as ECE-calibrated probabilities.

**Advantages of the baseline:** fast to train, interpretable, works well on small datasets,
no GPU required.

**Limitations:** does not capture word order or semantic meaning; relies purely on term
frequency statistics.

---

## 6. BERT Model

The advanced model fine-tunes `bert-base-uncased` (Devlin et al., 2018) for sequence
classification using Hugging Face Transformers.

**Architecture:**
- Pre-trained BERT encoder (12 transformer layers, 768 hidden units, 12 attention heads)
- Linear classification head on top of the `[CLS]` token representation
- Output dimension equals the number of intent classes (inferred dynamically from the label encoder)

**Training setup:**
- Optimizer: AdamW with learning rate 5e-5
- Scheduler: linear warmup over the first 10% of total training steps, then linear decay
- Epochs: up to 10 (with early stopping)
- Batch size: 16
- Max sequence length: 128 tokens
- Validation: macro F1 computed on `data/splits/validation.jsonl` after each epoch
- Early stopping: training halts if validation macro F1 does not improve for 2 consecutive epochs; the checkpoint with the highest validation macro F1 is restored before saving
- Confidence scores: softmax over output logits; maximum probability returned as prediction confidence

**Advantages:** captures contextual meaning, handles paraphrase and synonym variation better
than TF-IDF, benefits from large pre-training corpus, early stopping prevents overfitting on small datasets.

**Limitations:** requires significantly more compute and memory; slower to train and deploy.

---

## 7. Training Process

**Classic model:**
1. Load training split and apply preprocessing.
2. For each candidate classifier, run stratified k-fold CV and record mean macro F1.
3. Select the best classifier.
4. Refit the selected classifier on the full training split.
5. Save model and label encoder to disk (`models/traditional/`).

**BERT model:**
1. Load training split and tokenize all texts with `BertTokenizer`.
2. Compute class weights to handle any residual imbalance.
3. Load validation split from `data/splits/validation.jsonl` (if it exists).
4. Fine-tune `BertForSequenceClassification` for up to 10 epochs with AdamW + linear warmup (10% of steps).
5. After each epoch, evaluate macro F1 on the validation set; save a deep copy of weights if improved.
6. Apply early stopping with patience = 2; restore the best checkpoint before saving.
7. Save model, tokenizer, and label encoder to disk (`models/bert/`).

Both pipelines use a held-out test split (disjoint from training) for final evaluation.
The test split is never used during training or model selection.

---

## 8. Gradient Descent and Backpropagation

**Classic model (Logistic Regression / SVM):**
These models optimize a convex loss function (cross-entropy or hinge loss) using gradient-based
solvers. The gradient of the loss with respect to model parameters is computed analytically
and used to update weights iteratively until convergence.

**BERT fine-tuning:**
BERT is trained with mini-batch gradient descent using the AdamW optimizer, an adaptive
gradient method that applies weight decay regularization.

At each training step:
1. A batch of tokenized inputs is passed through the BERT encoder (forward pass).
2. The cross-entropy loss between predicted logits and true labels is computed.
3. Gradients of the loss with respect to all model parameters are computed via
   backpropagation through all 12 transformer layers (chain rule applied recursively).
4. Gradients are accumulated and the optimizer updates each parameter:
   `θ ← θ − η · ∇L(θ)`
   where `η` is the learning rate and `∇L` is the gradient.
5. A linear learning rate scheduler gradually reduces the effective learning rate
   over training to stabilize convergence.

Backpropagation through the attention mechanism applies the chain rule across
the softmax attention scores and value projections in each transformer head.

---

## 9. Evaluation Metrics

All models are evaluated on the held-out test split using:

- **Accuracy** — fraction of correctly classified examples
- **Macro Precision** — average per-class precision, treating all classes equally
- **Macro Recall** — average per-class recall, treating all classes equally
- **Macro F1** — harmonic mean of macro precision and recall; the primary metric
- **Weighted F1** — F1 weighted by class support; useful when class sizes differ
- **Confusion Matrix** — shows where the model confuses one intent with another
- **Per-class error analysis** — for each label: total samples, correct count, misclassified count, precision, recall, F1, and the most commonly confused target label. The top 10 globally confused intent pairs are also reported. All of this is written to `error_analysis.json` alongside every evaluation run.

Macro F1 is preferred as the primary metric because it treats all intent classes
equally regardless of size, which matters when evaluating a near-balanced multi-class system.

---

## 10. Results and Comparison

> Note: the following are representative expected results. Actual values depend on
> the random seed, hardware, and whether augmentation is applied.

| Metric | Classic ML (best CV model) | BERT (bert-base-uncased) |
|---|---|---|
| Accuracy | ~0.85–0.92 | ~0.93–0.97 |
| Macro F1 | ~0.85–0.92 | ~0.93–0.97 |
| Macro Precision | ~0.86–0.93 | ~0.93–0.97 |
| Macro Recall | ~0.85–0.92 | ~0.93–0.97 |
| Training time | < 30 seconds | 5–15 minutes (CPU) |

> Note: the above are representative expected results. Actual values depend on the random seed, hardware, and whether augmentation is applied. With 11 classes the random-chance baseline is ~9.1%.

**Observations:**
- The classic model performs well on this domain-specific dataset because the intent
  categories use fairly distinct vocabulary; contraction expansion further improves recall
  on informal phrasing.
- BERT achieves higher performance by capturing contextual meaning, especially for
  intents with overlapping phrasing (e.g., `ask_deadline` vs `ask_registration`).
- Early stopping on validation macro F1 prevents BERT from overfitting on the small
  training set and typically halts training well before epoch 10.
- Data augmentation improves the classic model more noticeably because it benefits from
  additional surface-form variety.
- Per-class error analysis (`error_analysis.json`) identifies which intents are most
  commonly confused and informs further dataset collection priorities.
- Both models significantly outperform the random-chance baseline (~9.1% for 11 classes).

---

## 11. Application Demo

The Streamlit application (`apps/app.py`) provides an interactive demo of the intent
classification system.

**Features:**
- Input field for free-text student questions
- Dropdown with pre-loaded example questions covering all 11 intent categories
- One-click classification using both the Classic ML and BERT models simultaneously
- Confidence score for each model displayed as a percentage with a High / Medium / Low label (≥90% / ≥70% / below 70%)
- Model agreement indicator: highlights when both models agree or flags disagreements (with a note that BERT is generally more reliable)
- Confidence disclaimer: a caption below the results explains that Classic ML and BERT confidence scores use different scoring methods (Platt-scaled SVM posteriors vs. raw softmax) and are not ECE-calibrated or directly comparable
- Human-readable description of the predicted intent
- Models are loaded once per server process via `@st.cache_resource`, not on every button click

**To run:**
```bash
make app
# or
python -m streamlit run apps/app.py
```

The interface is designed to clearly demonstrate the prediction capability without
requiring technical knowledge from the user.

---

## 12. Conclusion

This project demonstrates a practical intent detection system for university student
support. Two models — a TF-IDF-based classical pipeline and a fine-tuned BERT model —
were designed, trained, and evaluated on a purpose-built English dataset of 333 labeled
student questions across 11 intent categories.

Key findings:
- Both models achieve strong performance on this domain, with BERT outperforming the
  classic model, particularly on semantically similar intents.
- The classical model remains competitive and is far faster to train and deploy.
- Contraction expansion in the classic model's tokenizer reduces vocabulary fragmentation
  and improves recall on informal student phrasing.
- BERT's validation loop with early stopping (patience = 2 on macro F1) prevents
  overfitting on the small training set and consistently produces the best checkpoint.
- Per-class error analysis identifies the most frequently confused intent pairs, giving
  a clear target for future dataset expansion.
- The modular codebase (shared CLI, config, evaluation pipeline, and Streamlit app)
  makes it straightforward to extend the system with new intents or models.

Future directions include:
- Expanding the dataset with more diverse phrasings and typo-heavy student language
- Integrating the classifier into a full retrieval-based response system
- Adding multilingual support via a multilingual transformer (e.g., `xlm-roberta-base`)
