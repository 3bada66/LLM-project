# Course Concepts Audit

## 1. Artificial Neural Networks – TensorFlow
- **Status:** Not applied
- **Evidence:** `requirements.txt` lists `torch`, not `tensorflow`. No TensorFlow/Keras import anywhere.
- **Files:** `requirements.txt`
- **Why missing:** Project chose PyTorch as its DL backend.
- **Why acceptable:** PyTorch covers the same ANN fundamentals (layers, backprop, optimizers). TensorFlow is a framework choice, not a concept gap.

---

## 2. Convolutional Neural Networks (CNNs)
- **Status:** Not applied
- **Evidence:** No `Conv1D`, `Conv2D`, or convolutional layer in any model file.
- **Files:** `src/models/bert.py`, `src/models/classic.py`
- **Why missing:** Project is text-only intent classification.
- **Why acceptable:** CNNs are a vision/sequence architecture not required for sentence-level intent classification with BERT.

---

## 3. Deep Learning for Image Processing
- **Status:** Not applied
- **Evidence:** No image imports (`PIL`, `cv2`, `torchvision`), no image data. All data is text JSONL.
- **Files:** `requirements.txt`, `data/intent-detection-train.jsonl`
- **Why missing:** Project domain is NLP, not computer vision.
- **Why acceptable:** Image processing is irrelevant to an NLP chatbot intent classifier.

---

## 4. Introduction to Natural Language Processing
- **Status:** Applied
- **Evidence:** TF-IDF vectorization, custom `simple_tokenizer` with a 36-entry **contraction expansion** lookup table (e.g. `"don't"` → `"do not"`) applied before tokenization, text normalization (lowercasing, apostrophe stripping, whitespace collapse), rule-based augmentation (prefix/suffix/synonym injection). Contraction expansion directly addresses a classic NLP vocabulary-fragmentation problem: contracted and expanded forms now share the same tokens in the TF-IDF vocabulary.
- **Files:** `src/models/classic.py`, `src/data/data_augmentation.py`

---

## 5. Deep Learning for Natural Language Processing
- **Status:** Applied
- **Evidence:** `BertForSequenceClassification` fine-tuned via full PyTorch training loop — `loss.backward()`, `optimizer.step()`, `scheduler.step()`, AdamW optimizer, linear warmup over the first 10% of training steps, `DataLoader` batching, class-weighted loss. Additionally: a per-epoch **validation loop** computes macro F1 on a held-out validation split; **early stopping** (patience = 2) halts training when validation F1 stops improving and restores the best checkpoint via `copy.deepcopy(model.state_dict())`. Confidence scores are produced by applying `torch.softmax` over output logits.
- **Files:** `src/models/bert.py` (lines 118–201)

---

## 6. Transformers – BERT & NER
- **Status:** Partially applied
- **Evidence (BERT):** `BertForSequenceClassification`, `BertTokenizer`, `bert-base-uncased`, max_len=128, configured in `config/settings.yaml`. Full fine-tuning loop with AdamW, linear warmup (10% of steps), per-epoch validation on macro F1, early stopping with best-checkpoint restoration, dynamic `num_labels` inferred from `LabelEncoder.classes_` (no hardcoded class count), and softmax-based confidence scores.
- **Evidence (NER):** None. Data schema has only document-level `label` field. No `BertForTokenClassification`, no BIO tags, no token-level output. This is sentence classification, not NER.
- **Files:** `src/models/bert.py`, `config/settings.yaml`
- **Why NER missing:** Project task is intent classification (one label per sentence), not entity extraction (one label per token).
- **Why acceptable:** BERT is fully exercised for its core use case; NER is a separate downstream task not relevant to intent detection.

---

## 7. Multilingual Named Entity Recognition with Transformers
- **Status:** Not applied
- **Evidence:** Model is `bert-base-uncased` (English-only). No `mBERT`, `XLM-RoBERTa`, no language config, no BIO/IOB tags, no token classification pipeline anywhere.
- **Files:** `config/settings.yaml`, `src/models/bert.py`
- **Why missing:** Project is monolingual English, sentence-level classification.
- **Why acceptable:** Multilingual NER is a distinct specialization. An English intent classifier has no requirement for it.

---

## Summary

| # | Concept | Status |
|---|---------|--------|
| 1 | ANNs – TensorFlow | Not applied (PyTorch used instead) |
| 2 | CNNs | Not applied |
| 3 | DL for Image Processing | Not applied |
| 4 | Intro to NLP | **Applied** |
| 5 | DL for NLP | **Applied** |
| 6 | Transformers – BERT & NER | **Partially applied** (BERT yes, NER no) |
| 7 | Multilingual NER with Transformers | Not applied |

**Covered:** Intro NLP, DL for NLP, Transformers/BERT

**Missing:** TensorFlow, CNNs, Image Processing, NER, Multilingual NER

---

## Verdict

The project is **valid and coherent as an NLP intent-classification final project**. Concepts 4, 5, and the BERT half of 6 are directly and correctly implemented, and have been strengthened with additional real contributions: contraction expansion in the tokenizer (Concept 4), a full validation loop with early stopping and best-checkpoint restoration (Concept 5), and dynamic label inference with confidence scoring in BERT (Concept 6). The missing concepts (TensorFlow, CNNs, image processing, NER, multilingual) are architecturally irrelevant to the task — sentence-level English intent classification does not require vision pipelines, token-level labels, or multilingual models. The absence of TensorFlow is a framework choice, not a knowledge gap. The project demonstrates a complete, non-trivial NLP pipeline: preprocessing → classical baseline with confidence → BERT fine-tuning with early stopping → structured evaluation with per-class error analysis → interactive demo app.
