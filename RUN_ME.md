# Run Me

## Before You Start

Make sure you have the following installed:

- Python 3.10+
- pip
- make (Windows: install via [GnuWin32](http://gnuwin32.sourceforge.net/packages/make.htm) or use Git Bash)
- Git
- ~3 GB free disk space (for BERT model weights)
- GPU optional — CPU works for both models

---

## Step 1 — Create a virtual environment

```bash
python -m venv .venv
```

## Step 2 — Activate the virtual environment

**Windows:**
```bash
.venv\Scripts\activate
```

**Mac / Linux:**
```bash
source .venv/bin/activate
```

## Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

## Step 4 — Prepare the dataset splits

```bash
make prepare-data
```

If `make` doesn't work:
```bash
python -m src.cli.main prepare-data --dataset data/intent-detection-train.jsonl
```

This creates `data/splits/train.jsonl`, `validation.jsonl`, and `test.jsonl`.


## Step 5 — (Optional) Augment the training data

```bash
make augment-data
```

If `make` doesn't work:
```bash
python -m src.cli.main augment-data --dataset data/splits/train.jsonl
```

Generates additional training variants to balance classes.

## Step 6 — Train the models

Train the classic ML model:
```bash
make train MODEL=classic
```

If `make` doesn't work:
```bash
python -m src.cli.main train --model classic --dataset data/splits/train_expanded.jsonl
```

Train the BERT model *(slower, downloads ~400 MB on first run)*:
```bash
make train MODEL=bert
```

If `make` doesn't work:
```bash
python -m src.cli.main train --model bert --dataset data/splits/train_expanded.jsonl
```

## Step 7 — Evaluate the models

```bash
make evaluate MODEL=classic
```

If `make` doesn't work:
```bash
python -m src.cli.main evaluate --model classic
```

```bash
make evaluate MODEL=bert
```

If `make` doesn't work:
```bash
python -m src.cli.main evaluate --model bert
```

Results are saved to `outputs/evaluations/`. Each run produces:
- `metrics.json`, `classification_report.json`, `confusion_matrix.json`, `predictions.json`
- `error_analysis.json` — per-class error breakdown and top confused label pairs

## Step 7a — (Optional) Robustness evaluation

Requires the perturbed stress-test dataset. Generate it first if it doesn't exist:

```bash
python analysis/scripts/generate_stress_test.py
```

Then run:

```bash
python -m src.cli.main evaluate-robustness
```

This evaluates both classic and BERT on the perturbed dataset and logs a side-by-side accuracy / macro F1 comparison.

## Step 8 — Run the demo app

```bash
make app
```

If `make` doesn't work:
```bash
python -m streamlit run apps/app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.
