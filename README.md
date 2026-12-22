# Swiggy Care Copilot

A reproducible, CPU-friendly customer-care analytics and AI prototype built from **synthetic data only**. It predicts refund risk, segments customers, triages support tickets, retrieves policy passages, and exposes the workflow through a local FastAPI service.

> This is an educational simulation. It is not affiliated with Swiggy and contains no real customer information.

## Overview

| Part | Deliverable |
|---|---|
| A | Deterministic data generation, audit, cleaning, feature engineering |
| B | K-means customer segments, refund-risk models, threshold/cost analysis, fairness check |
| C | Ticket cleaning, TF-IDF classifier, 384-dimensional embedding + PyTorch classifier |
| D | Policy section/fixed-size chunking, embeddings, retrieval evaluation, deterministic mock LLM |
| E | Tool-using care agent, order lookup, compensation, risk scoring, conversation and vector memory |
| F | FastAPI endpoints, request log, batch prediction and model card |

## Setup

Python 3.13.5 is the reference runtime used to generate the committed artifacts. Create and activate a virtual environment, then install pinned dependencies:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The `sentence-transformers/all-MiniLM-L6-v2` model is public and keyless. On first use, `sentence-transformers` downloads it from Hugging Face and caches it locally. To use the real MiniLM model, set `SWIGGY_USE_MINILM=1` before running the pipeline (PowerShell: `$env:SWIGGY_USE_MINILM="1"`; macOS/Linux: `export SWIGGY_USE_MINILM=1`). When the model cannot be downloaded (for example, in an offline environment), the repository uses a deterministic 384-dimensional hashing fallback so tests and the rest of the application remain runnable. The committed embedding classifier was trained with that offline fallback; it is not a MiniLM-trained artifact. Re-run `python -m src.embedding_model` with MiniLM enabled before claiming MiniLM model metrics.

## How to reproduce

From the repository root:

```bash
python src/generate_data.py
python run_project.py
python -m src.embedding_model
python scripts/api_smoke.py
python scripts/benchmark.py
pytest -q
```

`run_project.py` regenerates processed datasets, reports and serialized models. Do not hand-edit `data/raw/`; it is produced by the fixed-seed generator. Commit the generated raw files and the derived artifacts required by the brief.

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── app.py
├── run_project.py
├── data/
│   ├── raw/                 # generated source files; do not edit
│   └── processed/           # derived CSV/JSON artifacts
├── docs/                    # Markdown reports and model card
├── models/                  # serialized model artifacts
├── notebooks/               # optional exploration only
├── prompts/system_prompt.md
├── scripts/benchmark.py
├── src/                     # reusable implementation
└── tests/test_core.py
```

## Versions used

Pinned package versions are listed in `requirements.txt`. The reference run records the actual interpreter and library versions in `docs/data_audit.md`; that file is authoritative for the committed run. The reference runtime was Python 3.13.5, NumPy 2.3.5, pandas 2.2.3 and scikit-learn 1.8.0.

## Local API

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

- `GET /health` — service and model version.
- `POST /predict-risk` — refund-risk probability and threshold flag. Required input is the cleaned order record (including `customer_id`).
- `POST /triage` — ticket category and confidence.
- `POST /ask` — care-agent answer and tool trace; send `message` and `session_id`.

Example requests:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/triage -H "Content-Type: application/json" -d '{"ticket_text":"My order is very late"}'
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"message":"How long does UPI refund take?","session_id":"demo"}'
```

## Batch prediction and benchmark

Use `predict_one` for a single incoming order and `predict_batch(input_csv, output_csv)` for a CSV. Run `python scripts/benchmark.py` to measure local latency. Batch and real-time predictions share the same serialized model and feature construction.

## Results summary

Run `python run_project.py` before quoting results. The reports in `docs/` are generated from the committed synthetic data. Reference results from the committed run are summarized below; see each report for full tables and limitations.

| Component | Reference result |
|---|---|
| Refund-risk model | Logistic Regression champion; test ROC AUC 0.7956; F1 0.3620; selected threshold 0.50 |
| Ticket classifier | TF-IDF + Logistic Regression macro-F1 0.9336; PyTorch MLP (offline hash embeddings) macro-F1 0.9276 |
| Policy RAG | Section chunking hit@1 12/12 (100%); hit@3 12/12 (100%) |

The model comparison is in `docs/modelling_report.md`; ticket results are in `docs/text_report.md`; policy retrieval results are in `docs/rag_report.md`. Re-run after changing the dependency environment because metrics can vary by library version.

## Model card

**Intended use:** educational demonstration of customer-care triage and operational prioritization on synthetic order records. It is not suitable for real customer decisions without independent validation, privacy/security review, policy approval and human oversight.

**Data:** fixed-seed synthetic data generated by `src/generate_data.py`; no real Swiggy or customer records. Synthetic relationships do not represent real-world performance.

**Target:** `refund_requested` indicates a synthetic refund request. The model estimates association with that target; it does not establish that a refund is deserved or should be denied.

**Metrics:** use the measured held-out ROC AUC, F1, precision and recall in `docs/modelling_report.md`. Threshold selection minimizes the assignment's stated INR cost (false positive INR 15; false negative INR 120) on the test set, so this threshold estimate is optimistic and must be revalidated on a separate operational validation set.

**Fairness:** the held-out city-tier gaps were 0.0786 for predicted-risk share, 0.0577 for recall and 0.0375 for precision (`docs/modelling_report.md`). We do not treat these synthetic-data estimates as evidence of production fairness; Tier-2 positive sample size is small and requires monitoring.

**Limitations:** synthetic data, injected duplicates/outliers, missingness assumptions, class imbalance, possible proxy effects, small subgroup sample sizes, distribution shift, and no real customer feedback. The model must never autonomously deny refunds.

**Human oversight:** a trained care professional reviews high-risk or disputed cases. Customers must have a clear appeal path. Policy answers must cite the handbook and be checked against current approved policy.

## Monitoring and retraining plan

Monitor at least weekly: (1) refund-request prevalence and calibration, triggering investigation if prevalence shifts by more than 20% relative to the trailing 8-week baseline; (2) delivery-delay and order-value feature distributions using PSI, triggering review above 0.20; (3) precision/recall and ROC AUC on subsequently labelled outcomes, triggering review if ROC AUC falls by 0.05 or recall falls by 10 percentage points; (4) ticket-category mix and classifier macro-F1, triggering review after a 0.05 decline; (5) policy retrieval hit@1/hit@3 after every handbook revision, requiring re-indexing and approval if any in-scope query fails. Retraining requires a versioned data snapshot, time-based holdout, cross-validation, subgroup review, calibration, documented approval and rollback plan.

## Versioning

For this one-repository assignment, all required files are committed on `main` so the grader can reproduce the work from one public link. In a production workflow, Git should version source code, tests, prompts, requirements, reports, schemas and model-registry metadata. A data/model versioning tool such as DVC should track immutable raw/processed dataset snapshots, feature tables, embedding stores and serialized model artifacts, with hashes referenced from Git. This repository commits the generated data and models directly because the brief requires one self-contained repository. Code alone cannot reproduce a trained model: the exact data snapshot, generator seed, dependency versions, cleaning/feature schema, train/test split, hyperparameters and serialized weights all affect the result. `models/model_v1.pkl` is the untuned random-forest baseline; `models/model_v2.pkl` is the champion selected by training-only cross-validation; `models/segmenter.pkl` and `models/ticket_mlp_v1.pt` store the customer segmentation and ticket neural network. `models/model_registry.md` records model metadata.

## Responsible AI checklist

- [x] Data representativeness limitations stated (synthetic data only; Model card and `docs/data_audit.md`).
- [x] Missing values and outliers handled and documented (`docs/data_audit.md`, `docs/eda_findings.md`).
- [x] Bias/fairness evaluated by city tier (`docs/modelling_report.md`).
- [x] Stability evaluated using stratified cross-validation (`docs/modelling_report.md`).
- [x] Explainability reported using permutation importance (`docs/modelling_report.md`).
- [x] Privacy: synthetic data only; no secrets or personal records (`data/raw/`, Model card).
- [x] Human oversight and appeal path required; no automatic refund denial (Model card).
- [x] Monitoring signals and review triggers documented (Monitoring and retraining plan).

## Reproducibility and versions

Pinned versions are in `requirements.txt`. The project is designed to run locally on CPU; XGBoost and PyTorch may take several minutes. The sentence-transformer model is cached after first download. No API key, paid service, or cloud deployment is required.
