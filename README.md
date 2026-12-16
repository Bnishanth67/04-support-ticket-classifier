# Support Ticket Text Classifier

TF-IDF + random projection + multi-head logistic regression classifier for structured support ticket triage (`category`, `priority`, `team`, `requires_escalation`), benchmarked against a keyword rule baseline.

> Live interactive demo available at `/classifier` in `06-ai-copilot-fastapi-docker` (powered by exported JSON weights from this pipeline).

## Synthetic Template Dataset Note
`data/train.jsonl` (180 rows), `data/val.jsonl` (30 rows), and `data/test.jsonl` (60 rows) are synthetic tickets generated from the same 10 templates with randomized prefixes and suffixes (`src/prepare_data.py`). Because train and test share the same 10 underlying templates, the linear classifier achieves 100% exact match on this synthetic test split.

## Rule Baseline vs. Classifier (`60` Synthetic Test Tickets)

Generated via `python -m src.evaluate` (`docs/eval_report.json`):

| Metric | Rule Baseline | TF-IDF + LogReg Classifier |
| :--- | :---: | :---: |
| Category Accuracy | 0.4000 | 1.0000 |
| Priority Accuracy | 0.3000 | 1.0000 |
| Team Routing Accuracy | 0.3000 | 1.0000 |
| Escalation Accuracy | 0.6000 | 1.0000 |
| **Exact JSON Match** | **0.0000** | **1.0000** |

## Usage
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.prepare_data
python -m src.train_classifier
python -m src.evaluate
pytest -v
```
