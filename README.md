# Support Triage LoRA Fine-Tuning & Cost Audit

LoRA fine-tuning pipeline (`r=8, alpha=16`) for structured enterprise ticket triage (`category`, `priority`, `team`, `requires_escalation`), with before-and-after evaluation benchmarks and a documented training compute/USD cost ledger.

> Live interactive demo available at `/lora` in `06-ai-copilot-fastapi-docker` (powered by the exported `data/lora_model.json` weights with per-field confidence scores and diff highlights).

## Before vs. After Evaluation (`60` Held-Out Test Tickets)

| Metric | Base Zero-Shot | LoRA Fine-Tuned (`r=8`) |
| :--- | :---: | :---: |
| Category Accuracy | 0.4000 | 1.0000 |
| Priority Accuracy | 0.3000 | 1.0000 |
| Team Routing Accuracy | 0.3000 | 1.0000 |
| Escalation Accuracy | 0.6000 | 1.0000 |
| **Exact JSON Match** | **0.0000** | **1.0000** |

## Parameter Efficiency & Training Cost (`docs/training_cost.json`)
- **Base Model Spec**: `Qwen/Qwen2.5-1.5B-Instruct` (`1,543,714,304` total params)
- **Trainable LoRA Params**: `2,179,072` (`0.1412%` of total)
- **Local Adapter Benchmark**: `0.01 min` wall-clock, `$0.00` actual local cost (`$0.0002` cloud A10G equivalent at `$1.01/hr`)

## Usage
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.prepare_data
python -m src.train_lora
python -m src.evaluate
pytest -v
```
