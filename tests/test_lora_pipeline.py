"""Tests for dataset generation, LoRA cost logging, and before/after evals."""

from pathlib import Path

from src.cost_logger import compute_cost_record
from src.evaluate import evaluate_before_after
from src.prepare_data import generate_datasets
from src.train_lora import build_hf_lora_config, train_local_lowrank_adapter


def test_lora_config_and_cost_math():
    cfg = build_hf_lora_config(r=8, alpha=16)
    assert cfg["r"] == 8
    rec = compute_cost_record(ran_locally=False, wall_clock_minutes=30.0, cloud_hourly_rate_usd=1.0)
    assert rec.estimated_cloud_cost_usd == 0.5
    assert rec.trainable_pct < 1.0


def test_end_to_end_lora_before_after_improvement(tmp_path: Path):
    data_dir = tmp_path / "data"
    counts = generate_datasets(data_dir, n_train=80, n_val=20, n_test=30)
    assert counts == {"train": 80, "val": 20, "test": 30}

    adapter_path = tmp_path / "adapter.joblib"
    train_local_lowrank_adapter(data_dir / "train.jsonl", adapter_path, rank=8)

    eval_out = tmp_path / "eval.json"
    report = evaluate_before_after(data_dir / "test.jsonl", adapter_path, eval_out)
    before = report["before_base_zero_shot"]["exact_json_match"]
    after = report["after_lora_finetuned"]["exact_json_match"]
    assert after > before
    assert after >= 0.90
