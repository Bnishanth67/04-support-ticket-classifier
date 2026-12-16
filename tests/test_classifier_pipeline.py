"""Tests for synthetic dataset generation, TF-IDF + logistic regression training, and evaluation."""

from pathlib import Path

from src.evaluate import evaluate_before_after
from src.prepare_data import generate_datasets
from src.train_classifier import train_ticket_classifier


def test_end_to_end_classifier_improvement(tmp_path: Path):
    data_dir = tmp_path / "data"
    counts = generate_datasets(data_dir, n_train=80, n_val=20, n_test=30)
    assert counts == {"train": 80, "val": 20, "test": 30}

    model_path = tmp_path / "classifier.joblib"
    train_ticket_classifier(data_dir / "train.jsonl", model_path, proj_dim=8)

    eval_out = tmp_path / "eval.json"
    report = evaluate_before_after(data_dir / "test.jsonl", model_path, eval_out)
    before = report["rule_baseline"]["exact_json_match"]
    after = report["tfidf_logreg_classifier"]["exact_json_match"]
    assert after > before
    assert after >= 0.90
