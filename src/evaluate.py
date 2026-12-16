"""Evaluation comparing keyword rule baseline vs. TF-IDF + Logistic Regression classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np


def _load_jsonl(path: Path) -> List[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def rule_baseline_predict(text: str) -> dict:
    """Simple keyword rule baseline for support ticket triage."""
    t = text.lower()
    if "refund" in t or "charge" in t:
        return {"category": "billing_refund", "priority": "P2", "team": "billing_ops", "requires_escalation": False}
    if "503" in t or "outage" in t:
        return {"category": "outage_incident", "priority": "P2", "team": "sre_oncall", "requires_escalation": True}
    return {"category": "analytics_request", "priority": "P3", "team": "support_general", "requires_escalation": False}


def classifier_predict(artifact: dict, text: str) -> dict:
    X = artifact["vectorizer"].transform([text]).toarray()
    Z = X @ artifact["B"]
    X_features = np.hstack([X, Z])
    return {
        "category": str(artifact["clf_cat"].predict(X_features)[0]),
        "priority": str(artifact["clf_prio"].predict(X_features)[0]),
        "team": str(artifact["clf_team"].predict(X_features)[0]),
        "requires_escalation": bool(artifact["clf_esc"].predict(X_features)[0]),
    }


def evaluate_before_after(
    test_path: Path = Path("data/test.jsonl"),
    model_path: Path = Path("models/ticket_classifier.joblib"),
    out_path: Path = Path("docs/eval_report.json"),
) -> Dict[str, dict]:
    rows = _load_jsonl(test_path)
    artifact = joblib.load(model_path)

    def _score(preds: List[dict]) -> dict:
        n = len(rows)
        cat_acc = sum(p["category"] == r["target"]["category"] for p, r in zip(preds, rows)) / n
        prio_acc = sum(p["priority"] == r["target"]["priority"] for p, r in zip(preds, rows)) / n
        team_acc = sum(p["team"] == r["target"]["team"] for p, r in zip(preds, rows)) / n
        esc_acc = sum(
            p["requires_escalation"] == r["target"]["requires_escalation"]
            for p, r in zip(preds, rows)
        ) / n
        exact_all = sum(p == r["target"] for p, r in zip(preds, rows)) / n
        return {
            "category_accuracy": round(cat_acc, 4),
            "priority_accuracy": round(prio_acc, 4),
            "team_accuracy": round(team_acc, 4),
            "escalation_accuracy": round(esc_acc, 4),
            "exact_json_match": round(exact_all, 4),
        }

    baseline_preds = [rule_baseline_predict(r["input"]) for r in rows]
    clf_preds = [classifier_predict(artifact, r["input"]) for r in rows]

    report = {
        "test_samples": len(rows),
        "rule_baseline": _score(baseline_preds),
        "tfidf_logreg_classifier": _score(clf_preds),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = evaluate_before_after()
    print(json.dumps(res, indent=2))
