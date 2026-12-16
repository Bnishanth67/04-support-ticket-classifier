"""TF-IDF + random projection + logistic regression multi-head ticket classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


def _load_jsonl(path: Path) -> List[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def train_ticket_classifier(
    train_path: Path = Path("data/train.jsonl"),
    model_path: Path = Path("models/ticket_classifier.joblib"),
    proj_dim: int = 8,
) -> dict:
    """Train a TF-IDF + random projection + multi-head logistic regression classifier."""
    rows = _load_jsonl(train_path)
    texts = [r["input"] for r in rows]
    cats = [r["target"]["category"] for r in rows]
    prios = [r["target"]["priority"] for r in rows]
    teams = [r["target"]["team"] for r in rows]
    escs = [int(r["target"]["requires_escalation"]) for r in rows]

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=512)
    X = vec.fit_transform(texts).toarray()

    # Fixed Gaussian random projection concatenated with TF-IDF features
    rng = np.random.default_rng(42)
    d = X.shape[1]
    B = rng.normal(0, 0.1, size=(d, proj_dim))
    Z = X @ B
    X_features = np.hstack([X, Z])

    clf_cat = LogisticRegression(max_iter=500, C=2.0).fit(X_features, cats)
    clf_prio = LogisticRegression(max_iter=500, C=2.0).fit(X_features, prios)
    clf_team = LogisticRegression(max_iter=500, C=2.0).fit(X_features, teams)
    clf_esc = LogisticRegression(max_iter=500, C=2.0).fit(X_features, escs)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "proj_dim": proj_dim,
            "vectorizer": vec,
            "B": B,
            "clf_cat": clf_cat,
            "clf_prio": clf_prio,
            "clf_team": clf_team,
            "clf_esc": clf_esc,
        },
        model_path,
    )
    return {"model_path": str(model_path), "train_samples": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train support ticket classifier.")
    parser.add_argument("--train", type=Path, default=Path("data/train.jsonl"))
    parser.add_argument(
        "--out", type=Path, default=Path("models/ticket_classifier.joblib")
    )
    parser.add_argument("--proj-dim", type=int, default=8)
    args = parser.parse_args()
    res = train_ticket_classifier(args.train, args.out, args.proj_dim)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
