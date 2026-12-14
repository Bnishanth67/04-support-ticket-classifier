"""Generate train/val/test JSONL datasets for structured support & analytics triage."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Dict, List

TEMPLATES = [
    ("Snowflake warehouse query timed out after 300s on BI_WH dashboard", "data_warehouse", "P1", "data_platform", True),
    ("Tableau extract refresh failed due to expired Snowflake OAuth token", "data_warehouse", "P1", "data_platform", True),
    ("Duplicate charge of $450 appeared on monthly SaaS invoice", "billing_refund", "P2", "billing_ops", True),
    ("Customer requested refund of $85 for accidental double-click renewal", "billing_refund", "P3", "billing_ops", False),
    ("API returning HTTP 429 Too Many Requests for enterprise webhook client", "api_rate_limit", "P2", "platform_api", False),
    ("Production checkout service returning 503 across us-east for 20 minutes", "outage_incident", "P1", "sre_oncall", True),
    ("Unmasked SSN detected in staging analytics export table", "pii_security", "P1", "security_ops", True),
    ("Requesting quarterly IAM access review for finance analyst role", "access_request", "P3", "iam_admin", False),
    ("Need new dbt metric definition added to revenue semantic layer", "analytics_request", "P3", "analytics_eng", False),
    ("Docker health check failing on port 8000 during staging rollout", "cicd_deploy", "P2", "devops", False),
]

NOISE_PREFIXES = [
    "URGENT:",
    "Hi team,",
    "Customer reported:",
    "Automated alert -",
    "Follow-up from Slack:",
    "Ticket #4921:",
]

NOISE_SUFFIXES = [
    "Please advise ASAP.",
    "Impact: multiple enterprise accounts.",
    "Happened after the 06:00 EST deploy.",
    "Needs structured triage routing.",
    "Logged by support shift lead.",
]


def generate_datasets(
    out_dir: Path = Path("data"),
    seed: int = 42,
    n_train: int = 180,
    n_val: int = 30,
    n_test: int = 60,
) -> Dict[str, int]:
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    def _make_split(n: int, split_tag: str) -> List[dict]:
        rows = []
        for i in range(n):
            base_text, cat, prio, team, esc = TEMPLATES[i % len(TEMPLATES)]
            prefix = rng.choice(NOISE_PREFIXES)
            suffix = rng.choice(NOISE_SUFFIXES)
            ticket_text = f"{prefix} {base_text} ({split_tag}-{i}). {suffix}"
            target = {
                "category": cat,
                "priority": prio,
                "team": team,
                "requires_escalation": esc,
            }
            rows.append(
                {
                    "id": f"{split_tag}_{i:04d}",
                    "input": ticket_text,
                    "target": target,
                }
            )
        rng.shuffle(rows)
        return rows

    splits = {
        "train": _make_split(n_train, "tr"),
        "val": _make_split(n_val, "va"),
        "test": _make_split(n_test, "te"),
    }
    for name, rows in splits.items():
        path = out_dir / f"{name}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return {k: len(v) for k, v in splits.items()}


if __name__ == "__main__":
    counts = generate_datasets()
    print(json.dumps(counts, indent=2))
