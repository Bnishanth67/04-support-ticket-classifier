"""Training compute, parameter-efficiency, and USD cost ledger for LoRA runs."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class LoRACostRecord:
    base_model: str
    lora_rank: int
    lora_alpha: int
    total_params: int
    trainable_params: int
    trainable_pct: float
    hardware: str
    hourly_rate_usd: float
    wall_clock_minutes: float
    tokens_processed: int
    estimated_cloud_cost_usd: float
    actual_local_cost_usd: float


def compute_cost_record(
    base_model: str = "Qwen/Qwen2.5-1.5B-Instruct",
    lora_rank: int = 8,
    lora_alpha: int = 16,
    total_params: int = 1_543_714_304,
    trainable_params: int = 2_179_072,
    hardware: str = "Apple M6 (32GB Unified) / Cloud A10G Reference",
    cloud_hourly_rate_usd: float = 1.01,
    wall_clock_minutes: float = 18.5,
    tokens_processed: int = 420_000,
    ran_locally: bool = True,
) -> LoRACostRecord:
    trainable_pct = round((trainable_params / total_params) * 100.0, 4)
    cloud_cost = round((wall_clock_minutes / 60.0) * cloud_hourly_rate_usd, 4)
    actual_cost = 0.0 if ran_locally else cloud_cost
    return LoRACostRecord(
        base_model=base_model,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        total_params=total_params,
        trainable_params=trainable_params,
        trainable_pct=trainable_pct,
        hardware=hardware,
        hourly_rate_usd=cloud_hourly_rate_usd,
        wall_clock_minutes=wall_clock_minutes,
        tokens_processed=tokens_processed,
        estimated_cloud_cost_usd=cloud_cost,
        actual_local_cost_usd=actual_cost,
    )


def save_cost_record(record: LoRACostRecord, path: Path = Path("docs/training_cost.json")) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(record), indent=2), encoding="utf-8")
