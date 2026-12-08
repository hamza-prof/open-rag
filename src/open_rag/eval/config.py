"""Evaluation sweep configuration and YAML loader (Phase 2A)."""

from __future__ import annotations

from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["EvalSweepConfig", "load_eval_config"]


class EvalSweepConfig(BaseModel):
    """Configuration for an ``openrag eval`` sweep or live-store evaluation."""

    model_config = ConfigDict(extra="forbid")

    dataset: str = "golden.jsonl"
    path: str | None = None
    chunkers: list[str] = Field(default_factory=list)
    chunk_sizes: list[int] = Field(default_factory=list)
    overlaps: list[int | None] = Field(default_factory=list)
    models: list[str] = Field(default_factory=list)
    token_budget: int = 2048
    k_values: list[int] = Field(default_factory=lambda: [5])
    hit_threshold: float = 0.5
    bootstrap_samples: int = 1000
    seed: int = 42
    cache_path: str | None = ".openrag/eval_cache.db"
    include_drafts: bool = False
    skip_invalid: bool = False
    live: bool = False

    @model_validator(mode="after")
    def _check_fields(self) -> Self:
        if self.token_budget <= 0:
            raise ValueError("token_budget must be > 0")
        if not self.k_values or any(k <= 0 for k in self.k_values):
            raise ValueError("k_values must be non-empty positive integers")
        if not (0.0 < self.hit_threshold <= 1.0):
            raise ValueError("hit_threshold must be in (0, 1]")
        if any(s <= 0 for s in self.chunk_sizes):
            raise ValueError("chunk_sizes must be positive integers")
        if any(ov is not None and ov < 0 for ov in self.overlaps):
            raise ValueError("overlaps must be >= 0")
        if self.bootstrap_samples < 0:
            raise ValueError("bootstrap_samples must be >= 0")
        return self


def load_eval_config(path: str | Path) -> EvalSweepConfig:
    """Load and validate an ``eval.yaml`` file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"eval config not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"eval config {p} must be a YAML mapping")
    return EvalSweepConfig.model_validate(raw)
