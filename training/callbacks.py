"""Logging, checkpointing, and gradient-diagnostic callbacks."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import torch


def compute_grad_norm(loss: torch.Tensor, model: torch.nn.Module) -> float:
    """Measure L2 gradient norm of a single scalar loss without mutating `.grad`."""
    params = [p for p in model.parameters() if p.requires_grad]
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    sq_sum = 0.0
    for g in grads:
        if g is not None:
            sq_sum += float(g.detach().pow(2).sum().item())
    return sq_sum**0.5


class MetricsLogger:
    """Append-only CSV and JSONL metrics recorder."""

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.train_csv = run_dir / "train_log.csv"
        self.eval_csv = run_dir / "eval_log.csv"
        self._train_header_written = self.train_csv.exists()
        self._eval_header_written = self.eval_csv.exists()

    def log_train(self, row: dict[str, Any]) -> None:
        write_header = not self._train_header_written
        with open(self.train_csv, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
                self._train_header_written = True
            writer.writerow(row)

    def log_eval(self, row: dict[str, Any]) -> None:
        write_header = not self._eval_header_written
        with open(self.eval_csv, "a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
                self._eval_header_written = True
            writer.writerow(row)

    def save_summary(self, summary: dict[str, Any]) -> None:
        with open(self.run_dir / "summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
