"""Tabelas de métricas, métricas de execução e tabela LaTeX."""

from __future__ import annotations

import csv
import statistics
from pathlib import Path
from typing import Any

from .schemas import read_jsonl


def write_csv(path: str | Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, delimiter=";")
        w.writeheader()
        w.writerows(rows)


def runtime_metrics(raw_path: str | Path, system: str) -> dict[str, Any]:
    rows = read_jsonl(raw_path)
    durations = [
        r["runtime"].get("duration_seconds", 0.0)
        for r in rows
        if isinstance(r.get("runtime"), dict)
    ]
    n_err = sum(1 for r in rows if r["status"] != "ok")
    n_triples = sum(r.get("n_triples", 0) for r in rows)
    per_sent = [r.get("n_triples", 0) for r in rows if r["status"] == "ok"]
    out: dict[str, Any] = {
        "system": system,
        "n_sentences": len(rows),
        "n_sentences_error": n_err,
        "failure_rate": n_err / len(rows) if rows else 0.0,
        "n_triples": n_triples,
        "triples_per_sentence_mean": statistics.mean(per_sent) if per_sent else 0.0,
        "triples_per_sentence_median": statistics.median(per_sent) if per_sent else 0.0,
        "total_seconds": sum(durations),
        "mean_seconds": statistics.mean(durations) if durations else 0.0,
        "median_seconds": statistics.median(durations) if durations else 0.0,
        "p95_seconds": (
            sorted(durations)[max(0, int(0.95 * len(durations)) - 1)] if durations else 0.0
        ),
        "sentences_per_second": (
            len(durations) / sum(durations) if durations and sum(durations) > 0 else 0.0
        ),
    }
    return out
