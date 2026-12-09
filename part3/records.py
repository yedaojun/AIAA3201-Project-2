"""Paths and structured files for the final Part 3 implementation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from experiment_utils.common import ROOT

CATEGORIES = ("candle", "capsules", "cashew", "chewinggum", "fryum", "pipe_fryum")
SHOTS = (1, 2, 4, 8)
SEEDS = (0, 1, 2)
OUTPUT = ROOT / "results/part3_final"


def setting_folder(shots: int, seed: int) -> Path:
    if shots not in SHOTS or seed not in SEEDS:
        raise ValueError("Unsupported shot or seed")
    return OUTPUT / f"shot_{shots}" / f"seed_{seed}"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def read_keyed(path: Path, key: str) -> dict[str, dict]:
    rows = read_rows(path)
    result = {r[key]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate key {key} in {path}")
    return result


def write_rows(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Empty table: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
