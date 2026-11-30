"""Registro dos sistemas do benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

SYSTEM_NAMES = ("pt_oie", "ud_baseline")


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def build_system(name: str, config: dict[str, Any]):
    if name == "pt_oie":
        from .systems.pt_oie import PTOIESystem

        return PTOIESystem(config)
    if name == "ud_baseline":
        from .systems.pt_oie import UDBaselineSystem

        return UDBaselineSystem(config)
    raise ValueError(f"sistema desconhecido: {name}")


def system_config_path(configs_dir: str | Path, name: str) -> Path:
    return Path(configs_dir) / "systems" / f"{name}.yaml"
