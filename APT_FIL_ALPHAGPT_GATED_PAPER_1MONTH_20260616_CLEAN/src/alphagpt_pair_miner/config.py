from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    with target.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {target}")
    return data


def project_path(path: str | Path, base_dir: str | Path) -> Path:
    value = Path(path)
    if value.is_absolute():
        return value
    return (Path(base_dir) / value).resolve()

