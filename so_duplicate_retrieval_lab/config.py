from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path).expanduser().resolve()
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config at {path} must be a mapping.")
    cfg["_config_path"] = str(path)
    cfg["_config_dir"] = str(path.parent)
    cfg["_project_root"] = str(Path.cwd().resolve())
    return cfg


def resolve_path(cfg: Dict[str, Any], value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    base = Path(cfg.get("_project_root", cfg["_config_dir"]))
    return (base / path).resolve()
