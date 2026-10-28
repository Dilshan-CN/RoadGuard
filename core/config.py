"""
RoadGuard AI – central configuration loader.
Reads config.yaml (path overridable via ROADGUARD_CONFIG env var).
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config.yaml"


def load_config(path: Optional[str] = None) -> Dict[str, Any]:
    """Load YAML config from disk.  Returns a plain dict."""
    config_path = Path(path or os.getenv("ROADGUARD_CONFIG", str(_DEFAULT_CONFIG_PATH)))
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data or {}


class Config:
    """Thin wrapper that gives attribute-style access to nested config values."""

    def __init__(self, path: Optional[str] = None):
        self._data = load_config(path)

    # ── top-level sections ──────────────────────────────────────────────────
    @property
    def detection(self) -> Dict[str, Any]:
        return self._data.get("detection", {})

    @property
    def tracking(self) -> Dict[str, Any]:
        return self._data.get("tracking", {})

    @property
    def movement(self) -> Dict[str, Any]:
        return self._data.get("movement", {})

    @property
    def accident_detection(self) -> Dict[str, Any]:
        return self._data.get("accident_detection", {})

    @property
    def evidence(self) -> Dict[str, Any]:
        return self._data.get("evidence", {})

    @property
    def alerts(self) -> Dict[str, Any]:
        return self._data.get("alerts", {})

    @property
    def camera(self) -> Dict[str, Any]:
        return self._data.get("camera", {})

    @property
    def backend(self) -> Dict[str, Any]:
        return self._data.get("backend", {})

    @property
    def logging(self) -> Dict[str, Any]:
        return self._data.get("logging", {})

    # ── convenience helpers ─────────────────────────────────────────────────
    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def get_nested(self, *keys: str, default: Any = None) -> Any:
        """Return self._data[keys[0]][keys[1]]… or default."""
        node = self._data
        for k in keys:
            if not isinstance(node, dict):
                return default
            node = node.get(k, default)
        return node


# Module-level singleton – import this everywhere.
_cfg: Optional[Config] = None


def get_config(path: Optional[str] = None) -> Config:
    """Return (and lazily create) the module-level Config singleton."""
    global _cfg
    if _cfg is None:
        _cfg = Config(path)
    return _cfg


def reset_config() -> None:
    """Force reload – useful in tests."""
    global _cfg
    _cfg = None
