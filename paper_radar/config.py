"""Configuration loading with dotted-path access and sane defaults."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Dict, Optional

from .utils import ensure_dir, read_json

try:  # PyYAML is present in most Python setups; fall back to JSON if not.
    import yaml  # type: ignore
except Exception:  # pragma: no cover
    yaml = None


DEFAULTS: Dict[str, Any] = {
    "product": {"name": "Paper Radar", "tagline": "", "language": "zh"},
    "sources": {
        "arxiv": {
            "categories": ["cs.AI", "cs.DC", "cs.OS"],
            "lookback_days": 1,
            "max_backfill_days": 5,
            "max_results": 1500,
            "page_size": 200,
            "request_interval_sec": 3.2,
        },
        "hf_daily": {"enabled": True, "lookback_days": 3},
        "fulltext": {
            "enabled": True,
            "max_papers": 18,
            "max_chars": 60000,
            "sources": ["arxiv_html", "ar5iv"],
        },
    },
    "interests": {"topics": {}, "negative_keywords": []},
    "scoring": {
        "weights": {
            "relevance": 0.38,
            "novelty": 0.16,
            "rigor": 0.16,
            "impact": 0.18,
            "clarity": 0.12,
        },
        "systems_category_bonus": 0.03,
        "llm_blend_alpha": 0.35,
        "llm_prefilter_top_n": 60,
        "llm_batch_size": 8,
        "llm_summary_tiers": ["focus"],
        "explain_top_n": 30,
        "tiers": {
            "focus_count": 5,
            "worth_count": 12,
            "min_focus_score": 0.52,
            "min_worth_score": 0.38,
        },
        "venues": [],
    },
    "llm": {
        "enabled": True,
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com",
        "model": "deepseek-chat",
        "api_key_env": "DEEPSEEK_API_KEY",
        "temperature": 0.2,
        "max_tokens": 2600,
        "timeout_sec": 150,
        "max_calls_per_run": 40,
        "prompt_version": "v1",
        "cache_enabled": True,
        "models": {"scoring": "", "summary": "", "qa": ""},
    },
    "report": {
        "dir": "reports",
        "data_dir": "data",
        "top_table_rows": 60,
        "archive_page_size": 5,
        "open_after": False,
        "keep_days": 90,
    },
}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


class Config:
    """Thin wrapper so call sites read like ``cfg.p("scoring.weights.relevance", 0.3)``."""

    def __init__(self, data: Dict[str, Any], path: Optional[Path] = None):
        self.data = data
        self.path = Path(path).resolve() if path else None
        self.root = self.path.parent if self.path else Path.cwd()

    # ---------------------------------------------------------------- load
    @classmethod
    def load(cls, path: Optional[str] = None) -> "Config":
        candidates = []
        if path:
            candidates.append(Path(path))
        if os.environ.get("PAPER_RADAR_CONFIG"):
            candidates.append(Path(os.environ["PAPER_RADAR_CONFIG"]))
        candidates.append(Path.cwd() / "config.yaml")
        candidates.append(Path(__file__).resolve().parent.parent / "config.yaml")

        for candidate in candidates:
            if candidate and candidate.exists():
                raw = cls._read(candidate)
                cfg = cls(_deep_merge(DEFAULTS, raw or {}), candidate)
                cfg._apply_env_overrides()
                cfg._prepare_paths()
                return cfg

        cfg = cls(copy.deepcopy(DEFAULTS), Path.cwd() / "config.yaml")
        cfg._apply_env_overrides()
        cfg._prepare_paths()
        return cfg

    def _apply_env_overrides(self) -> None:
        """Small escape hatch for CI, mock servers and per-run overrides."""
        overrides = {
            "PAPER_RADAR_LLM_BASE_URL": "llm.base_url",
            "PAPER_RADAR_LLM_MODEL": "llm.model",
            "PAPER_RADAR_LLM_API_KEY_ENV": "llm.api_key_env",
            "PAPER_RADAR_DATA_DIR": "report.data_dir",
            "PAPER_RADAR_REPORTS_DIR": "report.dir",
        }
        for env_key, dotted in overrides.items():
            value = os.environ.get(env_key)
            if value:
                self.set(dotted, value)

    @staticmethod
    def _read(path: Path) -> Dict[str, Any]:
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".json",) or yaml is None:
            import json

            return json.loads(text)
        return yaml.safe_load(text) or {}

    def _prepare_paths(self) -> None:
        for key in ("data_dir", "dir"):
            raw = self.p("report." + key, None)
            if not raw:
                continue
            p = Path(raw)
            if not p.is_absolute():
                p = self.root / p
            self.data["report"][key] = str(p)
        ensure_dir(self.data_dir)
        ensure_dir(self.reports_dir)

    # ------------------------------------------------------------- access
    def p(self, dotted: str, default: Any = None) -> Any:
        node: Any = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node = self.data
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value

    @property
    def data_dir(self) -> Path:
        p = Path(self.p("report.data_dir", "data"))
        ensure_dir(p)
        return p

    @property
    def reports_dir(self) -> Path:
        p = Path(self.p("report.dir", "reports"))
        ensure_dir(p)
        return p

    @property
    def cache_dir(self) -> Path:
        p = self.data_dir / "cache"
        ensure_dir(p)
        return p

    @property
    def db_path(self) -> Path:
        return self.data_dir / "paper_radar.db"

    @property
    def topics(self) -> Dict[str, Any]:
        return self.p("interests.topics", {}) or {}

    @property
    def categories(self) -> list:
        return list(self.p("sources.arxiv.categories", []) or [])

    @property
    def weights(self) -> Dict[str, float]:
        weights = dict(self.p("scoring.weights", {}) or {})
        total = sum(float(v) for v in weights.values()) or 1.0
        return {k: float(v) / total for k, v in weights.items()}

    def dump_effective(self) -> Dict[str, Any]:
        return copy.deepcopy(self.data)


def write_default_config(path: Path) -> Path:
    """Write the packaged config (if available) to ``path``."""
    packaged = Path(__file__).resolve().parent.parent / "config.yaml"
    target = Path(path)
    ensure_dir(target.parent)
    if packaged.exists() and packaged.resolve() != target.resolve():
        target.write_text(packaged.read_text(encoding="utf-8"), encoding="utf-8")
    return target
