"""Content-addressed cache for LLM results.

The cache lives under ``data/cache/llm`` which is already restored/saved by the
GitHub Actions cache, so re-running a digest for the same day (or re-running the
backfill after a failure) costs zero tokens for unchanged papers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional

from .utils import ensure_dir, read_json, write_json


class LLMCache:
    def __init__(self, cache_dir: Any, enabled: bool = True):
        self.enabled = bool(enabled)
        self.dir: Optional[Path] = ensure_dir(cache_dir) if self.enabled else None
        self.hits = 0
        self.misses = 0
        self.writes = 0

    @staticmethod
    def make_key(*parts: Any) -> str:
        digest = hashlib.sha1()
        for part in parts:
            if not isinstance(part, str):
                part = json.dumps(part, ensure_ascii=False, sort_keys=True, default=str)
            digest.update(part.encode("utf-8", "replace"))
            digest.update(b"\x1f")
        return digest.hexdigest()

    def _path(self, key: str) -> Path:
        assert self.dir is not None
        return self.dir / key[:2] / (key + ".json")

    def get(self, key: str) -> Optional[dict]:
        if not self.enabled:
            self.misses += 1
            return None
        data = read_json(self._path(key), None)
        if isinstance(data, dict):
            self.hits += 1
            return data
        self.misses += 1
        return None

    def put(self, key: str, value: dict) -> None:
        if not self.enabled:
            return
        write_json(self._path(key), value)
        self.writes += 1
