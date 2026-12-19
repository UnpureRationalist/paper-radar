"""Hugging Face Daily Papers client - a cheap external 'what people care about' signal."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

from .config import Config
from .utils import day_range, log, read_json, write_json

API = "https://huggingface.co/api/daily_papers"
USER_AGENT = "paper-radar/0.1"


def _get_json(url: str, timeout: int = 30, retries: int = 2) -> Any:
    last: Optional[Exception] = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (attempt + 1))
    log("  HF Daily Papers 请求失败：%s" % last)
    return None


def _norm_id(value: str) -> str:
    value = (value or "").strip()
    if value.startswith("http"):
        value = value.rstrip("/").split("/")[-1]
    for suffix in ("v1", "v2", "v3", "v4", "v5"):
        if value.endswith(suffix) and value[:-2].replace(".", "").isdigit():
            return value[:-2]
    return value


def fetch_signals(
    cfg: Config, day: str, offline: bool = False, force: bool = False
) -> Dict[str, Dict[str, Any]]:
    """Return {arxiv_id: {upvotes, date, title, github_repo, github_stars}}."""
    if not cfg.p("sources.hf_daily.enabled", True):
        return {}

    lookback = int(cfg.p("sources.hf_daily.lookback_days", 3) or 3)
    days = day_range(day, lookback)
    cache_path = cfg.cache_dir / ("hf_daily_%s_%s.json" % (days[0], days[-1]))
    if cache_path.exists() and not force:
        cached = read_json(cache_path, {})
        if cached.get("signals"):
            log("HF Daily：命中缓存（%s 篇有信号）" % len(cached["signals"]))
            return cached["signals"]

    if offline:
        return {}

    signals: Dict[str, Dict[str, Any]] = {}
    for d in days:
        url = "%s?date=%s" % (API, d)
        payload = _get_json(url)
        if not isinstance(payload, list):
            continue
        for item in payload:
            paper = item.get("paper") or {}
            pid = _norm_id(str(paper.get("id") or ""))
            if not pid:
                continue
            upvotes = int(paper.get("upvotes") or item.get("upvotes") or 0)
            prev = signals.get(pid)
            if prev and prev.get("upvotes", 0) >= upvotes:
                continue
            signals[pid] = {
                "upvotes": upvotes,
                "date": d,
                "title": paper.get("title") or item.get("title") or "",
                "github_repo": paper.get("githubRepo") or "",
                "github_stars": int(paper.get("githubStars") or 0),
            }
        time.sleep(0.4)

    write_json(cache_path, {"days": days, "signals": signals})
    log("HF Daily：%s 篇有社区信号" % len(signals))
    return signals
