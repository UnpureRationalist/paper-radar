"""arXiv Atom API client: one calendar day of submissions across categories."""
from __future__ import annotations

import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import Config
from .models import Paper
from .utils import clean_text, day_range, ensure_dir, log, read_json, shift_day, write_json

ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"
API = "https://export.arxiv.org/api/query"
USER_AGENT = "paper-radar/0.1 (+https://arxiv.org/help/api; research digest tool)"


class ArxivError(RuntimeError):
    pass


def _get(url: str, timeout: int = 120, retries: int = 7) -> bytes:
    """GET with patient backoff; arXiv 429/503 is usually transient throttling."""
    last: Optional[Exception] = None
    delays = [10, 20, 30, 45, 60, 90, 120]
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    raise ArxivError("HTTP %s" % resp.status)
                return resp.read()
        except Exception as exc:  # noqa: BLE001 - network layer, retry everything
            last = exc
            if attempt >= retries - 1:
                break
            wait = delays[min(attempt, len(delays) - 1)]
            retry_after = None
            if isinstance(exc, urllib.error.HTTPError) and exc.headers:
                retry_after = exc.headers.get("Retry-After")
            if retry_after and str(retry_after).strip().isdigit():
                wait = max(wait, int(str(retry_after).strip()))
            log("  arXiv 请求失败（%s），%ss 后重试 %s/%s" % (exc, wait, attempt + 1, retries))
            time.sleep(wait)
    raise ArxivError("arXiv API unreachable: %s" % last) from last


def build_query(categories: List[str], start_day: str, end_day: str) -> str:
    cat_part = " OR ".join("cat:%s" % c for c in categories)
    window = "submittedDate:[%s0000 TO %s2359]" % (
        start_day.replace("-", ""),
        end_day.replace("-", ""),
    )
    return "(%s) AND %s" % (cat_part, window)


def _parse_entry(entry: ET.Element) -> Optional[Paper]:
    raw_id = entry.findtext("%sid" % ATOM, default="") or ""
    match = re.search(r"abs/([^\s]+?)(v\d+)?$", raw_id.strip())
    if not match:
        return None
    paper_id = match.group(1)
    title = clean_text(entry.findtext("%stitle" % ATOM, default="") or "")
    abstract = clean_text(entry.findtext("%ssummary" % ATOM, default="") or "")
    if not title:
        return None

    authors = [
        clean_text(node.findtext("%sname" % ATOM, default="") or "")
        for node in entry.findall("%sauthor" % ATOM)
    ]
    categories = [c.get("term", "") for c in entry.findall("%scategory" % ATOM) if c.get("term")]
    primary_node = entry.find("%sprimary_category" % ARXIV)
    primary = (
        primary_node.get("term", "")
        if primary_node is not None
        else (categories[0] if categories else "")
    )

    links = {}
    for link in entry.findall("%slink" % ATOM):
        rel = link.get("rel", "")
        title_attr = link.get("title", "")
        if rel == "alternate":
            links["abs"] = link.get("href", "")
        elif title_attr == "pdf" or rel == "related":
            links["pdf"] = link.get("href", "")

    return Paper(
        id=paper_id,
        title=title,
        abstract=abstract,
        authors=[a for a in authors if a],
        categories=categories,
        primary_category=primary,
        published=entry.findtext("%spublished" % ATOM, default="") or "",
        updated=entry.findtext("%supdated" % ATOM, default="") or "",
        comment=clean_text(entry.findtext("%scomment" % ARXIV, default="") or ""),
        journal_ref=clean_text(entry.findtext("%sjournal_ref" % ARXIV, default="") or ""),
        doi=clean_text(entry.findtext("%sdoi" % ARXIV, default="") or ""),
        abs_url=links.get("abs") or "https://arxiv.org/abs/%s" % paper_id,
        pdf_url=links.get("pdf") or "https://arxiv.org/pdf/%s" % paper_id,
    )


def fetch_day(
    cfg: Config,
    day: str,
    offline: bool = False,
    force: bool = False,
) -> List[Paper]:
    """Fetch submissions for the configured lookback window ending at ``day``."""
    categories = cfg.categories
    lookback = int(cfg.p("sources.arxiv.lookback_days", 1) or 1)
    window = day_range(day, lookback)
    tag = "-".join(c.replace(".", "") for c in categories)
    cache_name = "arxiv_%s_%s_%s.json" % (window[0], window[-1], tag)
    cache_path = cfg.cache_dir / cache_name

    if cache_path.exists() and not force:
        cached = read_json(cache_path, {})
        papers = [Paper.from_dict(d) for d in cached.get("papers", [])]
        if papers:
            log("arXiv：命中缓存 %s（%s 篇）" % (cache_path.name, len(papers)))
            return papers

    if offline:
        log("arXiv：离线模式且无缓存，返回空列表")
        return []

    query = build_query(categories, window[0], window[-1])
    page_size = int(cfg.p("sources.arxiv.page_size", 200) or 200)
    max_results = int(cfg.p("sources.arxiv.max_results", 1500) or 1500)
    interval = float(cfg.p("sources.arxiv.request_interval_sec", 3.2) or 3.2)

    log("arXiv：%s ~ %s | %s | 查询 %s" % (window[0], window[-1], "/".join(categories), query))
    papers: Dict[str, Paper] = {}
    start = 0
    first = True
    while start < max_results:
        params = {
            "search_query": query,
            "start": start,
            "max_results": min(page_size, max_results - start),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        url = API + "?" + urllib.parse.urlencode(params)
        if not first:
            time.sleep(interval)
        first = False
        raw = _get(url)
        try:
            root = ET.fromstring(raw)
        except ET.ParseError as exc:
            raise ArxivError("arXiv 返回了无法解析的内容: %s" % exc) from exc

        entries = root.findall("%sentry" % ATOM)
        if not entries:
            break
        for entry in entries:
            paper = _parse_entry(entry)
            if paper and paper.id not in papers:
                papers[paper.id] = paper
        log("  已获取 %s 篇（本页 %s）" % (len(papers), len(entries)))
        if len(entries) < params["max_results"]:
            break
        start += len(entries)

    result = sorted(papers.values(), key=lambda p: p.published, reverse=True)
    if result:
        ensure_dir(cache_path.parent)
        write_json(
            cache_path,
            {
                "day": day,
                "window": window,
                "categories": categories,
                "papers": [p.to_dict() for p in result],
            },
        )
        log("arXiv：共 %s 篇，已缓存" % len(result))
    else:
        log("arXiv：%s 没有已公告的论文（周末/公告延迟）" % day)
    return result


def fetch_latest(
    cfg: Config,
    day: str,
    offline: bool = False,
    force: bool = False,
    max_backfill: Optional[int] = None,
) -> Any:
    """Return (effective_day, papers), walking back when a day has no announcement.

    The arXiv API only exposes *announced* papers. Friday/Saturday submissions and
    the 14:00 ET cutoff mean "yesterday" can legitimately be empty, so the digest
    targets the most recent day that actually has data instead of failing.
    """
    if max_backfill is None:
        max_backfill = int(cfg.p("sources.arxiv.max_backfill_days", 5) or 5)
    for offset in range(max_backfill + 1):
        candidate = shift_day(day, -offset)
        papers = fetch_day(cfg, candidate, offline=offline, force=force)
        if papers:
            if offset:
                log("arXiv：%s 尚无公告数据，回退到 %s" % (day, candidate))
            return candidate, papers
    return day, []
