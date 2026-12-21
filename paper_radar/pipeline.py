"""End-to-end daily pipeline: fetch -> score -> index -> summarize -> report."""
from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from .config import Config
from .fetch_arxiv import fetch_day, fetch_latest
from .fetch_hf import fetch_signals
from .fulltext import build_chunks, fetch_for_papers
from .llm import build_client
from .models import Paper, Score
from .report import build_brief, write_report
from .scoring import Scored, score_papers
from .store import Store
from .summarize import summarize_papers
from .utils import log, now_iso, read_json, report_dir_for, resolve_day, shift_day


def _index(store: Store, papers: List[Paper], fulltexts: Dict[str, Dict[str, Any]], limit: int = 240) -> int:
    count = 0
    for paper in papers[:limit]:
        chunks = []
        if paper.abstract:
            chunks.append({"section": "Abstract", "text": paper.abstract})
        fulltext = fulltexts.get(paper.id)
        if fulltext:
            chunks.extend(build_chunks(fulltext))
        if chunks:
            store.save_chunks(paper.id, chunks)
            count += 1
    return count


def existing_report_meta(
    cfg: Config,
    day: str,
    llm_available: bool,
    force: bool = False,
) -> Optional[Dict[str, Any]]:
    """Return the existing report meta when this day is already summarized.

    A report generated in heuristic mode counts as done only when no LLM is
    available now; when an LLM is available the day is re-generated to upgrade
    its summaries. ``force=True`` always bypasses this guard.
    """
    if force:
        return None
    report_dir = report_dir_for(cfg.reports_dir, day)
    if not (report_dir / "brief.html").is_file():
        return None
    meta = read_json(report_dir / "meta.json", {})
    if not isinstance(meta, dict):
        meta = {}
    model = str(meta.get("llm_model") or "")
    if llm_available and model in ("", "heuristic"):
        return None
    return meta


def run_digest(
    cfg: Config,
    day: str,
    offline: bool = False,
    use_llm: bool = True,
    with_fulltext: bool = True,
    force: bool = False,
    llm_top: Optional[int] = None,
    allow_backfill: bool = True,
) -> Dict[str, Any]:
    started = time.time()
    store = Store(cfg.db_path)
    requested_day = day
    meta: Dict[str, Any] = {
        "started_at": now_iso(),
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "config": str(cfg.path) if cfg.path else "",
        "requested_day": requested_day,
    }
    store.start_run(day, meta)

    try:
        if allow_backfill:
            day, papers = fetch_latest(cfg, day, offline=offline, force=force)
        else:
            papers = fetch_day(cfg, day, offline=offline, force=force)
        if day != requested_day:
            meta["effective_day"] = day
            store.finish_run(requested_day, "superseded", meta)
            store.start_run(day, meta)
        if not papers:
            raise RuntimeError("没有抓到论文：检查网络 / 日期 / categories，或先用 --offline 复用缓存")

        llm_client = build_client(cfg) if use_llm else None
        llm_available = bool(llm_client and llm_client.available)
        existing_meta = existing_report_meta(cfg, day, llm_available, force)
        if existing_meta is not None:
            log("arXiv：%s 已有日报，跳过生成（已总结）" % day)
            meta["skipped"] = True
            meta["reason"] = "report_exists"
            meta["existing_llm_model"] = str(existing_meta.get("llm_model") or "")
            store.finish_run(day, "skipped", meta)
            report_dir = report_dir_for(cfg.reports_dir, day)
            return {
                "day": day,
                "skipped": True,
                "reason": "report_exists",
                "paths": {
                    "html": str(report_dir / "brief.html"),
                    "md": str(report_dir / "brief.md"),
                    "json": str(report_dir / "brief.json"),
                    "meta": str(report_dir / "meta.json"),
                },
                "meta": meta,
                "focus": [],
                "worth": [],
            }

        signals = fetch_signals(cfg, day, offline=offline, force=force)
        store.upsert_papers(papers)
        log(f"入库：{len(papers)} 篇，社区信号 {len(signals)} 条")

        llm = llm_client
        if llm is not None and not llm.available:
            log(f"LLM 未启用：{llm.reason_unavailable()}（本次仅用规则排序）")
            llm = None

        scored: List[Scored] = score_papers(
            cfg, papers, signals, llm=llm, use_llm=bool(llm), llm_top=llm_top
        )
        for item in scored:
            item.score.day = day
        store.save_scores(day, scored)

        focus_worth = [item.paper for item in scored if item.score.tier in ("focus", "worth")]
        fulltexts: Dict[str, Dict[str, Any]] = {}
        if with_fulltext and cfg.p("sources.fulltext.enabled", True):
            fulltexts = fetch_for_papers(cfg, focus_worth, offline=offline)

        indexed = _index(store, papers, fulltexts)
        log(f"索引：{indexed} 篇论文的摘要/全文片段")

        summary_tiers_raw = cfg.p("scoring.llm_summary_tiers", ["focus"]) or []
        if isinstance(summary_tiers_raw, str):
            summary_tiers_raw = [summary_tiers_raw]
        summary_tiers = set(summary_tiers_raw)
        llm_summary_ids = {item.paper.id for item in scored if item.score.tier in summary_tiers}
        summaries = summarize_papers(
            cfg,
            llm,
            focus_worth,
            {item.paper.id: item.score for item in scored},
            {item.paper.id: item.features for item in scored},
            fulltexts,
            use_llm=bool(llm),
            llm_ids=llm_summary_ids,
        )
        for paper_id, content in summaries.items():
            store.save_summary(paper_id, content, model=(llm.model_for("summary") if llm else "extractive"))

        elapsed = time.time() - started
        meta.update(
            {
                "candidates": len(papers),
                "scored": len(scored),
                "fulltext": len(fulltexts),
                "indexed": indexed,
                "llm_used": bool(llm),
                "llm_model": llm.model_for("scoring") if llm else "heuristic",
                "llm_calls": llm.calls if llm else 0,
                "llm_prompt_tokens": llm.prompt_tokens if llm else 0,
                "llm_completion_tokens": llm.completion_tokens if llm else 0,
                "llm_cache_hits": llm.cache.hits if llm else 0,
                "llm_cache_misses": llm.cache.misses if llm else 0,
                "elapsed_sec": round(elapsed, 1),
                "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            }
        )
        if llm:
            log(
                "LLM：%s 次调用，输入 %s / 输出 %s tokens，缓存命中 %s"
                % (llm.calls, llm.prompt_tokens, llm.completion_tokens, llm.cache.hits)
            )
        paths = write_report(day, store, cfg, meta)
        brief = build_brief(day, store, cfg, meta)
        store.finish_run(day, "ok", meta)

        return {
            "day": day,
            "paths": {k: str(v) for k, v in paths.items()},
            "meta": meta,
            "focus": [
                {
                    "rank": item["rank"],
                    "id": item["paper"]["id"],
                    "title": item["paper"]["title"],
                    "score": item["score"]["final"],
                    "one_liner": item["score"]["one_liner"],
                    "url": item["paper"]["abs_url"],
                }
                for item in brief["focus"]
            ],
            "worth": [
                {
                    "rank": item["rank"],
                    "id": item["paper"]["id"],
                    "title": item["paper"]["title"],
                    "score": item["score"]["final"],
                }
                for item in brief["worth"]
            ],
        }
    except Exception as exc:  # noqa: BLE001
        meta["error"] = str(exc)
        store.finish_run(day, "error", meta)
        store.close()
        raise
    finally:
        try:
            store.close()
        except Exception:  # noqa: BLE001
            pass


def run_backfill(
    cfg: Config,
    days: int = 7,
    end_day: Optional[str] = None,
    offline: bool = False,
    use_llm: bool = True,
    with_fulltext: bool = True,
    llm_top: Optional[int] = None,
    max_window: Optional[int] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Generate ``days`` daily reports by walking backwards from ``end_day``.

    Days without announced arXiv data (weekends/holidays) are skipped; days that
    already have a summarized report are counted but not regenerated (unless
    ``force``). The walk continues until ``days`` days are covered or the window
    is exhausted.
    """
    end = resolve_day(end_day)
    target = max(1, int(days))
    window = int(max_window or (target + 14))
    reports: List[Dict[str, Any]] = []
    existing: List[str] = []
    skipped: List[str] = []
    failed: List[str] = []

    for offset in range(window):
        candidate = shift_day(end, -offset)
        for attempt in range(1, 4):
            try:
                papers = fetch_day(cfg, candidate, offline=offline)
            except Exception as exc:  # noqa: BLE001
                if attempt == 3:
                    failed.append(candidate)
                    log("%s 抓取失败：%s" % (candidate, exc))
                else:
                    log("%s 抓取失败（%s），30s 后重试 %s/3" % (candidate, exc, attempt))
                    time.sleep(30)
                continue
            if not papers:
                skipped.append(candidate)
                log("跳过 %s（无公告数据）" % candidate)
                break
            try:
                result = run_digest(
                    cfg,
                    candidate,
                    offline=offline,
                    use_llm=use_llm,
                    with_fulltext=with_fulltext,
                    llm_top=llm_top,
                    allow_backfill=False,
                    force=force,
                )
                if result.get("skipped"):
                    existing.append(candidate)
                    log("%s 已有日报，跳过" % candidate)
                else:
                    reports.append(result)
                    log(
                        "已生成：%s（覆盖 %s/%s）"
                        % (candidate, len(reports) + len(existing), target)
                    )
                break
            except Exception as exc:  # noqa: BLE001 - keep going through the window
                if attempt == 3:
                    failed.append(candidate)
                    log("%s 失败：%s" % (candidate, exc))
                else:
                    log("%s 失败（%s），30s 后重试 %s/3" % (candidate, exc, attempt))
                    time.sleep(30)
        if len(reports) + len(existing) >= target:
            break

    return {
        "days": [r["day"] for r in reports],
        "existing": existing,
        "reports": reports,
        "skipped": skipped,
        "failed": failed,
    }
