"""Build a static site (landing page + archive) for GitHub Pages."""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import Config
from .utils import ensure_dir, log, read_json, write_text

try:
    from jinja2 import Environment, FileSystemLoader, select_autoescape  # type: ignore

    _HAS_JINJA = True
except Exception:  # pragma: no cover
    _HAS_JINJA = False

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
WEEKDAYS_ZH = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


def _meta_from_brief(brief: Dict[str, Any]) -> Dict[str, Any]:
    stats = brief.get("stats", {})
    top = []
    for item in brief.get("focus", []):
        paper = item.get("paper", {})
        score = item.get("score", {})
        top.append(
            {
                "rank": item.get("rank"),
                "id": paper.get("id", ""),
                "title": paper.get("title", ""),
                "score": score.get("final", 0.0),
                "one_liner": score.get("one_liner", ""),
                "url": paper.get("abs_url", ""),
            }
        )
    return {
        "generated_at": stats.get("generated_at", ""),
        "candidates": stats.get("candidates", 0),
        "focus_count": stats.get("focus", 0),
        "worth_count": stats.get("worth", 0),
        "fulltext": stats.get("fulltext", 0),
        "llm_model": stats.get("llm_model", "heuristic"),
        "top": top,
    }


def _load_meta(report_dir: Path, day: str) -> Optional[Dict[str, Any]]:
    meta = read_json(report_dir / "meta.json", None)
    if not meta:
        brief = read_json(report_dir / "brief.json", None)
        if not brief:
            return None
        meta = _meta_from_brief(brief)
    meta = dict(meta)
    meta["day"] = day
    try:
        weekday = WEEKDAYS_ZH[datetime.strptime(day, "%Y-%m-%d").weekday()]
    except (ValueError, TypeError):
        weekday = ""
    meta["weekday"] = weekday
    meta["month"] = day[:7]
    return meta


def prune_reports(reports_dir: Path, keep_days: int) -> List[str]:
    """Delete report directories older than ``keep_days`` (0 = keep everything)."""
    if not keep_days or keep_days <= 0:
        return []
    today = datetime.now()
    removed: List[str] = []
    for report_dir in sorted(Path(reports_dir).iterdir()):
        if not report_dir.is_dir():
            continue
        try:
            day = datetime.strptime(report_dir.name, "%Y-%m-%d")
        except ValueError:
            continue
        if (today - day).days > keep_days:
            shutil.rmtree(report_dir)
            removed.append(report_dir.name)
    if removed:
        log("清理旧报告：%s" % ", ".join(removed))
    return removed


def _render_index(entries: List[Dict[str, Any]], site_name: str, tagline: str, repo_url: str) -> str:
    if _HAS_JINJA and (TEMPLATE_DIR / "site_index.html.j2").exists():
        env = Environment(
            loader=FileSystemLoader(str(TEMPLATE_DIR)),
            autoescape=select_autoescape(["html", "xml"]),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        template = env.get_template("site_index.html.j2")
        return template.render(
            entries=entries, site_name=site_name, tagline=tagline,
            repo_url=repo_url, latest=entries[0] if entries else None,
        )

    items = []
    for entry in entries:
        items.append(
            '<li><a href="reports/%s/brief.html">%s</a> — %s 篇候选</li>'
            % (entry["day"], entry["day"], entry.get("candidates", 0))
        )
    return (
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
        "<body style='max-width:820px;margin:40px auto;font-family:sans-serif'>"
        "<h1>%s</h1><p>%s</p><ul>%s</ul></body></html>"
        % (site_name, tagline, "".join(items))
    )


def build_site(
    reports_dir: Path,
    out_dir: Path,
    cfg: Optional[Config] = None,
    repo_url: str = "https://github.com/UnpureRationalist/paper-radar",
    keep_days: int = 0,
) -> List[Dict[str, Any]]:
    reports_dir = Path(reports_dir)
    out_dir = ensure_dir(out_dir)
    if keep_days:
        prune_reports(reports_dir, keep_days)

    out_reports = out_dir / "reports"
    if out_reports.exists():
        shutil.rmtree(out_reports)

    entries: List[Dict[str, Any]] = []
    for report_dir in sorted(reports_dir.iterdir(), reverse=True):
        if not report_dir.is_dir() or not (report_dir / "brief.html").exists():
            continue
        meta = _load_meta(report_dir, report_dir.name)
        if not meta:
            continue
        dest = ensure_dir(out_reports / report_dir.name)
        shutil.copy2(report_dir / "brief.html", dest / "brief.html")
        entries.append(meta)

    site_name = cfg.p("product.name", "Paper Radar · 论文雷达") if cfg else "Paper Radar · 论文雷达"
    tagline = cfg.p("product.tagline", "") if cfg else ""
    html = _render_index(entries, site_name, tagline, repo_url)
    write_text(out_dir / "index.html", html)
    if entries:
        latest_day = entries[0]["day"]
        redirect = (
            "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
            "<title>最新一期</title>"
            "<meta http-equiv='refresh' content='0; url=reports/%s/brief.html'>"
            "</head><body><p>正在跳转到 <a href='reports/%s/brief.html'>最新一期（%s）</a>…</p></body></html>"
            % (latest_day, latest_day, latest_day)
        )
        write_text(out_dir / "latest.html", redirect)
    log("站点：%s（%s 期日报）" % (out_dir, len(entries)))
    return entries
