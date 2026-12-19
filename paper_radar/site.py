"""Build a static site (landing page + archive) for GitHub Pages."""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import Config
from .utils import ensure_dir, iter_report_days, log, read_json, write_text

try:
    from jinja2 import Environment, FileSystemLoader, select_autoescape  # type: ignore

    _HAS_JINJA = True
except Exception:  # pragma: no cover
    _HAS_JINJA = False

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"
STATIC_DIR = Path(__file__).resolve().parent / "static"
STATIC_FILES = [
    "favicon.ico",
    "favicon.svg",
    "favicon-16x16.png",
    "favicon-32x32.png",
    "favicon-192.png",
    "favicon-512.png",
    "apple-touch-icon.png",
]
WEEKDAYS_ZH = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]


FAVICON_LINKS = (
    '<link rel="icon" type="image/svg+xml" href="../../../../favicon.svg">\n'
    '<link rel="icon" type="image/x-icon" href="../../../../favicon.ico" sizes="any">\n'
    '<link rel="icon" type="image/png" sizes="32x32" href="../../../../favicon-32x32.png">\n'
    '<link rel="icon" type="image/png" sizes="16x16" href="../../../../favicon-16x16.png">\n'
    '<link rel="apple-touch-icon" sizes="180x180" href="../../../../apple-touch-icon.png">\n'
    '<meta name="theme-color" content="#1b1c1f">\n'
)


def _inject_favicon(html: str) -> str:
    """Add favicon links to reports generated before the template had them."""
    if 'rel="icon"' in html:
        return html
    return html.replace("</title>", "</title>\n" + FAVICON_LINKS, 1)


def copy_static(out_dir: Path) -> None:
    """Copy favicons (and any other static assets) into the site root."""
    for name in STATIC_FILES:
        source = STATIC_DIR / name
        if source.is_file():
            shutil.copy2(source, Path(out_dir) / name)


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
    for day, report_dir in iter_report_days(reports_dir):
        try:
            report_day = datetime.strptime(day, "%Y-%m-%d")
        except ValueError:
            continue
        if (today - report_day).days > keep_days:
            shutil.rmtree(report_dir, ignore_errors=True)
            removed.append(day)
    # clean up empty month/year folders left behind
    root = Path(reports_dir)
    if root.exists():
        for year_dir in root.iterdir():
            if not year_dir.is_dir():
                continue
            for month_dir in list(year_dir.iterdir()):
                if month_dir.is_dir() and not any(month_dir.iterdir()):
                    month_dir.rmdir()
            if not any(year_dir.iterdir()):
                year_dir.rmdir()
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
        href = entry.get("url") or "reports/%s/brief.html" % entry["day"].replace("-", "/")
        items.append(
            '<li><a href="%s">%s</a> — %s 篇候选</li>'
            % (href, entry["day"], entry.get("candidates", 0))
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
    copy_static(out_dir)

    entries: List[Dict[str, Any]] = []
    for day, report_dir in iter_report_days(reports_dir):
        if not (report_dir / "brief.html").exists():
            continue
        meta = _load_meta(report_dir, day)
        if not meta:
            continue
        year, month, day_num = day.split("-")
        dest = ensure_dir(out_reports / year / month / day_num)
        html = _inject_favicon((report_dir / "brief.html").read_text(encoding="utf-8"))
        write_text(dest / "brief.html", html)
        meta["url"] = "reports/%s/%s/%s/brief.html" % (year, month, day_num)
        entries.append(meta)

    entries.sort(key=lambda item: item.get("day", ""), reverse=True)

    site_name = cfg.p("product.name", "Paper Radar · 论文雷达") if cfg else "Paper Radar · 论文雷达"
    tagline = cfg.p("product.tagline", "") if cfg else ""
    html = _render_index(entries, site_name, tagline, repo_url)
    write_text(out_dir / "index.html", html)
    if entries:
        latest = entries[0]
        redirect = (
            "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
            "<title>最新一期</title>"
            "<link rel='icon' type='image/svg+xml' href='favicon.svg'>"
            "<link rel='icon' type='image/x-icon' href='favicon.ico' sizes='any'>"
            "<meta http-equiv='refresh' content='0; url=%s'>"
            "</head><body><p>正在跳转到 <a href='%s'>最新一期（%s）</a>…</p></body></html>"
            % (latest["url"], latest["url"], latest["day"])
        )
        write_text(out_dir / "latest.html", redirect)
    log("站点：%s（%s 期日报）" % (out_dir, len(entries)))
    return entries
