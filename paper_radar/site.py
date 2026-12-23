"""Build a static site (landing page + archive) for GitHub Pages."""
from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import Config
from .utils import ensure_dir, iter_report_days, log, mathify, mathify_html, read_json, write_text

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
    "backtotop.js",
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

MATHJAX_SNIPPET = r"""<script>
window.MathJax = {
  tex: {
    inlineMath: [['\\(', '\\)']],
    displayMath: [['\\[', '\\]']]
  },
  options: { skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code'] }
};
</script>
<script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
"""


def _inject_favicon(html: str) -> str:
    """Add favicon links to reports generated before the template had them."""
    if 'rel="icon"' in html:
        return html
    return html.replace("</title>", "</title>\n" + FAVICON_LINKS, 1)


def _prepare_report_html(html: str) -> str:
    """Backfill favicon, 'back to home' and back-to-top for older reports."""
    if 'rel="icon"' not in html:
        html = html.replace("</title>", "</title>\n" + FAVICON_LINKS, 1)
    if "返回首页" not in html:
        back = (
            '<div style="margin:0 0 14px">'
            '<a href="../../../../" style="display:inline-block;padding:5px 12px;'
            'border:1px solid #e4dfd3;border-radius:999px;background:#fff;color:#78756c;'
            'font:600 13px/1.4 system-ui,sans-serif;text-decoration:none">← 返回首页</a></div>\n'
        )
        if '<div class="page">' in html:
            html = html.replace('<div class="page">', '<div class="page">\n' + back, 1)
        elif "<body>" in html:
            html = html.replace("<body>", "<body>\n" + back, 1)
    if "backtotop.js" not in html and "</body>" in html:
        html = html.replace(
            "</body>", '<script src="../../../../backtotop.js" defer></script>\n</body>', 1
        )
    if "mathjax@3" not in html.lower():
        if "</body>" in html:
            html = html.replace("</body>", MATHJAX_SNIPPET + "</body>", 1)
        else:
            html += MATHJAX_SNIPPET
    return mathify_html(html)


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


def _render_index(
    entries: List[Dict[str, Any]],
    site_name: str,
    tagline: str,
    repo_url: str,
    latest: Optional[Dict[str, Any]] = None,
    page: int = 1,
    total_pages: int = 1,
    root_prefix: str = "",
) -> str:
    if latest is None and entries:
        latest = entries[0]

    def page_href(number: int) -> str:
        if number <= 1:
            return root_prefix + "index.html"
        return "%spage/%d/index.html" % (root_prefix, number)

    prev_url = page_href(page - 1) if page > 1 else ""
    next_url = page_href(page + 1) if page < total_pages else ""

    if _HAS_JINJA and (TEMPLATE_DIR / "site_index.html.j2").exists():
        env = Environment(
            loader=FileSystemLoader(str(TEMPLATE_DIR)),
            autoescape=select_autoescape(["html", "xml"]),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        env.filters["mathify"] = mathify
        template = env.get_template("site_index.html.j2")
        rendered = template.render(
            entries=entries,
            site_name=site_name,
            tagline=tagline,
            repo_url=repo_url,
            latest=latest,
            page=page,
            total_pages=total_pages,
            root_prefix=root_prefix,
            prev_url=prev_url,
            next_url=next_url,
        )
        return mathify_html(rendered)

    items = []
    for entry in entries:
        href = root_prefix + (entry.get("url") or "reports/%s/brief.html" % entry["day"].replace("-", "/"))
        items.append(
            '<li><a href="%s">%s</a> — %s 篇候选</li>'
            % (href, entry["day"], entry.get("candidates", 0))
        )
    pager = ""
    if total_pages > 1:
        pager = "<p>第 %s / %s 页 %s %s</p>" % (
            page,
            total_pages,
            ('<a href="%s">上一页</a>' % prev_url) if prev_url else "",
            ('<a href="%s">下一页</a>' % next_url) if next_url else "",
        )
    return mathify_html(
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
        "<body style='max-width:820px;margin:40px auto;font-family:sans-serif'>"
        "<h1>%s</h1><p>%s</p><ul>%s</ul>%s</body></html>"
        % (site_name, tagline, "".join(items), pager)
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
        html = _prepare_report_html((report_dir / "brief.html").read_text(encoding="utf-8"))
        write_text(dest / "brief.html", html)
        meta["url"] = "reports/%s/%s/%s/brief.html" % (year, month, day_num)
        entries.append(meta)

    entries.sort(key=lambda item: item.get("day", ""), reverse=True)

    site_name = cfg.p("product.name", "Paper Radar · 论文雷达") if cfg else "Paper Radar · 论文雷达"
    tagline = cfg.p("product.tagline", "") if cfg else ""
    page_size = int(cfg.p("report.archive_page_size", 5) or 5) if cfg else 5
    page_size = max(1, page_size)
    total_pages = max(1, (len(entries) + page_size - 1) // page_size)
    latest = entries[0] if entries else None

    pages_dir = out_dir / "page"
    if pages_dir.exists():
        shutil.rmtree(pages_dir)

    for page_no in range(1, total_pages + 1):
        page_entries = entries[(page_no - 1) * page_size : page_no * page_size]
        root_prefix = "" if page_no == 1 else "../../"
        html = _render_index(
            page_entries,
            site_name,
            tagline,
            repo_url,
            latest=latest,
            page=page_no,
            total_pages=total_pages,
            root_prefix=root_prefix,
        )
        if page_no == 1:
            write_text(out_dir / "index.html", html)
        else:
            write_text(ensure_dir(pages_dir / str(page_no)) / "index.html", html)

    if latest:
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
    log("站点：%s（%s 期日报，%s 页）" % (out_dir, len(entries), total_pages))
    return entries
