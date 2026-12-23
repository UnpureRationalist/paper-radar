"""Daily brief rendering: Markdown for agents/git, single-file HTML for humans."""
from __future__ import annotations

import html as _html
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .config import Config
from .models import DIM_LABELS_ZH, DIMS, TIER_LABELS_ZH
from .store import Store
from .utils import ensure_dir, log, mathify, mathify_html, report_dir_for, write_json, write_text

try:
    from jinja2 import Environment, FileSystemLoader, select_autoescape  # type: ignore

    _HAS_JINJA = True
except Exception:  # pragma: no cover
    _HAS_JINJA = False

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


# ---------------------------------------------------------------------------
# tiny markdown renderer (headings / lists / bold / code / links / quotes)
# ---------------------------------------------------------------------------
def _inline(text: str) -> str:
    text = mathify(text)
    text = _html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"<em>\1</em>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(
        r"\[([^\]]+)\]\((https?://[^)\s]+)\)",
        r'<a href="\2" target="_blank" rel="noopener">\1</a>',
        text,
    )
    return text


def mini_md(text: str) -> str:
    if not text:
        return ""
    lines = text.replace("\r\n", "\n").split("\n")
    out: List[str] = []
    in_list = False
    paragraph: List[str] = []

    def close_list() -> None:
        nonlocal in_list
        if in_list:
            out.append("</ul>")
            in_list = False

    def flush_paragraph() -> None:
        if paragraph:
            out.append("<p>" + _inline(" ".join(paragraph)) + "</p>")
            paragraph.clear()

    for raw in lines:
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            flush_paragraph()
            close_list()
            continue
        heading = re.match(r"^(#{1,6})\s+(.*)$", stripped)
        if heading:
            flush_paragraph()
            close_list()
            level = min(6, len(heading.group(1)) + 1)
            out.append(f"<h{level}>{_inline(heading.group(2))}</h{level}>")
            continue
        if stripped.startswith(("- ", "* ")):
            flush_paragraph()
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append("<li>" + _inline(stripped[2:]) + "</li>")
            continue
        if stripped.startswith("> "):
            flush_paragraph()
            close_list()
            out.append("<blockquote>" + _inline(stripped[2:]) + "</blockquote>")
            continue
        if in_list:
            out.append("<li>" + _inline(stripped) + "</li>")
            continue
        paragraph.append(stripped)
    flush_paragraph()
    close_list()
    return "\n".join(out)


# ---------------------------------------------------------------------------
# brief assembly
# ---------------------------------------------------------------------------
def _dims_payload(dims: Dict[str, float]) -> List[Dict[str, Any]]:
    payload = []
    for key in DIMS:
        value = float(dims.get(key, 0.0) or 0.0)
        payload.append(
            {
                "key": key,
                "label": DIM_LABELS_ZH.get(key, key),
                "value": round(value, 3),
                "pct": int(round(max(0.0, min(1.0, value)) * 100)),
            }
        )
    return payload


def _item_from_row(row: Dict[str, Any], store: Store) -> Dict[str, Any]:
    summary = store.get_summary(row["paper_id"]) or ""
    authors = row.get("authors") or []
    author_line = ", ".join(authors[:3]) + (" et al." if len(authors) > 3 else "")
    return {
        "rank": row.get("rank"),
        "paper": {
            "id": row["paper_id"],
            "title": row.get("title", ""),
            "authors": authors,
            "author_line": author_line,
            "categories": row.get("categories") or [],
            "primary_category": row.get("primary_category", ""),
            "abstract": row.get("abstract", ""),
            "abs_url": row.get("abs_url") or f"https://arxiv.org/abs/{row['paper_id']}",
            "pdf_url": row.get("pdf_url") or f"https://arxiv.org/pdf/{row['paper_id']}",
            "code_url": row.get("paper_code_url") or "",
            "venue": row.get("venue") or "",
            "published": row.get("published", ""),
            "comment": row.get("comment", ""),
        },
        "score": {
            "final": round(float(row.get("final") or 0.0), 3),
            "heuristic": round(float(row.get("heuristic") or 0.0), 3),
            "llm": round(float(row["llm_score"]), 3) if row.get("llm_score") is not None else None,
            "tier": row.get("tier", "rest"),
            "one_liner": row.get("one_liner", ""),
            "why": row.get("why", ""),
            "risks": row.get("risks", ""),
            "model": row.get("model", ""),
        },
        "dims": _dims_payload(row.get("dims") or {}),
        "topics": row.get("topics") or [],
        "reasons": row.get("reasons") or [],
        "summary_md": summary,
        "summary_html": mini_md(summary),
    }


def build_brief(day: str, store: Store, cfg: Config, meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rows = store.get_day_scores(day)
    if not rows:
        raise RuntimeError(f"{day} 还没有评分数据，请先运行 digest")

    focus = [_item_from_row(r, store) for r in rows if r.get("tier") == "focus"]
    worth = [_item_from_row(r, store) for r in rows if r.get("tier") == "worth"]
    table_rows = []
    limit = int(cfg.p("report.top_table_rows", 60) or 60)
    for row in rows[:limit]:
        table_rows.append(
            {
                "rank": row.get("rank"),
                "id": row["paper_id"],
                "title": row.get("title", ""),
                "url": row.get("abs_url") or f"https://arxiv.org/abs/{row['paper_id']}",
                "cats": ", ".join((row.get("categories") or [])[:2]),
                "dims": _dims_payload(row.get("dims") or {}),
                "final": round(float(row.get("final") or 0.0), 3),
                "tier": row.get("tier", "rest"),
                "llm": row.get("llm_score") is not None,
                "one_liner": row.get("one_liner", ""),
                "topics": row.get("topics") or [],
            }
        )

    meta = meta or {}
    stats = {
        "candidates": int(meta.get("candidates") or len(rows)),
        "scored": int(meta.get("scored") or len(rows)),
        "focus": len(focus),
        "worth": len(worth),
        "fulltext": int(meta.get("fulltext") or 0),
        "llm_model": meta.get("llm_model") or "heuristic",
        "llm_calls": int(meta.get("llm_calls") or 0),
        "llm_prompt_tokens": int(meta.get("llm_prompt_tokens") or 0),
        "llm_completion_tokens": int(meta.get("llm_completion_tokens") or 0),
        "llm_cache_hits": int(meta.get("llm_cache_hits") or 0),
        "generated_at": meta.get("generated_at") or "",
        "elapsed_sec": meta.get("elapsed_sec") or 0,
    }

    weights = cfg.weights
    return {
        "day": day,
        "product": cfg.p("product.name", "Paper Radar"),
        "tagline": cfg.p("product.tagline", ""),
        "stats": stats,
        "focus": focus,
        "worth": worth,
        "table": table_rows,
        "weights": {DIM_LABELS_ZH.get(k, k): round(v, 2) for k, v in weights.items()},
        "llm_enabled": bool(meta.get("llm_used")),
        "categories": cfg.categories,
    }


# ---------------------------------------------------------------------------
# markdown
# ---------------------------------------------------------------------------
def _demote(text: str) -> str:
    """Summary markdown uses ### for its own sections; push one level down in the brief."""
    return re.sub(r"(?m)^(#{1,4})\s", lambda m: m.group(1) + "# ", text or "")


def render_markdown(brief: Dict[str, Any]) -> str:
    stats = brief["stats"]
    lines = [
        f"# {brief['day']} · 论文雷达",
        "",
        f"> 候选 {stats['candidates']} 篇 · 评分 {stats['scored']} 篇 · 重点 {stats['focus']} 篇 · 值得关注 {stats['worth']} 篇",
        f"> 分类：{', '.join(brief['categories'])} · 模型：{stats['llm_model']} · 生成于 {stats['generated_at']}",
        "",
        "## 今日重点",
        "",
    ]
    for item in brief["focus"]:
        p = item["paper"]
        s = item["score"]
        lines.append(f"### {item['rank']}. [{p['title']}]({p['abs_url']})")
        meta_bits = [f"`{p['id']}`", "、".join(p["categories"][:2])]
        if p.get("venue"):
            meta_bits.append(p["venue"])
        if p.get("code_url"):
            meta_bits.append(f"[代码]({p['code_url']})")
        lines.append(" · ".join(bit for bit in meta_bits if bit))
        lines.append("")
        lines.append(f"**综合 {s['final']:.2f}**（规则 {s['heuristic']:.2f}"
                     + (f" / LLM {s['llm']:.2f}" if s.get("llm") is not None else "")
                     + "） · " + " · ".join(f"{d['label']} {d['value']:.2f}" for d in item["dims"]))
        lines.append("")
        if s.get("one_liner"):
            lines.append(f"> {s['one_liner']}")
            lines.append("")
        lines.append(_demote(item["summary_md"]).strip())
        if item.get("reasons"):
            lines.append("")
            lines.append("**入选理由**：" + "；".join(item["reasons"][:5]))
        lines.append("")

    if brief["worth"]:
        lines += ["## 也值得关注", ""]
        for item in brief["worth"]:
            p, s = item["paper"], item["score"]
            lines.append(f"- **[{s['final']:.2f}] [{p['title']}]({p['abs_url']})** — {s.get('one_liner','')}")
        lines.append("")

    lines += [
        "## 评分明细（透明度）",
        "",
        "| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in brief["table"]:
        dims = {d["key"]: d["value"] for d in row["dims"]}
        title = row["title"].replace("|", "\\|")
        lines.append(
            f"| {row['rank']} | [{title}]({row['url']}) | {dims.get('relevance',0):.2f} | "
            f"{dims.get('novelty',0):.2f} | {dims.get('rigor',0):.2f} | {dims.get('impact',0):.2f} | "
            f"{dims.get('clarity',0):.2f} | **{row['final']:.2f}** |"
        )
    lines += [
        "",
        "---",
        "",
        f"权重：{brief['weights']}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；"
        "LLM 分数为 5 维 1-5 打分。两者按配置权重混合。",
        "",
        f"本次生成 LLM 用量：{stats['llm_calls']} 次调用 · 输入 {stats['llm_prompt_tokens']} tokens · "
        f"输出 {stats['llm_completion_tokens']} tokens · 缓存命中 {stats['llm_cache_hits']} 次。",
        "",
        "自检：`python -m paper_radar digest --day " + brief["day"] + "` 可复现本期；"
        "`python -m paper_radar ask \"你的问题\"` 可对已索引论文做溯源问答。",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# html
# ---------------------------------------------------------------------------
def render_html(brief: Dict[str, Any]) -> str:
    context = dict(brief)
    if _HAS_JINJA and (TEMPLATE_DIR / "brief.html.j2").exists():
        env = Environment(
            loader=FileSystemLoader(str(TEMPLATE_DIR)),
            autoescape=select_autoescape(["html", "xml"]),
            trim_blocks=True,
            lstrip_blocks=True,
        )
        env.filters["mathify"] = mathify
        template = env.get_template("brief.html.j2")
        return template.render(**context)
    return _fallback_html(brief)


def _fallback_html(brief: Dict[str, Any]) -> str:
    body = [f"<h1>{_html.escape(brief['day'])} · 论文雷达</h1>"]
    for item in brief["focus"]:
        p = item["paper"]
        body.append(f"<h2>{item['rank']}. <a href='{p['abs_url']}'>{_html.escape(mathify(p['title']))}</a></h2>")
        body.append(item["summary_html"])
    return (
        "<!doctype html><html lang='zh-CN'><meta charset='utf-8'>"
        "<body style='max-width:820px;margin:40px auto;font-family:sans-serif'>"
        + "\n".join(body)
        + "</body></html>"
    )


def _compact_meta(day: str, brief: Dict[str, Any]) -> Dict[str, Any]:
    """Small per-day index record (committed to git and read by the site builder)."""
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
        "day": day,
        "generated_at": stats.get("generated_at", ""),
        "candidates": stats.get("candidates", 0),
        "focus_count": stats.get("focus", 0),
        "worth_count": stats.get("worth", 0),
        "fulltext": stats.get("fulltext", 0),
        "llm_model": stats.get("llm_model", "heuristic"),
        "llm_calls": stats.get("llm_calls", 0),
        "llm_prompt_tokens": stats.get("llm_prompt_tokens", 0),
        "llm_completion_tokens": stats.get("llm_completion_tokens", 0),
        "llm_cache_hits": stats.get("llm_cache_hits", 0),
        "top": top,
    }


def write_report(
    day: str,
    store: Store,
    cfg: Config,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Path]:
    brief = build_brief(day, store, cfg, meta)
    out_dir = ensure_dir(report_dir_for(cfg.reports_dir, day))
    md = render_markdown(brief)
    html_doc = mathify_html(render_html(brief))
    write_text(out_dir / "brief.md", md)
    write_text(out_dir / "brief.html", html_doc)
    write_json(out_dir / "brief.json", brief)
    write_json(out_dir / "meta.json", _compact_meta(day, brief))
    log(f"报告：{out_dir / 'brief.html'}")
    return {
        "md": out_dir / "brief.md",
        "html": out_dir / "brief.html",
        "json": out_dir / "brief.json",
        "meta": out_dir / "meta.json",
    }
