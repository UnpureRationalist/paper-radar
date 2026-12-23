"""Small dependency-light helpers shared across Paper Radar."""
from __future__ import annotations

import html as _html
import json
import os
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

CJK_RE = re.compile(r"[\u4e00-\u9fff]")


# --------------------------------------------------------------------------
# time
# --------------------------------------------------------------------------
def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def resolve_day(day: Optional[str] = None, lag: int = 0) -> str:
    """Return YYYY-MM-DD, shifted back by ``lag`` days."""
    if day:
        base = datetime.strptime(day, "%Y-%m-%d")
    else:
        base = datetime.now()
    return (base - timedelta(days=int(lag or 0))).strftime("%Y-%m-%d")


def shift_day(day: str, delta: int) -> str:
    return (datetime.strptime(day, "%Y-%m-%d") + timedelta(days=delta)).strftime("%Y-%m-%d")


def day_range(day: str, lookback_days: int) -> List[str]:
    """[day - (lookback-1), ..., day] oldest first."""
    n = max(1, int(lookback_days or 1))
    return [shift_day(day, -i) for i in range(n - 1, -1, -1)]


# --------------------------------------------------------------------------
# files
# --------------------------------------------------------------------------
def ensure_dir(path: Any) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def read_json(path: Any, default: Any = None) -> Any:
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return default


def write_json(path: Any, obj: Any) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def write_text(path: Any, text: str) -> None:
    p = Path(path)
    ensure_dir(p.parent)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, p)


# --------------------------------------------------------------------------
# text
# --------------------------------------------------------------------------
_WS_RE = re.compile(r"[ \t\r\f\v]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    if not text:
        return ""
    text = _html.unescape(str(text))
    text = text.replace("\u00a0", " ")
    text = _WS_RE.sub(" ", text)
    text = re.sub(r" *\n *", "\n", text)
    return _MULTI_NL_RE.sub("\n\n", text).strip()


def truncate(text: str, limit: int, suffix: str = "…") -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    # prefer cutting at a sentence boundary
    for sep in ("。", ". ", "! ", "? ", "; "):
        idx = cut.rfind(sep)
        if idx > limit * 0.6:
            return cut[: idx + len(sep)].rstrip() + suffix
    return cut.rstrip() + suffix


def has_cjk(text: str) -> bool:
    return bool(CJK_RE.search(text or ""))


def cjk_bigrams(text: str) -> List[str]:
    chars = CJK_RE.findall(text or "")
    out = []
    for i in range(len(chars) - 1):
        out.append(chars[i] + chars[i + 1])
    if len(chars) == 1:
        out.append(chars[0])
    return out


def tokenize(text: str) -> List[str]:
    """ASCII-ish tokens used for BM25 / keyword overlap."""
    return re.findall(r"[a-z0-9][a-z0-9._+#\-]*", (text or "").lower())


def word_count(text: str) -> int:
    return len((text or "").split())


def chunk_text(text: str, size: int = 1200, overlap: int = 150) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            window = text[start:end]
            for sep in ("\n\n", "。", ". ", "\n"):
                idx = window.rfind(sep)
                if idx > size * 0.55:
                    end = start + idx + len(sep)
                    break
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if len(c) > 40]


def strip_html(raw: str) -> str:
    """Crude HTML -> text used only as a fallback."""
    raw = re.sub(r"(?is)<(script|style|noscript|svg)[^>]*>.*?</\1>", " ", raw)
    raw = re.sub(r"(?i)<br\s*/?>", "\n", raw)
    raw = re.sub(r"(?i)</(p|div|li|h[1-6]|tr|section|article)>", "\n", raw)
    raw = re.sub(r"<[^>]+>", " ", raw)
    return clean_text(_html.unescape(raw))


# --------------------------------------------------------------------------
# math delimiters for the static HTML reports
# --------------------------------------------------------------------------
_DISPLAY_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"(?<!\\)\$(?!\$)([^$\n]+?)(?<!\\)\$(?!\$)")
_MATH_SIGNAL_RE = re.compile(r"[\\^_=+<>|*]|[α-ωΑ-Ω]")
_MATH_IDENT_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9]{0,2}|[A-Za-z]\([^()\n]*\))$")

# Tags whose contents must not be passed through mathify_html().
_MATH_SKIP_TAGS = {"script", "style", "pre", "code", "textarea", "noscript"}


def mathify(text: str) -> str:
    """Turn likely LaTeX ``$...$`` / ``$$...$$`` into MathJax delimiters.

    Only math-looking pairs are converted; currency such as ``$4.79`` is left
    untouched. MathJax is configured to process ``\\(...\\)`` and ``\\[...\\]``
    only, so leftover dollar signs render as plain text.
    """
    if not text or "$" not in text:
        return text or ""

    def display(match: "re.Match[str]") -> str:
        content = match.group(1)
        if CJK_RE.search(content):
            return match.group(0)
        return "\\[" + content.strip() + "\\]"

    def inline(match: "re.Match[str]") -> str:
        content = match.group(1)
        if CJK_RE.search(content):
            return match.group(0)
        stripped = content.strip()
        if not stripped:
            return match.group(0)
        if _MATH_SIGNAL_RE.search(stripped) or _MATH_IDENT_RE.match(stripped):
            return "\\(" + content + "\\)"
        return match.group(0)

    text = _DISPLAY_MATH_RE.sub(display, text)
    return _INLINE_MATH_RE.sub(inline, text)


def mathify_html(html_text: str) -> str:
    """Apply :func:`mathify` to HTML text nodes, leaving tags/scripts alone."""
    if not html_text or "$" not in html_text:
        return html_text or ""
    parts = re.split(r"(<[^>]+>)", html_text)
    out: List[str] = []
    skip_stack: List[str] = []
    for part in parts:
        if not part:
            continue
        if part.startswith("<"):
            tag_match = re.match(r"<\s*(/?)\s*([a-zA-Z0-9]+)", part)
            if tag_match:
                closing = bool(tag_match.group(1))
                tag = tag_match.group(2).lower()
                if tag in _MATH_SKIP_TAGS:
                    if closing:
                        if skip_stack and skip_stack[-1] == tag:
                            skip_stack.pop()
                        elif tag in skip_stack:
                            skip_stack.remove(tag)
                    elif not part.rstrip().endswith("/>"):
                        skip_stack.append(tag)
            out.append(part)
        else:
            out.append(part if skip_stack else mathify(part))
    return "".join(out)


# --------------------------------------------------------------------------
# logging / retry
# --------------------------------------------------------------------------
def log(message: str) -> None:
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", file=sys.stderr, flush=True)


def sleep(seconds: float) -> None:
    if seconds and seconds > 0:
        time.sleep(seconds)


def slugify(text: str, limit: int = 60) -> str:
    text = re.sub(r"[^\w\s\-.]", "", (text or "").lower()).strip()
    text = re.sub(r"[\s_]+", "-", text)
    return text[:limit].strip("-") or "item"


def dedupe_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


# --------------------------------------------------------------------------
# report archive layout: reports/<year>/<month>/<day>/
# --------------------------------------------------------------------------
def report_dir_for(reports_dir: Any, day: str) -> Path:
    """Map ``2026-12-17`` to ``<reports_dir>/2026/12/17``."""
    parts = str(day).split("-")
    if len(parts) != 3:
        raise ValueError("invalid day: %s" % day)
    return Path(reports_dir).joinpath(*parts)


def iter_report_days(reports_dir: Any) -> List[Tuple[str, Path]]:
    """Return ``[(YYYY-MM-DD, path)]`` for nested report directories, oldest first."""
    root = Path(reports_dir)
    if not root.exists():
        return []
    out: List[Tuple[str, Path]] = []
    for year_dir in sorted(root.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        for month_dir in sorted(year_dir.iterdir()):
            if not month_dir.is_dir() or not month_dir.name.isdigit():
                continue
            for day_dir in sorted(month_dir.iterdir()):
                if not day_dir.is_dir() or not day_dir.name.isdigit():
                    continue
                out.append(("%s-%s-%s" % (year_dir.name, month_dir.name, day_dir.name), day_dir))
    return out
