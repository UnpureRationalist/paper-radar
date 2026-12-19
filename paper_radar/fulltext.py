"""Full-text acquisition and sectioning (arXiv HTML first, ar5iv fallback)."""
from __future__ import annotations

import re
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional

from .config import Config
from .models import Paper
from .utils import chunk_text, clean_text, log, read_json, strip_html, write_json

USER_AGENT = "Mozilla/5.0 (compatible; paper-radar/0.1; +https://arxiv.org)"

_SKIP_TAGS = {"script", "style", "nav", "header", "footer", "svg", "math", "button", "form"}
_BLOCK_TAGS = {"p", "div", "li", "tr", "section", "article", "figure", "figcaption", "br", "table"}
_HEADING_TAGS = {"h1", "h2", "h3", "h4"}
_STOP_SECTIONS = {
    "references",
    "bibliography",
    "acknowledgements",
    "acknowledgments",
    "appendix",
    "appendices",
}

_NUMBERING_RE = re.compile(r"^(?:\d+(?:\.\d+)*\.?|[A-Z]\.)\s+")
_KNOWN_SECTION_RE = re.compile(
    r"^(abstract|introduction|related work|background|preliminar(?:y|ies)|method(?:ology)?|approach|"
    r"system design|design|implementation|experiments?|experimental setup|results?|evaluation|"
    r"analysis|discussion|limitations?|conclusions?(?: and future work)?|future work)\b",
    re.IGNORECASE,
)


class _Extractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: List[Dict[str, str]] = []
        self._buf: List[str] = []
        self._mode: Optional[str] = None
        self._skip_depth = 0

    # ---------------------------------------------------------------- API
    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
            return
        if tag in _HEADING_TAGS:
            self._flush()
            self._mode = "heading"
        elif tag in _BLOCK_TAGS:
            self._flush()
            self._mode = "para"

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag in _HEADING_TAGS or tag in _BLOCK_TAGS:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip_depth or not data:
            return
        if self._mode is None:
            self._mode = "para"
        self._buf.append(data)

    def close(self) -> None:
        super().close()
        self._flush()

    # ----------------------------------------------------------- internal
    def _flush(self) -> None:
        text = clean_text("".join(self._buf))
        self._buf = []
        if not text:
            return
        kind = self._mode or "para"
        self.items.append({"kind": kind, "text": text})
        self._mode = None


def _normalise_heading(text: str) -> Optional[str]:
    heading = _NUMBERING_RE.sub("", text).strip().rstrip(":.")
    if not heading or len(heading) > 90:
        return None
    if _KNOWN_SECTION_RE.match(heading):
        return heading[0].upper() + heading[1:]
    if len(heading) <= 60 and heading[0].isupper() and heading.count(" ") <= 8:
        return heading
    return None


def _items_to_sections(items: List[Dict[str, str]]) -> List[Dict[str, str]]:
    sections: List[Dict[str, str]] = []
    current_name = "Body"
    current: List[str] = []
    seen_abstract = False
    stopped = False

    def flush() -> None:
        nonlocal current
        if not current:
            return
        name = current_name
        if sections and sections[-1]["name"] == name:
            sections[-1]["text"] += "\n\n" + "\n\n".join(current)
        else:
            sections.append({"name": name, "text": "\n\n".join(current)})
        current = []

    for item in items:
        if item["kind"] == "heading":
            heading = _normalise_heading(item["text"])
            if heading is None:
                current.append(item["text"])
                continue
            lowered = heading.lower()
            if lowered in _STOP_SECTIONS:
                flush()
                stopped = True
                continue
            if stopped:
                continue
            if lowered == "abstract" and seen_abstract:
                continue
            flush()
            current_name = heading
            if lowered == "abstract":
                seen_abstract = True
        else:
            if stopped:
                continue
            current.append(item["text"])
    flush()
    return [s for s in sections if s["text"].strip()]


def html_to_sections(raw: str) -> List[Dict[str, str]]:
    parser = _Extractor()
    try:
        parser.feed(raw)
        parser.close()
    except Exception:  # noqa: BLE001 - malformed HTML: fall back to regex strip
        text = strip_html(raw)
        return [{"name": "Body", "text": text}] if text else []
    sections = _items_to_sections(parser.items)
    if not sections:
        text = strip_html(raw)
        if text:
            sections = [{"name": "Body", "text": text}]
    return sections


def _http_get(url: str, timeout: int = 45) -> Optional[str]:
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            charset = resp.headers.get_content_charset() or "utf-8"
            return resp.read().decode(charset, errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code not in (404, 403, 410):
            log("  全文请求 %s 失败：HTTP %s" % (url, exc.code))
        return None
    except Exception as exc:  # noqa: BLE001
        log("  全文请求 %s 失败：%s" % (url, exc))
        return None


def _urls_for(paper: Paper, sources: List[str]) -> List[str]:
    urls: List[str] = []
    for source in sources:
        if source == "arxiv_html":
            urls.append("https://arxiv.org/html/%s" % paper.id)
        elif source == "ar5iv":
            urls.append("https://ar5iv.labs.arxiv.org/html/%s" % paper.id)
    return urls


def _safe_name(paper_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", paper_id)


def load_fulltext(
    cfg: Config, paper: Paper, offline: bool = False
) -> Optional[Dict[str, Any]]:
    cache_path = cfg.cache_dir / "fulltext" / (_safe_name(paper.id) + ".json")
    if cache_path.exists():
        data = read_json(cache_path, None)
        if data and data.get("sections"):
            return data
    if offline:
        return None

    sources = list(cfg.p("sources.fulltext.sources", ["arxiv_html", "ar5iv"]) or [])
    max_chars = int(cfg.p("sources.fulltext.max_chars", 60000) or 60000)
    for url in _urls_for(paper, sources):
        raw = _http_get(url)
        if not raw or len(raw) < 2000:
            continue
        sections = html_to_sections(raw)
        if not sections:
            continue
        total = 0
        trimmed: List[Dict[str, str]] = []
        for section in sections:
            text = section["text"]
            if total + len(text) > max_chars:
                text = text[: max(0, max_chars - total)]
            if text.strip():
                trimmed.append({"name": section["name"], "text": text})
                total += len(text)
            if total >= max_chars:
                break
        if not trimmed:
            continue
        data = {"paper_id": paper.id, "source": url, "sections": trimmed, "chars": total}
        write_json(cache_path, data)
        return data
    return None


def build_chunks(fulltext: Dict[str, Any], max_chunks: int = 120) -> List[Dict[str, str]]:
    """Split sections into retrieval units, keeping the section label."""
    out: List[Dict[str, str]] = []
    for section in fulltext.get("sections", []):
        for piece in chunk_text(section["text"], size=1300, overlap=160):
            out.append({"section": section["name"], "text": piece})
            if len(out) >= max_chunks:
                return out
    return out


def fetch_for_papers(
    cfg: Config,
    papers: List[Paper],
    offline: bool = False,
    sleep_sec: float = 1.2,
) -> Dict[str, Dict[str, Any]]:
    limit = int(cfg.p("sources.fulltext.max_papers", 18) or 18)
    results: Dict[str, Dict[str, Any]] = {}
    for idx, paper in enumerate(papers[:limit]):
        if idx:
            time.sleep(sleep_sec)
        data = load_fulltext(cfg, paper, offline=offline)
        if data:
            results[paper.id] = data
        else:
            log("  全文不可用，退回摘要：%s" % paper.id)
    log("全文：%s/%s 篇可用" % (len(results), min(len(papers), limit)))
    return results
