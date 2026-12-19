"""Heuristic (LLM-free) feature extraction: the always-available ranking layer.

Every dimension lands in [0, 1] and every bump comes with a human-readable
reason, so the daily report can explain itself (like a sources page).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Pattern, Tuple

from .config import Config
from .models import Paper
from .utils import clean_text

# ---------------------------------------------------------------------------
# cue lexicons
# ---------------------------------------------------------------------------
NOVELTY_CUES = [
    "we propose",
    "we present",
    "we introduce",
    "we design",
    "we develop",
    "novel",
    "new paradigm",
    "first",
    "unlike existing",
    "rethink",
    "rethinking",
    "from scratch",
    "end-to-end",
    "outperforms",
    "state-of-the-art",
    "significantly",
    "breakthrough",
    "for the first time",
]

RIGOR_CUES = [
    "ablation",
    "baseline",
    "benchmark",
    "we evaluate",
    "we compare",
    "experiments",
    "experimental results",
    "dataset",
    "scaling",
    "sensitivity",
    "robustness",
    "we measure",
    "we profile",
    "trace",
    "case study",
    "error analysis",
    "statistical",
]

IMPACT_CUES = [
    "deploy",
    "deployment",
    "production",
    "real-world",
    "practical",
    "cost",
    "throughput",
    "latency",
    "speedup",
    "memory footprint",
    "open-source",
    "open source",
    "we release",
    "available at",
    "industry",
    "serving",
    "training time",
    "reduces",
]

METRIC_RE = re.compile(
    r"(\d+(?:\.\d+)?\s*(?:%|×|x\b|ms\b|s\b|gb\b|tb\b|k\b|m\b|b\b|tokens?/s|tokens? per second|"
    r"hours?\b|days?\b|gpus?\b|nodes?\b|speedup|times faster|reduction|improvement))",
    re.IGNORECASE,
)
CODE_RE = re.compile(r"(https?://(?:www\.)?(?:github\.com|gitlab\.com|huggingface\.co)/[A-Za-z0-9_.\-/]+)", re.I)
SOTA_RE = re.compile(r"(state[- ]of[- ]the[- ]art|sota|outperform|surpass|beat)\b", re.I)
SURVEY_RE = re.compile(r"\b(survey|review|overview|tutorial|position paper)\b", re.I)


def _compile(phrase: str) -> Pattern[str]:
    phrase = phrase.lower().strip()
    if " " in phrase or "-" in phrase or "." in phrase:
        return re.compile(re.escape(phrase))
    return re.compile(r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])")


@dataclass
class TopicDef:
    name: str
    label: str
    weight: float
    keywords: List[str]
    patterns: List[Tuple[str, Pattern[str]]]


class Lexicon:
    """Compiled keyword matcher, built once per run."""

    def __init__(self, cfg: Config):
        self.topics: List[TopicDef] = []
        for name, spec in (cfg.topics or {}).items():
            spec = spec or {}
            kws = [str(k).lower() for k in (spec.get("keywords") or []) if str(k).strip()]
            self.topics.append(
                TopicDef(
                    name=name,
                    label=str(spec.get("label") or name),
                    weight=float(spec.get("weight", 0.5) or 0.5),
                    keywords=kws,
                    patterns=[(kw, _compile(kw)) for kw in kws],
                )
            )
        self.negative = [
            (kw, _compile(kw)) for kw in (cfg.p("interests.negative_keywords", []) or [])
        ]
        self.novelty = [(c, _compile(c)) for c in NOVELTY_CUES]
        self.rigor = [(c, _compile(c)) for c in RIGOR_CUES]
        self.impact = [(c, _compile(c)) for c in IMPACT_CUES]
        self.venues = [str(v) for v in (cfg.p("scoring.venues", []) or [])]

    # ------------------------------------------------------------------
    def match_topic(self, text: str, topic: TopicDef) -> List[str]:
        low = text.lower()
        return [kw for kw, pat in topic.patterns if pat.search(low)]

    def match_any(self, text: str, cues: List[Tuple[str, Pattern[str]]]) -> List[str]:
        low = text.lower()
        return [cue for cue, pat in cues if pat.search(low)]

    def match_negative(self, text: str) -> List[str]:
        low = text.lower()
        return [kw for kw, pat in self.negative if pat.search(low)]


@dataclass
class Features:
    dims: Dict[str, float] = field(default_factory=dict)
    topic_strength: Dict[str, float] = field(default_factory=dict)
    matched_topics: List[str] = field(default_factory=list)
    matched_keywords: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    accepted_venue: str = ""
    code_url: str = ""
    metric_mentions: int = 0


def _clamp(value: float, low: float = 0.02, high: float = 0.98) -> float:
    return max(low, min(high, float(value)))


def extract_code_url(paper: Paper) -> str:
    for blob in (paper.abstract, paper.comment):
        match = CODE_RE.search(blob or "")
        if match:
            return match.group(1).rstrip(".,;)")
    return ""


def detect_venue(paper: Paper, venues: List[str]) -> str:
    blob = f"{paper.comment} {paper.journal_ref}".lower()
    if not blob.strip():
        return ""
    for venue in venues:
        if re.search(r"(?<![a-z])" + re.escape(venue.lower()) + r"(?![a-z])", blob):
            return venue
    return ""


def compute_features(
    paper: Paper,
    lex: Lexicon,
    cfg: Config,
    hf_upvotes: int = 0,
) -> Features:
    title = paper.title or ""
    abstract = paper.abstract or ""
    blob = f"{title}\n{abstract}\n{paper.comment}"

    # ---------------------------------------------------------- topics
    topic_strength: Dict[str, float] = {}
    matched_topics: List[str] = []
    matched_keywords: List[str] = []
    for topic in lex.topics:
        title_hits = lex.match_topic(title, topic)
        body_hits = lex.match_topic(abstract, topic)
        union = list(dict.fromkeys(title_hits + body_hits))
        if not union:
            continue
        strength = min(1.0, (1.4 * len(title_hits) + 0.8 * len(body_hits)) / 5.0)
        topic_strength[topic.name] = round(strength, 3)
        if strength >= 0.15:
            matched_topics.append(topic.label)
            matched_keywords.extend(union[:6])

    total = sum(
        topic.weight * topic_strength.get(topic.name, 0.0) for topic in lex.topics
    )
    relevance = min(1.0, total / 1.7)

    negatives = lex.match_negative(blob)
    if negatives:
        relevance *= 0.55

    # --------------------------------------------------------- novelty
    novelty_hits = lex.match_any(title, lex.novelty)
    body_novelty = lex.match_any(abstract, lex.novelty)
    arch_strength = sum(
        topic_strength.get(t, 0.0) for t in ("novel_architectures", "reasoning_rl_test_time")
    )
    novelty = 0.18 + 0.11 * min(4, len(novelty_hits)) + 0.04 * min(4, len(body_novelty))
    novelty += 0.14 * min(1.0, arch_strength)
    if SURVEY_RE.search(title):
        novelty -= 0.22
    novelty = _clamp(novelty)

    # ----------------------------------------------------------- rigor
    metrics = METRIC_RE.findall(abstract)
    metric_mentions = len(metrics)
    rigor_hits = lex.match_any(blob, lex.rigor)
    has_ablation = bool(re.search(r"ablation", blob, re.I))
    has_benchmark = bool(re.search(r"benchmark|evaluation|experiment", blob, re.I))
    rigor = 0.12 + 0.075 * min(5, len(rigor_hits)) + 0.05 * min(6, metric_mentions)
    rigor += 0.10 if has_ablation else 0.0
    rigor += 0.07 if has_benchmark else 0.0
    if len(abstract) < 350:
        rigor -= 0.08
    rigor = _clamp(rigor)

    # ---------------------------------------------------------- impact
    code_url = extract_code_url(paper)
    venue = detect_venue(paper, lex.venues)
    impact_hits = lex.match_any(blob, lex.impact)
    upvote_norm = min(1.0, math.log1p(max(0, hf_upvotes)) / math.log1p(80))
    impact = 0.10
    impact += 0.22 if code_url else 0.0
    impact += 0.18 if venue else 0.0
    impact += 0.16 * upvote_norm
    impact += 0.05 * min(4, len(impact_hits))
    impact += 0.05 if SOTA_RE.search(abstract) else 0.0
    impact = _clamp(impact)

    # --------------------------------------------------------- clarity
    length = len(abstract)
    if 700 <= length <= 1900:
        length_score = 0.78
    elif 400 <= length < 700:
        length_score = 0.55
    elif 1900 < length <= 2600:
        length_score = 0.62
    else:
        length_score = 0.40
    structured = len(re.findall(r"we (propose|present|show|demonstrate|find)", abstract, re.I))
    clarity = 0.25 + 0.55 * length_score + 0.05 * min(3, structured)
    clarity = _clamp(clarity)

    dims = {
        "relevance": round(relevance, 4),
        "novelty": round(novelty, 4),
        "rigor": round(rigor, 4),
        "impact": round(impact, 4),
        "clarity": round(clarity, 4),
    }

    # --------------------------------------------------------- reasons
    reasons: List[str] = []
    if matched_topics:
        top = sorted(
            topic_strength.items(), key=lambda kv: kv[1], reverse=True
        )[:2]
        labels = {t.name: t.label for t in lex.topics}
        pretty = "、".join(f"{labels.get(k, k)}({v:.0%})" for k, v in top)
        reasons.append(f"命中方向：{pretty}")
    if code_url:
        reasons.append(f"有开源实现：{code_url.split('/')[-2] + '/' + code_url.split('/')[-1] if '/' in code_url else code_url}")
    if venue:
        reasons.append(f"已被 {venue} 接收")
    if hf_upvotes:
        reasons.append(f"HF 社区 {hf_upvotes} 票")
    if metric_mentions >= 3:
        reasons.append(f"摘要含 {metric_mentions} 处量化结果")
    if has_ablation:
        reasons.append("包含消融实验")
    if novelty_hits:
        reasons.append("新颖性线索：" + "、".join(dict.fromkeys(novelty_hits))[:60])
    if negatives:
        reasons.append("含降权词：" + "、".join(negatives))

    matched_keywords = list(dict.fromkeys(matched_keywords))[:12]
    return Features(
        dims=dims,
        topic_strength=topic_strength,
        matched_topics=list(dict.fromkeys(matched_topics)),
        matched_keywords=matched_keywords,
        reasons=reasons,
        accepted_venue=venue,
        code_url=code_url,
        metric_mentions=metric_mentions,
    )


def heuristic_score(dims: Dict[str, float], weights: Dict[str, float], paper: Paper, cfg: Config) -> float:
    score = sum(float(weights.get(k, 0.0)) * float(dims.get(k, 0.0)) for k in weights)
    systems_cats = {"cs.DC", "cs.OS", "cs.DB"}
    if paper.primary_category in systems_cats:
        score += float(cfg.p("scoring.systems_category_bonus", 0.03) or 0.0)
    return round(max(0.0, min(1.0, score)), 4)
