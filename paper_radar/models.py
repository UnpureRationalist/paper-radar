"""Typed containers for papers, scores and QA citations."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

DIMS = ("relevance", "novelty", "rigor", "impact", "clarity")
DIM_LABELS_ZH = {
    "relevance": "相关性",
    "novelty": "新颖性",
    "rigor": "严谨性",
    "impact": "影响力",
    "clarity": "清晰度",
}
TIER_LABELS_ZH = {"focus": "重点关注", "worth": "值得关注", "rest": "候选"}

_VERSION_RE = re.compile(r"v(\d+)$")


@dataclass
class Paper:
    id: str
    title: str
    abstract: str = ""
    authors: List[str] = field(default_factory=list)
    categories: List[str] = field(default_factory=list)
    primary_category: str = ""
    published: str = ""
    updated: str = ""
    comment: str = ""
    journal_ref: str = ""
    doi: str = ""
    abs_url: str = ""
    pdf_url: str = ""
    # external signals (filled by enrichers)
    hf_upvotes: int = 0
    hf_featured_on: str = ""
    code_url: str = ""
    github_stars: int = 0
    accepted_venue: str = ""

    def __post_init__(self) -> None:
        if not self.id:
            return
        self.id = self.id.strip()
        m = _VERSION_RE.search(self.id)
        if m and "/" not in self.id:
            self.id = self.id[: m.start()]
        if not self.abs_url:
            self.abs_url = f"https://arxiv.org/abs/{self.id}"
        if not self.pdf_url:
            self.pdf_url = f"https://arxiv.org/pdf/{self.id}"

    # ------------------------------------------------------------------
    @property
    def short_id(self) -> str:
        return self.id.split("/")[-1]

    @property
    def first_author(self) -> str:
        return self.authors[0] if self.authors else ""

    @property
    def author_line(self) -> str:
        if not self.authors:
            return ""
        if len(self.authors) <= 3:
            return ", ".join(self.authors)
        return f"{self.authors[0]} et al."

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Paper":
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in (data or {}).items() if k in allowed})


@dataclass
class Score:
    paper_id: str
    day: str
    dims: Dict[str, float] = field(default_factory=dict)
    final: float = 0.0
    tier: str = "rest"
    reasons: List[str] = field(default_factory=list)
    matched_topics: List[str] = field(default_factory=list)
    matched_keywords: List[str] = field(default_factory=list)
    one_liner: str = ""
    why: str = ""
    risks: str = ""
    heuristic: float = 0.0
    llm_score: Optional[float] = None
    llm_dims: Dict[str, float] = field(default_factory=dict)
    model: str = ""
    prompt_version: str = ""
    rank: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Score":
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in (data or {}).items() if k in allowed})

    @property
    def llm_final(self) -> Optional[float]:
        if not self.llm_dims:
            return None
        vals = [float(self.llm_dims.get(d, 3.0)) for d in DIMS]
        return sum(vals) / (len(vals) * 5.0)


@dataclass
class Citation:
    paper_id: str
    title: str
    section: str
    snippet: str
    score: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
