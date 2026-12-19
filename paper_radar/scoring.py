"""Two-layer ranking: interpretable heuristics first, LLM rubric on the shortlist."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .config import Config
from .features import Features, Lexicon, compute_features, heuristic_score
from .llm import BudgetExceeded, LLM, LLMError
from .models import DIMS, Paper, Score
from .utils import log, truncate

SCORING_SYSTEM = """你是一位资深的 AI 系统研究员，同时是工程团队的技术选型负责人。你的任务是从海量 arXiv 论文中，替一位只关心「AI Infra / LLM 训练与推理系统 / 新算法与新模型结构」的工程师做初筛。

请对每篇论文按 5 个维度打分（1-5 的整数）：
- relevance：与上述方向的相关程度。5 = 直接解决训练/推理系统、内核、并行、KV cache、服务调度、新架构等核心问题；3 = 方法可迁移到该方向；1 = 基本无关（如纯医学影像应用）。
- novelty：相对已有工作的真实新增量。5 = 提出新问题或新范式；3 = 有意义的组合与改进；1 = 增量调参或复现。
- rigor：实验与论证的严谨性。5 = 多规模、多基线、有消融、有可复现细节；3 = 常规实验；1 = 只有初步结果或纯观点。
- impact：对实际系统、成本、性能或后续研究的潜在影响。5 = 可能改变工程实践；3 = 局部有用；1 = 影响有限。
- clarity：问题定义与贡献表述是否清晰。

打分纪律：
1. 不要因为标题里有热门词就给高分，要看它到底解决了什么。
2. 纯理论但思想深刻的工作，rigor 或 impact 可以高；综述类 novelty 低但 rigor 可高。
3. 摘要没给数字不代表工作差，但 rigor 不应给 5。
4. 宁可给 2 分，也不要为了礼貌给 3 分。

只输出 JSON，不要输出任何解释文字。格式：
{"scores":[{"i":1,"relevance":4,"novelty":3,"rigor":4,"impact":4,"clarity":4,"one_liner":"不超过40字的中文结论"}]}
i 必须与输入编号一致，每篇论文一条，不得遗漏。"""


@dataclass
class Scored:
    paper: Paper
    features: Features
    score: Score

    @property
    def final(self) -> float:
        return self.score.final


def _paper_payload(idx: int, paper: Paper) -> Dict[str, Any]:
    return {
        "i": idx,
        "id": paper.id,
        "title": truncate(paper.title, 220),
        "abstract": truncate(paper.abstract, 1500),
        "categories": ",".join(paper.categories[:4]),
        "comment": truncate(paper.comment, 160),
    }


def _normalise_dims(raw: Dict[str, Any]) -> Dict[str, float]:
    dims: Dict[str, float] = {}
    for dim in DIMS:
        try:
            value = float(raw.get(dim, 3))
        except (TypeError, ValueError):
            value = 3.0
        dims[dim] = max(1.0, min(5.0, value))
    return dims


def _rubric_cache_key(llm: LLM, paper: Paper) -> str:
    return llm.cache.make_key(
        "scoring",
        llm.model_for("scoring"),
        llm.prompt_version,
        SCORING_SYSTEM,
        paper.title,
        paper.abstract,
        paper.categories,
        paper.comment,
    )


def llm_rubric(
    cfg: Config,
    llm: LLM,
    papers: List[Paper],
    limit: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return {paper_id: {dims, one_liner, why, risks}} for the shortlist."""
    if not llm.available or not papers:
        return {}
    top_n = int(limit or cfg.p("scoring.llm_prefilter_top_n", 60) or 60)
    batch_size = max(1, int(cfg.p("scoring.llm_batch_size", 8) or 8))
    shortlist = papers[:top_n]

    # Reuse previous results first; only pay for papers we have not scored yet.
    results: Dict[str, Dict[str, Any]] = {}
    pending: List[Paper] = []
    for paper in shortlist:
        cached = llm.cache.get(_rubric_cache_key(llm, paper))
        if cached and cached.get("dims"):
            results[paper.id] = cached
        else:
            pending.append(paper)
    if not pending:
        log("  LLM 评分全部命中缓存（%s 篇）" % len(shortlist))
        return results
    if results:
        log("  LLM 评分：%s 篇中 %s 篇命中缓存，实际调用 %s 篇" % (len(shortlist), len(results), len(pending)))

    for start in range(0, len(pending), batch_size):
        batch = pending[start : start + batch_size]
        payload = [_paper_payload(i + 1, p) for i, p in enumerate(batch)]
        user = (
            "请给下面这批论文打分。输入是 JSON 数组，输出必须包含同样数量的条目，"
            "i 从 1 到 %d。\n\n" % len(batch)
        ) + json.dumps(payload, ensure_ascii=False, indent=1)
        try:
            data = llm.chat_json(
                [
                    {"role": "system", "content": SCORING_SYSTEM},
                    {"role": "user", "content": user},
                ],
                role="scoring",
            )
        except BudgetExceeded as exc:
            log(f"LLM 预算用尽，剩余论文仅用启发式评分：{exc}")
            break
        except LLMError as exc:
            log(f"LLM 批次失败，跳过（{exc}）")
            continue

        items = data.get("scores") if isinstance(data, dict) else data
        if not isinstance(items, list):
            log("LLM 返回格式异常，跳过该批次")
            continue
        by_index = {}
        for pos, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            try:
                idx = int(item.get("i", pos + 1))
            except (TypeError, ValueError):
                idx = pos + 1
            by_index[idx] = item
        for i, paper in enumerate(batch, start=1):
            item = by_index.get(i)
            if not item:
                continue
            result = {
                "dims": _normalise_dims(item),
                "one_liner": str(item.get("one_liner") or "").strip()[:120],
                "why": str(item.get("why") or "").strip()[:240],
                "risks": str(item.get("risks") or "").strip()[:200],
            }
            results[paper.id] = result
            llm.cache.put(_rubric_cache_key(llm, paper), result)
        log(f"  LLM 评分 {min(start + batch_size, len(pending))}/{len(pending)}")

    return results


def assign_tiers(scored: List[Scored], cfg: Config) -> None:
    tiers = cfg.p("scoring.tiers", {}) or {}
    focus_count = int(tiers.get("focus_count", 5) or 5)
    worth_count = int(tiers.get("worth_count", 12) or 12)
    min_focus = float(tiers.get("min_focus_score", 0.52) or 0.52)
    min_worth = float(tiers.get("min_worth_score", 0.38) or 0.38)

    above = sum(1 for item in scored if item.final >= min_focus)
    focus_n = min(focus_count, max(3, above)) if len(scored) >= 3 else len(scored)
    focus_n = min(focus_n, len(scored))

    for idx, item in enumerate(scored):
        item.score.rank = idx + 1
        if idx < focus_n:
            item.score.tier = "focus"
        elif idx < focus_n + worth_count and item.final >= min_worth:
            item.score.tier = "worth"
        else:
            item.score.tier = "rest"


def score_papers(
    cfg: Config,
    papers: List[Paper],
    signals: Dict[str, Dict[str, Any]],
    llm: Optional[LLM] = None,
    use_llm: bool = True,
    llm_top: Optional[int] = None,
) -> List[Scored]:
    weights = cfg.weights
    lex = Lexicon(cfg)
    scored: List[Scored] = []

    for paper in papers:
        signal = signals.get(paper.id, {})
        if signal:
            paper.hf_upvotes = int(signal.get("upvotes") or 0)
            paper.hf_featured_on = signal.get("date") or ""
            paper.code_url = signal.get("github_repo") or ""
            paper.github_stars = int(signal.get("github_stars") or 0)
        features = compute_features(paper, lex, cfg, hf_upvotes=paper.hf_upvotes)
        if not paper.code_url and features.code_url:
            paper.code_url = features.code_url
        heur = heuristic_score(features.dims, weights, paper, cfg)
        score = Score(
            paper_id=paper.id,
            day="",
            dims=dict(features.dims),
            heuristic=heur,
            final=heur,
            reasons=list(features.reasons),
            matched_topics=list(features.matched_topics),
            matched_keywords=list(features.matched_keywords),
            one_liner=_fallback_one_liner(paper),
            why="；".join(features.reasons[:2]),
            model="heuristic",
            prompt_version="",
        )
        scored.append(Scored(paper=paper, features=features, score=score))

    scored.sort(key=lambda s: s.final, reverse=True)

    if use_llm and llm and llm.available:
        shortlist = [s.paper for s in scored[: int(llm_top or cfg.p("scoring.llm_prefilter_top_n", 60) or 60)]]
        log(f"LLM 精评：候选 {len(shortlist)} 篇，模型 {llm.model_for('scoring')}")
        rubric = llm_rubric(cfg, llm, shortlist, limit=llm_top)
        alpha = float(cfg.p("scoring.llm_blend_alpha", 0.35) or 0.35)
        for item in scored:
            data = rubric.get(item.paper.id)
            if not data:
                continue
            llm_dims = data["dims"]
            llm_final = sum(llm_dims.values()) / (len(llm_dims) * 5.0)
            item.score.llm_dims = llm_dims
            item.score.llm_score = round(llm_final, 4)
            item.score.final = round(alpha * item.score.heuristic + (1 - alpha) * llm_final, 4)
            item.score.dims = {k: round(v / 5.0, 4) for k, v in llm_dims.items()}
            item.score.one_liner = data["one_liner"] or item.score.one_liner
            item.score.why = data["why"] or item.score.why
            item.score.risks = data["risks"]
            item.score.model = llm.model_for("scoring")
            item.score.prompt_version = llm.prompt_version
        scored.sort(key=lambda s: s.final, reverse=True)

    assign_tiers(scored, cfg)
    return scored


def _fallback_one_liner(paper: Paper) -> str:
    first = (paper.abstract or "").split(". ")[0]
    return truncate(first, 70)


def explain(scored: Scored, limit: int = 6) -> str:
    parts = [f"{k}={v:.2f}" for k, v in scored.score.dims.items()]
    return " ".join(parts) + " | " + "；".join(scored.score.reasons[:limit])
