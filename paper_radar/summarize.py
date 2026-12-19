"""Structured Chinese briefs: LLM-written when available, extractive otherwise."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set

from .config import Config
from .features import METRIC_RE, Features
from .llm import BudgetExceeded, LLM, LLMError
from .models import Paper, Score
from .utils import clean_text, log, truncate

SUMMARY_SYSTEM = """你是一位 AI Infra 方向的技术分析师，为一位关注「LLM 训练/推理系统、内核与编译、新模型结构」的资深工程师写每日论文卡片。

写作要求：
1. 先讲问题，再讲方案；重点是「这意味着什么」，不是复述摘要。
2. 只使用输入中明确给出的信息。没有的数字、数据集、机构、结论，一律不要编。
3. 如果摘要没有量化结果，就写「摘要未给出量化结果」，不要用「显著提升」搪塞。
4. 明确指出可疑之处：小规模实验、缺失基线、只在合成数据上验证、与已有工作差异不清等。
5. 中文写作，术语保留英文（如 KV cache、MoE、tensor parallel）。

严格按以下 Markdown 结构输出，不要加一级标题，不要加前言或结尾：

### 一句话
不超过 40 字，说清这篇论文做了什么、改变了什么。

### 要解决的问题
2-3 句。说明现有做法卡在哪里。

### 方法核心
3-5 句，可含 2-4 个要点列表。讲清关键机制，而不是罗列模块名。

### 关键结果
只写输入中出现的数字与对比；没有就写「摘要未给出量化结果」。

### 为什么值得你关注
2-3 句，落到 AI Infra / 训练推理 / 架构创新的具体影响（成本、吞吐、显存、可部署性、可迁移性）。

### 局限与疑点
2-3 条，指出证据强度与适用边界。"""

READING_SYSTEM = """你是一位帮工程师精读论文的助手。基于给定论文的标题、摘要与正文节选，输出一份「深读笔记」。

要求：
1. 忠实于原文，区分「论文明确说的」和「你的推断」。
2. 关注系统与算法细节：关键设计选择、与 baseline 的差异、实验规模、是否可复现。
3. 中文写作，术语保留英文。

Markdown 结构：
### TL;DR
### 问题设定与动机
### 方法拆解
（分点，讲清每个设计选择解决了什么）
### 实验与证据
（数据集、基线、规模、关键数字；指出缺什么）
### 与相关工作的差异
### 工程可用性评估
（能否落地、代价、前置条件）
### 未解问题 / 值得追问
"""


def fulltext_excerpt(fulltext: Optional[Dict[str, Any]], max_chars: int = 12000) -> str:
    if not fulltext:
        return ""
    wanted = ("abstract", "introduction", "method", "approach", "design", "implementation",
              "experiment", "result", "evaluation", "analysis", "conclusion", "limitation")
    picked: List[Dict[str, str]] = []
    for section in fulltext.get("sections", []):
        low = (section.get("name") or "").lower()
        if any(w in low for w in wanted):
            picked.append(section)

    if not picked:
        picked = fulltext.get("sections", [])[:6]

    parts: List[str] = []
    used = 0
    for section in picked:
        text = section.get("text", "")
        budget = min(3200, max_chars - used)
        if budget <= 200:
            break
        piece = truncate(text, budget, suffix="")
        parts.append(f"## {section.get('name','')}\n{piece}")
        used += len(piece)
    return "\n\n".join(parts)


def _llm_summary(
    cfg: Config,
    llm: LLM,
    paper: Paper,
    fulltext: Optional[Dict[str, Any]],
    deep: bool = False,
) -> str:
    excerpt = fulltext_excerpt(fulltext, max_chars=14000 if deep else 7000)
    system = READING_SYSTEM if deep else SUMMARY_SYSTEM
    cache_key = llm.cache.make_key(
        "summary", "deep" if deep else "daily",
        llm.model_for("summary"), llm.prompt_version, system,
        paper.title, paper.abstract, paper.categories, paper.comment, excerpt,
    )
    cached = llm.cache.get(cache_key)
    if cached and cached.get("content"):
        return str(cached["content"])

    body = (
        f"标题：{paper.title}\n"
        f"arXiv ID：{paper.id}\n"
        f"分类：{', '.join(paper.categories)}\n"
        f"作者：{paper.author_line}\n"
        f"Comment：{paper.comment}\n\n"
        f"摘要：\n{paper.abstract}\n"
    )
    if excerpt:
        body += f"\n正文节选：\n{excerpt}\n"
    else:
        body += "\n（没有拿到正文，只能基于摘要写作；凡是正文才能确认的内容，标注「摘要未说明」。）\n"

    content = llm.chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": body},
        ],
        role="summary",
        max_tokens=1800 if deep else 1200,
    )
    content = content.strip()
    llm.cache.put(cache_key, {"content": content})
    return content


def _split_sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?。])\s+", clean_text(text)) if len(s.strip()) > 20]


def _sentences_with_numbers(abstract: str, limit: int = 3) -> List[str]:
    hits = [s for s in _split_sentences(abstract) if METRIC_RE.search(s)]
    return [truncate(s, 260) for s in hits[:limit]]


def _fallback_summary(paper: Paper, features: Optional[Features], score: Optional[Score]) -> str:
    sentences = _split_sentences(paper.abstract)
    problem = " ".join(sentences[1:3]) if len(sentences) >= 3 else " ".join(sentences[:2])

    method = [
        s
        for s in sentences
        if re.search(r"\b(propose|present|introduce|design|develop|build|formulate)\b", s, re.I)
    ][:3]
    method_text = (
        "\n".join("- " + truncate(s, 260) for s in method)
        if method
        else "（未配置 LLM，摘要中也没有明确的方法句；建议直接读原文。）"
    )

    results = _sentences_with_numbers(paper.abstract) or ["摘要未给出量化结果。"]
    reasons = (score.why if score else "") or "；".join((features.reasons if features else [])[:3])
    if not reasons:
        reasons = "与你的关注方向匹配度一般，建议先看摘要判断。"

    lines = [
        "### 要解决的问题",
        truncate(problem or paper.abstract, 420),
        "",
        "### 方法核心",
        method_text,
        "",
        "### 关键结果",
    ]
    lines += [f"- {item}" for item in results]
    lines += [
        "",
        "### 为什么值得你关注",
        reasons,
        "",
        "### 局限与疑点",
        "- 以上为规则抽取（未配置 LLM），未做语义核对；关键结论请以原文为准。",
    ]
    return "\n".join(lines)


def summarize_papers(
    cfg: Config,
    llm: Optional[LLM],
    papers: List[Paper],
    scores: Dict[str, Score],
    features: Dict[str, Features],
    fulltexts: Dict[str, Dict[str, Any]],
    use_llm: bool = True,
    llm_ids: Optional[Set[str]] = None,
) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for idx, paper in enumerate(papers, start=1):
        allowed = llm_ids is None or paper.id in llm_ids
        if use_llm and llm and llm.available and allowed:
            try:
                out[paper.id] = _llm_summary(cfg, llm, paper, fulltexts.get(paper.id))
                log(f"  摘要 {idx}/{len(papers)}：{paper.short_id}")
                continue
            except BudgetExceeded as exc:
                log(f"LLM 预算用尽，剩余摘要改用抽取式：{exc}")
                use_llm = False
            except LLMError as exc:
                log(f"  摘要失败（{exc}），改用抽取式：{paper.short_id}")
        out[paper.id] = _fallback_summary(paper, features.get(paper.id), scores.get(paper.id))
    return out


def deep_read(
    cfg: Config,
    llm: Optional[LLM],
    paper: Paper,
    fulltext: Optional[Dict[str, Any]],
    score: Optional[Score] = None,
    features: Optional[Features] = None,
    use_llm: bool = True,
) -> str:
    if use_llm and llm and llm.available:
        try:
            return _llm_summary(cfg, llm, paper, fulltext, deep=True)
        except (LLMError, BudgetExceeded) as exc:
            log(f"深读生成失败，退回抽取式：{exc}")
    base = _fallback_summary(paper, features, score)
    if fulltext:
        names = [s.get("name", "") for s in fulltext.get("sections", [])]
        base += "\n\n### 已获取的正文结构\n" + "、".join(names[:12])
    return base
