"""Grounded paper QA: FTS retrieval over abstract/full-text chunks + cited answers."""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Optional

from .config import Config
from .llm import BudgetExceeded, LLM, LLMError
from .store import Store
from .utils import clean_text, log, tokenize, truncate

STOPWORDS = {
    "the", "a", "an", "of", "for", "and", "or", "to", "in", "on", "with", "is", "are",
    "was", "were", "be", "been", "this", "that", "these", "those", "it", "its", "as",
    "by", "from", "at", "how", "what", "why", "which", "does", "do", "can", "could",
    "paper", "papers", "方法", "论文", "如何", "什么", "为什么", "怎么", "以及", "是否",
    "可以", "这个", "那个", "他们", "我们", "的", "了", "是", "在", "和", "与",
}

# Chinese -> English expansion. Deliberately small; the LLM rewrite handles the rest.
GLOSSARY: Dict[str, List[str]] = {
    "训练": ["training", "train"],
    "预训练": ["pretraining", "pre-training"],
    "推理": ["inference", "serving"],
    "服务": ["serving", "service"],
    "显存": ["memory", "gpu memory"],
    "内存": ["memory"],
    "带宽": ["bandwidth"],
    "量化": ["quantization", "quantize"],
    "稀疏": ["sparse", "sparsity"],
    "注意力": ["attention"],
    "长上下文": ["long context"],
    "上下文": ["context"],
    "并行": ["parallel", "parallelism"],
    "通信": ["communication"],
    "调度": ["scheduling", "scheduler"],
    "缓存": ["cache", "caching"],
    "内核": ["kernel"],
    "算子": ["operator", "kernel"],
    "编译": ["compiler", "compilation"],
    "蒸馏": ["distillation"],
    "剪枝": ["pruning"],
    "混合专家": ["mixture of experts", "moe"],
    "专家并行": ["expert parallel"],
    "张量并行": ["tensor parallel"],
    "流水线并行": ["pipeline parallel"],
    "数据并行": ["data parallel"],
    "容错": ["fault tolerance", "fault-tolerant"],
    "检查点": ["checkpoint", "checkpointing"],
    "集群": ["cluster"],
    "测试时": ["test-time", "test time"],
    "思维链": ["chain-of-thought", "chain of thought"],
    "强化学习": ["reinforcement learning", "rl"],
    "奖励": ["reward"],
    "智能体": ["agent"],
    "检索": ["retrieval", "rag"],
    "向量": ["vector", "embedding"],
    "存储": ["storage"],
    "文件系统": ["file system", "filesystem"],
    "数据库": ["database"],
    "吞吐": ["throughput"],
    "延迟": ["latency"],
    "成本": ["cost"],
    "能效": ["energy", "efficiency"],
    "架构": ["architecture"],
    "缩放定律": ["scaling law"],
    "位置编码": ["positional encoding"],
    "分词": ["tokenizer", "tokenization"],
    "投机解码": ["speculative decoding"],
    "前缀缓存": ["prefix caching"],
    "批处理": ["batching"],
    "压缩": ["compression", "compress"],
    "负载均衡": ["load balancing", "load balance"],
    "弹性": ["elastic", "elasticity"],
    "异构": ["heterogeneous"],
    "加速器": ["accelerator"],
    "推理引擎": ["inference engine", "serving engine"],
    "算子融合": ["operator fusion", "kernel fusion"],
    "内存墙": ["memory wall"],
    "通信开销": ["communication overhead"],
    "抢占": ["preemption", "preempt"],
    "卸载": ["offload", "offloading"],
    "分布式": ["distributed"],
    "功耗": ["power", "energy"],
    "精度": ["precision", "accuracy"],
    "对齐": ["alignment"],
    "扩容": ["scaling", "autoscaling"],
}

QA_SYSTEM = """你是一位严谨的论文阅读助手。你只能依据用户提供的论文片段回答，不得使用片段之外的知识冒充论文内容。

回答规则：
1. 先用 2-4 句给出直接结论，再展开依据。
2. 每一个来自片段的事实后面用 [P1]、[P2] 这样的编号标注来源；不要创造不存在的编号。
3. 区分「论文声称」与「你的推断」，推断要显式写明。
4. 如果片段不足以回答，直接说「现有片段不足以回答这个问题」，并指出还需要读论文的哪一节（如实验设置、消融、附录）。
5. 用中文回答，专业术语保留英文原文。
6. 不要复述问题，不要空话。"""

QUERY_SYSTEM = """你把中文（或中英混合）的论文问题改写成英文检索词，用于在英文学术论文全文索引里做关键词检索。
输出 JSON：{"terms":["...","..."]}，3-8 个词或短语，只保留最有区分度的技术名词，不要整句，不要布尔运算符。
不要输出其他内容。"""


def _glossary_terms(question: str) -> List[str]:
    terms: List[str] = []
    for zh, ens in GLOSSARY.items():
        if zh in question:
            terms.extend(ens)
    return terms


def base_terms(question: str) -> List[str]:
    terms = [t for t in tokenize(question) if len(t) > 2 and t not in STOPWORDS]
    terms.extend(_glossary_terms(question))
    return [t for t in dict.fromkeys(terms) if t][:18]


def llm_terms(question: str, llm: LLM) -> List[str]:
    try:
        data = llm.chat_json(
            [
                {"role": "system", "content": QUERY_SYSTEM},
                {"role": "user", "content": question},
            ],
            role="qa",
            max_tokens=300,
        )
    except (LLMError, BudgetExceeded) as exc:
        log(f"检索词改写失败，使用本地扩展：{exc}")
        return []
    if isinstance(data, dict):
        items = data.get("terms") or []
    elif isinstance(data, list):
        items = data
    else:
        items = []
    return [str(t).strip().lower() for t in items if str(t).strip()][:8]


SECTION_BONUS = {
    "abstract": 0.12,
    "introduction": 0.10,
    "results": 0.10,
    "experiments": 0.08,
    "evaluation": 0.08,
    "discussion": 0.06,
    "conclusion": 0.06,
    "limitations": 0.05,
    "method": 0.05,
}


def _section_bonus(name: str) -> float:
    low = (name or "").lower()
    for key, bonus in SECTION_BONUS.items():
        if key in low:
            return bonus
    return 0.0


def retrieve(
    store: Store,
    cfg: Config,
    question: str,
    paper_id: Optional[str] = None,
    k: int = 8,
    llm: Optional[LLM] = None,
    use_llm: bool = True,
) -> Dict[str, Any]:
    terms = base_terms(question)
    if use_llm and llm and llm.available:
        terms = list(dict.fromkeys(terms + llm_terms(question, llm)))

    hits = store.search_chunks(terms, limit=max(k * 4, 24), paper_id=paper_id)
    papers = store.get_papers({h["paper_id"] for h in hits})
    max_score = max((h["score"] for h in hits), default=0.0) or 1.0
    for hit in hits:
        paper = papers.get(hit["paper_id"], {})
        hit["title"] = paper.get("title", "")
        hit["abs_url"] = paper.get("abs_url", f"https://arxiv.org/abs/{hit['paper_id']}")
        text_low = (hit.get("text") or "").lower()
        hit["coverage"] = sum(1 for t in terms if t.lower() in text_low) / max(1, len(terms))
        hit["section_bonus"] = _section_bonus(hit.get("section", ""))
        hit["rank_score"] = (
            0.55 * (hit["score"] / max_score) + 0.35 * hit["coverage"] + hit["section_bonus"]
        )

    hits.sort(key=lambda h: h["rank_score"], reverse=True)

    # diversity: at most 3 chunks per paper
    selected: List[Dict[str, Any]] = []
    per_paper: Dict[str, int] = {}
    for hit in hits:
        if per_paper.get(hit["paper_id"], 0) >= 3:
            continue
        per_paper[hit["paper_id"]] = per_paper.get(hit["paper_id"], 0) + 1
        selected.append(hit)
        if len(selected) >= k:
            break
    return {"terms": terms, "hits": selected}


def _best_sentence(text: str, terms: Iterable[str], limit: int = 320) -> str:
    sentences = re.split(r"(?<=[.!?。])\s+", clean_text(text))
    best, best_score = "", -1
    for sentence in sentences:
        if len(sentence) < 30:
            continue
        low = sentence.lower()
        score = sum(1 for t in terms if t and t in low)
        if score > best_score:
            best, best_score = sentence, score
    return truncate(best or text, limit)


def _build_context(hits: List[Dict[str, Any]], max_chars: int = 9000) -> str:
    blocks: List[str] = []
    used = 0
    for idx, hit in enumerate(hits, start=1):
        block = (
            f"[P{idx}] {hit.get('title','')} (arXiv:{hit['paper_id']}, §{hit.get('section','')})\n"
            f"{truncate(hit.get('text',''), 900, suffix='')}"
        )
        if used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks)


def answer_question(
    store: Store,
    cfg: Config,
    question: str,
    paper_id: Optional[str] = None,
    k: int = 8,
    llm: Optional[LLM] = None,
    use_llm: bool = True,
    history: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    retrieved = retrieve(store, cfg, question, paper_id=paper_id, k=k, llm=llm, use_llm=use_llm)
    hits = retrieved["hits"]
    if not hits:
        return {
            "answer": "没有在本地索引里检索到相关内容。请先运行 `python -m paper_radar digest` 抓取并索引论文，或换一个更具体的关键词。",
            "citations": [],
            "mode": "empty",
            "terms": retrieved["terms"],
        }

    citations = [
        {
            "ref": f"P{i}",
            "paper_id": hit["paper_id"],
            "title": hit.get("title", ""),
            "section": hit.get("section", ""),
            "snippet": truncate(hit.get("text", ""), 380),
            "score": round(hit.get("rank_score", 0.0), 3),
            "url": hit.get("abs_url", ""),
        }
        for i, hit in enumerate(hits, start=1)
    ]

    if use_llm and llm and llm.available:
        context = _build_context(hits)
        messages: List[Dict[str, str]] = [{"role": "system", "content": QA_SYSTEM}]
        if history:
            messages.extend(history[-6:])
        messages.append(
            {
                "role": "user",
                "content": f"论文片段：\n{context}\n\n问题：{question}\n\n请按规则作答，并用 [P1] 形式标注引用。",
            }
        )
        try:
            answer = llm.chat(messages, role="qa", max_tokens=1400)
            mode = "llm"
        except (LLMError, BudgetExceeded) as exc:
            log(f"LLM 回答失败，退回抽取式：{exc}")
            answer = _extractive_answer(question, hits, retrieved["terms"])
            mode = "extractive"
    else:
        answer = _extractive_answer(question, hits, retrieved["terms"])
        mode = "extractive"

    store.log_qa(question, answer, citations, mode, paper_id or "")
    return {"answer": answer, "citations": citations, "mode": mode, "terms": retrieved["terms"]}


def _extractive_answer(question: str, hits: List[Dict[str, Any]], terms: List[str]) -> str:
    lines = [
        "> 未配置 LLM（或调用失败），以下是检索到的原文证据，按相关度排序。设置 `DEEPSEEK_API_KEY` 后可获得综合回答。",
        "",
    ]
    for idx, hit in enumerate(hits[:5], start=1):
        sentence = _best_sentence(hit.get("text", ""), terms)
        lines.append(f"**[P{idx}] {hit.get('title','')}**（§{hit.get('section','')}）")
        lines.append(f"> {sentence}")
        lines.append("")
    return "\n".join(lines).strip()


def format_answer(result: Dict[str, Any]) -> str:
    out = [result["answer"], "", "---", "**来源**", ""]
    for cite in result.get("citations", []):
        out.append(
            f"- [{cite['ref']}] {cite['title']}（{cite['paper_id']}，§{cite['section']}）{cite['url']}"
        )
    return "\n".join(out)
