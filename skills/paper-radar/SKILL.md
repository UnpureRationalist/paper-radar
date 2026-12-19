---
name: paper-radar
description: 当用户想看「今天的 arXiv 论文 / 每日精选 / AI Infra 论文日报」，想知道某篇论文讲了什么，或想追问 KV cache、MoE、并行策略、推理服务、新模型结构等技术细节时使用。调用本地 Paper Radar CLI，返回结构化日报或带引用来源的回答。
---

# Paper Radar · 论文雷达

本地 arXiv 日报与追问工具。项目目录：

```
<PROJECT_ROOT>
```

`<PROJECT_ROOT>` 是本仓库克隆到本地的路径；所有命令都在该目录下执行（`cd` 过去，或用 `--config` 指定配置）。

## 何时调用

| 用户意图 | 命令 |
|---|---|
| 「今天有什么值得看的论文」 | `python -m paper_radar digest --json` |
| 「前几天/周末的」 | `digest --lag 1 --json` |
| 「某篇论文讲了什么」 | `python -m paper_radar show <arxiv_id>` |
| 「这篇的实验靠谱吗」 | `python -m paper_radar ask "..." --paper <arxiv_id> --json` |
| 「最近 KV cache 有哪些新做法」 | `python -m paper_radar ask "..." --json` |
| 「看看本地有哪些数据」 | `python -m paper_radar stats` |

## 输出与引用规则

`digest --json` 返回：

```json
{"day": "...", "paths": {...}, "meta": {...},
 "focus": [{"rank": 1, "id": "...", "title": "...", "score": 0.71, "one_liner": "...", "url": "..."}],
 "worth": [...]}
```

`ask --json` 返回：

```json
{"answer": "...", "mode": "llm|extractive",
 "citations": [{"ref": "P1", "paper_id": "...", "title": "...", "section": "Introduction", "snippet": "...", "url": "..."}],
 "terms": ["kv cache", "..."]}
```

回答用户时：

1. 先给 3–5 篇「今日重点」：标题 + 一句结论 + arXiv 链接；再补「值得关注」。
2. 引用论文必须来自 `focus` / `citations`，**不要补充 JSON 里没有的论文或数字**。
3. `mode == "extractive"` 说明 LLM 未配置或失败：明确告诉用户「当前为检索证据模式，摘要未经过 LLM 综合」，并建议配置 `DEEPSEEK_API_KEY`。
4. 追问回答要保留 `[P1]` 这样的引用编号，并在末尾列出对应论文链接。

## 注意

- arXiv 有公告延迟：周五/周末或北京时间上午，当天可能还没有数据；`digest` 会自动回退到最近有数据的一天，并在 `meta.effective_day` 里体现。向用户说明实际日期。
- 抓取一次约 60–120 秒（arXiv 限速 3 秒/请求），不要并行启动多个 `digest`。
- 不要手工修改 `data/paper_radar.db`；需要更新就重跑 `digest`（同一天会覆盖评分与摘要）。
- `--no-llm` 可在没有 key 或想省钱时使用；排序仍然有效，摘要降级为抽取式。
