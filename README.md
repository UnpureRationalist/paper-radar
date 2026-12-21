# Paper Radar · 论文雷达

> 每天 5 分钟，只看与 **AI Infra / LLM 训练推理 / 新架构** 真正相关的论文。

一个可自托管、可解释、可追问的 arXiv 每日精选工具：从 `cs.AI / cs.DC / cs.OS` 里抓当天论文，用「规则信号 + LLM 精评」两层排序，挑出综合分最高的 3–5 篇写成中文卡片，并把全文切片入库，支持带引用的追问。

![日报预览](docs/preview.png)

---

## 1. 它解决什么问题

- arXiv 四个分类每天新增 200–400 篇，`cs.AI` 里大量论文与系统方向无关。
- 通用热榜（HF Daily Papers）衡量的是**社区热度**，不是**你的偏好**；`cs.DC / cs.OS` 在热榜上几乎没有曝光。
- 读完摘要仍然会追问：它和 vLLM 的差距在哪？实验规模多大？适不适合我的场景？

所以这个工具做三件事：

1. **发现**：按你的兴趣画像排序，而不是按全网热度。
2. **速读**：每篇给结构化中文卡片（问题 / 方法 / 结果 / 为什么与你相关 / 局限）。
3. **追问**：全文切片 + 引用回答，答案必须能追溯到论文的某一节。

## 2. 为什么不用现成工具

| 工具 | 每日发现 | 按我的偏好排序 | 多维可解释评分 | 中文速读 | 全文溯源问答 | 自托管 |
|---|---|---|---|---|---|---|
| [HF Daily Papers](https://huggingface.co/papers) | ✅ | ❌ 社区投票 | ❌ | ❌ | ❌ | ❌ |
| [AI 论文简报](https://ai-brief.liziran.com/zh/methodology) | ✅ | ❌ 人工判断 | 8 类信号规则 | ✅ | ❌ | ❌（已停更） |
| [arxiv-sanity](https://arxiv-sanity-lite.com/) | ✅ | ✅ 点赞/SVM | ❌ | ❌ | ❌ | ✅ |
| [PaperQA2](https://github.com/Future-House/paper-qa) | ❌ | ❌ | ❌ | ❌ | ✅✅ | ✅ |
| [alphaXiv](https://www.alphaxiv.org/) | ✅ 热门 | ❌ | ❌ | 部分 | ✅ | ❌ |
| Paper Espresso | ✅ trending | ❌ | ❌ | 部分 | ❌ | ✅ |
| **Paper Radar** | ✅ | ✅ 兴趣画像 | ✅ 5 维 + 理由 | ✅ | ✅ | ✅ |

结论：**没有一个工具同时覆盖「个性化发现 + 可解释排序 + 中文速读 + 全文问答」**。常见做法是拼三个：热榜发现、自己读、PaperQA 追问。Paper Radar 把它们串成一条流水线。

## 3. 四个设计决定

**① 两层排序，钱花在刀刃上**
先用零成本的规则特征给全部论文打分，只把前 60 篇送 LLM 做 5 维精评。没配 API key 时整条链路仍然能跑（规则排序 + 抽取式摘要），只是解读质量下降。

**② 分数必须能解释**
每个维度都由具体信号合成：命中了哪些主题词、有没有开源代码、是否被顶会接收、HF 多少票、摘要里有几处量化结果。日报里直接展示「入选理由」和全部候选的评分表——和 ai-brief 的 sources 页同一个思路。

**③ 摘要与问答分离**
日报解决「今天看哪几篇」，问答解决「这篇到底怎么做」。摘要基于标题+摘要+正文节选；问答基于全文切片检索，回答强制带 `[P1]` 引用。

**④ 一切落库，报告只是派生产物**
论文、评分、摘要、全文切片、反馈全部进 SQLite（含 FTS5 索引）。报告可以随时重渲染，问答可以跨天检索。

## 4. 架构与数据流

```
arXiv API (cs.AI/DC/DB/OS) ─┐
                             ├─> 归一化/去重 ─> 规则特征 ─> 预排序 ─> LLM 精评(可选) ─> 混合分 ─> 分档
HF Daily Papers (社区票) ────┘                                          │
                                                                       ▼
                         arXiv HTML / ar5iv ─> 分节 ─> 切片 ──> SQLite (papers / scores / summaries / chunks+FTS5)
                                                                       │
                                                    ┌──────────────────┴──────────────────┐
                                                    ▼                                     ▼
                                          日报 MD / HTML / JSON                   ask：BM25 检索 + 引用回答
```

代码分层（单向依赖，方便替换）：

```
config.py     配置加载（YAML，缺失时回退 JSON；支持环境变量覆盖）
fetch_arxiv.py / fetch_hf.py   数据源
features.py   规则特征（纯函数，可单测）
scoring.py    两层打分、混合、分档
llm.py        OpenAI 兼容客户端（DeepSeek/Qwen/vLLM 都能用）
summarize.py  结构化中文卡片 / 深读笔记
fulltext.py   全文抓取、分节、切片
store.py      SQLite + FTS5
qa.py         检索、重排、引用回答
report.py     Markdown / 单文件 HTML 渲染
pipeline.py   串起来
cli.py        命令行
```

## 5. 快速开始

```powershell
cd paper-radar

# 1) 可选：配置 LLM（不配也能跑）
$env:DEEPSEEK_API_KEY = "sk-..."      # 或写进 .env

# 2) 抓取 + 排序 + 摘要 + 生成日报（首次约 60–120 秒）
python -m paper_radar digest

# 3) 打开报告
start reports\<年>\<月>\<日>\brief.html      # 例如 reports\2026\12\17\brief.html

# 4) 追问（跨论文 / 指定单篇）
python -m paper_radar ask "KV cache 压缩主要有哪些权衡？"
python -m paper_radar ask "它的实验规模够吗？" --paper 2612.16214
python -m paper_radar show 2612.16214 --deep
```

零第三方依赖即可运行：YAML 缺失时读 JSON，Jinja2 缺失时输出简化 HTML。想要完整体验：`pip install -r requirements.txt`。

## 6. 评分体系

| 维度 | 默认权重 | 规则层信号 | LLM 层 |
|---|---|---|---|
| 相关性 relevance | 0.38 | 9 个主题的关键词加权命中（标题 ×1.4）；负向词降权 | 1–5 |
| 新颖性 novelty | 0.16 | `we propose / first / novel` 等线索；架构类主题加分；survey 降权 | 1–5 |
| 严谨性 rigor | 0.16 | 量化指标数量、ablation、benchmark、实验句 | 1–5 |
| 影响力 impact | 0.18 | 开源代码、顶会接收、HF 票数、部署/成本词、SOTA 声明 | 1–5 |
| 清晰度 clarity | 0.12 | 摘要长度、结构句 | 1–5 |

```
final = α · heuristic + (1-α) · mean(llm_dims)/5      α = 0.35（可配）
```

分档：`重点关注` = 分数 ≥ 0.52 的论文，至少 3 篇、最多 5 篇；`值得关注` = 之后 12 篇且 ≥ 0.38；其余进「评分明细」表，全部公开。

主题画像在 `config.yaml` 的 `interests.topics` 里，默认 9 个方向：

`LLM 训练系统` · `LLM 推理与服务` · `内核/编译/硬件` · `新模型结构/新算法` · `推理/RL/测试时计算` · `数据/存储/系统` · `效率/评测/成本` · `Agent/工具调用`

改权重或加关键词即可调整口味，不需要动代码。

### 脚本 vs LLM：默认分工

| 环节 | 执行者 | 每日 LLM 调用 |
|---|---|---|
| 抓 arXiv / HF / 全文，解析、分节、切片、SQLite FTS | 脚本 | 0 |
| 关键词画像、5 维规则打分、预排序、分档 | 脚本 | 0 |
| 启发式前 60 篇送 LLM 打 5 维分（8 篇/批，只输出维度 + 一句话） | LLM | 约 8 次 |
| 重点关注 3–5 篇写结构化中文卡片 | LLM | 约 5 次 |
| 值得关注 12 篇 | 规则摘要 + 评分时的一句话 | 0 |
| 日报 / 首页 / 部署 / 定时 | 脚本 + GitHub Actions | 0 |
| `ask` / `show --deep`（按需） | LLM | 按需，不计入每日 |

- 默认每天约 **13 次调用**（之前是约 32 次：120 篇评分 + 17 篇摘要）。
- 实测（269 篇候选、5 篇重点）：**13 次调用，输入 35,060 tokens、输出 7,540 tokens**；同一份数据第二次运行 **0 次调用**（65 次缓存命中）。
- LLM 结果按「模型 + prompt 版本 + 论文内容/prompt」缓存在 `data/cache/llm`，同样的论文重跑直接命中缓存，不再花 token；GitHub Actions 的缓存也会复用。
- 想再省：把 `scoring.llm_prefilter_top_n` 改成 30–40、`digest --top 30`、`--no-llm`，或把 `scoring.llm_summary_tiers` 改成 `[]`（所有卡片都用规则摘要）。

## 7. 命令

| 命令 | 作用 |
|---|---|
| `python -m paper_radar digest` | 抓取 → 排序 → 摘要 → 日报 |
| `digest --lag 2` | T+2：用两天前的论文，让 HF 票数沉淀 |
| `digest --no-llm` | 只用规则排序 + 抽取式摘要 |
| `digest --no-fulltext` | 不抓全文（更快） |
| `digest --top 60` | 只把前 60 篇送 LLM（省钱） |
| `digest --json` | 输出 JSON，给 agent / 脚本用 |
| `backfill --days 7` | 回溯最近 7 个有公告数据的日子，逐日生成日报 |
| `publish --out site` | 把 `reports/` 汇总成静态站点 |
| `ask "问题"` | 跨论文问答，带引用 |
| `ask "问题" --paper <id>` | 只在单篇内检索 |
| `ask --interactive` | 多轮追问 |
| `show <id> [--deep]` | 看单篇详情 / 基于全文重新深读 |
| `list [--limit 30]` | 终端看某天排名 |
| `feedback <id> --rating up\|down` | 记录偏好（供后续调权重） |
| `stats` | 本地库统计 |

## 8. 配置

只需要改 `config.yaml` 三处：

```yaml
sources:
  arxiv:
    categories: [cs.AI, cs.DC, cs.OS]   # 你的领域
    lookback_days: 1
    max_backfill_days: 5                       # 当天无公告时自动回退

interests:
  topics:
    llm_inference_serving:
      weight: 1.0                              # 0–1，越大越重要
      keywords: [kv cache, continuous batching, ...]

llm:
  base_url: "https://api.deepseek.com"         # 任何 OpenAI 兼容端点
  model: "deepseek-chat"
  api_key_env: "DEEPSEEK_API_KEY"
```

环境变量覆盖（方便 CI / 换模型）：

`PAPER_RADAR_LLM_BASE_URL`、`PAPER_RADAR_LLM_MODEL`、`PAPER_RADAR_DATA_DIR`、`PAPER_RADAR_REPORTS_DIR`。

成本参考：默认配置约 13 次调用/天（60 篇评分分 8 批 + 5 篇重点摘要），比旧配置（约 32 次）少约 60%；命中缓存时为 0 次。实际花费取决于所用模型的价格。

## 9. 定时运行

Windows：

```powershell
.\scripts\run_daily.ps1            # 手动跑一次（自动加载 .env）
.\scripts\register_task.ps1        # 注册每天 08:30 的计划任务
```

Linux / macOS（crontab）：

```cron
30 8 * * * cd /path/to/paper-radar && /usr/bin/python3 -m paper_radar digest --lag 0 >> data/logs/cron.log 2>&1
```

建议 `--lag 1` 或 `2`：arXiv 有公告延迟（T+0 经常为空，工具会自动回退），而且 HF 票数需要时间积累。

> **arXiv 公布节奏**：美国东部时间周日–周四 20:00 公布新一批论文，周五、周六不公布（见 [Availability of submissions](https://info.arxiv.org/help/availability.html)）。例如周五提交的论文要等到周日晚才公布，北京时间周一上午才会出现在日报里。因此 GitHub Actions 的定时任务放在**北京时间 10:00**（公告之后约 1 小时）；遇到节假日延迟，`fetch_latest` 会自动回退到最近一期。

## 10. GitHub Pages 自动部署

仓库：[UnpureRationalist/paper-radar](https://github.com/UnpureRationalist/paper-radar)

- 站点（已上线）：<https://unpurerationalist.github.io/paper-radar/>
- 首页 `index.html` 按 `report.archive_page_size`（默认 5 期）分页，列出日期与当日 Top 3；`latest.html` 跳转到最新一期；日报详情页顶部有「返回首页」、右下角有「回到顶部」按钮；每期日报在 `reports/<年>/<月>/<日>/brief.html`
- 自定义域名：`arcsin2.cloud` 目前解析到 Cloudflare 上的独立站点，`https://arcsin2.cloud/paper-radar/` 还没有接入。要接入两种做法：① 在 Cloudflare/服务器上把 `/paper-radar/*` 重定向或反代到上面的 Pages 地址；② 把 `arcsin2.cloud` 绑定为该站点的自定义域名（当前用户站点的 Pages 配置里 `cname` 为空，说明域名目前不在 GitHub Pages 上）。

工作流：[`.github/workflows/daily.yml`](.github/workflows/daily.yml)

| 触发 | 行为 |
|---|---|
| 每天 `0 2 * * *`（UTC）= 北京时间 10:00 | 抓取 → 排序 → 摘要 → 生成日报 → 重建站点 → 部署 |
| push 到 main（改了代码/配置） | 同上 |
| Actions 页面手动 Run workflow | `days`：1 = 最新一期，7 = 最近一周；勾选 `force` 可强制重算已有日报 |

每次运行会：

1. `python -m paper_radar digest --lag 0`
2. `python -m paper_radar publish --out site --prune-days 180`（汇总首页、复制历史日报、清理 180 天前的旧报告）
3. 把 `reports/`（只含 `brief.html` / `brief.md` / `meta.json`）提交回 main，作为历史存档
4. 用 `actions/deploy-pages` 发布到 GitHub Pages

**重复执行校验**：`digest` 抓取到的最新日期如果已经有日报（且 meta 显示已用 LLM 总结；或者当前没有可用 LLM），会直接跳过，不再调用 LLM、不重写报告。`backfill` 则跳过已有日报的日期，只补缺失的日期。即使跳过生成，脚本仍会重建站点并部署（所以修改模板/代码后 push 依然生效）。需要强制重算时：Run workflow 勾选 `force`，或本地命令加 `--force`。

手动补齐最近一周：

- GitHub 网页：**Actions → Daily Paper Radar → Run workflow → `days` 填 `7` → Run workflow**
- 本地：`python -m paper_radar backfill --days 7 --publish site`

`backfill` 会从今天往前找，遇到没有公告数据的日期（周末/节假日）自动跳过，直到凑齐 7 期；每期都会走 LLM 精评（前 60 篇）+ 重点摘要（5 篇），其余层级走规则摘要（需要 `DEEPSEEK_API_KEY`）。

一次性配置：

1. 仓库 **Settings → Pages → Build and deployment → Source** 选 **GitHub Actions**（本仓库已通过 API 设置好）。
2. （可选但强烈建议）**Settings → Secrets and variables → Actions → New repository secret**，名字 `DEEPSEEK_API_KEY`，值是 DeepSeek API key。没有这个 secret 时工作流会用「规则排序 + 抽取式摘要」降级运行，不会报错，但日报里的大段摘要会是英文摘录。

本地预览整站：

```powershell
python -m paper_radar publish --out site
start site\index.html
```

注意：GitHub 的 `schedule` 事件在仓库 60 天无活动后可能被暂停；本工作流每天会把日报提交回 main，通常能保持活跃。长时间没有新 commit 时，到 Actions 页面点一次 **Enable workflow** 即可。

## 11. 在 DSH / Agent 里用

- `skills/paper-radar/SKILL.md` 是一个可直接加载的 DSH Skill 描述：它告诉 agent 什么时候调用 `digest --json` / `ask --json`，以及如何引用返回的 `citations`。
- 所有命令都支持 `--json`，输出结构稳定（`day / paths / meta / focus / worth` 与 `answer / citations / mode`），适合作为工具后端。
- 进一步可以把 CLI 包成 DSH Host Plugin 的 tool（`arxiv_daily`、`arxiv_ask`），此时问答可以直接复用 DSH 的会话上下文。

## 12. 目录结构

```
paper-radar/
├─ config.yaml              # 兴趣画像 + 权重 + 数据源
├─ .github/workflows/daily.yml   # 每天抓取 + 重建站点 + 部署 Pages
├─ paper_radar/             # 主包（零硬依赖）
│  ├─ templates/brief.html.j2
│  ├─ templates/site_index.html.j2
│  ├─ site.py               # 首页/归档/最新一期
│  └─ ...
├─ scripts/
│  ├─ run_daily.ps1         # 每日运行（加载 .env）
│  ├─ register_task.ps1     # 注册 Windows 计划任务
│  ├─ mock_llm.py           # 本地假 LLM，验证 LLM 链路不用花钱
│  ├─ preview_report.py     # 渲染预览页
│  └─ inspect_scores.py     # 分数分布诊断
├─ skills/paper-radar/SKILL.md
├─ tests/test_core.py       # 离线单测（不联网）
├─ data/                    # SQLite + 抓取缓存（gitignore）
├─ reports/<year>/<month>/<day>/   # brief.md / brief.html / meta.json（提交）；brief.json（本地）
└─ site/                    # 由 `publish` 生成的静态站点（gitignore）
```

## 13. 路线图

1. **语义检索**：目前是 BM25 + 中英术语表；下一步加 embedding（bge-m3 / Qwen3-Embedding），做 hybrid + rerank，中文提问不再依赖词表。
2. **反馈学习**：`feedback` 已经在存；下一步把 up/down 变成 pairwise 训练，自动调主题权重，而不是手改 YAML。
3. **多 Agent 深读**：对 top-3 用 DSH subagent 并行精读（方法 / 实验 / 相关工作各一个），再合成对比综述。
4. **周报与趋势**：主题时间序列、机构/作者追踪、`新出现的关键词` 检测。
5. **推送**：飞书/邮件/RSS，把「打开网页」变成「推到眼前」。
6. **增量索引**：只对新论文做切片和 embedding，控制库体积。

## 14. 已知局限

- 规则层基于标题+摘要，**小众但硬核的 systems 论文可能缺少社区信号**（HF 票数天然偏向 cs.CL/CV）。
- LLM 打分有随机性：固定 `prompt_version` + `temperature 0.2`，换 prompt 要重新校准。
- arXiv API 只暴露**已公告**的论文，周五/周末会回退到最近有数据的一天。
- 中文提问的检索质量取决于术语表或 LLM 改写；纯规则模式下长中文问句效果一般。
- SQLite 单机方案适合个人/小团队；多人共享需要换 Postgres + 向量库。

---

MIT License. 数据来自 arXiv 与 Hugging Face，版权归原作者；本工具只做筛选与摘要，关键结论请以原文为准。
