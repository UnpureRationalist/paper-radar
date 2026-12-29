# 2026-12-28 · 论文雷达

> 候选 157 篇 · 评分 157 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.OS · 模型：deepseek-chat · 生成于 2026-12-29 08:56

## 今日重点

### 1. [SpliceServe: Making Position-Independent KV Caching Pay Off for Concurrent Reasoning](https://arxiv.org/abs/2612.45125v1)
`2612.45125` · cs.DC

**综合 0.77**（规则 0.65 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 位置无关KV缓存服务系统，层组交错修复兼顾吞吐与解码延迟

#### 一句话
SpliceServe 把位置无关 KV 缓存（PIC）的修复计算按层切片、插进 decode 步之间，让并发长推理下的重复 prefill 真正转化为吞吐。

#### 要解决的问题
检索文档在推理请求间反复出现但组合与顺序不断变化，prefix cache 只能命中相同的前导 token 序列，导致大量重复 prefill。并发长推理时 batching 摊薄了 decode 的权重读取，却摊不薄每个请求各自 compute-bound 的 prefill——摘要给出的例子是 Qwen3-8B 上 prefill 占比从 1 并发时的 30% 升到 32 并发时的 82%。已有 PIC 服务面向短输出延迟设计，修复过程会让并发 decode 停顿超过一秒，无法直接用于长推理场景。

#### 方法核心
- **按层切片修复，而非按 token 分块**：把跨文档 attention 的修复计算切成 layer group，与 decode step 交错执行，避免 token 分块方式反复重读权重，同时把 decode 停顿压到可控范围。
- **节点内共享 host-memory KV 缓存**：单 GPU 副本之间共享文档级 KV，每篇文档在每个节点上只 precompute 一次，把「重复 prefill」变成「一次计算 + 多次加载」。
- **基于 profile 的在线决策**：用一份 model–GPU 时序 profile 估算修复成本与 prefill 节省，控制器在 PIC 与 prefix cache 之间选择，并按实时负载调整重算量。
- **工程落地方式**：约 7000 行 Python + Triton，作为 SGLang 插件挂接 radix cache 与 scheduler，修复切片与 SGLang 的 CUDA forward stream 同步，复用未修改的 FP8 KV pool；TP 下通过 all-reduce 对齐各 rank 的选位与切片边界。

#### 关键结果
- 在 NVIDIA H20 上、五个推理模型（8B–235B）预计算缓存条件下，相对 SGLang host-memory prefix cache：dense 模型吞吐 1.60–3.00×，MoE 模型 1.19–1.43×。
- 17 个 model–workload 设置下，每个请求最长 decode 停顿的 P90 保持在 0.109–0.223 s。
- 答案质量：采用一个已有的 training-free 规则，与 full prefill 相当（摘要未给出具体质量数字）。
- 三篇论文 QA 上，把 SGLang warm-cache 的 prefill chunk 缩小到可比停顿水平后，五模型吞吐领先从 1.29–2.58× 变为 1.33–2.83×。
- 背景数据：RAGPulse 回放中 97.5% 的 passage 引用是重复的，但两种 prompt 布局中较好的一个在无限 prefix cache 下仍 miss 68.6%。

#### 为什么值得你关注
这是把「PIC 理论收益」兑现成端到端吞吐的一次系统级工程：关键不在新算法，而在调度粒度（layer group 交错 decode）和缓存层级（节点共享 host memory）的选择，直接对应 RAG/agent 类长推理服务的 GPU 成本。对做推理框架的人，它给出了一个可迁移的范式——用 profile 驱动的在线策略在「重算 vs 复用」之间动态切换，而不是静态选一种缓存策略；插件式实现也意味着可以不改 SGLang 主干就验证。

#### 局限与疑点
- 吞吐对比的主要基线是 SGLang 的 host-memory prefix cache，摘要中未给出与 LMCache 等已发布 PIC 系统的量化对比结果，PIC 路线内部的优势幅度不清楚。
- 质量结论依赖「已有的 training-free 规则」且摘要未给量化数字，修复后 attention 的精度损失边界需要看正文；同时主实验的 QA 查询常把源文档排在首位（摘要自述），可能高估了 prefix 命中率、低估了 PIC 的收益场景。
- 停顿指标是 P90 而非 P99/最坏情况，且实验集中在 H20/H200 单节点与特定模型族，跨节点、跨硬件与更激进并发下的表现未在摘要中体现。

**入选理由**：命中方向：LLM 推理与服务(100%)、推理 / RL / 测试时计算(44%)；摘要含 4 处量化结果

### 2. [Efficient Serving of LLM Agents on MoE Models](https://arxiv.org/abs/2612.44757v1)
`2612.44757` · cs.DC、cs.LG

**综合 0.77**（规则 0.63 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 以slice抽象调度MoE智能体请求，提升专家局部性与吞吐

#### 一句话
把 agentic workflow 的「slice」作为调度单位，让 MoE 推理按 slice 做专家局部性优化。

#### 要解决的问题
Agent 工作流由多个角色不同的 LLM 调用组成（规划、总结工具输出、合成答案等），但现有推理引擎对所有请求一视同仁地调度。与此同时，MoE 模型的专家权重常超出单卡 HBM，需要跨 GPU 或 offload 到 CPU DRAM，而每个 token 的专家选择是运行时决定的，数据搬运难以提前规划。已有工作分别优化 agent 工作流调度和 MoE 执行，但两者的交叉点基本空白——尽管工作流结构在请求到达时就已经对引擎可见。

#### 方法核心
- **slice 抽象**：把一次 LLM 调用按 (stage, phase) 划分为 slice，stage 是工作流中的角色步骤，phase 由 reasoning parser 的 `</think>` token 区分。论文观察到不同 slice 倾向于激活各自的专家块。
- **slice-aware 请求分发**：引擎在生成前就知道每个请求的 slice，因此按 slice 而非按请求决定 token 在哪里生成，把每个 slice 导向专属 GPU pool，提升专家局部性。
- **专家预置（provisioning）**：由于每个 pool 的专家工作集在请求到达前已知，可提前准备——CPU DRAM offload 场景下把未缓存专家放在 GPU 可寻址的 pinned host memory 中由 fused MoE kernel 原地读取（而非 SGLang 现有做法那样每层每次前向都拷贝到 HBM）；多 GPU 场景下做跨 HBM 的专家放置。
- **Reason-Answer 迁移**：扩展 PD 分离，reason worker 采样到 `</think>` 后保留 KV cache 并把请求移交给同 stage 的 answer worker；为兼容 overlap scheduling，采用 drain 策略让在途 decode step 完成，避免 hybrid 模型（如 Qwen-397B）的 recurrent state 被原地覆盖导致输出不一致。

#### 关键结果
在相同 median TBT 预算下，decode 吞吐提升：expert parallelism 下最高 1.40x，CPU DRAM offloading 下最高 1.45x，单 GPU 实例上最高 1.39x。实现基于 SGLang，约 1000 行 Python + 20 行 CUDA + 250 行离线工具。评测覆盖 7 个 MoE 模型（30B 到 397B），工作流包括 ReAct（HotpotQA、FEVER）、LATS（HumanEval、MATH）和 Aider 的 Polyglot benchmark。

#### 为什么值得你关注
这是把「上层工作流语义」直接下沉到「底层 MoE 专家放置与数据搬运」的一次具体尝试，思路可迁移：任何能提前暴露请求角色/阶段信息的 serving 场景（多轮对话、RAG pipeline、多 agent 编排）都可能复用 slice 级调度。对成本敏感的大 MoE 部署尤其相关——CPU DRAM offload 和跨 GPU 专家搬运正是权重超出 HBM 时的核心瓶颈，1.4x 级别的吞吐提升直接对应 GPU 小时成本。RA 迁移对 overlap scheduling 与 hybrid 模型 recurrent state 的处理，也是 PD 分离工程中容易被忽略的正确性细节。

#### 局限与疑点
- 加速比是「最高」值（up to），摘要未给出各模型、各工作流下的分布或中位数，也未说明 baseline 具体配置，难以判断收益的普遍性。
- 依赖 agent 工作流显式传入 stage 字段（每个调用点一行代码），且所有评测请求都来自 agent 工作流；对混合负载（agent + 普通 chat）或无法标注 stage 的第三方 agent，收益与开销未知。
- 专家工作集预置依赖离线构建的频率表和放置方案（250 行离线工具），工作流或模型变化后需要重新 profiling，动态性/泛化性存疑；实验规模（4 卡 Hopper、单卡 B300）也偏小，未验证大规模集群下的负载均衡与 pool 间倾斜问题。

**入选理由**：命中方向：LLM 推理与服务(100%)、新模型结构 / 新算法(60%)；摘要含 3 处量化结果

### 3. [Thrashing in the KV Cache: Load Control for Multi-Agent LLM Serving](https://arxiv.org/abs/2612.45137v1)
`2612.45137` · cs.DC、cs.OS

**综合 0.74**（规则 0.56 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 多智能体KV缓存抖动问题，比较优先级与准入并提Cardea

#### 一句话
提出 Cardea：按 KV cache 容量与任务 KV 占用限制在飞任务数，把等待挡在 vLLM 之外，减少 preemption。

#### 要解决的问题
多 agent 任务由 planner、并行 worker 和 final call 组成，final call 需要等最慢的 worker，且 prompt 最长、KV 占用最大。vLLM 默认按 call 独立 FCFS 调度，KV cache 耗尽时 preempt 运行中的 call 并事后重算，直接拉高 final call 的 TTFT。已有工作要么改引擎按 call 优先级重排（不减少在飞任务的内存占用），要么做 admission，但作者称没有研究在多 agent 任务上对比这两种手段。

#### 方法核心
- 关键观察是「任务在哪里等」：在飞任务持有 KV cache 且 final call 还需要更多，而停在 client 侧的任务不占任何 KV。
- Cardea 在 client 侧做 admission，依据 KV cache 大小和每个任务的 KV footprint 设定在飞任务数上限，不改动 vLLM 本身。
- 在未修改的 vLLM 上系统对比四个旋钮：engine flags、per-call priority、online rule selection、admission，并明确 admission 是唯一作用于整个任务的旋钮。
- 评价用三个延迟目标（final call TTFT P99、TPOT P99、任务总延迟 P95）定义 goodput，任务延迟计入 gate 等待，避免把等待「藏」到别处。

#### 关键结果
2 GiB KV cache、bursty 到达下：Cardea 相对 FCFS 平均 goodput 提升 69%，40 个负载点通过 28 个（FCFS 为 11 个）；满足全部延迟目标的任务占比平均提升 20.5 个百分点（8 个 workload seed）；preemption 减少 97%，在飞任务在 vLLM 内耗时最多减少 39%。最高到达率下 68% 任务达标，FCFS 为 37%。FCFS 下 31.9% 的 final call TTFT 超过 2 s。默认 KV cache 下瓶颈是任务延迟 P95（疑似受 GPU 计算限制），2 GiB 下失败全部来自 final call TTFT P99。

#### 为什么值得你关注
这是把「KV cache 压力下的排队位置」当作一等调度变量，而不是继续在引擎内部调优先级——对 agentic serving 的 admission control 和 SLO 设计有直接参考价值，且方案不改 vLLM，落地成本低。它同时给出一个可复用的诊断结论：KV cache 大小决定瓶颈从 compute 迁移到 final call TTFT，这对容量规划和 KV 池配置有指导意义。

#### 局限与疑点
- 全部实验基于合成 token ID 的 workload 和自建 load generator，未在真实 agent 轨迹上验证，任务结构（planner/worker/final 的 prompt 长度分布）可能过于理想。
- 只测单 GPU、2 GiB KV cache 这一压力设定，未给出更大 cache 或多卡/tensor parallel 下的表现；60 s 任务延迟目标由作者自定，虽做了 30–120 s 敏感性测试，但目标选择本身影响 goodput 结论。
- admission 本质是把 vLLM 内的 stall 换成 client 侧等待，任务总延迟仍计入该等待；摘要未说明在更紧的任务延迟目标下 Cardea 相对 FCFS 是否仍占优，也未与 MARS/CONCUR 等已有 admission 方案做直接对比。

**入选理由**：命中方向：LLM 推理与服务(100%)、Agent / 工具调用(100%)

### 4. [Revisiting Execution and Persistence Granularity for Hybrid LLM Prefill](https://arxiv.org/abs/2612.44169v1)
`2612.44169` · cs.LG、cs.DC

**综合 0.73**（规则 0.60 / LLM 0.80） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.60 · 影响力 0.80 · 清晰度 0.80

> 解耦执行与状态持久化粒度的双时间尺度预填充调度

#### 一句话
把 prefill 的执行 chunk 与 recurrent-state checkpoint 粒度解耦，用快慢两个控制器分别调度。

#### 要解决的问题
PCIe-only 集群上 prefill 用 pipeline parallelism 比 tensor parallelism 通信更省，但会引入 pipeline bubble，需要把长 prompt 切 chunk 来填泡。chunk 太小会在高负载下排队，太大则 bubble 变多，而在线流量是变化的，固定 chunk 无法兼顾。现有 SGLang 的动态 chunking 用二次延迟模型拟合，假设 dense self-attention 的代价曲线，对带 recurrent state 和 sparse attention 的 hybrid 模型不成立；更麻烦的是引擎把执行 chunk 和 recurrent-state checkpoint 绑在一起，chunk 变小会推高 state-cache 压力、驱逐可复用 prefix、放大后续重算。

#### 方法核心
核心主张是这两个粒度本来就该分开调，因为它们的驱动信号不同：执行 chunk 取决于瞬时负载，checkpoint stride 取决于 state pool 容量和 prefix 复用情况。
- 快控制器（每个调度步）：根据队列压力、待处理的未缓存工作量、到达率以及 profile 出的 pipeline 代价，选当前执行 chunk。
- 慢控制器（更长决策窗口）：根据 state-pool 占用率、驱逐遥测和观测到的 prefix 复用，独立设定 recurrent-state 的 checkpoint stride。
- 在 SGLang 内实现，不改动模型本身，属于调度层改动。

#### 关键结果
摘要只给出定性结论：优于固定 chunk 和 SGLang 动态 chunking，未给出量化数字。正文节选提到在 8 张 PCIe-only Pro6000D GPU 上服务 GLM-5.3-Flash（320B total / 18B active，NVFP4）与 Qwen2.5-14B-Instruct-AWQ，跨 29 个 operating point 的 P50/P90/P99 TTFT 接近逐点最优，几何平均快于 Fixed 4096/2048/1024 和 SGLang 动态 chunking——但具体倍数在节选中被截断，无法引用。Table 1 给出的是背景数据：GLM-5.3-Flash 在 8 卡上 PP8 的 max SLA TPM 为 22M、P50 TTFT 1.421s，优于 TP2PP4 的 19M/1.753s 和 TPCP8 的 8M/1.302s。

#### 为什么值得你关注
hybrid 模型（recurrent state + sparse attention + MoE）正在成为主流，而现有推理引擎的 chunking 逻辑基本还是按 dense attention 的代价模型写的，这条路线上的调度器迟早要重写。把「执行粒度」和「状态持久化粒度」拆成两个时间尺度，是一个成本很低、但直接作用于 TTFT 和 prefix cache 命中率的改动，且不依赖特定硬件，可迁移到其他 PD 分离部署。对 PCIe-only 这类通信受限集群尤其相关，因为那里 pipeline parallelism 是现实选择，bubble 问题绕不开。

#### 局限与疑点
- 实验规模偏小：只有 8 卡单机、两个模型，且是 PCIe-only 这一特定场景；跨节点、更大规模 pipeline 下两个控制器的耦合行为是否仍成立，摘要未验证。
- 流量来源混合了合成 trace（std_mixed、agent_burst、rag_heavy）和公开数据集，虽然声称源自生产 trace，但合成部分的代表性存疑；且只报 TTFT 和 cache hit rate，没有吞吐、成本或 state-cache 内存占用的量化对比。
- 与 SGLang 动态 chunking 的差异主要在「解耦」这一点上，但慢控制器的决策窗口长度、两个控制器冲突时如何仲裁等关键设计在摘要和节选中都没有交代，复现难度和调参成本不明。

**入选理由**：命中方向：LLM 推理与服务(100%)、LLM 训练系统(64%)

### 5. [ReDAPT: Recurrent Depth Adaptation for Large Reasoning Models](https://arxiv.org/abs/2612.44397v1)
`2612.44397` · cs.LG、cs.AI

**综合 0.72**（规则 0.58 / LLM 0.80） · 相关性 0.80 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 两阶段将非循环模型转为循环深度模型，推理能力显著提升

#### 一句话
用 SFT + on-policy distillation 两阶段，把已后训练好的非循环 Transformer 改造成中间层循环 3 次的 looped 模型。

#### 要解决的问题
现有 looped Transformer 要么从头训练，要么只在 pretrained base model 上做 SFT 时顺带引入循环，都没有利用「已经完全 post-trained、本身就很强的推理模型」这一起点。作者验证了直接对强推理模型做 OPD 引入循环会失败：Qwen3-4B 在 HMMT25 上原模型 OPD 得 51.35%，looped 变体完全失败。也就是说，额外深度不是靠蒸馏反馈就能自动学会用的。

#### 方法核心
- 两阶段流水线：SFT 阶段用专家示范教模型「怎么用循环深度」；OPD 阶段再用 teacher 对模型自己生成的带循环回答做 token 级反馈，把新增深度转化为推理能力。
- 循环结构：对中间层做 3 次 pass（摘要未说明具体层区间与是否共享参数细节，正文提到 LoopRes 作为 looped 变体基线）。
- 关键观察：SFT 是 OPD 生效的前提；循环会把 OPD 的收益推向更难的数学题；同一次 OPD 更新在后几次 pass 上带来的准确率提升大于第一次 pass。
- 对照设计：每个规模用同一 checkpoint 初始化非循环与循环模型，并跑相同的 SFT+OPD recipe，以分离「循环本身」与「训练配方」的贡献。

#### 关键结果
六个模型（Qwen3-1.7B/4B/8B/30B-A3B、OLMo-3-7B-Think、Ministral-3-8B-Reasoning）上，相对起始模型平均提升：竞赛数学 +13.4 个百分点、代码生成 +19.3 个百分点；四个 Qwen3 模型上 BFCL multi-turn +17.1 个百分点。五基准平均提升从 OLMo-3-7B-Think 的 9.51 点到 Qwen3-8B 的 19.22 点。单点示例：Qwen3-8B 在 AIME26 上 68.44% → 86.35%（仅 OPD 75.42%，仅 SFT 79.38%，非循环同配方 80.52%）；Qwen3-4B 在 HMMT25 上 45.52% → 62.81%。34 个 model–benchmark 组合全部超过起始模型与同配方非循环基线。

#### 为什么值得你关注
这是一条「不重训、不换架构」的推理能力扩容路径：把已有 post-trained 模型改造成循环结构，用额外 pass 换推理深度，而不是加参数或加长 CoT。对部署侧的意义是显存/参数不变、只增加每 token 的计算量，属于典型的 compute-for-quality 权衡，且方法在 dense 1.7B 到 MoE 30B-A3B 上都成立，迁移性看起来不错。另外「SFT 是 OPD 的前置条件」这一发现，对任何想把新结构（循环、latent reasoning）接到已收敛模型上的后训练流程都有直接参考价值。

#### 局限与疑点
- 摘要与正文都没有给出循环带来的实际计算开销（3 次 pass 的 FLOPs/延迟增幅）与吞吐代价，因此「+13.4 / +19.3 点」是否划算无法判断；缺少与「同等算力下延长 CoT 或加大模型」的对比基线。
- 评测集中在竞赛数学、LiveCodeBench、BFCL 三类，且 BFCL 只覆盖四个 Qwen3 模型，OLMo 与 Ministral 未测 multi-turn tool use；泛化到通用对话/长上下文任务未知。
- 循环结构细节（哪些中间层、是否参数共享、3 次 pass 是否固定）在摘要中未说明，且「后几次 pass 收益更大」的分析仅基于四个 Qwen3 模型，属于小范围机制性观察，不宜当作普适结论。

**入选理由**：命中方向：新模型结构 / 新算法(60%)、推理 / RL / 测试时计算(44%)；有开源实现：jet-ai-projects/ReDAPT

## 也值得关注

- **[0.72] [Obscura: Reshaping MoE Computation with Hidden Communication](https://arxiv.org/abs/2612.44469v1)** — 利用流水线通信气泡隐藏跨服务器专家复制，实测降低MoE训练与预填充尾延迟
- **[0.72] [Mini Runtime: Mechanisms and Implementation of an Independent NVIDIA GPU User-Mode Runtime](https://arxiv.org/abs/2612.44301v1)** — 逆向公开RM接口实现独立GPU用户态运行时，对CUDA生态与系统研究价值高
- **[0.71] [C2A-Kernel-Bench: Benchmarking Continuous Kernel Evolution for CUDA-to-Ascend Migration](https://arxiv.org/abs/2612.44332v1)** — CUDA到昇腾内核迁移基准，115任务评测编码Agent持续内核演化能力
- **[0.71] [Same Text, Different Cache: Characterizing KV Cache Interventions in LLM Agents](https://arxiv.org/abs/2612.44916v1)** — 量化Agent场景KV cache删除工具响应的行为影响，给出安全释放显存协议
- **[0.69] [Making Waves in the Cloud: A Paradigm Shift for Atmosphere and Ocean Modeling through Compiler Technology](https://arxiv.org/abs/2612.44516v1)** — 编译器自动将科学模拟代码重定向到AI加速器，8192卡规模运行，工程价值高
- **[0.68] [Retrieval Layers: Fast End-to-End Retrieval with Sparse Attention](https://arxiv.org/abs/2612.44477v1)** — 可学习稀疏检索层替代RAG预填充，TTFT降3倍以上
- **[0.68] [From Completions to Concurrency: Rethinking Host I/O for High-Bandwidth Flash](https://arxiv.org/abs/2612.44770v1)** — 重构主机I/O路径提升高带宽闪存读并发，带宽从199提升至496 GB/s
- **[0.66] [WeTrain: Decoupling an Agent-Native Training Control Plane from Heterogeneous Execution Engines](https://arxiv.org/abs/2612.45090v1)** — 解耦智能体训练控制面与执行引擎，含故障注入分析
- **[0.66] [Characterizing and Exploiting Dispatch Regimes in Heterogeneous On-Device LLM Inference](https://arxiv.org/abs/2612.44062v1)** — 异构端侧LLM推理调度机制刻画与regime感知调度器，实测接近最优
- **[0.65] [LiveTrainBench: Evaluating AI Agents as Online Training Supervisors](https://arxiv.org/abs/2612.44999v1)** — 在线训练监督Agent基准，规模大、可反事实回放，评测严谨
- **[0.65] [A Few Advantage Signs Can Make or Break On-Policy Distillation](https://arxiv.org/abs/2612.44503v1)** — 揭示on-policy蒸馏中优势符号的关键作用，对训练有指导意义
- **[0.64] [PathBalance: Diagnosing Path-Load Imbalance in Dense Language Models](https://arxiv.org/abs/2612.44529v1)** — 揭示微调中路径负载失衡并提出负载感知dropout，无需改推理架构即可显著提升数学能力

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [SpliceServe: Making Position-Independent KV Caching Pay Off for Concurrent Reasoning](https://arxiv.org/abs/2612.45125v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.77** |
| 2 | [Efficient Serving of LLM Agents on MoE Models](https://arxiv.org/abs/2612.44757v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.77** |
| 3 | [Thrashing in the KV Cache: Load Control for Multi-Agent LLM Serving](https://arxiv.org/abs/2612.45137v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.74** |
| 4 | [Revisiting Execution and Persistence Granularity for Hybrid LLM Prefill](https://arxiv.org/abs/2612.44169v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.73** |
| 5 | [ReDAPT: Recurrent Depth Adaptation for Large Reasoning Models](https://arxiv.org/abs/2612.44397v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.72** |
| 6 | [Obscura: Reshaping MoE Computation with Hidden Communication](https://arxiv.org/abs/2612.44469v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.72** |
| 7 | [Mini Runtime: Mechanisms and Implementation of an Independent NVIDIA GPU User-Mode Runtime](https://arxiv.org/abs/2612.44301v1) | 1.00 | 1.00 | 0.80 | 1.00 | 0.80 | **0.72** |
| 8 | [C2A-Kernel-Bench: Benchmarking Continuous Kernel Evolution for CUDA-to-Ascend Migration](https://arxiv.org/abs/2612.44332v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.71** |
| 9 | [Same Text, Different Cache: Characterizing KV Cache Interventions in LLM Agents](https://arxiv.org/abs/2612.44916v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.71** |
| 10 | [Making Waves in the Cloud: A Paradigm Shift for Atmosphere and Ocean Modeling through Compiler Technology](https://arxiv.org/abs/2612.44516v1) | 0.80 | 1.00 | 0.80 | 1.00 | 0.80 | **0.69** |
| 11 | [Retrieval Layers: Fast End-to-End Retrieval with Sparse Attention](https://arxiv.org/abs/2612.44477v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 12 | [From Completions to Concurrency: Rethinking Host I/O for High-Bandwidth Flash](https://arxiv.org/abs/2612.44770v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 13 | [WeTrain: Decoupling an Agent-Native Training Control Plane from Heterogeneous Execution Engines](https://arxiv.org/abs/2612.45090v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.66** |
| 14 | [Characterizing and Exploiting Dispatch Regimes in Heterogeneous On-Device LLM Inference](https://arxiv.org/abs/2612.44062v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 15 | [LiveTrainBench: Evaluating AI Agents as Online Training Supervisors](https://arxiv.org/abs/2612.44999v1) | 0.80 | 0.80 | 1.00 | 0.80 | 0.80 | **0.65** |
| 16 | [A Few Advantage Signs Can Make or Break On-Policy Distillation](https://arxiv.org/abs/2612.44503v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 17 | [PathBalance: Diagnosing Path-Load Imbalance in Dense Language Models](https://arxiv.org/abs/2612.44529v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 18 | [MemDist: Memory-Guided Self-Distillation for Recursive Agentic Post-Training](https://arxiv.org/abs/2612.44208v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.63** |
| 19 | [webProgramBench: Can Coding Agents Reconstruct Live Applications from Scratch via Black-Box Interaction?](https://arxiv.org/abs/2612.44359v1) | 0.60 | 0.80 | 1.00 | 0.80 | 0.80 | **0.63** |
| 20 | [SwitchPoint: Learning When an Autonomous Post-Training Agent Should Change Strategy](https://arxiv.org/abs/2612.44306v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.62** |
| 21 | [Mochi 2: Scaling Next-Frame Prediction for Generalist Robot Intelligence](https://arxiv.org/abs/2612.44398v1) | 0.60 | 0.80 | 0.80 | 0.80 | 0.80 | **0.62** |
| 22 | [coManager: Coordinating Heterogeneous Workloads through SLO-Driven GPU API Gating](https://arxiv.org/abs/2612.44240v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.62** |
| 23 | [Showing the Reasoning Hinders Correction: What a Language Model Should See When It Retries](https://arxiv.org/abs/2612.44839v1) | 0.60 | 0.80 | 0.80 | 0.60 | 1.00 | **0.62** |
| 24 | [SWE-Xplorer: Scaling Coding Agents through Iterative Tree Search](https://arxiv.org/abs/2612.44936v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.61** |
| 25 | [AFORTS: Reflective Tree Search with Pareto Guidance for Agentic Workflow Optimization](https://arxiv.org/abs/2612.44590v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.61** |
| 26 | [LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex](https://arxiv.org/abs/2612.44721v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.61** |
| 27 | [CCMamba: Rank-Aware State-Space Modeling from Causal Scans to Incidence-Structured Mixing on Combinatorial Complexes](https://arxiv.org/abs/2612.44429v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.60** |
| 28 | [Tidal: Long-Horizon Memory for Streaming Multimodal Understanding](https://arxiv.org/abs/2612.44168v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.60** |
| 29 | [Trajectory-Consistent Diffusion Policies for Offline Reinforcement Learning](https://arxiv.org/abs/2612.44457v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.59** |
| 30 | [d3LLM-v2: Ultra-Fast Agentic Diffusion LLM via Reward Gating and Online Distillation](https://arxiv.org/abs/2612.44293v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.59** |
| 31 | [Don't Summarize, Tether: Breaking Epistemic Decoupling in Long-Horizon Search Agent](https://arxiv.org/abs/2612.44278v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 32 | [mdx-MaaS: A Scalable AI Inference Service on the Academic Cloud mdx](https://arxiv.org/abs/2612.44181v1) | 0.60 | 0.40 | 0.60 | 0.40 | 0.80 | **0.58** |
| 33 | [Inverse Forcing for World Action Modeling](https://arxiv.org/abs/2612.44619v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 34 | [FlashCodeReview: Efficient Agentic Code Review with Breadth-First Reasoning](https://arxiv.org/abs/2612.45092v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 35 | [QCover: Coverage-Guaranteed Query Synthesis for Knowledge Self-Improvement](https://arxiv.org/abs/2612.44536v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 36 | [When Do World Models Get "What If" Right? Auditing Self-Imagined Interventions via Checkpoint-Forked Rung-2 CATE](https://arxiv.org/abs/2612.44547v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.60 | **0.56** |
| 37 | [OrgLaw: Bridging Organizational Topology and Context Representation via Scaling Laws](https://arxiv.org/abs/2612.44876v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |
| 38 | [Reusing Trainable States, Not Just Solutions: Policy-Archive Search at Test Time for Automated Discovery](https://arxiv.org/abs/2612.44312v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.55** |
| 39 | [GameLoop: Recurrent Decision Model for Real-Time Visual Game Control](https://arxiv.org/abs/2612.44595v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.55** |
| 40 | [Lifelong Reachability in Multi-Agent Path Finding for All Maps through Empty Vertex Routing](https://arxiv.org/abs/2612.44327v1) | 0.20 | 0.80 | 1.00 | 0.40 | 0.80 | **0.55** |
| 41 | [Suppression or Relocation? Safe-Anchored Relocation for LLM Unlearning](https://arxiv.org/abs/2612.44629v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |
| 42 | [Auto-Chroma: Automating the Design of Test-Time Time-Series Model Portfolios](https://arxiv.org/abs/2612.44281v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.54** |
| 43 | [SIQ2-Long: Evaluating Evidence Retrieval for Long-Horizon Social Reasoning](https://arxiv.org/abs/2612.45089v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.53** |
| 44 | [AHA: Multi-agent Adversarial Hypothesis Audit for AI-Generated Text Detection](https://arxiv.org/abs/2612.44501v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.52** |
| 45 | [SERAM: Self-Evolving Runtime Anomaly Detection for LLM Agents](https://arxiv.org/abs/2612.44287v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.52** |
| 46 | [QuantitativeFinance-Bench: Benchmarking AI Agents on Real-World Quantitative Finance Tasks](https://arxiv.org/abs/2612.44333v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 47 | [Reduced DM-RS Overhead in 6G NTNs with EP2D Channel Prediction](https://arxiv.org/abs/2612.44678v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 48 | [GoodRUA: A Practical Recipe for Efficient Post-Training of Robot-Use Agents](https://arxiv.org/abs/2612.44628v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.50** |
| 49 | [HandoffHarness: Adaptive Task Recovery Across Human-Agent Handoffs on Mobile Devices](https://arxiv.org/abs/2612.44234v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 50 | [RTS-Bench for Measuring Repeatability and Transfer After First Success in Open-Weight LLMs](https://arxiv.org/abs/2612.45009v1) | 0.60 | 0.60 | 0.80 | 0.40 | 0.60 | **0.49** |
| 51 | [TimingAttack: Repair-Resilient Targeted Poisoning of Dynamic Graph-Based Agent Memory](https://arxiv.org/abs/2612.45072v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.49** |
| 52 | [Evaluating Mobile Agent Safety in Real-World Scam Scenarios](https://arxiv.org/abs/2612.44229v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.48** |
| 53 | [ZYMA: falsification-driven self-evolving modeling across multi-scale biocatalysis](https://arxiv.org/abs/2612.44748v1) | 0.20 | 0.60 | 0.80 | 0.40 | 0.60 | **0.48** |
| 54 | [Bilaterally Equivariant and Modular Architecture for Learning General-Terrain Humanoid Locomotion](https://arxiv.org/abs/2612.45000v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.47** |
| 55 | [Grant Once, Revoke Everywhere: Cross-Application AI Agent Authorization via On-Chain Credentials](https://arxiv.org/abs/2612.44375v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.47** |
| 56 | [TickCUA: A Real-Time Computer-Use Agent with 0.2M Parameters](https://arxiv.org/abs/2612.44286v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.47** |
| 57 | [JEPGeR: Joint-Embedding Prediction for 3D Fetal Brain MRI Generation from Radiology Reports](https://arxiv.org/abs/2612.44194v1) | 0.20 | 0.60 | 0.80 | 0.20 | 0.80 | **0.46** |
| 58 | [PolySync: LLM-Agent-Driven Polypropylene Scheduling System](https://arxiv.org/abs/2612.44382v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.80 | **0.44** |
| 59 | [Don't Wear Too Many Hats: Capability Modularization for Multi-Document Analytical Question Answering](https://arxiv.org/abs/2612.44313v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.42** |
| 60 | [D$^2$Guide: Completion-Aware Agent-Relative Guidance for Cooperative Multi-Robot Search for Multiple Directional Transmitters](https://arxiv.org/abs/2612.44202v1) | 0.20 | 0.40 | 0.60 | 0.20 | 0.60 | **0.40** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

本次生成 LLM 用量：13 次调用 · 输入 36073 tokens · 输出 7535 tokens · 缓存命中 0 次。

自检：`python -m paper_radar digest --day 2026-12-28` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
