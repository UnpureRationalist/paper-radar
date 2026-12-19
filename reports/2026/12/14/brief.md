# 2026-12-14 · 论文雷达

> 候选 286 篇 · 评分 286 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.DB, cs.OS · 模型：deepseek-chat · 生成于 2026-12-19 08:24

## 今日重点

### 1. [BigRabbit: Concurrent Local MoE Serving with Dynamic Right-Sized Batching](https://arxiv.org/abs/2612.22935v1)
`2612.22935` · cs.AI、cs.MA

**综合 0.80**（规则 0.64 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 0.80 · 清晰度 0.80

> 消费级GPU MoE卸载服务，动态批大小逼近离线最优

#### 一句话
BigRabbit 为消费级 GPU 上的 MoE 专家卸载推理，动态调整并发 batch 大小，平衡 KV cache 与 expert cache 的显存竞争。

#### 要解决的问题
MoE 权重超出消费级 GPU 显存时，本地引擎只能把专家缓存在 GPU 上，而每个运行请求的 KV cache 会与 expert cache 争夺同一块显存。多接纳一个请求能摊薄每步共享开销，却会挤掉专家缓存、引发更多 PCIe 传输或 CPU 执行的 expert miss，因此 decode 吞吐在某个内部 batch size 处达到峰值，且该峰值随上下文增长而移动。现有引擎抓不住这个点：串行执行损失最高 6.35x decode 吞吐，数据中心式 continuous batching 损失最高 1.86x，而工作站又没有 scale-out 副本可卸载负载。

#### 方法核心
把「多道程序度 right-sizing 以防 thrashing」这一经典 OS 问题搬到 MoE 卸载推理上，核心是让 batch 大小全程跟随最优值：
- **性能模型**：仅用两个 workload 参数预测 expert miss，并证明每 token decode 时间存在唯一最优 batch size（且该最优点会漂移）。
- **在线学习器**：在线跟踪这个最优点，论文证明其近似一个不知道未来到达与输出长度的离线 clairvoyant 调度；学习器每步约 20–25s CPU 时间、每轮重拟合 4–15ms，合计约占解码时间 0.04%。
- **CUDA 虚拟内存池**：在 request state 与 expert cache 之间无拷贝地迁移 GPU 显存；多余请求暂停到 host memory 而非重算。配合两条不变量保证与 CUDA graph、异步预取共存时的内存安全（用前映射、用后回收）。
- 实现基于 FreeToken，约 12,900 行代码，学习器与调度器同进程同线程、无 RPC。

#### 关键结果
- 在 3 块消费级 GPU（RTX 4090/5090/A6000）与 35B–320B 参数 MoE 模型上，BigRabbit 平均只比「预先知道请求长度」的离线调度多 1.4% decode 时间。
- decode 吞吐最高达最快开源基线 Strata 的 1.75x；64 并发会话下 P95 完成时间最高降低 2.9x；多 agent build 比调优后的 Strata 快 1.13x，比其他本地引擎最高快 6.58x。
- 消融：统一内存池、在线调度、wave prefill 分别贡献 1.47x、1.33x、1.15x，合计 2.25x decode 吞吐。
- 测试床中 GPU 初始可容纳的专家权重比例跨度很大（24.6% 到 95.5%），覆盖不同卸载强度。

#### 为什么值得你关注
这是把「显存预算在请求状态与权重缓存之间动态切分」做成可证明近最优的调度问题，直接关系到本地/边缘 MoE 部署的吞吐与可部署性——工作站没有副本可扩，只能原地解决竞争。CUDA VMM 无拷贝重映射 + host-backed 暂停（而非重算）这套机制，对任何「权重放不下、靠缓存换吞吐」的推理引擎都有可迁移性；在线学习器只拟合两个参数、开销 0.04%，说明这类自适应调度在工程上可行。

#### 局限与疑点
- 评测集中在单一主模型（Qwen3.8-Flash-Next 的三种量化）与三块消费级 GPU，泛化性主要靠 GLM-5.3-Flash 和 Qwen3.6-35B-A3B 两个补充点支撑，规模仍偏小。
- 论文明确只优化 decode 吞吐，prefill 因几乎激活全部专家而不存在该权衡；对 prefill 主导或短输出场景的收益未给出证据。
- 基线对比中 BigRabbit 默认使用 CPU–PCIe 联合执行，而基线是否同等调优、以及「调优后 Strata」的具体配置，摘要与节选中交代不足，1.75x 的对比公平性需要看正文细节。

**入选理由**：命中方向：LLM 推理与服务(92%)、新模型结构 / 新算法(60%)；摘要含 8 处量化结果

### 2. [BOLT-KV: Rethinking KV Movement in Confidential LLM Serving](https://arxiv.org/abs/2612.22447v1)
`2612.22447` · cs.DC、cs.CR

**综合 0.77**（规则 0.65 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 揭示机密计算下KV迁移干扰，分块提交恢复吞吐

#### 一句话
BOLT-KV 通过消除 legacy stream 耦合、把 KV 搬运切成字节有界的小块提交，缓解机密计算下后台 KV 搬运对前台解码的干扰。

#### 要解决的问题
LLM serving 需要把 KV cache 在 GPU 与 CPU 之间搬运以支持长上下文和并发请求，常规做法是异步发起、与计算重叠。但在开启 confidential computing（CC）的 H100 上，后台 D2H KV 搬运会让 vLLM 解码吞吐掉约 30%，而同样的搬运负载在非 CC 系统上几乎不影响吞吐。作者定位到两种干扰：CUDA legacy default stream 会隐式同步阻塞流，拖住无关的前台操作；即使换到显式 non-blocking stream，同方向的小传输仍会排在大块传输后面。

#### 方法核心
关键观察是：前台小操作被延迟的时间约等于当前活跃传输「剩余完成时间」，而不是总带宽——所以瓶颈在「一次提交的活跃时长」，不在吞吐。
- 去掉可避免的 legacy-stream 耦合，让推理跑在显式 non-blocking stream 上；这一步之后主要瓶颈转移到必须的输出 readback。
- 把选定的 KV 搬运拆成分别提交、字节有界的 chunk，每个 chunk 在前一个到达后端 issuance 边界后才发下一个，从而在保持传输顺序和完成依赖的前提下制造前台插入机会。
- 设计原则是「控制活跃提交单元」：在 CC 路径上受保护的 host 调用几乎覆盖整个搬运区间，仅在一个 API 调用内部拆 descriptor 不会产生新的 API 返回边界，因此必须拆成多次提交。

#### 关键结果
在 H100 NVL、开启 GPU CC、Qwen3-8B BF16 上，每组配置 20 次独立启动：
- SGLang：GPU→CPU KV 搬运时吞吐从无搬运基线的 78.5% 提升到 99.7%，p99 inter-token latency 从 101ms 降到 8ms。
- vLLM KV-store 后端：吞吐从基线的 80.1% 提升到 88.5%，p99 延迟从 74ms 降到 41ms。
- CPU→GPU KV 恢复阶段也降低了前台干扰，但摘要未给出该阶段的量化数字。

#### 为什么值得你关注
这是把「受保护数据搬运」当作一等系统问题来处理的案例：不改 KV 生命周期策略、不改模型，只在提交粒度上做文章，就能把 CC 场景下的吞吐损失从约 20% 压到接近零（SGLang）。对做 KV tiering / offload 的推理系统来说，这意味着 CC 部署的成本评估需要重做——之前认为「CC 让搬运变贵」的部分损失其实来自提交方式而非硬件。该机制与具体 serving 框架解耦，理论上可迁移到任何 GPU↔host 分层方案。

#### 局限与疑点
- 实验规模偏小：单一模型（Qwen3-8B BF16）、单一 GPU（H100 NVL），未给出更大模型、多卡 tensor parallel 或高并发请求数下的表现，泛化性存疑。
- vLLM 路径只恢复到基线的 88.5%，明显弱于 SGLang 的 99.7%，摘要未解释差距来源，也未说明 chunk 大小如何选取、对吞吐/延迟的敏感性如何。
- 摘要只对比了「有搬运 vs 无搬运」基线，没有与已有的 stream 隔离或异步搬运方案做横向对比，因此「与已有工作差异」的论证强度不足。

**入选理由**：命中方向：LLM 推理与服务(100%)、内核 / 编译 / 硬件(32%)；摘要含 8 处量化结果；新颖性线索：rethinking

### 3. [ChronoServe: High-Throughput Serving for Block-Diffusion Large Language Models](https://arxiv.org/abs/2612.21600v1)
`2612.21600` · cs.DC

**综合 0.76**（规则 0.47 / LLM 0.92） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 1.00 · 清晰度 1.00

> 块扩散LLM服务系统，解耦块切换与批调度，吞吐提升显著

#### 一句话
把 block 切换移出 batch 调度，让 host 只在请求到达/完成时介入，GPU 连续执行多步区间。

#### 要解决的问题
block-diffusion 模型里，请求由 block 组成、block 由可变步数的 denoising step 组成，block 切换频率比请求到达/完成高一个数量级。现有 serving 引擎沿用 AR 的 per-step 调度循环，于是陷入两难：粗粒度同步（独立 prefill 轮次、或锁 batch 等最慢 block 收敛）会浪费 GPU 算力——摘要称锁 batch 最多浪费 58% 的 batch row-steps；而每步重调度又让 GPU 卡在无法隐藏的 CPU 调度往返上，摘要称这类往返最多占去一半 step 时间，多卡还要叠加跨 GPU 控制协调。

#### 方法核心
核心不变量：在一个执行区间内，batch 中每一行都持续执行一个 block。为此做了三件事：
- **prompt 与 denoising block 共批**：把单步完成的 prompt block 和变步数的 denoising block 放进同一个 uniform CUDA graph，避免为 prompt 单独开 prefill 轮次而打断生成。
- **GPU 原地 block 切换**：在预先租好的 KV page 上直接完成 block 切换，不需要 host 参与 KV 分配和 attention metadata 的提前准备。
- **跨区间状态表**：未完成的 block 内部状态留在 GPU state table 里，跨调度区间持久化，因此 host 调度器只在请求到达或完成时才需要介入。

#### 关键结果
在六个开源 block-diffusion 模型上，多 GPU 峰值吞吐平均比 LMDeploy 和 vLLM 高 2.23×；在线流量下服务容量最高扩展 3.6×，延迟明显更低，且保持 exact decoding semantics。摘要未给出单卡吞吐、具体模型规模、延迟绝对值或消融数字。

#### 为什么值得你关注
这是把「调度粒度」从 step 抬到 interval 的系统级改造，直接针对 dLLM 这类新解码范式与 AR 调度器之间的结构性错配，思路可迁移到任何「一步内完成哪些行不确定」的迭代式生成。对推理部署而言，它把 block 切换的 CPU 往返和 KV 管理成本从关键路径上拿掉，意味着 dLLM 的吞吐优势不必再被 serving 层吃掉；uniform CUDA graph 共批也顺带解决了 prompt/denoise 混批的图捕获问题。

#### 局限与疑点
- 对比基线只有 LMDeploy 和 vLLM，未与 SGLang 等同样做 prefill 隔离的方案对比，也未说明基线是否已针对 dLLM 做过适配，2.23× 的归因可能被放大。
- 摘要只给峰值吞吐和容量倍数，缺少延迟分布、尾延迟、显存占用与 state table 开销的量化，无法判断「pre-leased KV pages」在长上下文下的显存代价。
- 六个模型的具体规模、GPU 型号与数量未在摘要中给出；「exact decoding semantics」的验证方式（是否逐 token 对齐）也未说明，需看正文确认是否只在特定 block size 下成立。

**入选理由**：命中方向：LLM 推理与服务(100%)、内核 / 编译 / 硬件(16%)

### 4. [IterSim: Rethinking Training Simulation in the Agent Era](https://arxiv.org/abs/2612.21875v1)
`2612.21875` · cs.DC、cs.AI

**综合 0.76**（规则 0.45 / LLM 0.92） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 1.00 · 清晰度 1.00

> 面向智能体驱动优化的训练模拟器，单GPU高精度预测大规模训练

#### 一句话
IterSim 用单张 GPU 模拟大规模分布式训练，为 coding agent 提供低成本、可持续的性能反馈。

#### 要解决的问题
LLM 训练性能优化越来越依赖 kernel 级手工调优，coding agent 可以自动化这一过程，但每个候选实现都要在真实集群上评测，成本极高。现有训练模拟器面向「配置探索」设计，无法应对实现代码持续演化带来的三个问题：分析模型抓不住 kernel 间动态干扰、硬件辅助模拟器仍需整个通信组物理在场、离线 profiling 的摊销假设被频繁的代码改动打破。

#### 方法核心
- **单 GPU 硬件辅助模拟**：在一张物理 GPU 上模拟本地 kernel 交互，远端 GPU 行为用模拟替代，从而把物理硬件需求与通信组规模解耦（对 expert parallelism 这类大通信组尤其关键）。
- **跨实现变更的测量复用**：kernel 改动后并非所有历史测量都失效，系统识别仍有效的测量并复用；不足时自适应调整性能建模粒度，避免每次改动都重新 profiling。
- **保真度机制**：通过 library interposition（LD_PRELOAD 拦截 NCCL 与 profiling 符号）、GPU 侧 pacing、单 shard 内存隔离等手段，在单卡上保留资源竞争、计算-通信 overlap 与执行依赖等交互效应。
- **不改动上游**：实现约 9.7K 行 C++17/CUDA + 29K 行 Python，不修改 Megatron-LM、TorchTitan、PyTorch、NCCL、DeepEP 或开源 MegaKernels。

#### 关键结果
- 在 32–256 张 H200 的 35 组训练配置上，step time 平均绝对百分比误差 1.75%，峰值显存误差 0.66%，GPU-hours 比某 SOTA 训练模拟器少 126×。
- 在一个目标为原始吞吐 1.5× 的 kernel 优化任务中，使用 IterSim 的 coding agent 达成目标的速度快 7.24×，GPU-hours 少 155.6×，最终实现的 step time 预测误差 2.7%。
- 摘要未给出与真实集群端到端训练吞吐的直接对比数字。

#### 为什么值得你关注
如果 agent 驱动的 kernel 优化成为常态，评测成本会取代开发成本成为瓶颈，IterSim 把「一次迭代的反馈成本」从整集群压到单卡，直接改变 agent 搜索的可行迭代次数与预算分配。对做训练系统的人来说，它提供了一条不依赖大规模集群就能评估 megakernel、DeepEP 类 overlap 优化的路径，且声称无需改动框架与通信库，迁移门槛低。

#### 局限与疑点
- 核心精度指标（1.75% step time、0.66% 显存）是在 35 组配置上测得的，但摘要未说明这些配置是否覆盖了极端通信模式或非 H200 硬件；正文提到另有 A100 PCIe 无 NVLink 的测试台，但摘要未给出该平台上的误差数字。
- 「126× fewer GPU-hours」和「7.24× faster」都是相对某个未在摘要中点名的 SOTA 模拟器，缺少绝对 GPU-hours 数值，难以判断基线是否被公平配置。
- 单卡模拟远端 GPU 行为本质上依赖建模假设，摘要未说明在通信主导（如大规模 EP all-to-all）场景下误差是否会显著放大；agent 任务只报告了一个 1.5× 吞吐目标的结果，样本量为 1。

**入选理由**：命中方向：Agent / 工具调用(60%)、LLM 训练系统(32%)；摘要含 4 处量化结果；新颖性线索：rethinking

### 5. [BubbleTune: Moving Agent Experience into Weights with Spare Serving Capacity](https://arxiv.org/abs/2612.21547v1)
`2612.21547` · cs.AI

**综合 0.75**（规则 0.51 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 1.00 · 清晰度 0.80

> 利用服务气泡做在线蒸馏，把 agent 经验写入 LoRA 权重

#### 一句话
BubbleTune 利用推理服务的空闲 GPU 时段（serving bubbles）在线训练 LoRA，把 agent 经验直接写进权重。

#### 要解决的问题
Agent 把经验存成文本（playbook、skill library、memory）并注入后续 prompt，几百个任务后 prompt 会膨胀 17K–60K tokens，p99 TTFT 最高涨 10 倍。Test-time training 能把经验内化进权重，但现有做法依赖手工离线流水线和专用 GPU，既无法持续学习，也要额外资源。

#### 方法核心
核心观察是 agent 负载本身会让 serving GPU 大量空闲（serving bubbles），这些空档足以完成轨迹生成、验证和训练。系统把内化过程做成 producer–consumer 循环：
- **Producer（engine step）**：正常服务 agent 会话，可选地带上 skill 上下文做蒸馏推理，产出轨迹；CPU 侧 trace collector 交给 verifier（规则、测试或 judge model）筛选，通过验证的轨迹去掉 skill 后进入 sample store。
- **Consumer（backward pass）**：在 engine step 之间的空隙里用这些样本训练 LoRA adapter，复用常驻的 base model 权重。
- **Bubble-aware scheduler**：根据 agent 会话状态预测空闲窗口，决定两侧何时运行；adapter manager 把更新后的权重直接发布到 serving slot，无需重启服务。

#### 关键结果
在 Qwen3-32B、4×H200（vLLM，TP=4）上回放生产 agent 流量：训练期间满足延迟 SLO；相比 co-located training，p99 延迟降低 2.5–7.1 倍；相比 sequential training，p99 TTFT 降低 48–88 倍，adapter 更新快 1.3–1.7 倍。不带额外 prompt 上下文时，adapter 在 FiNER 上达 75.2%（ACE 为 72.6%），Formula 上 81.5%，与 52K-token prompt 的 ICL 持平；多步任务 AppWorld 27.2%→33.4%，WebArena-Shopping 16.3%→21.8%，分别恢复 ACE 和 ReasoningBank 增益的 78% 和 81%。六个 WebArena agent 上 p99 请求延迟降 2.3 倍、中位任务时间降 1.7 倍，SM activity 提升 2.9 倍，每个请求首 token 仍在 0.3s 内。

#### 为什么值得你关注
这是把「训练」真正塞进推理引擎调度器的系统工作：复用常驻 base model 权重、LoRA 热切换、按会话状态预测 bubble，直接关系到在线持续学习的显存与吞吐成本。它把经验内化从离线作业变成 serving workload 的一部分，任何「轨迹→监督样本→LoRA」的方法都能迁移到这套框架上，对 agent 长期部署的 prompt 成本问题是一个可落地的解法。

#### 局限与疑点
- 实验基于回放流量（production-replayed / TraceLab 会话回放）和单一模型配置（Qwen3-32B、4×H200、TP=4），真实生产负载下的 bubble 预测准确度和 SLO 余量未验证。
- 摘要未给出训练开销的完整账目（如 bubble 利用率、verifier 的 CPU/GPU 成本、judge model 调用开销），也未说明 LoRA 更新频率与效果之间的权衡。
- 与 co-located training 的对比基线细节不清，且「恢复 ACE/ReasoningBank 增益的 78%/81%」意味着仍未追平上下文方法，长尾任务上的差距值得追问。

**入选理由**：命中方向：LLM 推理与服务(92%)、Agent / 工具调用(44%)；摘要含 18 处量化结果

## 也值得关注

- **[0.75] [Eidolon: Accelerating OS Agent Serving with Speculative Action Execution](https://arxiv.org/abs/2612.21689v1)** — OS agent 服务系统，用投机动作执行与桌面 fork 隐藏执行延迟
- **[0.74] [Mooring: Scaling AI Agent Sandboxing with Memory Tiering and Pooling over CXL](https://arxiv.org/abs/2612.21578v1)** — 用CXL内存分层与池化扩展AI Agent沙箱密度，显著降低恢复开销
- **[0.74] [SWE-KERNEL-BENCH: A Live Benchmark for GPU Kernel Generation](https://arxiv.org/abs/2612.21630v1)** — 面向GPU内核生成的动态基准，揭示智能体优化真实差距
- **[0.74] [Virtualizing Long-Context KV Caches with Multipole Far-Field Approximations: Zero-Sync GPU-LRU Offloading Beyond VRAM Limits](https://arxiv.org/abs/2612.21735v1)** — 多极近似KV虚拟化，零同步GPU-LRU卸载突破显存
- **[0.73] [Plan Before You Deploy: Simulating KV-Cache Management in LLM Serving](https://arxiv.org/abs/2612.22271v1)** — KV缓存原生执行模拟器，对齐CUDA Graph时间线
- **[0.73] [Coda: Efficient Long-Context LLM Serving via Lossless KV Cache Offloading](https://arxiv.org/abs/2612.22688v1)** — 自投机解码+分层KV卸载，无损长上下文服务
- **[0.73] [SoloSpec: Turning Any LLM into Its Own Diffusion Drafter](https://arxiv.org/abs/2612.23239v1)** — 冻结AR模型加LoRA自当扩散草稿器，无需外部draft模型与额外KV
- **[0.71] [When to Remember: Working-Set Scheduling for Agentic RL Rollouts](https://arxiv.org/abs/2612.22039v1)** — Agentic RL rollout的工作集调度，SGLang上最高3.7倍加速
- **[0.70] [ConServe: Decoupled Prefill-Decode Power Management as Load-Adaptive Orchestrator for High Throughput LLM Serving](https://arxiv.org/abs/2612.21567v1)** — PD分离下跨实例功耗编排，节能22%且SLO提升
- **[0.70] [ST-DAG: Verified State-Transition DAG for Efficient Agentic Reinforcement Learning Rollouts](https://arxiv.org/abs/2612.21412v1)** — 状态转移DAG缓存加速agentic RL rollout，最高3.96x
- **[0.70] [StreamPart: Fine-Grained and Dynamic Pipeline Partitioning for Multi-GPU Streaming Video Diffusion](https://arxiv.org/abs/2612.22465v1)** — 流式视频扩散细粒度+动态流水线切分，吞吐2.9x
- **[0.69] [EDMA: An On-device Dynamic Neural Network Mapping Engine for Extreme-edge Accelerators](https://arxiv.org/abs/2612.23110v1)** — 面向极端边缘加速器的动态DNN在线映射引擎，116字节成本模型

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [BigRabbit: Concurrent Local MoE Serving with Dynamic Right-Sized Batching](https://arxiv.org/abs/2612.22935v1) | 1.00 | 0.80 | 1.00 | 0.80 | 0.80 | **0.80** |
| 2 | [BOLT-KV: Rethinking KV Movement in Confidential LLM Serving](https://arxiv.org/abs/2612.22447v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.77** |
| 3 | [ChronoServe: High-Throughput Serving for Block-Diffusion Large Language Models](https://arxiv.org/abs/2612.21600v1) | 1.00 | 0.80 | 0.80 | 1.00 | 1.00 | **0.76** |
| 4 | [IterSim: Rethinking Training Simulation in the Agent Era](https://arxiv.org/abs/2612.21875v1) | 1.00 | 0.80 | 0.80 | 1.00 | 1.00 | **0.76** |
| 5 | [BubbleTune: Moving Agent Experience into Weights with Spare Serving Capacity](https://arxiv.org/abs/2612.21547v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.75** |
| 6 | [Eidolon: Accelerating OS Agent Serving with Speculative Action Execution](https://arxiv.org/abs/2612.21689v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.75** |
| 7 | [Mooring: Scaling AI Agent Sandboxing with Memory Tiering and Pooling over CXL](https://arxiv.org/abs/2612.21578v1) | 1.00 | 0.80 | 0.80 | 1.00 | 1.00 | **0.74** |
| 8 | [SWE-KERNEL-BENCH: A Live Benchmark for GPU Kernel Generation](https://arxiv.org/abs/2612.21630v1) | 1.00 | 0.80 | 0.80 | 0.80 | 1.00 | **0.74** |
| 9 | [Virtualizing Long-Context KV Caches with Multipole Far-Field Approximations: Zero-Sync GPU-LRU Offloading Beyond VRAM Limits](https://arxiv.org/abs/2612.21735v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.60 | **0.74** |
| 10 | [Plan Before You Deploy: Simulating KV-Cache Management in LLM Serving](https://arxiv.org/abs/2612.22271v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.73** |
| 11 | [Coda: Efficient Long-Context LLM Serving via Lossless KV Cache Offloading](https://arxiv.org/abs/2612.22688v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.73** |
| 12 | [SoloSpec: Turning Any LLM into Its Own Diffusion Drafter](https://arxiv.org/abs/2612.23239v1) | 1.00 | 1.00 | 0.80 | 1.00 | 0.80 | **0.73** |
| 13 | [When to Remember: Working-Set Scheduling for Agentic RL Rollouts](https://arxiv.org/abs/2612.22039v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.71** |
| 14 | [ConServe: Decoupled Prefill-Decode Power Management as Load-Adaptive Orchestrator for High Throughput LLM Serving](https://arxiv.org/abs/2612.21567v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.70** |
| 15 | [ST-DAG: Verified State-Transition DAG for Efficient Agentic Reinforcement Learning Rollouts](https://arxiv.org/abs/2612.21412v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 16 | [StreamPart: Fine-Grained and Dynamic Pipeline Partitioning for Multi-GPU Streaming Video Diffusion](https://arxiv.org/abs/2612.22465v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 17 | [EDMA: An On-device Dynamic Neural Network Mapping Engine for Extreme-edge Accelerators](https://arxiv.org/abs/2612.23110v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.69** |
| 18 | [Round the Sink, Not the Basis: Learned Sink Rounding for Low-Bit LLM Quantization](https://arxiv.org/abs/2612.21533v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.69** |
| 19 | [LatentJoin: Subspace RoPE-Phase Repair and Spectral Anomaly Governance for Fork-Join KV Reuse in Autonomous Network Agent Systems](https://arxiv.org/abs/2612.21308v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.60 | **0.68** |
| 20 | [DEFECT: Query-Calibrated Mixed-Precision KV Cache Compression for Long-Context LLM Serving](https://arxiv.org/abs/2612.22714v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.68** |
| 21 | [EmuSpMM: Emulating FP64 Sparse Matrix-Matrix Multiplication on AI-Centric Accelerators](https://arxiv.org/abs/2612.22735v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.67** |
| 22 | [WETAP: Width-Entropy-Aware Token Tree with Probability-Depth Pruning for LLM Speculative Decoding](https://arxiv.org/abs/2612.21876v1) | 1.00 | 0.60 | 0.80 | 0.80 | 0.80 | **0.67** |
| 23 | [Bundle Within, Hand Off Across: Decision Ownership for LLM Kernel Optimization](https://arxiv.org/abs/2612.23217v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.67** |
| 24 | [One Rollout Is Enough: Offline On-Policy Distillation for Vision-Language Models](https://arxiv.org/abs/2612.21623v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.67** |
| 25 | [AgentTax: Understanding AI Coding Agents as an Emerged Systems Workload](https://arxiv.org/abs/2612.22614v1) | 0.80 | 0.80 | 0.80 | 0.80 | 1.00 | **0.67** |
| 26 | [Beyond Teacher Preference: Adapting On-Policy Distillation to Student Capability](https://arxiv.org/abs/2612.21617v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.67** |
| 27 | [From Zero to Evolved: Autonomous Model Development for Self-Improvement with Zevo](https://arxiv.org/abs/2612.22933v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 28 | [B-PAC: Training Ten Million Logic Gates Without Real Numbers](https://arxiv.org/abs/2612.23184v2) | 0.80 | 1.00 | 0.80 | 0.80 | 0.80 | **0.66** |
| 29 | [Return of the Graph: Cost-Effective Large-k ANNS for Production Search and Recommendation](https://arxiv.org/abs/2612.21696v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 30 | [Rescuing Zero-Gradient Groups in Agent Reinforcement Learning through Execution-Certified Hindsight Relabeling](https://arxiv.org/abs/2612.22000v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.65** |
| 31 | [Thanks for Failing: Better Test-Time Search from Wrong Attempts](https://arxiv.org/abs/2612.21487v1) | 0.60 | 0.60 | 1.00 | 0.60 | 0.80 | **0.64** |
| 32 | [SteerNavy: A Small Navigator That Learns When to Accept and How to Repair LLM Reasoning](https://arxiv.org/abs/2612.21529v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.64** |
| 33 | [Nanbeige4.3-3B: Effective On-Policy Distillation for Strong Compact Agents](https://arxiv.org/abs/2612.22025v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.63** |
| 34 | [Pull-Push Vector Quantization: Learning Every Code without Auxiliary Losses](https://arxiv.org/abs/2612.21769v2) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 35 | [Build on Recall: Query-reusable Just-in-Time Construction for On-Device Agent Memory](https://arxiv.org/abs/2612.21580v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.62** |
| 36 | [Page Parcels: Reducing Memory Storage and Traffic Requirements for Lossless LLM Inference](https://arxiv.org/abs/2612.21497v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.60 | **0.62** |
| 37 | [RSI-Audit: Measuring Frontier Agents on Auditing RL Environments for Recursive Self-Improvement](https://arxiv.org/abs/2612.22670v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.61** |
| 38 | [Resource-Constrained LLM Inference in Edge Computing Systems with Provable Guarantees](https://arxiv.org/abs/2612.23325v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.61** |
| 39 | [Efficient Reward Manipulation Attacks against GRPO under RLVR](https://arxiv.org/abs/2612.21403v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.61** |
| 40 | [AgentMerge: Topology-Agnostic Role Merging for Token-Efficient LLM-based Multi-Agent Systems](https://arxiv.org/abs/2612.22073v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.61** |
| 41 | [Uproot: Black-Box Discovery of Re-Derivation Routes for Fact Forgetting in LLM Agent Memory](https://arxiv.org/abs/2612.21492v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.61** |
| 42 | [RSI-Drift: Do Recursively Self-Improving Agents Evolve in the Right Direction When the World Changes?](https://arxiv.org/abs/2612.21771v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.61** |
| 43 | [M$^2$-Merge: Modality-Compatible Expert Merging for Multimodal Mixture-of-Experts Models](https://arxiv.org/abs/2612.21671v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.61** |
| 44 | [WAYFARER: Sharing Initialized Function State Across Hosts with CXL Pooled Memory](https://arxiv.org/abs/2612.21551v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.61** |
| 45 | [Fish Audio Realtime1-Mini Technical Report](https://arxiv.org/abs/2612.21664v1) | 0.80 | 0.60 | 0.60 | 0.80 | 0.80 | **0.60** |
| 46 | [Slurmtainer: Safer Agentic Supercomputer Use in Userland](https://arxiv.org/abs/2612.21776v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.60** |
| 47 | [HintTrees: Counterfactual Credit Assignment for Self-Guided Agent Reinforcement Learning](https://arxiv.org/abs/2612.21469v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.60** |
| 48 | [Allocate, Don't Just Rank: Reducing Redundancy in Test-Time Search for Scientific Discovery](https://arxiv.org/abs/2612.21499v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.60** |
| 49 | [CEDAR: CUDA-Enabled Decision-Tree Algorithm for Regression](https://arxiv.org/abs/2612.21706v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.60** |
| 50 | [Who Guards the Guard? Measuring and Enforcing Execution Integrity of AI Coding-Agent Security Controls](https://arxiv.org/abs/2612.22175v2) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.60** |
| 51 | [Do Reasoning Models Learn When to Revise, or Only How Often?](https://arxiv.org/abs/2612.21468v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.60** |
| 52 | [PhysAgentGym: Physical-Law Verifiers for Training Small Code-Reasoning Agents](https://arxiv.org/abs/2612.23406v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.59** |
| 53 | [Structured Category-wise Selective On-Policy Distillation](https://arxiv.org/abs/2612.21381v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.59** |
| 54 | [FalseLead: Auditing Research Records for Reliable AI Self-Improvement](https://arxiv.org/abs/2612.23467v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 55 | [Scalable Runtime Safety Enforcement for Tool-Using LLM Agents via Learned Safety Games](https://arxiv.org/abs/2612.23339v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 56 | [Global Geometry Hides Local Conflict: Coordinate-Level Control of Preference Drift Under Continual Learning](https://arxiv.org/abs/2612.23314v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 57 | [AS1Bench: Evaluating System-One Decisions Across the Agent Lifecycle](https://arxiv.org/abs/2612.22634v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 58 | [Encode to Decode: Scalable Knowledge Graph Foundation Models from Embedding Models](https://arxiv.org/abs/2612.22051v2) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.57** |
| 59 | [360°-JEPA: Latent Prediction Is All You Need](https://arxiv.org/abs/2612.22573v2) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 60 | [Efficiency or Collapse? Reward Shaping for Token-Efficient Mathematical Reasoning in GRPO Under Sparse Verifiable Rewards](https://arxiv.org/abs/2612.23441v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.57** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

自检：`python -m paper_radar digest --day 2026-12-14` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
