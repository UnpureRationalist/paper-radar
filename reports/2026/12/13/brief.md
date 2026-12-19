# 2026-12-13 · 论文雷达

> 候选 112 篇 · 评分 112 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.DB, cs.OS · 模型：deepseek-chat · 生成于 2026-12-19 08:27

## 今日重点

### 1. [LoopServe: Efficient Serving of Looped Language Models at Loop-Step Granularity](https://arxiv.org/abs/2612.20507v1)
`2612.20507` · cs.OS、cs.LG

**综合 0.74**（规则 0.54 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 面向循环语言模型的循环步粒度服务调度系统

#### 一句话
在 token 层之下插入 Step Layer，把 LoopLM 的调度粒度从 token 降到 loop step，统一控制、执行与 2D KV 管理。

#### 要解决的问题
现有 LLM serving 系统只在 token 边界调度，把每个 token 当黑盒，无法观察 token 内部的 loop step 状态，只能把自适应深度 token 补齐到最大深度。loop-sglang 等 LoopLM 专用系统只把 Execution 降到 step 粒度，Control 和 Memory 仍停在 token 级：要么延迟一步退出决策（浪费 20–33% 的 slot-step），要么每步走 host 路径导致 GPU 停顿。同时各系统把模型与策略假设硬编码进代码，换模型（如带 6 层 coda 和 per-loop sliding-window KV 的 Inkling 2 Mini）就要改 Control 和 Memory。

#### 方法核心
核心是把 serving 抽象从 token 边界下移到 loop-step 边界，在不变的 Token Layer 之下加一个 host 拥有的 Step Layer，用一个统一的 Step State 承载所有 per-step 状态。

- **声明式绑定**：模型在加载时通过 LoopSpec 声明 layer topology、step bounds、exit criterion、KV policy 四个字段，把模型差异与运行时解耦，避免 per-model fork。
- **host Control Core**：在 host 侧以单写者方式统一执行退出、回滚、推测等状态转移，避免每步 host–GPU 往返暴露控制延迟。
- **bucketed wave dispatch**：把混合深度（继续 loop body / 退出到 non-loop 层 / 开始新 token）的请求按计划分桶成 wave，用 plan-driven GPU graph 执行，绕开静态 CUDA graph 无法处理混合 batch 的问题。
- **zero-copy 2D KV translation**：KV cache 沿 token 位置和 loop step 两个维度增长，用按需 2D 管理替代固定块分配，避免事件驱动的生命周期造成 2D 碎片和 HBM 拷贝。

#### 关键结果
在 Ouro、Huginn、Dory、Inkling 2 Mini 四个 LoopLM 上，GSM8K 与 ShareGPT 评测：active-kernel GPU 时间提升到 77–90%；per-request depth 下相对未修改 fixed-depth vLLM 达 1.69x geomean capacity；dense 模型 iso-accuracy early exit 下 1.38–1.80x；相同自适应准则下请求率比 loop-sglang 高 2.0x geomean、比 patched vLLM 高 2.7x，P99 延迟降低 3.0–8.1x；GSM8K 峰值吞吐相对 fixed-depth vLLM 为 1.1–3.8x。用 15 行 LoopSpec 绑定 exact adaptive self-speculation，达 1.55x capacity，饱和吞吐比 static self-speculation 高至多 23.8%。Step Layer 运行时开销 0.9%。

#### 为什么值得你关注
LoopLM 正从研究走向生产（Inkling 2 Mini 已有 vLLM 支持，GLM-5.4 为闭源），而固定深度展开会随 loop step 线性拉高 TPOT，自适应深度是这类模型可部署的前提。这篇工作指出真正的瓶颈不在单点优化，而在 Control/Execution/Memory 三平面的耦合——单独修任一平面只会把 stall 转移到另外两个，这对任何 step 粒度调度的系统设计都有参考价值。声明式 LoopSpec 的思路也可迁移到其他需要 per-step 策略的架构（如 looped-MoE、hybrid）。

#### 局限与疑点
- 评测仅覆盖 GSM8K 和 ShareGPT 两个数据集、四个公开 LoopLM，未涉及长上下文或大规模生产负载，泛化性证据有限。
- 对比基线主要是 loop-sglang 和 patched vLLM，缺少与其他 step 级调度方案的横向比较；"patched vLLM" 的具体补丁内容摘要未说明，2.7x 的对比公平性存疑。
- 摘要称 naive exact step batching 损失 36–76% GPU 时间，但未给出该数字的测量条件与模型分布，且 0.9% 运行时开销的测量口径（是否含 host Control Core 全部路径）未交代。

**入选理由**：命中方向：LLM 推理与服务(100%)、LLM 训练系统(16%)；摘要含 8 处量化结果

### 2. [MORE-MoE: Memory-Optimized Route Expansion for Collaborative MoE Inference at the Edge](https://arxiv.org/abs/2612.20491v1)
`2612.20491` · cs.DC

**综合 0.72**（规则 0.66 / LLM 0.76） · 相关性 1.00 · 新颖性 0.60 · 严谨性 0.60 · 影响力 0.80 · 清晰度 0.80

> 边缘MoE协同推理的影子模型量化与候选扩展，降低预测内存开销

#### 一句话
MORE-MoE 用角色感知混合量化压缩 shadow model、用候选扩宽预取更多专家，让边缘协同 MoE 推理在单张 24GiB 消费级 GPU 上跑起预测式 offloading。

#### 要解决的问题
预测式 expert offloading 依赖 shadow model 提前预测路由，但 shadow 的显存占用与预测精度互相牵制：模型压得太狠，路由预测就漂移；留得太大，边缘节点装不下。此外，现代 hybrid linear-attention MoE 模型（如含 GDN 层）的状态对齐开销落在 shadow 的关键路径上，逐 token 全量同步会拖慢预测时效；而各 worker 速度不均时，慢节点会形成 straggler。

#### 方法核心
- **Role-Aware Hybrid Quantization**：对 routed experts 激进量化，但对路由敏感组件保留更高精度，把有限的 shadow 显存预算花在影响路由决策的部分上，而不是均匀压缩。
- **Candidate Widening**：用额外的轻量 worker 预加载更多候选专家，用冗余预取换取预测失误时的容错空间；这些富余 worker 还可被重新分配去缓解 straggler。
- **异步与循环状态对齐 + Nonblocking Invalidation**：针对 hybrid linear-attention 模型，把 shadow 与主模型的状态对齐从关键路径上挪开（异步、循环式对齐），避免逐 token 全量同步造成的全局屏障。

#### 关键结果
在 Qwen3.6-35B-A3B（40 个 MoE 层、每层 256 个 routed experts）上，shadow model 可运行在单张 24-GiB 消费级 GPU 上，平均路由预测 recall 达 99.24%，top-8 containment rate 为 94.82%；decode 吞吐接近 BF16 OD-MoE 的两倍，达到全驻留 BF16 部署吞吐的近 80%。测试平台为主节点 + shadow 节点 + 最多 10 个 expert worker，均为 RTX 3090，主/影节点间 10-GbE、worker 侧 2.5-GbE。

#### 为什么值得你关注
这是把「预测式 offloading」从理想假设拉回真实边缘约束的工作：显存预算、对齐延迟、异构 worker 速度三个假设被逐一拆解并给出对应机制，对多设备协同推理的部署可行性有直接参考价值。Role-Aware 量化的思路（按对路由的敏感度分配精度）也可迁移到其他需要轻量代理模型的场景，比如 speculative decoding 的 draft model 或路由预测器。

#### 局限与疑点
- 评测仅覆盖单一模型（Qwen3.6-35B-A3B）和单一数据集（Stanford Alpaca prompts），batch size 固定为 1、greedy decoding、固定 128 输出 token，未验证 batch 增大或长上下文下的表现。
- 硬件配置不均衡：worker 实测峰值增量显存仅约 350 MiB 却仍配 RTX 3090，且主/影节点 10-GbE 与 worker 2.5-GbE 的带宽差异是否影响结论未说明；「近 80% 全驻留吞吐」的基线是 8 卡服务器，对比口径需留意。
- 摘要与正文均未给出 Candidate Widening 的额外 worker 数量与吞吐/显存的具体权衡曲线，扩宽候选的代价（更多预取流量、更多 worker 占用）是否被充分计入存疑。

**入选理由**：命中方向：LLM 推理与服务(76%)、新模型结构 / 新算法(60%)；摘要含 5 处量化结果

### 3. [KVStripe: Load-Balanced Execution of Decode Attention in LLM Serving](https://arxiv.org/abs/2612.20395v1)
`2612.20395` · cs.DC

**综合 0.70**（规则 0.53 / LLM 0.80） · 相关性 1.00 · 新颖性 0.60 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 解码注意力负载均衡的分片执行接口，跨多后端提升goodput

#### 一句话
KVStripe 把 decode attention 的负载均衡从「怎么切」推进到「怎么落地执行」，用统一 page limit 规划加直接写回，提升服务 goodput。

#### 要解决的问题
decode 一步内各请求的 KV 历史长度差异超过一个数量级（重建状态中 47 行从 345 到 18,056 token，最长任务读 142 个 KV tile，均值仅 52），导致 batch 被单行拖慢、其余 attention 算力闲置。已有做法（如 FlashInfer 的 length-aware plan）只优化「最大任务」这一目标，却忽略了切分带来的实现成本：partial 结果要物化、归约、再按引擎期望的 layout 交付，还要在每层把 range 解析到 paged KV 地址上；这些成本随切分片数增长，可能让「更均衡的切分」反而更慢。

#### 方法核心
- **把规划与执行解耦**：每步只发布一份 per-step range map，通过引擎的 graph runtime 传递，并在每一层对照引擎的 KV 地址映射解析，从而不破坏原有 KV 地址空间与输出 layout（摘要中的 R1/R3）。
- **规划退化为二分搜索**：证明在固定 merge 并行度下，对任何关于「最大片、任务数、merge fan-in」单调非减的代理成本，统一的 page limit 都是最优的，因此规划只需二分搜索，且与后端无关。
- **执行侧才是收益来源**：固定 plan 后单独测量执行选择——直接写入调用方的 decode slice（而非先 merge 到临时 tensor）、复用物理 page index、register reduction 等。
- **固定 merge 分组足够**：一个固定的四组 worker 就能拿到在线选择的大部分收益，说明「实现方式」比「反复重规划」更重要。

#### 关键结果
- C550 上，固定 plan 时直接写入调用方输出 layout 使 40 ms goodput 提升 10.08% 与 10.19%，与分配规则本身的收益相当；复用物理 page index 再增 3.88% 与 3.37%。
- 匹配回放（1 s / 40 ms 目标）goodput 提升：SGLang/FlashInfer on H20 为 2.97–4.24%，vLLM-Ascend on 910C 为 3.92–4.19%，vLLM on C550 为 11.94–12.11%。
- C550 另一窗口：90% 达成率的到达率区间从 [0.325, 0.35)x 移到 [0.475, 0.50)x，TPOT deadline 从约 42 ms 降到 20 ms。
- 单图对比：H20 上完整 paged attention graph 从 8.54 ms 降到 5.53 ms（约 35%）；C550 上直接写回使 attention graph 在五个固定 shape 上缩短 2.0–7.0%。

#### 为什么值得你关注
这是一篇典型的「系统实现细节决定收益」的工作：它指出负载均衡的收益上限不由切分算法决定，而由 partial 归约、输出 layout 写回、paged 地址解析这些 worker 侧实现成本决定——对做推理引擎（SGLang/vLLM/FlashInfer）的人来说，这类接口契约比再写一个调度启发式更可迁移。统一 page limit 的最优性结论让规划与后端解耦，意味着可以低成本移植到不同硬件与 graph runtime。另外「固定四组 worker 已足够」暗示在线重规划的边际收益有限，工程上可以省掉这部分复杂度。

#### 局限与疑点
- 收益高度依赖平台：C550 上 11.94–12.11% 与 H20 上 2.97–4.24% 差距明显，摘要未说明差异来源（硬件、基线实现还是负载特征），跨平台可迁移性存疑。
- 部分关键数字来自「固定 shape」的图级微基准（2.0–7.0%）和单一重建 trace 的状态分析（47 行、6,514 个状态），端到端结论依赖「匹配回放」这一实验设置，摘要未给出与已有 length-aware plan 基线的完整对照细节。
- 作者自述尚未扩展到 latent attention 与其他 graph runtime，且 90% 达成率区间的移动来自「单独的 C550 窗口」，样本窗口代表性未知。

**入选理由**：命中方向：LLM 推理与服务(100%)、推理 / RL / 测试时计算(16%)；摘要含 12 处量化结果

### 4. [Interlace: Reclaiming Host KV Cache for LLM Agent Workflows](https://arxiv.org/abs/2612.20381v1)
`2612.20381` · cs.DC

**综合 0.70**（规则 0.37 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 1.00 · 清晰度 0.80

> 利用工作流生命周期事件回收主机KV缓存，服务智能体工具调用

#### 一句话
Interlace 用「工作流结束事件」替代 LRU 预测来回收 host KV cache，让 tool-calling agent 的长历史在等待期间留在主机内存。

#### 要解决的问题
Tool-calling agent 的私有 KV 历史在工具等待期间长期闲置，但基于 recency 或复用次数的 host cache 无法区分「暂停」和「结束」——工作流恰好在最需要保留时表现为最久未用。一旦 return 时 miss，重算 prefill 会占用共享引擎、拖慢队列中所有工作流，形成「延迟→更多活跃工作流→逻辑需求超出容量→更多 miss」的正反馈。

#### 方法核心
- **把缓存问题从预测下一次访问反转为观察最后一次访问**：调用方知道工作流何时停止调用，因此把 workflow completion 当作 ownership event，而不是靠预测。
- **不可变整页 source + 引用计数式回收**：每次生成发布一个不可变的 whole-page source，只有当没有已观测 owner 且没有 in-flight copy 引用时才回收，从而兼容共享前缀与并发读者。
- **精确恢复缺失的 device extent**：return 时 device cache 可能已持有部分历史，只恢复缺失部分；恢复后的页与 prefill 得到的页在引擎看来无差别，不改 attention kernel、prefill scheduler 和执行图。
- **快速恢复是独立需求**：pinned-chunk 路径把跨所有层的连续块用一次非阻塞 H2D copy 传输，把 per-layer gather 从 host 移到 device，与回收策略正交。

#### 关键结果
- C550 节点（12.58 GiB device KV / 16 GiB host KV）：Interlace 在两种顺序下均按时服务全部 48 个工作流，平均 19.3 s；vLLM APC 与原生 LMCache 仅服务 4 个，分别为 112.2 s 和 125.1 s。
- 仅把 completion 规则加到 LMCache：host lookup 时完整初始历史可用性从 11/96 提升到 96/96（每顺序），按时达成从 4 提升到 48。
- 容量干预：device KV 从 18.94 降到 12.58 GiB，return coverage 从 99.84% 崩到 5.07%，initial-call TTFT 从 2.2 s 升到 27.5 s，峰值逻辑需求达 73.8 GiB。
- 单次 return 生成 16 token：从 host copy 0.52 s，重算 4.55 s。
- Ascend（Qwen3-14B，9.22 GiB device / 11 GiB host）：held-out offers 上 19.90 s、48/48 按时，对比 stock 的 28.91 s、27/48；host retrieval 69 次/顺序 vs 24。
- 公共等待负载（38 个 TraceLab session、76 次等待，3 ms–602 s）：40 GiB host 下容量主导，port 与 stock 均 44.3 s vs APC 70.5 s；16 GiB 紧池下信息主导，port 相对 timer 降 9.1–14.1%，相对 stock 降 11.7–15.8%。
- 接口已移植到 Ascend NPU、H20 GPU、AMD GPU；910C 节点上两种方法均 0/48 按时（runtime 太慢，规则无法挽回）。

#### 为什么值得你关注
这是把「agent 工作流的生命周期语义」下沉到 KV cache 管理层的一个干净接口设计：不改引擎内核、不改调度器，只在 KV-transfer API 上加一个 completion receipt 和 generation 绑定，就能与现有 cache policy 组合。对推理服务的直接影响是 tail latency 而非 hit rate——它切断的是「miss 重算→队列堆积→更多 miss」的反馈环，这在多租户 agent serving 里比单点命中率更值钱。跨 Ascend/ROCm/CUDA 的移植说明该抽象不依赖特定硬件，可迁移性较好。

#### 局限与疑点
- 核心收益依赖「调用方主动上报完成事件」这一前提，摘要与正文都未讨论调用方崩溃、超时或忘记上报时的兜底机制，实际部署中这可能是主要失效模式。
- 实验规模偏小：主服务 48 个工作流、公共等待负载 38 个工作流，且多数对比是单节点单 rank connector；摘要未给出更大规模或真实生产 trace 的验证。
- 910C 节点上两种方法均 0/48 按时，说明该规则在慢 runtime 下完全失效；同时 40 GiB 大容量下 port 与 stock 表现相同（44.3 s），收益边界高度依赖 host 容量与 device 覆盖率的组合，适用区间需要按部署环境重新标定。

**入选理由**：命中方向：LLM 推理与服务(44%)、Agent / 工具调用(44%)；摘要含 3 处量化结果

### 5. [Continuous Formal Verification of Control Planes in Reinforcement Learning Systems](https://arxiv.org/abs/2612.20562v1)
`2612.20562` · cs.DC、cs.LG

**综合 0.69**（规则 0.42 / LLM 0.84） · 相关性 0.80 · 新颖性 0.80 · 严谨性 1.00 · 影响力 0.80 · 清晰度 0.80

> RL 系统控制面声明式规格到 Lean4 验证的持续形式化框架

#### 一句话
用声明式 DSL 同时编译出可执行控制面与 Lean 4 形式化模型，对 RL 系统控制面做持续形式化验证。

#### 要解决的问题
主流 RL 系统（verl、slime、RLinf）把控制面逻辑与训练循环、资源管理器、worker 模块紧耦合，导致设备驻留、weight/KV cache 一致性、跨 worker 并发和故障恢复等不变量难以审查。作者统计 3699 个 issue 与 8258 个 PR 后发现，控制面改动占非文档 PR 的 24.2%–30.9%，其中 46.5%–58.4% 的修复针对静默错误、hang 或 OOM，而 81.1%–90.9% 的控制面修复 PR 本质是安全不变量被违反。现有测试/仿真只覆盖有限调度或具体运行，TLA+ 类方法只检查有界模型或孤立组件，Verus 类实现验证则要求重写 Python/GPU 代码库。

#### 方法核心
- **单一声明式规格双编译**：从一份 DSL 规格同时导出并发约束、可执行控制面（Python）和对齐的 Lean 4 模型；控制面被建模为有限状态、自然数与布尔上的无环 workflow 状态机，外层训练循环留在 host 侧，数据面操作藏在 typed interface 之后。
- **两层验证管线**：TCB 外做不可信的静态分析与不变量合成（关系边界检查、guard 违例检测并给出具体反例、边界不变量与调用前置条件自动合成），TCB 内做模块化 Lean 4 证明，按 step 与子系统分解义务以避免证明超时。
- **独立审计器**：用冻结模型、精确 theorem signature 和标准公理校验不可信证明，使 coding agent 产出的规格与证明可被复用而不扩大信任边界。
- **运行时绑定**：通过 typed interface 绑定未修改的数据面，配合 hardware-aware scheduling 与 runtime guards 适配不同 GPU 平台并拒绝非法 host 调用。

#### 关键结果
在 verl、slime、RLinf 上评估：覆盖 88.4%–92.9% 的历史控制面 issue 和 92.5%–96.1% 的修复 PR；发现 103 个未报告 bug，其中 RLinf 的 38 个全部被上游确认；在通过的演化任务上 coding agent 复用 93.8%–98.5% 的已审计证明；验证过的调度与 runtime guard 可跨 GPU 适配并消除测试到的违例；控制面开销低于 step latency 的 0.001%。

#### 为什么值得你关注
RL 后训练系统的控制面（colocated offloading、异步 rollout、weight/KV cache 版本一致性）正是 OOM 与 hang 的高发区，而 AI coding agent 提交占比已从 2025 年的 0.4%–5.2% 升到 2026 年的 12.8%–15.3%（单月峰值 57.7%），人工 review 已跟不上。这套「声明式规格 → 可执行控制面 + 形式化模型」的双编译路线，把形式化验证的成本压到 0.001% step latency 以下，且不要求重写数据面，对现有 Python RL 框架的可迁移性较高。若成立，它给「控制面与数据面解耦」提供了一个可落地的工程范式。

#### 局限与疑点
- 摘要未给出量化结果说明验证本身的编译/证明耗时、以及 88.4%–92.9% 覆盖率之外剩余 issue 的失败原因，无法判断未覆盖部分是否恰是最难的形式化对象（如跨节点分布式失败语义）。
- 模型假设状态转移在单一逻辑 driver 线程上串行执行、workflow 无环、分布式失败统一表现为 operation failure，这些抽象与真实异步 rollout、多 worker 并发之间的保真度（refinement）在摘要中未给出验证证据。
- 评估对象限于 verl/slime/RLinf 三个框架的历史 issue/PR 回放，属于回溯性验证；对新引入特性（如 agent loop）的在线持续验证效果、以及 Lean 4 证明维护成本随规格演化的增长趋势，摘要未提供数据。

**入选理由**：命中方向：推理 / RL / 测试时计算(60%)、LLM 推理与服务(16%)；摘要含 7 处量化结果

## 也值得关注

- **[0.69] [What It Costs to Remember: The Energy of Cached Context in LLM Agents](https://arxiv.org/abs/2612.20495v1)** — 实测LLM智能体缓存上下文的能耗，挑战10%固定比例假设
- **[0.69] [Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling](https://arxiv.org/abs/2612.20844v2)** — Delta-Softmax 注意力：键选择性擦除与常量内存扩展
- **[0.68] [Clearline: Multi-Host Dynamic Vector Search on Non-Coherent CXL Memory](https://arxiv.org/abs/2612.20425v1)** — 非一致性CXL共享内存上的动态向量检索，利用ANNS容忍临时不一致
- **[0.67] [Closed-Gate Activations Carry One Bit: Binary-Gated Static Biases, Downstream Cascades, and Zero-Cost Sparsity Compensation in Gated MLPs](https://arxiv.org/abs/2612.21007v1)** — 门控 MLP 关闭门激活仅携带 1 bit，可零成本补偿稀疏
- **[0.66] [PinBeat: Optimizing AI Kernel Performance with Power-Centric Execution Planning](https://arxiv.org/abs/2612.20682v1)** — 以功耗为中心的GPU内核执行规划，替代纯周期数优化
- **[0.65] [Dragstrip: Measuring GPU Optimization by Coding Agents as Pass Rates Approach Saturation](https://arxiv.org/abs/2612.21036v1)** — GPU代码生成基准，揭示通过率饱和下的加速比差异
- **[0.65] [Shale: Co-Virtualizing Memory and Layered Storage for Forkable MicroVM Agent Sandboxes](https://arxiv.org/abs/2612.20824v1)** — 可fork微虚拟机沙箱的内存与分层存储协同虚拟化
- **[0.64] [Who Selects? Covert Policy Steering through Rollout Selection in Decentralized GRPO](https://arxiv.org/abs/2612.20458v1)** — 揭示去中心化GRPO中worker通过rollout选择隐蔽操纵策略，并提出修复设计
- **[0.63] [PreMortem: Predicting the Payoff of Agentic Code Changes](https://arxiv.org/abs/2612.21234v1)** — 构建448个Agent代码变更数据集，评估LLM裁判预测改进收益的能力
- **[0.63] [Decide on a Copy, Act on Behalf: What a Process Sandbox, Can and Cannot Guarantee for Self-Evolving Agents](https://arxiv.org/abs/2612.20339v1)** — 面向自演化智能体的Linux进程沙箱，解决TOCTOU竞态
- **[0.62] [Keep Feeding: Accelerating AI Agents via Rolling-Horizon Action Speculation](https://arxiv.org/abs/2612.20946v2)** — 滚动窗口动作投机调度，提升LLM智能体跨轮并行度
- **[0.62] [vkdispatch: Cross-Platform GPU Code Generation and Fused FFTs in Python](https://arxiv.org/abs/2612.21127v1)** — Python 端跨平台 GPU 内核生成与融合 FFT 引擎

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [LoopServe: Efficient Serving of Looped Language Models at Loop-Step Granularity](https://arxiv.org/abs/2612.20507v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.74** |
| 2 | [MORE-MoE: Memory-Optimized Route Expansion for Collaborative MoE Inference at the Edge](https://arxiv.org/abs/2612.20491v1) | 1.00 | 0.60 | 0.60 | 0.80 | 0.80 | **0.72** |
| 3 | [KVStripe: Load-Balanced Execution of Decode Attention in LLM Serving](https://arxiv.org/abs/2612.20395v1) | 1.00 | 0.60 | 0.80 | 0.80 | 0.80 | **0.70** |
| 4 | [Interlace: Reclaiming Host KV Cache for LLM Agent Workflows](https://arxiv.org/abs/2612.20381v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.70** |
| 5 | [Continuous Formal Verification of Control Planes in Reinforcement Learning Systems](https://arxiv.org/abs/2612.20562v1) | 0.80 | 0.80 | 1.00 | 0.80 | 0.80 | **0.69** |
| 6 | [What It Costs to Remember: The Energy of Cached Context in LLM Agents](https://arxiv.org/abs/2612.20495v1) | 0.80 | 0.80 | 0.60 | 0.80 | 1.00 | **0.69** |
| 7 | [Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling](https://arxiv.org/abs/2612.20844v2) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.69** |
| 8 | [Clearline: Multi-Host Dynamic Vector Search on Non-Coherent CXL Memory](https://arxiv.org/abs/2612.20425v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.68** |
| 9 | [Closed-Gate Activations Carry One Bit: Binary-Gated Static Biases, Downstream Cascades, and Zero-Cost Sparsity Compensation in Gated MLPs](https://arxiv.org/abs/2612.21007v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.67** |
| 10 | [PinBeat: Optimizing AI Kernel Performance with Power-Centric Execution Planning](https://arxiv.org/abs/2612.20682v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.66** |
| 11 | [Dragstrip: Measuring GPU Optimization by Coding Agents as Pass Rates Approach Saturation](https://arxiv.org/abs/2612.21036v1) | 0.80 | 0.80 | 0.80 | 0.80 | 1.00 | **0.65** |
| 12 | [Shale: Co-Virtualizing Memory and Layered Storage for Forkable MicroVM Agent Sandboxes](https://arxiv.org/abs/2612.20824v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.65** |
| 13 | [Who Selects? Covert Policy Steering through Rollout Selection in Decentralized GRPO](https://arxiv.org/abs/2612.20458v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 14 | [PreMortem: Predicting the Payoff of Agentic Code Changes](https://arxiv.org/abs/2612.21234v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 15 | [Decide on a Copy, Act on Behalf: What a Process Sandbox, Can and Cannot Guarantee for Self-Evolving Agents](https://arxiv.org/abs/2612.20339v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 16 | [Keep Feeding: Accelerating AI Agents via Rolling-Horizon Action Speculation](https://arxiv.org/abs/2612.20946v2) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.62** |
| 17 | [vkdispatch: Cross-Platform GPU Code Generation and Fused FFTs in Python](https://arxiv.org/abs/2612.21127v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.62** |
| 18 | [Stage-Wise Deterministic Inference for Vision-Language-Action Models](https://arxiv.org/abs/2612.20552v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.62** |
| 19 | [Consensus Without Verification: When Does Multi-Agent Debate Outperform Majority Voting?](https://arxiv.org/abs/2612.20577v1) | 0.60 | 0.60 | 1.00 | 0.60 | 0.80 | **0.61** |
| 20 | [Treating Reasoning as a Cost in Open-World Agentic Planning](https://arxiv.org/abs/2612.20708v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.60** |
| 21 | [vHarness: Formally Verifying AI Agent Harnesses via a Microkernel Architecture](https://arxiv.org/abs/2612.20556v1) | 0.40 | 0.80 | 0.80 | 0.60 | 0.80 | **0.60** |
| 22 | [Onus: Guilty Until Proven Better - Self-Improving Tool-Using Agents Without Verifiers](https://arxiv.org/abs/2612.21080v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 23 | [$α$-Smith: Workflow-Level Fuzzing for Agent Frameworks](https://arxiv.org/abs/2612.20320v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 24 | [Beyond Uniform Rewards: Shaping Margins at Decision Boundaries for Group Relative Policy Optimization](https://arxiv.org/abs/2612.20757v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 25 | [Solving Tasks or Building Spaghetti Repositories? SpaghettiCodeBench: Benchmarking Repository Maintainability Beyond Task Completion](https://arxiv.org/abs/2612.25624v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 26 | [InfraMaint: Can Coding Agents Maintain Low-Resource AI Infrastructure?](https://arxiv.org/abs/2612.20437v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 27 | [When Does Data Mixing Superscale?](https://arxiv.org/abs/2612.21025v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.56** |
| 28 | [Fractal: Navigating the LABS Trade-off in Branchable Databases with CXL Shared Memory](https://arxiv.org/abs/2612.21227v1) | 0.40 | 0.80 | 0.60 | 0.60 | 0.80 | **0.56** |
| 29 | [ProSwiftSNNI: Memory-Aware Scheduling for Distributed Secure Neural Network Inference under Network Constraints](https://arxiv.org/abs/2612.20654v1) | 0.60 | 0.60 | 0.60 | 0.40 | 0.80 | **0.56** |
| 30 | [Reasoning Without Generation: Constraint Solving with a Frozen Decision Model and a Symbolic Controller](https://arxiv.org/abs/2612.23085v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.55** |
| 31 | [A Sequence Modelling Approach for Efficient Uncertainty Quantification for Large Language Models](https://arxiv.org/abs/2612.21091v1) | 0.80 | 0.60 | 0.60 | 0.80 | 0.80 | **0.55** |
| 32 | [One Model, Two Failure Modes: Near-Orthogonal Hallucination Directions in Large Vision-Language Models](https://arxiv.org/abs/2612.20803v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.55** |
| 33 | [CircuitPERTURB: certifying circuit claims in LLMs beyond their prompt set](https://arxiv.org/abs/2612.20402v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.54** |
| 34 | [SILICONBENCH-V1.0: Benchmarking Agents on Full-Stack Front-to-Back Silicon Engineering](https://arxiv.org/abs/2612.20526v1) | 0.40 | 0.60 | 0.80 | 0.60 | 0.80 | **0.54** |
| 35 | [Inferring the Winner among Dependent Binomials](https://arxiv.org/abs/2612.20565v1) | 0.40 | 0.80 | 1.00 | 0.40 | 0.80 | **0.54** |
| 36 | [SpillScan: Black-Box Detection and Functional Reconstruction of Natural-Language Backdoor Triggers in LLMs](https://arxiv.org/abs/2612.23082v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.54** |
| 37 | [CliGen: Layer-Contrastive Intervention for Grammar-Constrained Generation of Large Language Models](https://arxiv.org/abs/2612.20920v2) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.53** |
| 38 | [MAGIA: An Open-Source Mesh-of-Tiles Platform for Edge Physical AI](https://arxiv.org/abs/2612.21166v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.53** |
| 39 | [Token-Efficient Agent Skill Evolution via Adaptive Experience Selection and Empirical Convergence](https://arxiv.org/abs/2612.20695v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.53** |
| 40 | [LogPoseCC: Cost-Efficient Concurrency Control Synthesis via Early Candidate Selection](https://arxiv.org/abs/2612.20378v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.53** |
| 41 | [QwenPaw-Data 2.0: An Agentic Data System for Reliable and Adaptive Enterprise Analytics](https://arxiv.org/abs/2612.20375v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.60 | **0.52** |
| 42 | [Large Language Models as Graph Computational Solvers via Topology-aware Residual Attention](https://arxiv.org/abs/2612.23088v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.51** |
| 43 | [SWE-OpenHarmony: Benchmarking AI Coding Agents for Implementing OpenHarmony Apps](https://arxiv.org/abs/2612.20489v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 44 | [WorkMem: Evolving Workspace Memory for Long-Horizon Agents](https://arxiv.org/abs/2612.20547v2) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.51** |
| 45 | [Scaling Fleet-Wide Network Configuration Review with a Deployed Multi-Agent LLM Rule-Authoring System](https://arxiv.org/abs/2612.20439v1) | 0.40 | 0.60 | 0.80 | 0.60 | 0.80 | **0.51** |
| 46 | [SVI-Bench: Evaluating Human-Perceived Interaction Trajectories in Streaming Video Systems](https://arxiv.org/abs/2612.20777v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.50** |
| 47 | [Evaluation Framework of Mathematical Reasoning in Vision and Language Models](https://arxiv.org/abs/2612.20818v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 48 | [BioScout: Agentic Evidence Navigation for Biomedical Knowledge Graph Link Prediction](https://arxiv.org/abs/2612.20542v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 49 | [PreGuard: Pre-LLM Guardrails for Implicit Malicious Detection](https://arxiv.org/abs/2612.23078v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.50** |
| 50 | [Efficient Concept-Level Representation Learning with Cross-Document Context Awareness](https://arxiv.org/abs/2612.24781v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.60 | **0.50** |
| 51 | [Look Then Write: How Attention Heads Turn Temporal Evidence into Decisions in Vision-Language Models](https://arxiv.org/abs/2612.20531v1) | 0.40 | 0.80 | 0.80 | 0.40 | 0.80 | **0.50** |
| 52 | [CogSpace: Unleashing Spatial Intelligence in MLLMs via Decoupled Cognitive Agent](https://arxiv.org/abs/2612.20859v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.60 | **0.49** |
| 53 | [APXInf-RACE: An Efficient Robot-Use Agent System via Cloud-Edge Collaboration from Routing Policy Search to Execution](https://arxiv.org/abs/2612.20788v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.49** |
| 54 | [One Concept, Three Vectors: How the Contrast Format Shapes Activation Steering](https://arxiv.org/abs/2612.20485v1) | 0.60 | 0.60 | 0.60 | 0.40 | 0.80 | **0.49** |
| 55 | [Keep Defeating Defaults? An Update to a Worrying Analysis of Reproducibility and Progress in Recommender Systems](https://arxiv.org/abs/2612.20728v1) | 0.40 | 0.60 | 0.80 | 0.60 | 0.80 | **0.48** |
| 56 | [GenMarketBench: A Leakage-Safe Benchmark for Evaluating Generative Market Models under Unseen Crises](https://arxiv.org/abs/2612.21195v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.48** |
| 57 | [Generation in the Limit as a Criterion of Scientific Success](https://arxiv.org/abs/2612.20321v1) | 0.40 | 0.80 | 0.60 | 0.60 | 0.80 | **0.48** |
| 58 | [Covert Attenuation and Trainable Persistence of Antagonistic Behavior in LLMs](https://arxiv.org/abs/2612.21216v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.48** |
| 59 | [A Nearly Logarithmic Lower Bound for Triangle Detection in CONGEST](https://arxiv.org/abs/2612.20743v1) | 0.20 | 0.80 | 1.00 | 0.40 | 0.80 | **0.48** |
| 60 | [Automating Combinatorial Optimization Knowledge Transfer with LLMs](https://arxiv.org/abs/2612.21047v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.48** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

自检：`python -m paper_radar digest --day 2026-12-13` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
