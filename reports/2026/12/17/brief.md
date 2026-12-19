# 2026-12-17 · 论文雷达

> 候选 269 篇 · 评分 269 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.DB, cs.OS · 模型：deepseek-chat · 生成于 2026-12-19 08:46

## 今日重点

### 1. [Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference](https://arxiv.org/abs/2612.28329v1)
`2612.28329` · cs.DC、cs.LG

**综合 0.79**（规则 0.70 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 把MoE all-reduce提前到CPU专家计算期间，隐藏CPU延迟，提升混合推理吞吐

#### 一句话
把 MoE 的 GPU all-reduce 提前到 CPU expert 计算期间执行，让 CPU 输出最后再叠加，从而把 all-reduce 从关键路径上移走。

#### 要解决的问题
Hybrid CPU–GPU 推理中，CPU expert 是小 batch decode 的最慢一方；现有 SGLang/AdaOffload 做法是先把 CPU 输出加到某个 rank 的 partial 上再做 all-reduce，导致 all-reduce 必须等 CPU 返回，整层被最慢者拖住。已有的 collective-compute overlap 只能与 GPU 工作重叠，而这里 GPU 正在空等 CPU；双 micro-batch 流水线又至少需要两个请求，且把 hand-off 和 CPU 步骤都付两遍。

#### 方法核心
利用加法顺序无关这一事实：GPU partial 与 CPU 输出只是求和项，只有 CPU 项迟到，因此先归约 GPU 项、最后加 CPU 项，不改变层的数学函数。
- **提前归约**：在 CPU experts 运行的同时，先对 GPU partials 做 all-reduce；host 随后把 CPU 输出和一个 completion word 写入每张 GPU 的显存，各 GPU 等待并加上该项。
- **保持单图捕获**：decode step 仍能录进一个 device graph，不引入 host callback。
- **自适应开关**：按 batch size 阈值在 early reduction 与今天的顺序之间切换，大 batch 走原路径。
- **实现规模**：约 1,680 行 SYCL 扩展（PyTorch on Level Zero），SGLang 侧约 110 行集成加约 50 行控制逻辑。

#### 关键结果
- 四张 Intel Arc Pro B60、Qwen3-235B-A22B FP8、每层 128 个 expert 中 40 个在 GPU、固定路由回放：batch size 1 下 time per output token 缩短 3.6%（四轮均衡），回收 MoE all-reduce 成本的 92%；2 和 4 请求分别缩短 2.5% 和 1.5%；24 个 GPU expert 且用模型自身路由时缩短 3.2%。
- Qwen3-30B-A3B（24/128 expert 在四 GPU，模拟切分，两台 Xeon host）：在 CPU expert 步骤之外节省 4.3% 和 5.9% 的 token 时间。
- 2–6 GPU microbenchmark：单 token 每 MoE 层省 7.4–15.1 µs；而把 CPU 输出在 GPU 间 broadcast 的方案没有收益。
- 0.5 req/s 服务：median inter-token latency 缩短 5.3%（三轮 4.5–6.4%），但 99th percentile 每轮都更长（中位 +3.8%），作者称原因未找到。
- GSM8K 分数在三次运行的精度内无变化。

#### 为什么值得你关注
这是对 hybrid 推理关键路径的一次「零函数改动」重排：不新增算子、不改数值语义，只改求和顺序与同步点，就能把 all-reduce 藏进 CPU expert 的空窗，直接改善小 batch decode 的延迟。对显存受限、必须把 expert 放到 host 的部署（大 MoE + 少量 GPU）来说，这是低成本可迁移的优化；但收益上限被「从 host 内存读 CPU 输出」这一开销锁死，且只在 CPU 分支长于 GPU 分支时成立。

#### 局限与疑点
- 收益幅度小且依赖条件苛刻：3.6%/2.5%/1.5% 的端到端提升，且作者自己的模型表明只有 CPU 步骤覆盖 GPU 工作（及 all-reduce）时才省时间；大 batch 需靠自适应开关退回原路径，等于承认适用面窄。
- 实验平台单一：主结果全部在 Intel Arc Pro B60 + Level Zero/SYCL 上，Qwen3-30B-A3B 的切分是「emulated split」，且 235B 实验用「replayed expert choices」固定路由，与真实路由分布下的行为可能有差异（仅一项 3.2% 结果用了模型自身路由）。
- 99th percentile 延迟变差（中位 +3.8%）原因未查明，这对在线服务是实质性风险；此外与 Alcor 等并发工作的差异只在 expert-parallel 场景下被口头区分，缺少直接对比基线。

**入选理由**：命中方向：LLM 推理与服务(100%)、LLM 训练系统(60%)；有开源实现：siju/xpu-kt-early-reduction；摘要含 16 处量化结果

### 2. [Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents](https://arxiv.org/abs/2612.28038v1)
`2612.28038` · cs.CL、cs.AI

**综合 0.79**（规则 0.39 / LLM 1.00） · 相关性 1.00 · 新颖性 1.00 · 严谨性 1.00 · 影响力 1.00 · 清晰度 1.00

> 前缀缓存下上下文编辑的在线最优调度LazySweep，近最优且省1.6-2.3x输入成本

#### 一句话
把 agent 上下文编辑的时机建模为「租金 vs 买断」问题，提出 LazySweep 调度规则，逼近事后最优。

#### 要解决的问题
LLM agent 每步重读全部历史，prefix caching 让缓存 token 便宜 10–50 倍，但 harness 替换旧 tool result 会改变前缀、迫使其后内容重算。何时编辑目前是手调常数（每步、每三步、超 5k/100k token），且证据互相矛盾：有研究说 masking 让 coding agent 成本减半，也有研究说比不编辑更贵。已有按缓存定价的规则（Self-GC、CADOC）只与固定启发式比较过，从未与事后最优调度对照。

#### 方法核心
- 把「标记（什么已死）」与「清扫（何时删）」解耦，清扫变成价格随时间变化的 rent-or-buy 问题：死 token 留在 prompt 里每次调用都付一次 cache-read 租金，清扫则一次性支付保留尾部全部重算的溢价。
- 先离线算出事后最优调度作为标尺，再提出 LazySweep：累计已付租金达到当前清扫价格时才清扫一次。
- 理论保证：全量清扫下为 2(1+η)-competitive（η 为周期内价格涨幅），稳态下损失仅为二阶项。
- 摘要未说明 LazySweep+ 的具体机制，仅提到它没有最坏情况保证。

#### 关键结果
- 7,215 条 session、7 种价格比下，LazySweep 始终在最优解 6.8% 以内；按各价格比调参的固定调度最多偏离 13.5%；CADOC 规则在结果乱序死亡时最多贵 19.4%。
- SWE-bench Verified 上 5 次预注册 live run：LazySweep 解决数与 eager masking、overflow-only sweeping 相差 2 个百分点以内，而 eager masking 的 input 成本高 1.6–2.3 倍。
- 摘要未给出绝对成本、吞吐或延迟数字。

#### 为什么值得你关注
这是把 prefix cache 命中率从「监控指标」变成「调度决策变量」的工作：agent harness 的上下文压缩策略可以直接按缓存折扣率自适应，而不必为每个模型/价格手调常数。对推理侧的意义是，缓存失效的重算成本被显式定价后，agent 的 input token 账单有可证明的优化空间，且规则只需累计租金与当前价格两个量，工程上易落地。

#### 局限与疑点
- 证据主体是回放录制轨迹，live 验证只覆盖两个开源模型、两个 Python 仓库，未涉及 frontier 模型或其他语言；9 个 trace 集里 7 个是 coding agent，其中 4 个共享同一研究的任务，泛化性存疑。
- 价格模型假设缓存整个 session 存活、按 token 计费，忽略了用户轮次间的空闲导致缓存丢失（此时清扫免费）的情形；引擎模型只对一个 GPU、单 stream 校准。
- 内存压力下结论反转：仿真中 CADOC 平均更便宜、eager masking 在引擎上先完成，且 LazySweep 只做过回放、其运行份额对压力变化适应慢；最坏情况界只覆盖全量清扫，LazySweep+ 无保证；CADOC 的 commit 规则是在去掉 retrieval cards、容量守卫和 eligibility 规则后运行的，对比未必公平。

**入选理由**：命中方向：LLM 推理与服务(44%)、数据 / 存储 / 系统(44%)；摘要含 5 处量化结果

### 3. [Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving](https://arxiv.org/abs/2612.29390v1)
`2612.29390` · cs.LG、cs.DC

**综合 0.78**（规则 0.53 / LLM 0.92） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 0.80

> 揭示前缀缓存抖动阈值等于全miss吞吐，并给出准入控制方案

#### 一句话
证明 prefix cache 命中无法抬高 FCFS 稳定性阈值，并用并发会话上限防止 KV-cache thrashing 崩溃。

#### 要解决的问题
多轮 LLM agent 每轮重发增长的历史，依赖 GPU prefix cache 跳过重复 prefill；一旦请求速率超过引擎的 all-miss（关闭缓存）吞吐，稳态服务就要求高 KV-cache 命中率。但在 SGLang/vLLM 的 FCFS 调度下，超过该速率后并发会话会互相驱逐活跃前缀，命中率归零、队列线性增长，形成无法自愈的 thrashing 陷阱。

#### 方法核心
- **建模**：在 FCFS/LRU 排队模型下证明稳定性阈值恒等于 all-miss 容量，与命中成本无关——低于阈值 follow-up 命中，高于阈值命中消失、队列线性增长。
- **机制解释**：崩溃源于 working-set 驱逐放大——过量并发在 follow-up 到达前就驱逐了活跃 KV 前缀，把命中变成全量 prefill miss，进一步拉长队列，锁死在阈值之上。
- **干预手段**：限制并发会话数（无损 gate 排队或 shedding），以及过载中途暂停活跃会话（pausing cap）以恢复命中；模型下 pool-sized 非暂停上限 n* 可在任意速率消除崩溃。
- **多副本**：load-aware escape routing 会把崩溃级联到所有副本，需按副本做 n* 门控。

#### 关键结果
- 1 分钟 200 会话突发：30/30 初始 7B/8B 运行、8/8 A40 运行进入持久 thrashing；中位会话延迟放大 20.8–35.4×，未缓存 prefill token 放大 9.5–25.9×，SLO goodput 降至基线的 0.03。
- 突发摊到 10/30 分钟仍崩溃（8/8、8/8）；4-GPU TP4 32B 的 8 次突发全部丢命中（5 次满足队列增长规则），基线保持命中。
- 细粒度降载定位恢复边界在 all-miss 速率的 1.0055×（区间 [0.9709, 1.0371]），与实测深队列速度给出的 1.019 吻合。
- 并发上限在 30/30 突发运行保住高命中；中途暂停在 A100 9/9 与 10/10、A40 8/8、TP4 32B 4/4 恢复命中。
- 四副本 A100：escape routing 使 400 会话突发级联到全部 4 副本（3/3），中位延迟放大 13.7×、未缓存 prefill 7.8×；per-replica cap 32 在 3/3 保持集群级命中。
- 模拟器在 70% warm capacity 下跑公开 diurnal trace，6–72%（native 12–78%）时间处于崩溃，Poisson 仅 0.1%；静态 capping 在 12,735 次运行中消除崩溃。

#### 为什么值得你关注
这是推理服务容量规划的直接约束：prefix cache 不是免费的吞吐放大器，超过 all-miss 容量后命中率会自我毁灭，因此 admission control 必须按 all-miss 容量而非 warm 容量设阈值。对多副本部署，load-aware 路由在过载时会放大故障，per-replica 并发门控是更安全的默认策略。代价是 capping 的 on-time goodput 只有 shedding/parking 的 0.65–0.78，工程上需要在无损排队与丢弃之间权衡。

#### 局限与疑点
- 模型与引擎存在差距：vLLM 的 preemption、decode 期驱逐、等待前缀刷新均未建模，Theorem 1(ii) 仅在 keep mode 首次准入下成立；阈值在 300k token 池下才被定位，native pool 未解决。
- 工作负载真实性有限：引擎到达与 token 长度是合成的，会话来自单一 agent 且无客户端 backoff；replay 上 12 小时内仅 1/5 运行恢复命中，diurnal 结论来自模拟器而非实测。
- 硬件矩阵偏小：以 7B/8B 单卡为主，TP4 32B 每引擎仅一个 FCFS 版本、每格 3–10 次运行；cap 20 在 300k 下仅低于某速率时被证明，且 2/4 A100 运行队列仍增长。

**入选理由**：命中方向：LLM 推理与服务(92%)、Agent / 工具调用(28%)；摘要含 5 处量化结果

### 4. [TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models](https://arxiv.org/abs/2612.28716v1)
`2612.28716` · cs.DC、cs.AR

**综合 0.78**（规则 0.66 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> CPU冷专家与GPU Tensor Core逐位一致，保住前缀缓存与贪心轨迹

#### 一句话
TwinCore 让 CPU 上的冷 MoE expert 与 GPU Tensor Core 逐位一致地计算 logits，从而保住 GPU prefix cache 不被污染。

#### 要解决的问题
显存紧张时把冷 expert offload 到 CPU 可以省掉 PCIe 传输，但标准 CPU kernel 的浮点运算顺序与 GPU Tensor Core 及 fused activation 存在细微差异。这种差异会改变 greedy 解码轨迹，使已缓存的 GPU prefix 失效——摘要中的 364 任务审计里，传统 CPU 执行改变了 234 条轨迹和 7 个判定结果。聚合准确率掩盖了这种漂移，而恢复生成的真实代价被忽略。

#### 方法核心
核心思路不是「算得准」，而是「算得和 GPU 一模一样」，让 CPU 结果可以直接接进 GPU 的 prefix cache。
- **垂直 AVX2 精确 kernel**：把输出通道映射到 AVX2 lane 上，复刻原生 Tensor Core 与 fused-activation 的算术顺序，做到 pre-sampling logits 逐位一致。
- **单一 host 权重布局**：CPU 与 GPU 共用同一份 host 权重排布，避免权重重复存储和运行时 repack。
- **eligibility gate + 原地 GPU 恢复**：在 VRAM 上限内判断哪些 step 可走 CPU 路径，必要时在 GPU 上原地恢复，保证显存不超预算。

#### 关键结果
- Qwen4-35B-A3B-FP8 与 Qwen3-Omni-30B-A3B-Instruct 的 BF16 text thinker 上，每个 eligible step 的 logits 与原生 GPU 逐位一致。
- FP8、batch 16、15 GiB：156.1 tok/s，为 GPU staging 的 2.10x，保留传统 hybrid 吞吐（159.7 tok/s）的 97.8%；在线服务吞吐中位数 +45.78%。
- BF16、23 GiB：相对 staging 达 2.34x。
- 共享池 vLLM 多轮对话（BF16，batch 8）：prefix 复用从 114 提升到 272 tokens/request，首可见 token 时间降低 41.81%（首 token 吞吐 1.72x）。

#### 为什么值得你关注
这是把「数值确定性」当成系统契约来设计，而不是事后对齐——对依赖 prefix cache 的在线 serving 来说，一个 token 的漂移就会让整段 KV cache 作废，TwinCore 直接消除了这个隐性成本。共用 host 布局 + 原地恢复意味着 offload 方案可以在既有 VRAM 预算下部署，不需要额外显存或权重副本。这套「CPU 复刻 GPU 算术」的方法论对异构推理、跨 tier KV 复用都有可迁移性。

#### 局限与疑点
- 端到端 cache 收益依赖「共享原生 prefix 池」和「确定性参考执行」两个前提，属于特定部署配置，不是普适结论。
- 作者自己指出：Qwen4 默认短历史够不到 2,112-token 的 page，fused resident query 只剩 0.45 ms，稀疏注意力在 2,052 token 处可能变化——说明收益对序列长度和 cache 粒度敏感，部署前需先验证确定性与粒度。
- 实验集中在两个 Qwen 系列模型上，且为 preprint；逐位一致性的适用范围（其他架构、其他 GPU 代际、其他量化格式）未在摘要中给出证据。

**入选理由**：命中方向：LLM 推理与服务(92%)、新模型结构 / 新算法(60%)；摘要含 10 处量化结果

### 5. [NuXS: Efficient Execution of Adaptive-Compute MoEs](https://arxiv.org/abs/2612.27681v1)
`2612.27681` · cs.LG、cs.DC

**综合 0.77**（规则 0.55 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 0.80 · 清晰度 0.80

> null专家实现自适应计算MoE，内核与EP跳过空路由并保持静态形状

#### 一句话
NuXS 让预训练 MoE 通过新增 null expert 路由行实现自适应计算，并把省下的 FLOPs 真正变成训练与推理的 wall-time 收益。

#### 要解决的问题
标准 top-K 路由给每个 token 固定分配 K 个 expert，而自适应路由（null expert 输出为零、不参与计算）虽能按输入分配算力，但现有 MoE 系统仍按全部路由槽位调度工作。更麻烦的是，null 路由让每个 expert 平均收到的 token 变少，GEMM 更小、算术强度更低，padding 占比上升，expert parallel 下设备间负载也更难均衡——所以 wall-time 收益远落后于 FLOP 削减。

#### 方法核心
- **null-cycling 转换**：在每层 router 上只加一行 null 权重，从已有 router 权重推导初始化（data-free 版本），或用训练数据校准到目标计算预算（calibrated 版本），使续训从可用模型出发，复用已训练好的 expert。
- **null-aware 训练/推理 kernel**：路由、expert 计算、反向传播都只处理真实路由，但保持静态 shape 以支持 CUDA Graph replay；对齐与通信同样跳过 null 分配。
- **null-aware expert parallelism**：按真实路由而非路由槽位在设备间均衡负载，并把 null 分配排除在通信之外。

#### 关键结果
- 50% null 分配下，MoE 层延迟在训练（32K tokens）降低 35.2%；serving 在 16 tokens 以上时 FP8 降低 34.1–39.6%、BF16 降低 39.3–43.6%，而 FLOP 理想值为 43.6%。
- 序列长度 ≥4K 时，serving 层在 71 个 FP8 layer shape（10 个公开模型）上实现 FLOP 理想 null 节省的中位数 87–90%，在 73 个 BF16 layer shape（12 个公开模型）上为 91–95%。
- 35B MoE、75% null 目标下，calibrated null-cycling 续训 1,000 步后 NTP loss 为 0.49，零初始化 null 行为 0.90；50% 目标下 null 路由 loss 0.46，与继续 top-8 训练持平，但真实路由约为一半。

#### 为什么值得你关注
这是少见的把「自适应计算」从 FLOP 账本落到 wall-time 的系统工作：静态 shape + CUDA Graph 兼容的 null-aware kernel 和 EP 规划，直接对应推理服务的吞吐与显存/通信开销。对已有预训练 MoE 只需加一行 router 就能续训改造，迁移成本低，且给出了跨 10–12 个公开模型 layer shape 的覆盖度数据，比单一模型 demo 更有说服力。

#### 局限与疑点
- 延迟收益主要来自 layer 级 microbenchmark 与 35B 模型的 1,000 步续训，摘要未给出端到端训练吞吐或完整 serving 系统的量化结果，全模型层面的收益上界仍不清晰。
- 质量验证仅报告 NTP loss 与 1,000 步续训，缺少下游任务评测，也未与从头训练 null expert 的既有工作（如摘要引用的 Mixtral 微调、LongCat-Flash）做直接对比。
- 摘要提到「三种 null-cycling 初始化」但只对比了 calibrated 与零初始化两种，第三种（data-free）的效果未在摘要中量化；此外 null-aware 执行目前只覆盖部分并行策略，其他并行方式与 microscaling 格式留作未来工作。

**入选理由**：命中方向：LLM 训练系统(48%)、LLM 推理与服务(48%)；摘要含 12 处量化结果

## 也值得关注

- **[0.76] [SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts](https://arxiv.org/abs/2612.28051v1)** — 解耦rollout提议与验证，小模型提议大幅降训练时间
- **[0.74] [Cov-EPLB: Covariance-Aware Expert Parallel Load Balancing](https://arxiv.org/abs/2612.28972v1)** — 用协方差感知的专家重排与在线交换降低EP二阶负载波动
- **[0.73] [SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads](https://arxiv.org/abs/2612.28884v1)** — 无状态、逐位精确的GPU分词器，兼顾批量与在线低延迟
- **[0.73] [Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression](https://arxiv.org/abs/2612.27765v1)** — 以续写可观测失真指导KV缓存混合精度压缩
- **[0.72] [FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search](https://arxiv.org/abs/2612.28755v1)** — GPU图搜索中消除候选管理串行瓶颈的warp分片架构
- **[0.71] [Graft: Scaling Gaussian Splatting Training through Gradient Factorization](https://arxiv.org/abs/2612.28181v1)** — 3DGS训练主机卸载系统，梯度分解降传输并重叠调度
- **[0.71] [DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces](https://arxiv.org/abs/2612.28874v1)** — 解耦GPU发起通信与RNIC控制接口的CORD描述符机制
- **[0.71] [Let It Go: Reliable Online Evolution of System Policies with Humans Out of the Loop](https://arxiv.org/abs/2612.28558v1)** — 无人在环的在线LLM策略演化运行时，Lean证明检查+WASM沙箱
- **[0.70] [Composable and Exact Context Parallelism for Million-Token LLM Training](https://arxiv.org/abs/2612.28227v1)** — 百万token训练的可组合精确上下文并行，系统级贡献突出。
- **[0.70] [Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs](https://arxiv.org/abs/2612.28028v1)** — 负载自适应裁剪test-time search预算以满足质量SLO
- **[0.70] [On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score](https://arxiv.org/abs/2612.28503v1)** — 揭示稀疏注意力预填充的位置偏置并提出无位置先验选择器。
- **[0.70] [ToolKV: Turning Tool Waits into Scheduling Opportunities for Programmatic Tool-Calling Agents](https://arxiv.org/abs/2612.27994v1)** — 利用工具执行等待期做KV缓存调度与预取，降低agent服务时延

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference](https://arxiv.org/abs/2612.28329v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.79** |
| 2 | [Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents](https://arxiv.org/abs/2612.28038v1) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **0.79** |
| 3 | [Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving](https://arxiv.org/abs/2612.29390v1) | 1.00 | 0.80 | 1.00 | 1.00 | 0.80 | **0.78** |
| 4 | [TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models](https://arxiv.org/abs/2612.28716v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.78** |
| 5 | [NuXS: Efficient Execution of Adaptive-Compute MoEs](https://arxiv.org/abs/2612.27681v1) | 1.00 | 0.80 | 1.00 | 0.80 | 0.80 | **0.77** |
| 6 | [SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts](https://arxiv.org/abs/2612.28051v1) | 1.00 | 1.00 | 0.80 | 1.00 | 0.80 | **0.76** |
| 7 | [Cov-EPLB: Covariance-Aware Expert Parallel Load Balancing](https://arxiv.org/abs/2612.28972v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.74** |
| 8 | [SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads](https://arxiv.org/abs/2612.28884v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.73** |
| 9 | [Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression](https://arxiv.org/abs/2612.27765v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.73** |
| 10 | [FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search](https://arxiv.org/abs/2612.28755v1) | 0.80 | 0.80 | 1.00 | 0.80 | 0.80 | **0.72** |
| 11 | [Graft: Scaling Gaussian Splatting Training through Gradient Factorization](https://arxiv.org/abs/2612.28181v1) | 1.00 | 0.80 | 1.00 | 0.80 | 1.00 | **0.71** |
| 12 | [DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces](https://arxiv.org/abs/2612.28874v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.71** |
| 13 | [Let It Go: Reliable Online Evolution of System Policies with Humans Out of the Loop](https://arxiv.org/abs/2612.28558v1) | 1.00 | 1.00 | 0.80 | 1.00 | 0.80 | **0.71** |
| 14 | [Composable and Exact Context Parallelism for Million-Token LLM Training](https://arxiv.org/abs/2612.28227v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.70** |
| 15 | [Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs](https://arxiv.org/abs/2612.28028v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 16 | [On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score](https://arxiv.org/abs/2612.28503v1) | 1.00 | 0.80 | 0.80 | 0.80 | 1.00 | **0.70** |
| 17 | [ToolKV: Turning Tool Waits into Scheduling Opportunities for Programmatic Tool-Calling Agents](https://arxiv.org/abs/2612.27994v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 18 | [DeciTrain: Scheduling Decentralized LLM Training with Specialized Decision Models](https://arxiv.org/abs/2612.28692v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 19 | [RouteSizer: Sizing Wide Expert Parallelism from Routing Statistics in Mixture-of-Experts Inference](https://arxiv.org/abs/2612.28236v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.67** |
| 20 | [What Do Additional Agents Buy? A Controlled Comparison of Single- & Multi-Agent Systems](https://arxiv.org/abs/2612.28759v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.67** |
| 21 | [ESPA: An Efficient and Secure Personal Assistant Powered by Trillion-Parameter Models on Consumer Devices](https://arxiv.org/abs/2612.29160v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.67** |
| 22 | [StallRelay: Separating Stall Detection from Recovery in Distributed Training](https://arxiv.org/abs/2612.27823v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.67** |
| 23 | [REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling](https://arxiv.org/abs/2612.27713v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 24 | [Contention-Aware On-Device LLM Inference with Quality-Predicted KV Cache Compression](https://arxiv.org/abs/2612.27983v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.66** |
| 25 | [Chigusa: Efficient Multiprogramming for Local Generative AI Applications with Cooperative Runtimes](https://arxiv.org/abs/2612.27712v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 26 | [Gated Delta Hyper-Connections: Separating Residual Mixing from State Retention](https://arxiv.org/abs/2612.29156v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 27 | [Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs](https://arxiv.org/abs/2612.28783v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 28 | [Joint Discrete Diffusion](https://arxiv.org/abs/2612.29437v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 29 | [When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving](https://arxiv.org/abs/2612.29041v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.60 | **0.65** |
| 30 | [SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation](https://arxiv.org/abs/2612.29342v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 31 | [Agent Concurrency Beyond Paging: Lifecycle-Level Memory Management for Fleets of Claude Code Sessions](https://arxiv.org/abs/2612.27996v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 32 | [Curse of Corpus: Do Models Reason Beyond Counting and Composition?](https://arxiv.org/abs/2612.29403v1) | 0.60 | 0.80 | 1.00 | 0.80 | 0.80 | **0.64** |
| 33 | [CuVerFlo: An Agentic Harness for Generating Formally Verified Rust CUDA Kernels](https://arxiv.org/abs/2612.29125v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 34 | [Generative Verification of Evolving Code States for Early Feedback and RL Rewards](https://arxiv.org/abs/2612.29253v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 35 | [VDRA: Value Dispersion-Guided Rollout Allocation for Segment-level Policy Optimization](https://arxiv.org/abs/2612.28305v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.63** |
| 36 | [IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation](https://arxiv.org/abs/2612.28156v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.63** |
| 37 | [When Predicting the Environment Hurts Control: Loss Normalization and Target Alignment in Multi-Turn LLM Agents](https://arxiv.org/abs/2612.28456v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.62** |
| 38 | [WAMology: What Matters in World Action Modeling](https://arxiv.org/abs/2612.29375v1) | 0.60 | 0.80 | 1.00 | 0.80 | 0.80 | **0.62** |
| 39 | [Harvest Early, Cool Late: Thermal-Aware LLM Co-Serving for Tool-Calling Agents on Fanless Devices](https://arxiv.org/abs/2612.28004v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.61** |
| 40 | [autonuma_ext: Memory Protection Keys as an Immediate Signal for Extensible NUMA Balancing](https://arxiv.org/abs/2612.28865v1) | 0.60 | 0.80 | 0.80 | 0.80 | 0.80 | **0.61** |
| 41 | [ReelBranch: Reinforcement Learning for Long-Horizon Agentic Video Generation](https://arxiv.org/abs/2612.29305v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.60** |
| 42 | [Count the constraints, not the tests: verifier diversity in reinforcement learning from execution feedback](https://arxiv.org/abs/2612.29096v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.60** |
| 43 | [SWELSP: Symbol-Indexed Navigation for Efficient Coding Agents](https://arxiv.org/abs/2612.29124v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.60** |
| 44 | [Losing Track of Sources: Measuring and Preventing Revocation Errors in Agent Memory Systems](https://arxiv.org/abs/2612.28144v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 45 | [Training Recipes Leak Through Behavioral Fingerprints in Text-to-Image Diffusion Models](https://arxiv.org/abs/2612.29242v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 46 | [ReAdam: Reformulating Adam for Low-bit Quantization](https://arxiv.org/abs/2612.29311v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.59** |
| 47 | [Beyond Stage Isolation: Cross-Stage Encoder Reuse and I/O--Compute Orchestration for Open-Loop VLA RL Post-Training](https://arxiv.org/abs/2612.28239v1) | 0.80 | 0.60 | 0.40 | 0.60 | 0.60 | **0.58** |
| 48 | [LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding](https://arxiv.org/abs/2612.28261v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.60 | **0.58** |
| 49 | [Building Agentic Inference Platforms: The Case for Storage](https://arxiv.org/abs/2612.29155v1) | 0.80 | 0.40 | 0.40 | 0.60 | 0.80 | **0.58** |
| 50 | [Teach What the Student Can Execute: Executable Privileged Distillation for Multi-Turn Whole-Slide Agents](https://arxiv.org/abs/2612.28253v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 51 | [Ageval: Composable and Durable Framework for Evaluating Long-Running Agents](https://arxiv.org/abs/2612.28044v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 52 | [Logical Distillation of Transformer Encoders](https://arxiv.org/abs/2612.29214v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 53 | [WeLA: Everything as Evidence for Local Personal Agents](https://arxiv.org/abs/2612.28175v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.57** |
| 54 | [From Linguistic Information Density to Pretraining Efficiency: Evidence from Chinese-English Parallel Texts](https://arxiv.org/abs/2612.28351v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 55 | [Forging Obstacles into Reasoning via Guided Exploration](https://arxiv.org/abs/2612.27975v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.57** |
| 56 | [ReSoccer: Learning Generalized Humanoid Soccer Skills via Human-in-the-Loop Recursive Improvement](https://arxiv.org/abs/2612.28589v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 57 | [Inference Scaling](https://arxiv.org/abs/2612.27736v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.60 | **0.57** |
| 58 | [CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness](https://arxiv.org/abs/2612.29399v1) | 0.40 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 59 | [MosaicPFN: Behavioral Operator Tables for Agent World Modeling](https://arxiv.org/abs/2612.28765v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.56** |
| 60 | [How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use](https://arxiv.org/abs/2612.28037v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

自检：`python -m paper_radar digest --day 2026-12-17` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
