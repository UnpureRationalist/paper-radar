# 2026-12-17 · 论文雷达

> 候选 269 篇 · 评分 269 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.DB, cs.OS · 模型：deepseek-chat · 生成于 2026-12-19 08:15

## 今日重点

### 1. [Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference](https://arxiv.org/abs/2612.28329v1)
`2612.28329` · cs.DC、cs.LG

**综合 0.79**（规则 0.70 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 把MoE all-reduce提前到CPU专家计算期间，隐藏CPU延迟，提升混合推理吞吐

#### 一句话
把 MoE 的 all-reduce 提前到 CPU expert 计算期间执行，让 GPU 不再等 CPU 才做归约。

#### 要解决的问题
Hybrid CPU–GPU 推理中，CPU expert 是小 batch decode 的最慢一方；现有 SGLang/AdaOffload 做法是先把 CPU 输出加到某个 rank 的 partial 上再做 all-reduce，导致 all-reduce 排在 CPU 之后、落在关键路径上。已有 overlap 方案只能与 GPU 计算重叠，而这里 GPU 正在空等 CPU；双 micro-batch 流水又需要至少两个请求且要付两遍 CPU 步开销。

#### 方法核心
利用加法顺序无关：GPU partial 先归约，CPU 项最后加。
- GPU 侧在 CPU expert 运行期间先完成 partial 的 all-reduce，不再等 CPU 返回。
- Host 在 CPU 步结束后把 CPU 输出和一个 completion word 写入每张 GPU 的显存，各 GPU 等待该 word 后自行加上 CPU 项。
- 整个 decode step 仍可录进单个 device graph；另设 adaptive switch，大 batch 时回退到原有顺序。
- 实现为约 1,680 行 SYCL/Level Zero 扩展加约 110 行 SGLang 集成，保持与单 GPU hand-off 相同的 kt-kernel 接口。

#### 关键结果
- 4×Intel Arc Pro B60，Qwen3-235B-A22B FP8，每层 128 个 expert 中 40 个在 GPU，固定路由回放：batch size 1 时 time per output token 缩短 3.6%（四轮均衡），回收 MoE all-reduce 成本的 92%；2 和 4 请求时分别缩短 2.5% 和 1.5%；24 个 GPU expert 且用模型自身路由时缩短 3.2%。
- Qwen3-30B-A3B（24/128 expert，模拟切分）在两台 Xeon host 上，CPU expert 步之外节省 4.3% 和 5.9%。
- 2–6 GPU 微基准：单 token 每 MoE 层省 7.4–15.1 µs；而把 CPU 输出在 GPU 间 broadcast 的方案没有收益。
- 0.5 req/s 服务：median inter-token latency 缩短 5.3%（三轮 4.5–6.4%），但 99th percentile 每轮都变长（中位 +3.8%），作者称原因未找到。
- GSM8K 分数在三次运行的精度范围内不变。

#### 为什么值得你关注
这是对 hybrid 推理关键路径的一次低成本重排：不改层函数、不增加显存、不引入额外通信，只把 all-reduce 挪到 CPU 步的阴影里，对 batch size 1 这种流水线无法切分的场景直接有效。它给出了一条可迁移的原则——在 CPU/GPU 异构 MoE 中，把「谁先加」当作调度自由度，而不是固定实现细节；对 TP 部署的显存换吞吐路线有直接参考价值。

#### 局限与疑点
- 收益集中在 batch size 1，且依赖 CPU 步长于 GPU 步；作者自己的模型也表明 GPU 分支更长时收益退化为更小的项，适用窗口窄。
- 99th percentile 延迟系统性变差（中位 +3.8%）且原因未查明，对在线服务 SLA 是实质风险；同时 GSM8K 只验证了「不变」，没有精度提升证据。
- 实验平台为 Intel Arc + Level Zero/SYCL，Qwen3-30B-A3B 的切分是模拟的，路由在主要对比中被固定回放；结论能否迁移到 NVIDIA/NVLink 或真实路由分布下未验证。

**入选理由**：命中方向：LLM 推理与服务(100%)、LLM 训练系统(60%)；有开源实现：siju/xpu-kt-early-reduction；摘要含 16 处量化结果

### 2. [NuXS: Efficient Execution of Adaptive-Compute MoEs](https://arxiv.org/abs/2612.27681v1)
`2612.27681` · cs.LG、cs.DC

**综合 0.79**（规则 0.55 / LLM 0.92） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 0.80

> null专家实现自适应计算MoE，内核与EP跳过空路由，接近FLOP理想

#### 一句话
把预训练 MoE 改造成自适应计算：加一行 null router，并让 kernel 与 expert parallel 只处理真实路由。

#### 要解决的问题
标准 top-K 路由给每个 token 固定分配 K 个 expert，无法按输入调节计算量；而自适应路由（null expert）虽然能减少 FLOPs，实际 wall-time 收益却远落后于 FLOP 降幅。原因是现有 MoE 系统仍按全部路由槽位调度：null 分配也占位、参与 padding 和通信，且每个 expert 收到的 token 变少后 GEMM 更小、算术强度更低，expert parallel 下设备间负载也更难均衡。

#### 方法核心
- **null-cycling 转换**：不改动已训练 expert，只在每层 router 增加一行 null 输出，用无数据的 null-cycling 从现有 router 权重推导初值，或用 calibrated null-cycling 按目标稀疏度拟合，使续训从可用模型出发。
- **null-aware kernel**：路由、expert 计算、反向传播都按当步真实路由数缩放，跳过 null 分配；同时保持静态 shape 以支持 CUDA Graph replay。
- **null-aware expert parallel**：按真实路由而非槽位数做负载均衡，并把 null 分配排除在跨设备通信之外。
- 关键点在于把「稀疏度」从 FLOP 层面落到调度、对齐、通信三个实际开销来源上。

#### 关键结果
- 50% null 分配下，MoE 层延迟在训练（32K tokens）降低 35.2%；serving 在 16 tokens 以上时 FP8 降低 34.1–39.6%、BF16 降低 39.3–43.6%，对应 FLOP 理想值为 43.6%。
- 序列长度 ≥4K 时，serving 层在 71 个 FP8 layer shape（10 个公开模型）上达到 FLOP 理想 null 节省的中位数 87–90%，在 73 个 BF16 layer shape（12 个公开模型）上达到 91–95%。
- 35B MoE、75% null 目标下，calibrated null-cycling 续训 1,000 步后 NTP loss 为 0.49，零初始化 null 行为 0.90；50% 目标下 null routing 与继续 top-8 训练的 0.46 持平，但真实路由约为一半。

#### 为什么值得你关注
自适应计算长期停留在「FLOP 省了、时间没省」的阶段，这篇把 null 分配从路由语义一路打通到 kernel 对齐、CUDA Graph 兼容和 expert parallel 通信，直接针对 MoE serving 的 wall-time 瓶颈。对已有预训练 MoE 只需加一行 router 即可续训改造，迁移成本低，且方法不依赖特定模型结构，可复用到现有 MoE 部署栈。若后续扩展到更多并行策略和 microscaling 格式，可能成为动态计算 MoE 的默认执行路径。

#### 局限与疑点
- 延迟收益主要在「16 tokens 以上」和「4K 序列以上」成立，小 batch / 短序列场景未证明有效，而这恰是很多低延迟 serving 的常见形态。
- 质量验证集中在 35B 模型、1,000 步续训的 NTP loss，缺少下游任务评测与更长训练的证据；「与 top-8 持平」的结论强度有限。
- 与 SonicMoE、MoonEP、Megatron Core 等已有负载均衡/融合方案的差异被描述为「扩展」，但摘要未给出与这些基线在同一设置下的直接对比数字，收益中有多少来自 null 本身、多少来自 kernel 实现尚不清晰。

**入选理由**：命中方向：LLM 训练系统(48%)、LLM 推理与服务(48%)；摘要含 12 处量化结果

### 3. [Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving](https://arxiv.org/abs/2612.29390v1)
`2612.29390` · cs.LG、cs.DC

**综合 0.78**（规则 0.53 / LLM 0.92） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 0.80

> 揭示前缀缓存抖动稳定性阈值等于全miss容量，并给出准入控制

#### 一句话
证明前缀缓存命中无法抬高 FCFS 稳定性阈值，并用并发会话上限防止 KV-cache thrashing 崩溃。

#### 要解决的问题
多轮 LLM agent 每轮重发增长的历史上下文，依赖 GPU prefix cache 跳过重复 prefill；一旦请求速率超过引擎的 all-miss 吞吐，稳态服务就必须靠高 KV-cache 命中率维持。现有 FCFS 调度下，短时流量突增会驱逐活跃会话的 KV 前缀，把命中变成全量 prefill miss，进一步拉长队列，形成自我锁定的 thrashing 陷阱。

#### 方法核心
- 建立 FCFS/LRU 排队模型，证明稳定性阈值恒等于 all-miss 容量，与命中成本无关：低于阈值后续轮次命中，高于阈值命中消失、队列线性增长。
- 用 SGLang/vLLM 在 A100、A40、4-GPU TP4 32B 上做突增实验，并用细粒度降载切点定位恢复边界（SGLang 上为 all-miss 速率的 1.0055×，区间 [0.9709, 1.0371]）。
- 提出并发会话上限（无损排队或 shedding）与过载中途暂停（pausing cap）两类准入控制；在 processor sharing 模型下给出池规模上限 n* 的闭式无崩溃条件。
- 扩展到多副本：发现 load-aware escape routing 会把突增级联到全部副本，而 per-replica 上限可把命中保持在集群范围。

#### 关键结果
- 1 分钟 200 会话突增：30/30 初始 7B/8B 运行、8/8 A40 运行陷入持久 thrashing；中位会话延迟放大 20.8–35.4×，未缓存 prefill token 放大 9.5–25.9×，SLO goodput 降至基线的 0.03。
- 突增摊到 10/30 分钟仍崩溃（8/8、8/8）；TP4 32B 上 8/8 突增运行丢失命中（5 个满足队列增长判据），基线保持命中。
- 并发上限在 30/30 突增运行中保住高命中；过载中途暂停在 A100 9/9 与 10/10、A40 8/8、TP4 32B 4/4 运行中恢复命中。
- 四副本 A100 上 escape routing 使 400 会话突增级联到全部 4 副本（3/3），中位延迟放大 13.7×、未缓存 prefill 放大 7.8×；per-replica 上限 32 在 3/3 中保持集群命中。
- 校准模拟器在 70% warm capacity 下跑公开 diurnal trace，6–72%（原生 12–78%）时间处于崩溃，Poisson 仅 0.1%；静态上限在全部 12,735 次运行中消除崩溃。

#### 为什么值得你关注
这直接关系到 agent serving 的容量规划：prefix cache 不是免费加速，它把系统稳定性钉死在 all-miss 吞吐上，任何超过该速率的突增都可能让延迟和 prefill 成本放大一个量级以上。准入控制（会话上限、暂停、shedding）是比调 cache 策略更根本的防线，且多副本路由策略本身可能成为崩溃放大器，这对推理集群的调度器设计有直接约束。

#### 局限与疑点
- 模型与引擎存在差距：vLLM 的 preemption、decode 期间驱逐、等待前缀刷新等行为未被模型覆盖，Theorem 1(ii) 仅在 keep mode 首次准入下成立；阈值定位在原生池规模上未解决，A40 200k 池未夹逼。
- 工作负载真实性有限：引擎到达与 token 为合成，会话来自单一 agent 且无客户端 backoff；replay 上 12 小时内仅 1/5 运行恢复命中，diurnal 结论来自模拟器而非实测。
- 上限证书与 goodput 权衡：300k 池下 cap 20 仅在低于某速率时被证明，中途过载对比只用了一个开启时刻和一次突增；capping 的 on-time 完成数仅为 shedding、latency shedding、parking 的 0.65、0.74、0.78，且持久性只观测到运行结束（8,700 s–12 h），无实际崩溃时间上界。

**入选理由**：命中方向：LLM 推理与服务(92%)、Agent / 工具调用(28%)；摘要含 5 处量化结果

### 4. [TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models](https://arxiv.org/abs/2612.28716v1)
`2612.28716` · cs.DC、cs.AR

**综合 0.78**（规则 0.66 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> CPU冷专家与GPU Tensor Core逐位一致，保住前缀缓存与贪心轨迹

#### 一句话
TwinCore 让 CPU 上的冷 MoE expert 与 GPU Tensor Core 逐位一致，从而保住 prefix cache 与贪心轨迹。

#### 要解决的问题
显存紧张时把冷 expert offload 到 CPU 可以省掉 PCIe 传输，但标准 CPU kernel 的浮点运算顺序与 GPU Tensor Core 及 fused activation 存在细微差异。这种差异会改变贪心解码轨迹，使已缓存的 GPU prefix 失效——摘要中的 364 任务审计里，常规 CPU 执行改变了 234 条轨迹和 7 个判定结果。聚合准确率掩盖了这种漂移，而恢复生成的真实代价被忽略。

#### 方法核心
核心思路是把「数值一致性」当作 serving 的一等约束，而不是事后对齐。
- **垂直 AVX2 精确 kernel**：把输出通道映射到 AVX2 lane 上，按 GPU Tensor Core 与 fused-activation 的原生算术顺序复现，使 CPU 侧 pre-sampling logits 与部署 GPU 逐位相同。
- **共享 host 权重布局**：CPU 与 GPU 共用同一份 host 权重布局，避免权重重复存放与重排（repacking）开销。
- **eligibility gate + 原地 GPU 恢复**：在 VRAM 上限内，用资格门控判断哪些步骤可走 CPU 路径，必要时在 GPU 上原地恢复，保证显存不超限。

#### 关键结果
- Qwen4-35B-A3B-FP8 与 Qwen3-Omni-30B-A3B-Instruct 的 BF16 text thinker 上，每个 eligible step 的 logits 与原生 GPU 逐位一致。
- FP8、batch 16、15 GiB：156.1 tok/s，为 GPU staging 的 2.10x，保留常规 hybrid 吞吐（159.7 tok/s）的 97.8%；在线 serving 吞吐中位数 +45.78%。
- BF16、23 GiB：相对 staging 达 2.34x。
- 共享池 vLLM 多轮对话（BF16，batch 8）：prefix 复用从 114 提升到 272 tokens/request，首个可见 token 时间降低 41.81%（首 token 吞吐 1.72x）。

#### 为什么值得你关注
MoE 推理在显存受限场景下，offload 的瓶颈往往不是带宽而是「数值漂移导致 cache 失效」，这篇把问题定位到了算术顺序层面，对 prefix cache 复用、多轮对话 serving 的成本模型有直接影响。共享 host 布局 + 原地 GPU 恢复的组合，也给出了在 VRAM 硬上限下做异构调度的可部署形态。若这套「逐位一致」思路可迁移，对跨设备 KV/prefix 共享、确定性推理复现都有参考价值。

#### 局限与疑点
- 端到端 cache 收益明确依赖「共享原生 prefix pool」和「确定性参考执行」两个前提，摘要自己也承认部署前需先验证 reference determinism 与 cache 粒度，泛化性受限。
- 结论部分指出短默认 Qwen4 历史达不到 2,112-token page，fused resident query 仅剩 0.45 ms，且 sparse attention 在 2,052 tokens 处可能变化——说明收益对序列长度和 page 粒度敏感，短上下文场景可能吃不到好处。
- 实验集中在两个 Qwen 系列模型与特定 batch/显存配置，缺少与其他 offload 方案（如常规 hybrid、staging 之外基线）的系统对比，也未给出 CPU 型号与 AVX2 之外的硬件适用性说明。

**入选理由**：命中方向：LLM 推理与服务(92%)、新模型结构 / 新算法(60%)；摘要含 10 处量化结果

### 5. [Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents](https://arxiv.org/abs/2612.28038v1)
`2612.28038` · cs.CL、cs.AI

**综合 0.76**（规则 0.39 / LLM 0.96） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 1.00

> 前缀缓存下上下文编辑的最优调度，LazySweep距最优6.8%内

#### 一句话
把 agent 上下文编辑的时机建模为「租金 vs 买断」问题，提出 LazySweep 调度规则，逼近事后最优。

#### 要解决的问题
LLM agent 每步重读全量上下文，prefix caching 让缓存命中的 token 便宜 10–50x，但任何一次上下文编辑都会改变前缀，迫使编辑点之后的内容全部重算。现有 harness 的编辑频率是手调常数（每步、每三步、超过 5000 token 等），不随 cache miss 价格变化，且实证结论互相冲突：有研究说 masking 让 coding agent 成本减半，也有研究说裁剪比不编辑更贵。已有按 cache 决定时机的系统（Self-GC、CADOC）只与固定启发式比较过，没人拿它们和事后最优调度对比。

#### 方法核心
把「标记死内容」和「何时清除」解耦，清除时机变成一个价格随时间变化的 rent-or-buy 问题：
- **租金**：已失效的 tool result 留在 prompt 里，每次调用都要从 KV cache 读一遍，按 token 计费。
- **买断价**：清除它要改写前缀，编辑点之后保留的所有内容都要重算一次，付出 recompute premium。
- **LazySweep 规则**：累计已付租金达到当前买断价时，才做一次 sweep。摘要给出全量 sweep 下的 $2(1+\eta)$-competitive 保证（$\eta$ 为周期内价格涨幅），稳态下损失仅为二阶项。
- 论文同时算出事后最优调度作为标尺，用来衡量各类规则离最优有多远。

#### 关键结果
- 7,215 条 session、7 种价格比下：LazySweep 始终在最优的 6.8% 以内；按每个价格比单独调参的固定调度最多偏离 13.5%；CADOC 的规则在结果乱序失效时最多多花 19.4%。
- SWE-bench Verified 上 5 次预注册 live run：LazySweep 解决的 issue 数与 eager masking、overflow-only sweeping 相差在 2 个百分点内，而 eager masking 的 input 成本是 1.6–2.3x。
- 摘要未给出绝对成本、延迟或吞吐数字。

#### 为什么值得你关注
这是对 agent 推理成本的一个结构性观察：在 prefix caching 定价下，上下文编辑不是「越早越好」，而是一个带时变价格的在线决策问题，且固定阈值策略在价格变化时系统性次优。对做 agent harness、KV cache 复用和推理成本优化的团队，它给出了一个可直接落地的判据（累计租金 vs 重算代价），也解释了文献中 masking 收益互相矛盾的来源。结论还提示：cache 折扣 ≥10x 时不要每步编辑，几十次调用的 session 干脆不编辑。

#### 局限与疑点
- 证据主体是回放录制轨迹，live 验证只覆盖两个开源模型、两个 Python 仓库，未涉及 frontier 模型或其他语言；9 个 trace 集里 7 个是 coding agent，其中 4 个共享同一研究的任务，多样性有限。
- 价格模型假设 cache 在整个 session 内有效、按 token 计费，忽略了用户轮次间的空闲导致 cache 失效（此时 sweep 免费）的情形；引擎模型只针对单 GPU 单 stream 校准。作者自己承认在显存压力下结论会反转：CADOC 在仿真中更便宜，eager masking 在引擎上更快、在共享 GPU 的 live 运行中按引擎计数反而更省。
- LazySweep 只做了回放、未做 live 验证，且其运行份额对压力变化适应慢；最坏情况保证只覆盖全量 sweep，LazySweep+ 无保证；标记（哪些内容已死）被当作已知输入，CADOC 的 commit 规则也是在去掉 retrieval cards、容量守卫和 eligibility 规则后跑的，对比是否公平存疑。

**入选理由**：命中方向：LLM 推理与服务(44%)、数据 / 存储 / 系统(44%)；摘要含 5 处量化结果

## 也值得关注

- **[0.74] [Cov-EPLB: Covariance-Aware Expert Parallel Load Balancing](https://arxiv.org/abs/2612.28972v1)** — 用专家共激活协方差做EP负载均衡，压二阶波动而非均值
- **[0.73] [SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts](https://arxiv.org/abs/2612.28051v1)** — 用小proposer加目标验证器解耦RL rollout生成与训练分布
- **[0.73] [Composable and Exact Context Parallelism for Million-Token LLM Training](https://arxiv.org/abs/2612.28227v1)** — 百万token训练的组合式精确上下文并行框架
- **[0.73] [SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads](https://arxiv.org/abs/2612.28884v1)** — 无状态、逐位精确的GPU分词器，兼顾批量与在线低延迟请求
- **[0.72] [FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search](https://arxiv.org/abs/2612.28755v1)** — warp分片候选流架构消除GPU图搜索的串行瓶颈，最高6.6倍加速
- **[0.71] [Graft: Scaling Gaussian Splatting Training through Gradient Factorization](https://arxiv.org/abs/2612.28181v1)** — 梯度分解+调度重叠的3DGS主机卸载训练系统
- **[0.71] [DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces](https://arxiv.org/abs/2612.28874v1)** — 用64字节描述符把GPU发起通信与RNIC控制接口解耦
- **[0.71] [Let It Go: Reliable Online Evolution of System Policies with Humans Out of the Loop](https://arxiv.org/abs/2612.28558v1)** — 无人在环的在线LLM策略演化运行时，Lean4验证+WASM沙箱
- **[0.70] [Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs](https://arxiv.org/abs/2612.28028v1)** — 负载感知的测试时搜索弹性服务层，按SLO动态裁剪预算
- **[0.70] [Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression](https://arxiv.org/abs/2612.27765v1)** — 提出append-observational失真，按未来可观测误差分配KV压缩精度
- **[0.70] [On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score](https://arxiv.org/abs/2612.28503v1)** — 揭示稀疏注意力预填充的位置偏置并提出PLACE
- **[0.70] [ToolKV: Turning Tool Waits into Scheduling Opportunities for Programmatic Tool-Calling Agents](https://arxiv.org/abs/2612.27994v1)** — 利用工具执行等待期做KV缓存调度，降低agent服务时延

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference](https://arxiv.org/abs/2612.28329v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.79** |
| 2 | [NuXS: Efficient Execution of Adaptive-Compute MoEs](https://arxiv.org/abs/2612.27681v1) | 1.00 | 0.80 | 1.00 | 1.00 | 0.80 | **0.79** |
| 3 | [Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving](https://arxiv.org/abs/2612.29390v1) | 1.00 | 0.80 | 1.00 | 1.00 | 0.80 | **0.78** |
| 4 | [TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models](https://arxiv.org/abs/2612.28716v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.78** |
| 5 | [Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents](https://arxiv.org/abs/2612.28038v1) | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 | **0.76** |
| 6 | [Cov-EPLB: Covariance-Aware Expert Parallel Load Balancing](https://arxiv.org/abs/2612.28972v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.74** |
| 7 | [SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts](https://arxiv.org/abs/2612.28051v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.73** |
| 8 | [Composable and Exact Context Parallelism for Million-Token LLM Training](https://arxiv.org/abs/2612.28227v1) | 1.00 | 1.00 | 0.80 | 1.00 | 0.80 | **0.73** |
| 9 | [SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads](https://arxiv.org/abs/2612.28884v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.73** |
| 10 | [FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search](https://arxiv.org/abs/2612.28755v1) | 0.80 | 0.80 | 1.00 | 0.80 | 0.80 | **0.72** |
| 11 | [Graft: Scaling Gaussian Splatting Training through Gradient Factorization](https://arxiv.org/abs/2612.28181v1) | 1.00 | 0.80 | 1.00 | 0.80 | 1.00 | **0.71** |
| 12 | [DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces](https://arxiv.org/abs/2612.28874v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.71** |
| 13 | [Let It Go: Reliable Online Evolution of System Policies with Humans Out of the Loop](https://arxiv.org/abs/2612.28558v1) | 1.00 | 1.00 | 0.80 | 1.00 | 0.80 | **0.71** |
| 14 | [Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs](https://arxiv.org/abs/2612.28028v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 15 | [Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression](https://arxiv.org/abs/2612.27765v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 16 | [On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score](https://arxiv.org/abs/2612.28503v1) | 1.00 | 0.80 | 0.80 | 0.80 | 1.00 | **0.70** |
| 17 | [ToolKV: Turning Tool Waits into Scheduling Opportunities for Programmatic Tool-Calling Agents](https://arxiv.org/abs/2612.27994v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 18 | [REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling](https://arxiv.org/abs/2612.27713v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.69** |
| 19 | [DeciTrain: Scheduling Decentralized LLM Training with Specialized Decision Models](https://arxiv.org/abs/2612.28692v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 20 | [Gated Delta Hyper-Connections: Separating Residual Mixing from State Retention](https://arxiv.org/abs/2612.29156v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 21 | [RouteSizer: Sizing Wide Expert Parallelism from Routing Statistics in Mixture-of-Experts Inference](https://arxiv.org/abs/2612.28236v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.67** |
| 22 | [StallRelay: Separating Stall Detection from Recovery in Distributed Training](https://arxiv.org/abs/2612.27823v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.67** |
| 23 | [Contention-Aware On-Device LLM Inference with Quality-Predicted KV Cache Compression](https://arxiv.org/abs/2612.27983v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.66** |
| 24 | [Chigusa: Efficient Multiprogramming for Local Generative AI Applications with Cooperative Runtimes](https://arxiv.org/abs/2612.27712v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 25 | [Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs](https://arxiv.org/abs/2612.28783v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 26 | [Joint Discrete Diffusion](https://arxiv.org/abs/2612.29437v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 27 | [What Do Additional Agents Buy? A Controlled Comparison of Single- & Multi-Agent Systems](https://arxiv.org/abs/2612.28759v1) | 0.60 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 28 | [ESPA: An Efficient and Secure Personal Assistant Powered by Trillion-Parameter Models on Consumer Devices](https://arxiv.org/abs/2612.29160v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.60 | **0.64** |
| 29 | [Agent Concurrency Beyond Paging: Lifecycle-Level Memory Management for Fleets of Claude Code Sessions](https://arxiv.org/abs/2612.27996v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 30 | [Curse of Corpus: Do Models Reason Beyond Counting and Composition?](https://arxiv.org/abs/2612.29403v1) | 0.60 | 0.80 | 1.00 | 0.80 | 0.80 | **0.64** |
| 31 | [CuVerFlo: An Agentic Harness for Generating Formally Verified Rust CUDA Kernels](https://arxiv.org/abs/2612.29125v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 32 | [Building Agentic Inference Platforms: The Case for Storage](https://arxiv.org/abs/2612.29155v1) | 0.80 | 0.60 | 0.40 | 0.80 | 0.80 | **0.63** |
| 33 | [Generative Verification of Evolving Code States for Early Feedback and RL Rewards](https://arxiv.org/abs/2612.29253v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 34 | [VDRA: Value Dispersion-Guided Rollout Allocation for Segment-level Policy Optimization](https://arxiv.org/abs/2612.28305v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.63** |
| 35 | [IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation](https://arxiv.org/abs/2612.28156v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.63** |
| 36 | [ReelBranch: Reinforcement Learning for Long-Horizon Agentic Video Generation](https://arxiv.org/abs/2612.29305v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 37 | [Count the constraints, not the tests: verifier diversity in reinforcement learning from execution feedback](https://arxiv.org/abs/2612.29096v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.63** |
| 38 | [When Predicting the Environment Hurts Control: Loss Normalization and Target Alignment in Multi-Turn LLM Agents](https://arxiv.org/abs/2612.28456v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.62** |
| 39 | [WAMology: What Matters in World Action Modeling](https://arxiv.org/abs/2612.29375v1) | 0.60 | 0.80 | 1.00 | 0.80 | 0.80 | **0.62** |
| 40 | [When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving](https://arxiv.org/abs/2612.29041v1) | 1.00 | 0.60 | 0.60 | 0.80 | 0.60 | **0.62** |
| 41 | [SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation](https://arxiv.org/abs/2612.29342v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.62** |
| 42 | [Harvest Early, Cool Late: Thermal-Aware LLM Co-Serving for Tool-Calling Agents on Fanless Devices](https://arxiv.org/abs/2612.28004v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.61** |
| 43 | [Teach What the Student Can Execute: Executable Privileged Distillation for Multi-Turn Whole-Slide Agents](https://arxiv.org/abs/2612.28253v1) | 0.60 | 0.80 | 1.00 | 0.60 | 0.80 | **0.61** |
| 44 | [autonuma_ext: Memory Protection Keys as an Immediate Signal for Extensible NUMA Balancing](https://arxiv.org/abs/2612.28865v1) | 0.60 | 0.80 | 0.80 | 0.80 | 0.80 | **0.61** |
| 45 | [Ageval: Composable and Durable Framework for Evaluating Long-Running Agents](https://arxiv.org/abs/2612.28044v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.61** |
| 46 | [SWELSP: Symbol-Indexed Navigation for Efficient Coding Agents](https://arxiv.org/abs/2612.29124v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.60** |
| 47 | [ReAdam: Reformulating Adam for Low-bit Quantization](https://arxiv.org/abs/2612.29311v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.59** |
| 48 | [Beyond Stage Isolation: Cross-Stage Encoder Reuse and I/O--Compute Orchestration for Open-Loop VLA RL Post-Training](https://arxiv.org/abs/2612.28239v1) | 0.80 | 0.60 | 0.40 | 0.60 | 0.60 | **0.58** |
| 49 | [LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding](https://arxiv.org/abs/2612.28261v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.60 | **0.58** |
| 50 | [What Does Logit Distillation Preserve in Pre-Trained Class-Incremental Learning?](https://arxiv.org/abs/2612.29026v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 51 | [Negotiation-Based Attacks on Language Model Agents](https://arxiv.org/abs/2612.29325v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 52 | [Logical Distillation of Transformer Encoders](https://arxiv.org/abs/2612.29214v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 53 | [From Linguistic Information Density to Pretraining Efficiency: Evidence from Chinese-English Parallel Texts](https://arxiv.org/abs/2612.28351v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 54 | [ReSoccer: Learning Generalized Humanoid Soccer Skills via Human-in-the-Loop Recursive Improvement](https://arxiv.org/abs/2612.28589v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 55 | [Merge Once, Then Distill: Rethinking When to Use Expert Weights in Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2612.28478v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.57** |
| 56 | [CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness](https://arxiv.org/abs/2612.29399v1) | 0.40 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 57 | [MosaicPFN: Behavioral Operator Tables for Agent World Modeling](https://arxiv.org/abs/2612.28765v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.56** |
| 58 | [Losing Track of Sources: Measuring and Preventing Revocation Errors in Agent Memory Systems](https://arxiv.org/abs/2612.28144v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.56** |
| 59 | [How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use](https://arxiv.org/abs/2612.28037v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 60 | [VERGE-Mem: Counterfactual Policy Learning for Action-Conditioned Memory Intervention](https://arxiv.org/abs/2612.27839v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

自检：`python -m paper_radar digest --day 2026-12-17` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
