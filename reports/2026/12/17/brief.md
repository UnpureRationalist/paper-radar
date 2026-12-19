# 2026-12-17 · 论文雷达

> 候选 269 篇 · 评分 269 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.DB, cs.OS · 模型：deepseek-chat · 生成于 2026-12-19 09:16

## 今日重点

### 1. [Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference](https://arxiv.org/abs/2612.28329v1)
`2612.28329` · cs.DC、cs.LG

**综合 0.79**（规则 0.70 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 把MoE all-reduce提前到CPU专家计算期间，隐藏主机延迟

#### 一句话
把 MoE 的 all-reduce 提前到 CPU expert 计算期间执行，让 GPU 不再等 CPU 才启动通信。

#### 要解决的问题
Hybrid CPU–GPU 推理把放不进显存的 expert 放到 CPU 上算，但 tensor parallel 下每个 MoE 层末尾要对各 rank 的 partial 做 all-reduce。现有 SGLang / AdaOffload 的做法是先把 CPU expert 输出加到某个 rank 的 partial 上再做 all-reduce，于是 all-reduce 必须等最慢的 CPU 返回，在小 batch decode 时直接落在关键路径上（摘要给出该开销在 Qwen3-235B-A22B、4 GPU、batch size 1 下为每 MoE 层 19.0 µs，占每 token 时间 3.8%）。已有的 collective-compute overlap 方案重叠的是 GPU 计算，而这里 GPU 本身在空等 CPU；双 micro-batch 流水线则需要至少两个请求且把 CPU 步骤付两遍。

#### 方法核心
利用加法可交换：GPU partial 先归约，CPU 项最后加，不改变层的数学函数。
- **提前归约**：在 CPU expert 计算的同时，先对 GPU partial 做 all-reduce；host 随后把 CPU 输出和一个 completion word 写入每个 GPU 的显存，各 GPU 等待该 word 后自行加上 CPU 项。
- **保持单图捕获**：整个 decode step 仍可录进一个 device graph，不引入 host callback。
- **自适应开关**：按 batch size 阈值在 early reduction 与今天的顺序之间切换，大 batch 走原路径。
- **实现规模**：约 1,680 行 SYCL 扩展（PyTorch on Level Zero）+ SGLang 侧约 110 行集成、约 50 行控制逻辑。

#### 关键结果
- Qwen3-235B-A22B FP8，4×Intel Arc Pro B60，每层 128 个 expert 中 40 个在 GPU，固定路由回放：batch size 1 的 time per output token 缩短 3.6%（四轮平衡实验），回收 MoE all-reduce 开销的 92%；2 和 4 请求的 decode step 分别缩短 2.5% 和 1.5%；24 个 GPU expert + 模型自身路由时缩短 3.2%。
- Qwen3-30B-A3B，4 GPU（模拟切分）、两台 Xeon host：CPU expert 步骤之外节省 4.3% 和 5.9% 的 token 时间。
- 2–6 GPU microbenchmark：单 token 每 MoE 层省 7.4–15.1 µs；作为对比，把 CPU 输出在 GPU 间 broadcast 的方案没有收益。
- 0.5 req/s 服务：median inter-token latency 缩短 5.3%（三轮 4.5–6.4%），但 p99 每轮都变长（中位 +3.8%），作者称原因未找到。
- GSM8K 分数在三次运行的分辨率内不变。

#### 为什么值得你关注
这是一个几乎零算法改动的调度级优化：只改加法顺序和通信时机，就能在 hybrid 部署里把 all-reduce 从 CPU 关键路径上摘掉，对显存受限、必须把 expert 卸载到 CPU 的 MoE 推理是直接可用的吞吐/延迟收益。它同时给出了一个清晰的适用边界判据（CPU 步骤是否覆盖 GPU 工作与 all-reduce），这对判断其他 hybrid 系统是否值得照搬很有参考价值。代价是 host 需要向每个 GPU 写 CPU 输出，GPU 数增多时写开销线性增长，因此收益随 TP 规模收窄。

#### 局限与疑点
- 收益幅度小且高度依赖场景：端到端只有 1.5–5.9%，且明确只在 batch size 1 附近成立；作者自己也指出 2 请求时理想流水线可能省得更多，early reduction 的定位是 batch 1 这个流水线无法切分的点。
- p99 延迟在每一轮都变差（中位 +3.8%）且原因未查明，这对在线服务是实质性风险，不能只看 median。
- 实验平台单一（Intel Arc Pro B60 + Xeon，SYCL/Level Zero 路径），Qwen3-30B-A3B 的 4 GPU 切分是模拟的；microbenchmark 用 proxy 替代真实 CPU expert、无 attention all-reduce，且部分验证依赖固定路由回放，与真实动态路由下的行为差异未量化。

**入选理由**：命中方向：LLM 推理与服务(100%)、LLM 训练系统(60%)；有开源实现：siju/xpu-kt-early-reduction；摘要含 16 处量化结果

### 2. [Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents](https://arxiv.org/abs/2612.28038v1)
`2612.28038` · cs.CL、cs.AI

**综合 0.79**（规则 0.39 / LLM 1.00） · 相关性 1.00 · 新颖性 1.00 · 严谨性 1.00 · 影响力 1.00 · 清晰度 1.00

> 前缀缓存下上下文编辑的在线最优调度，LazySweep近最优且省1.6-2.3x输入成本

#### 一句话
把 agent 上下文编辑的时机建模为「租金 vs 买断」，提出 LazySweep 按累计缓存读取租金触发清扫，逼近事后最优调度。

#### 要解决的问题
Agent 每步都重读全量上下文，prefix caching 让缓存命中的 token 便宜 10–50 倍，但 harness 替换旧 tool result 会改变前缀，迫使其后所有内容重算。何时编辑目前多是手设常数（每步、每 3 步、每 5000 token），且证据互相矛盾：有研究报告 masking 让 coding agent 成本减半，也有工作发现滑动窗口/裁剪比不编辑更贵。已有按缓存定价的规则（Self-GC、CADOC）只与固定启发式比较，从未与事后最优调度对照。

#### 方法核心
把「标记死内容」与「何时清扫」解耦，清扫变成一个价格会变的 rent-or-buy 问题：
- **租金**：死 token 留在 prompt 里，每次调用都要付一次 cache read。
- **价格**：清扫替换成 stub 会改变前缀，需重算其后保留的全部内容，付一次 recompute 溢价。
- **LazySweep 规则**：累计已付租金达到当前清扫价格时，执行一次清扫。
- 理论保证：全量清扫下为 $2(1+\eta)$-competitive（$\eta$ 为周期内价格涨幅），稳态下仅二阶损失。

#### 关键结果
- 7,215 条 session、7 种价格比下，LazySweep 始终在事后最优的 6.8% 以内；按各价格比调参的固定调度最多偏离 13.5%；CADOC 规则在结果乱序死亡时最多贵 19.4%。
- SWE-bench Verified 上 5 次预注册 live run：LazySweep 解决 issue 数与 eager masking、overflow-only sweeping 相差 2 点以内，而 eager masking 的 input 成本高 1.6–2.3 倍。
- 摘要未给出绝对成本/吞吐数字，仅给出相对比例。

#### 为什么值得你关注
这是把 prefix cache 的失效代价显式纳入调度决策的框架，直接关系到 agent 推理的 input token 成本与缓存命中率——生产 agent 已把 cache hit rate 当第一指标，而一次 compaction 后首次调用中位损失 66% 命中率。结论有可操作边界：缓存折扣 ≥10 倍时不要每步编辑，几十次调用的 session 干脆不编辑；否则用已付租金决定时机。对共享 GPU、多 session 争抢缓存的部署场景，这套「把驱逐 token 计入租金」的思路可直接迁移。

#### 局限与疑点
- 证据主要来自回放录制轨迹，live 验证只覆盖两个开源模型、两个 Python 仓库，未涉及 frontier 模型或其他语言；9 个 trace 集里 7 个是 coding agent，其中 4 个共享同一研究的任务，独立性存疑。
- 价格模型假设缓存整个 session 存活、按 token 计费，忽略了用户轮次间的空闲导致缓存丢失（此时清扫免费）的情形；引擎模型只对单 GPU 单 stream 校准。
- 内存压力下结论反转：模拟中 CADOC 平均更便宜、eager masking 在引擎上先完成，而 LazySweep 只做过回放、其运行份额对压力变化适应慢；此外 CADOC 的 commit 规则是在去掉 retrieval cards、容量守卫和 eligibility 规则后跑的，对比公平性需打折扣。

**入选理由**：命中方向：LLM 推理与服务(44%)、数据 / 存储 / 系统(44%)；摘要含 5 处量化结果

### 3. [Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving](https://arxiv.org/abs/2612.29390v1)
`2612.29390` · cs.LG、cs.DC

**综合 0.78**（规则 0.53 / LLM 0.92） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 0.80

> 揭示前缀缓存抖动阈值并给出准入控制，避免延迟爆炸

#### 一句话
证明 prefix cache 命中无法抬高 FCFS 下的稳定吞吐阈值，并给出会话并发上限与准入控制来防止 KV-cache thrashing。

#### 要解决的问题
多轮 LLM agent 每轮重发增长的历史上下文，依赖 GPU prefix cache 跳过重复 prefill；一旦并发超过 cache-disabled（all-miss）吞吐，工作集被驱逐，命中变全量 prefill，队列增长又反过来锁死 thrashing。现有 serving 系统（SGLang、vLLM）在 FCFS 下没有针对这一失稳点的准入控制，一次短时流量尖峰就可能让引擎永久塌陷。

#### 方法核心
- 用 FCFS/LRU 排队模型刻画失稳：Theorem 1 证明稳定阈值恒等于 all-miss 容量，与命中成本无关——低于阈值 follow-up 命中，高于阈值命中消失、队列线性增长。
- 实证定位恢复边界：在 SGLang 上细粒度降载，把恢复点定在 all-miss 速率的 1.0055×（区间 [0.9709, 1.0371]），与深队列实测速度推出的 1.019 吻合。
- 控制手段是限制并发会话数：无损 gate 排队（不拒绝）或 shedding；过载中途加 pausing cap 可让已塌陷引擎恢复命中。模型下 pool-sized 非暂停 cap n* 在所有速率下消除塌陷。
- 多副本层面指出 load-aware escape routing 会把塌陷级联到全部副本，per-replica 的 n* 门控可阻断。

#### 关键结果
- 1 分钟注入 200 会话后，30/30 次 7B/8B 初始运行、8/8 次 A40 运行出现持续 thrashing；中位会话延迟放大 20.8–35.4×，未缓存 prefill token 放大 9.5–25.9×，SLO goodput 降至基线的 0.03。
- 把 200 会话摊到 10 或 30 分钟仍塌陷（各 8/8）；4-GPU TP4 32B 上 8/8 次 surge 运行丢失命中（5 次满足队列增长判据），基线保持命中。
- 并发上限在 30/30 次 burst 运行中保住高命中区间；过载中途 pausing cap 在 A100（9/9、10/10）、A40（7/7、8/8）、TP4 32B（4/4）恢复命中。
- 四副本 A100 上 escape routing 使 400 会话 surge 级联到全部 4 副本（3/3），中位延迟放大 13.7×、未缓存 prefill 放大 7.8×；per-replica cap 32 在 3/3 中保持全集群命中。
- 校准模拟器在 70% warm capacity 下跑公开 diurnal trace，6–72%（原生 78%）的时间处于塌陷，Poisson 仅 0.1%；静态 capping 在 12,735 次运行中消除塌陷。

#### 为什么值得你关注
这是把「prefix cache 命中率」从性能优化问题重新定义为稳定性问题：命中不能提高容量上限，只能降低单位请求成本，因此任何依赖高命中率支撑超卖的系统在 FCFS 下都有硬阈值。对推理引擎的准入控制、多副本路由（escape routing 会放大故障）和 SLO 调度都有直接约束；cap 的代价是 on-time goodput 只有 shedding/parking 的 0.65–0.78，说明生产上更可能需要 shedding 而非纯排队。

#### 局限与疑点
- 模型与引擎有差距：真实引擎会复用部分前缀、decode 期驱逐、preemption（vLLM 每次塌陷运行都触发），Theorem 1(ii) 只在 keep mode 首次准入下成立，且未建模 decode 步的显存增长。
- 阈值定位不完整：A100 上仅在 300k token 池定位，原生池未解；A40 上 200k token 未被 bracket；replay 工作负载中降载 12 小时仅 1/5 恢复命中，且会话来自单一 agent、无客户端 backoff，diurnal 研究是模拟而非实测。
- 证书与规模边界：cap 20 在 300k 以上未被证明（仅 pool-sized cap 有闭式保证），过载中途对比只用一个开启时刻和一次 surge；硬件矩阵以 7B/8B 单卡为主，TP4 32B 仅每引擎一个 FCFS 版本、每格 3–10 次运行，Theorem 1 是渐近结论、无实际塌陷时间上界。

**入选理由**：命中方向：LLM 推理与服务(92%)、Agent / 工具调用(28%)；摘要含 5 处量化结果

### 4. [TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models](https://arxiv.org/abs/2612.28716v1)
`2612.28716` · cs.DC、cs.AR

**综合 0.78**（规则 0.66 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> CPU冷专家与GPU Tensor Core逐位一致，保住前缀缓存

#### 一句话
TwinCore 让 CPU 冷专家与 GPU Tensor Core 逐位一致，保住 prefix cache 复用。

#### 要解决的问题
显存紧张时把 MoE 冷专家 offload 到 CPU 可省掉 PCIe 传输，但标准 CPU kernel 的浮点运算顺序与 GPU Tensor Core 及 fused activation 存在细微差异。这种差异会改变 greedy 采样轨迹，使已缓存的 GPU prefix 失效——摘要提到在 364 个任务的审计中，传统 CPU 执行改变了 234 条轨迹和 7 个判定结果。聚合准确率掩盖了这种漂移，而恢复生成的真实代价被忽略。

#### 方法核心
核心思路不是「算得差不多」，而是让 CPU 侧算术与部署 GPU 逐位对齐，从而让跨层 prefix cache 可以安全复用。
- **垂直 AVX2 精确 kernel**：把输出通道映射到 AVX2 lane 上，复刻原生 Tensor Core 与 fused-activation 的算术顺序，使 pre-sampling logits 与 GPU bit-for-bit 一致。
- **单一 host 权重布局**：CPU 与 GPU 共享同一份 host 权重布局，避免权重重复存储和重排（repacking）开销。
- **eligibility gate + 原地 GPU 恢复**：在 VRAM 上限内判断哪些步骤可走 CPU 路径，并配合原地 GPU 恢复机制，保证显存不超限。

#### 关键结果
- Qwen4-35B-A3B-FP8 与 Qwen3-Omni-30B-A3B-Instruct 的 BF16 text thinker 上，每个 eligible step 的 logits 与原生 GPU 逐位一致。
- FP8、batch 16、15 GiB 条件下：156.1 tok/s，为 GPU staging 的 2.10x，保留传统 hybrid 吞吐（159.7 tok/s）的 97.8%；在线服务吞吐中位数提升 +45.78%。
- BF16、23 GiB 条件下：为 staging 的 2.34x。
- 共享池 vLLM 多轮对话（BF16，batch 8）：prefix 复用从 114 提升到 272 tokens/request，首个可见 token 时间降低 41.81%（首 token 吞吐 1.72x）。

#### 为什么值得你关注
这是把「数值确定性」当作系统契约来设计的一个具体案例：一旦 CPU 与 GPU 的 logits 逐位一致，prefix cache 就能跨异构设备安全共享，直接转化为首 token 延迟和在线吞吐收益，而不是靠近似容忍。对显存受限的 MoE 部署（尤其是多轮对话、共享 prefix 池场景），这条路线比单纯追求 CPU kernel 峰值算力更有工程价值。同时它提示：任何跨层 cache 复用方案都应先验证参考执行的确定性。

#### 局限与疑点
- 摘要与结论都强调端到端 cache 收益依赖「shared native prefix pools 和 deterministic reference execution」，说明收益并非无条件成立，部署前需自行验证参考确定性与 cache 粒度。
- 结论自陈：Qwen4 默认短历史达不到 2,112-token 的 page，fused resident query 仅剩 0.45 ms，且 sparse attention 在 2,052 tokens 处可能变化——这些边界条件意味着收益对序列长度和 attention 实现敏感。
- 实验集中在两个 Qwen 系列模型、batch 8/16 的特定配置，未给出与已有 offload 方案（如常规 hybrid）在同等条件下的完整基线对比细节，泛化到其他架构或更大 batch 的证据不足。

**入选理由**：命中方向：LLM 推理与服务(92%)、新模型结构 / 新算法(60%)；摘要含 10 处量化结果

### 5. [NuXS: Efficient Execution of Adaptive-Compute MoEs](https://arxiv.org/abs/2612.27681v1)
`2612.27681` · cs.LG、cs.DC

**综合 0.77**（规则 0.55 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 0.80 · 清晰度 0.80

> null专家实现自适应计算MoE，内核与EP跳过空路由

#### 一句话
NuXS 把预训练 MoE 转成带 null expert 的自适应路由，并让内核与专家并行只处理真实路由，把稀疏度变成实际 wall-time 收益。

#### 要解决的问题
标准 top-K 路由给每个 token 固定分配 K 个专家，而自适应路由（null expert 输出为零、不计算）虽能按输入分配算力，但现有 MoE 系统仍按全部路由槽位调度工作。null 路由让每个专家平均收到的 token 更少，per-expert GEMM 更小、算术强度更低，padding 到 tile 倍数的开销占比更大；在 expert parallel 下，两台设备即使分配数相同，null 数量不同也会导致实际计算量悬殊。结果是 wall-time 收益远落后于 FLOP 削减。

#### 方法核心
- **null-cycling 转换**：每层只增加一行 router 权重，从已有 router 权重推导初始化（data-free 版本）或按目标计算预算拟合（calibrated 版本），使续训从可用模型出发，复用已训练专家而非重训。
- **null-aware 训练与推理内核**：路由、专家计算、反向传播都按当步真实路由数缩放，而非全部槽位；同时保持静态 shape 以支持 CUDA Graph replay。
- **null-aware expert parallelism**：按真实路由做跨设备负载均衡，并把 null 分配排除在通信之外；推理侧的对齐、专家内核与通信同样跳过 null。
- 关键设计取舍是「跳过计算但不改变张量形状」，这是能在 CUDA Graph 下拿到收益的前提。

#### 关键结果
- 50% null 分配下，MoE 层延迟在训练（32K tokens）降低 35.2%；serving 在 16 tokens 以上时 FP8 降低 34.1–39.6%、BF16 降低 39.3–43.6%，而 FLOP 理想值为 43.6%。
- 序列长度 ≥4K 时，serving 层在 71 个 FP8 layer shape（10 个公开模型）上实现 FLOP 理想 null 节省的中位数 87–90%，在 73 个 BF16 layer shape（12 个公开模型）上为 91–95%。
- 35B MoE、75% null 目标下，calibrated null-cycling 续训 1,000 步后 NTP loss 为 0.49，零初始化 null 行为 0.90；50% 目标下 null 路由 loss 0.46，与继续 top-8 训练持平，但真实路由约为一半。

#### 为什么值得你关注
它把「自适应计算」从算法概念落到系统层：null-aware 内核与 EP 规划直接决定稀疏度能否兑现为延迟，这对推理 serving 的吞吐和显存/带宽压力是实打实的杠杆。更值得注意的是转换路径——只加一行 router 就能让已有预训练 MoE 获得输入相关算力分配，意味着现有 checkpoint 不必重训即可迁移，部署成本低。CUDA Graph 兼容性这一点也说明作者清楚生产环境的约束。

#### 局限与疑点
- 延迟收益主要在 layer 级别测量，摘要承认「what bounds the gain in the full model」仍是待回答问题，端到端 wall-time 收益未给出。
- 质量验证仅限 35B MoE 上 1,000 步续训的 NTP loss，缺少下游任务评测，也未与从头训练 null expert 的既有工作（如摘要引用的 Mixtral 微调、LongCat-Flash）做直接对比。
- 摘要称「two require no data and one uses training data」，但正文节选只报告了 calibrated 与零初始化两种结果，data-free 初始化的效果证据不完整；此外仅覆盖 expert parallel，其他并行策略与 microscaling 格式留作未来工作。

**入选理由**：命中方向：LLM 训练系统(48%)、LLM 推理与服务(48%)；摘要含 12 处量化结果

## 也值得关注

- **[0.74] [Cov-EPLB: Covariance-Aware Expert Parallel Load Balancing](https://arxiv.org/abs/2612.28972v1)** — 用二阶协方差做专家并行负载均衡，减少瞬时拖尾
- **[0.73] [SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts](https://arxiv.org/abs/2612.28051v1)** — 用小proposer+目标verifier解耦rollout分布，显著降RL训练成本
- **[0.73] [Composable and Exact Context Parallelism for Million-Token LLM Training](https://arxiv.org/abs/2612.28227v1)** — 百万token训练的可组合精确上下文并行，系统级核心贡献
- **[0.73] [SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads](https://arxiv.org/abs/2612.28884v1)** — 无状态精确GPU分词器，兼顾批量与在线低延迟
- **[0.72] [FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search](https://arxiv.org/abs/2612.28755v1)** — warp分片候选流架构消除GPU图搜索串行瓶颈
- **[0.71] [Graft: Scaling Gaussian Splatting Training through Gradient Factorization](https://arxiv.org/abs/2612.28181v1)** — 梯度分解+主机卸载系统，3DGS训练提速最高3.27倍
- **[0.71] [DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces](https://arxiv.org/abs/2612.28874v1)** — 用64字节描述符把GPU发起通信与RNIC控制面解耦
- **[0.71] [Let It Go: Reliable Online Evolution of System Policies with Humans Out of the Loop](https://arxiv.org/abs/2612.28558v1)** — 无人在环的在线LLM策略演化运行时，含形式化检查与沙箱
- **[0.70] [Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs](https://arxiv.org/abs/2612.28028v1)** — 负载感知的test-time search弹性服务层，按SLO动态裁剪预算
- **[0.70] [On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score](https://arxiv.org/abs/2612.28503v1)** — 揭示稀疏注意力预填充的位置偏置，提出无位置先验的PLACE选择器
- **[0.70] [ToolKV: Turning Tool Waits into Scheduling Opportunities for Programmatic Tool-Calling Agents](https://arxiv.org/abs/2612.27994v1)** — 利用工具执行等待期做KV缓存调度与预取，降低agent服务时延
- **[0.68] [DeciTrain: Scheduling Decentralized LLM Training with Specialized Decision Models](https://arxiv.org/abs/2612.28692v1)** — 首个决策模型辅助的去中心化LLM训练调度器，JCT降13-15.5%

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference](https://arxiv.org/abs/2612.28329v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.79** |
| 2 | [Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents](https://arxiv.org/abs/2612.28038v1) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **0.79** |
| 3 | [Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving](https://arxiv.org/abs/2612.29390v1) | 1.00 | 0.80 | 1.00 | 1.00 | 0.80 | **0.78** |
| 4 | [TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models](https://arxiv.org/abs/2612.28716v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.78** |
| 5 | [NuXS: Efficient Execution of Adaptive-Compute MoEs](https://arxiv.org/abs/2612.27681v1) | 1.00 | 0.80 | 1.00 | 0.80 | 0.80 | **0.77** |
| 6 | [Cov-EPLB: Covariance-Aware Expert Parallel Load Balancing](https://arxiv.org/abs/2612.28972v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.74** |
| 7 | [SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts](https://arxiv.org/abs/2612.28051v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.73** |
| 8 | [Composable and Exact Context Parallelism for Million-Token LLM Training](https://arxiv.org/abs/2612.28227v1) | 1.00 | 1.00 | 0.80 | 1.00 | 0.80 | **0.73** |
| 9 | [SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads](https://arxiv.org/abs/2612.28884v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.73** |
| 10 | [FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search](https://arxiv.org/abs/2612.28755v1) | 0.80 | 0.80 | 1.00 | 0.80 | 0.80 | **0.72** |
| 11 | [Graft: Scaling Gaussian Splatting Training through Gradient Factorization](https://arxiv.org/abs/2612.28181v1) | 1.00 | 0.80 | 1.00 | 0.80 | 1.00 | **0.71** |
| 12 | [DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces](https://arxiv.org/abs/2612.28874v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.71** |
| 13 | [Let It Go: Reliable Online Evolution of System Policies with Humans Out of the Loop](https://arxiv.org/abs/2612.28558v1) | 1.00 | 1.00 | 0.80 | 1.00 | 0.80 | **0.71** |
| 14 | [Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs](https://arxiv.org/abs/2612.28028v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 15 | [On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score](https://arxiv.org/abs/2612.28503v1) | 1.00 | 0.80 | 0.80 | 0.80 | 1.00 | **0.70** |
| 16 | [ToolKV: Turning Tool Waits into Scheduling Opportunities for Programmatic Tool-Calling Agents](https://arxiv.org/abs/2612.27994v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 17 | [DeciTrain: Scheduling Decentralized LLM Training with Specialized Decision Models](https://arxiv.org/abs/2612.28692v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 18 | [Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression](https://arxiv.org/abs/2612.27765v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.68** |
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
| 29 | [Generative Verification of Evolving Code States for Early Feedback and RL Rewards](https://arxiv.org/abs/2612.29253v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 30 | [VDRA: Value Dispersion-Guided Rollout Allocation for Segment-level Policy Optimization](https://arxiv.org/abs/2612.28305v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.63** |
| 31 | [IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation](https://arxiv.org/abs/2612.28156v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.63** |
| 32 | [ReelBranch: Reinforcement Learning for Long-Horizon Agentic Video Generation](https://arxiv.org/abs/2612.29305v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 33 | [Count the constraints, not the tests: verifier diversity in reinforcement learning from execution feedback](https://arxiv.org/abs/2612.29096v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.63** |
| 34 | [When Predicting the Environment Hurts Control: Loss Normalization and Target Alignment in Multi-Turn LLM Agents](https://arxiv.org/abs/2612.28456v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.62** |
| 35 | [WAMology: What Matters in World Action Modeling](https://arxiv.org/abs/2612.29375v1) | 0.60 | 0.80 | 1.00 | 0.80 | 0.80 | **0.62** |
| 36 | [When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving](https://arxiv.org/abs/2612.29041v1) | 1.00 | 0.60 | 0.60 | 0.80 | 0.60 | **0.62** |
| 37 | [Agent Concurrency Beyond Paging: Lifecycle-Level Memory Management for Fleets of Claude Code Sessions](https://arxiv.org/abs/2612.27996v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.62** |
| 38 | [Curse of Corpus: Do Models Reason Beyond Counting and Composition?](https://arxiv.org/abs/2612.29403v1) | 0.60 | 0.80 | 0.80 | 0.80 | 0.80 | **0.61** |
| 39 | [CuVerFlo: An Agentic Harness for Generating Formally Verified Rust CUDA Kernels](https://arxiv.org/abs/2612.29125v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.61** |
| 40 | [Harvest Early, Cool Late: Thermal-Aware LLM Co-Serving for Tool-Calling Agents on Fanless Devices](https://arxiv.org/abs/2612.28004v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.61** |
| 41 | [Ageval: Composable and Durable Framework for Evaluating Long-Running Agents](https://arxiv.org/abs/2612.28044v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.61** |
| 42 | [SWELSP: Symbol-Indexed Navigation for Efficient Coding Agents](https://arxiv.org/abs/2612.29124v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.60** |
| 43 | [CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness](https://arxiv.org/abs/2612.29399v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 44 | [SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation](https://arxiv.org/abs/2612.29342v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.59** |
| 45 | [ReAdam: Reformulating Adam for Low-bit Quantization](https://arxiv.org/abs/2612.29311v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.59** |
| 46 | [Beyond Stage Isolation: Cross-Stage Encoder Reuse and I/O--Compute Orchestration for Open-Loop VLA RL Post-Training](https://arxiv.org/abs/2612.28239v1) | 0.80 | 0.60 | 0.40 | 0.60 | 0.60 | **0.58** |
| 47 | [LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding](https://arxiv.org/abs/2612.28261v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.60 | **0.58** |
| 48 | [Building Agentic Inference Platforms: The Case for Storage](https://arxiv.org/abs/2612.29155v1) | 0.80 | 0.40 | 0.40 | 0.60 | 0.80 | **0.58** |
| 49 | [Teach What the Student Can Execute: Executable Privileged Distillation for Multi-Turn Whole-Slide Agents](https://arxiv.org/abs/2612.28253v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 50 | [autonuma_ext: Memory Protection Keys as an Immediate Signal for Extensible NUMA Balancing](https://arxiv.org/abs/2612.28865v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 51 | [Negotiation-Based Attacks on Language Model Agents](https://arxiv.org/abs/2612.29325v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 52 | [Logical Distillation of Transformer Encoders](https://arxiv.org/abs/2612.29214v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 53 | [From Linguistic Information Density to Pretraining Efficiency: Evidence from Chinese-English Parallel Texts](https://arxiv.org/abs/2612.28351v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 54 | [Forging Obstacles into Reasoning via Guided Exploration](https://arxiv.org/abs/2612.27975v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.57** |
| 55 | [ReSoccer: Learning Generalized Humanoid Soccer Skills via Human-in-the-Loop Recursive Improvement](https://arxiv.org/abs/2612.28589v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 56 | [Merge Once, Then Distill: Rethinking When to Use Expert Weights in Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2612.28478v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.57** |
| 57 | [MemDirector: Instance-Conditioned Policy Routing for Adaptive Long-Term Memory Management](https://arxiv.org/abs/2612.29028v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.57** |
| 58 | [Losing Track of Sources: Measuring and Preventing Revocation Errors in Agent Memory Systems](https://arxiv.org/abs/2612.28144v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.56** |
| 59 | [How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use](https://arxiv.org/abs/2612.28037v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 60 | [VERGE-Mem: Counterfactual Policy Learning for Action-Conditioned Memory Intervention](https://arxiv.org/abs/2612.27839v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

自检：`python -m paper_radar digest --day 2026-12-17` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
