# 2026-12-21 · 论文雷达

> 候选 237 篇 · 评分 237 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.OS · 模型：deepseek-chat · 生成于 2026-12-22 08:08

## 今日重点

### 1. [Co-Optimizing Compute and Network for Fast KV Cache Migration Across LLM Agents](https://arxiv.org/abs/2612.34363v1)
`2612.34363` · cs.DC、cs.AI

**综合 0.81**（规则 0.61 / LLM 0.92） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 0.80

> 跨节点KV迁移联合调度发送端计算与网络，TTFT降80%，系统贡献扎实

#### 一句话
Handoff 把 sender 端 GPU 算力纳入 KV cache 迁移调度，逐层选择复用/投影/重算路线，降低跨模型 agent 的 TTFT。

#### 要解决的问题
多 agent LLM 服务中，下游专用模型与上游模型共享长前缀，但参数不同导致 KV cache 无法直接复用，只能重算 prefill。现有迁移方法（如 DroidSpeak 类）只在 receiver 端修复 cache，sender 的 GPU 在迁移期间闲置，而 KV/activation 传输本身又处在迁移关键路径上，receiver 必须等状态就绪才能继续解码。

#### 方法核心
- 逐层路由：每层在四种操作中选一——直接 KV 复用、sender 端投影、receiver 端投影、receiver 全层重算，把 sender 算力变成可调度资源。
- CROSS 求解器：先 profile 出「不安全」的选择，再用实测代价搜索路由分配，产出候选完整执行计划。
- 端到端验证门：每个候选计划在真实实现中跑一遍，用 task-score gate 校验质量，只保留通过验证的计划；最终返回筛选空间内延迟最小的已验证计划。
- 在线阶段：monitor 根据 sender/receiver 负载与带宽映射到已 profile 的 regime，查表分发操作，按输入与资源就绪情况调度计算与通信。

#### 关键结果
- 16 张 A100-80GB、两节点集群，9 个模型对（0.5B–70B），链路 10–400 Gbps。
- 100 Gbps 下，相对 SOTA 方法 TTFT 最多降低 80.7%。
- 21 个 case（7 个模型对 × 3 个数据集）中，绝对 task score 损失最多 2.1%。
- KV projection 权重占用 GPU 显存最多 0.04%。
- 70B 模型对的离线 profiling 约 20 分钟内完成。

#### 为什么值得你关注
跨模型 KV 迁移的瓶颈从「receiver 端怎么修 cache」变成了「sender 算力 + 网络带宽怎么联合调度」，这对多 agent 编排的 serving 系统是直接的 TTFT 优化路径。离线 profile + 在线查表的设计把搜索成本前置，且显存开销极小（0.04%），工程上较易嵌入 vLLM 这类框架。若你的服务里存在同源 fine-tune 的模型族，这套 sender 侧投影的思路可迁移到其他跨模型状态传递场景。

#### 局限与疑点
- 依赖离线 profiling 与端到端验证：每个模型对需约 20 分钟（70B），模型对组合增多时 profile 成本与策略表维护会成为部署负担；摘要未说明模型对数量扩展后的开销。
- 质量保证依赖 task-score gate，但只报告了「最多 2.1% 绝对损失」，未给出各 case 的分布、最差 case 与基线对比细节，也未说明 gate 阈值如何设定。
- 实验限于两节点、同构 A100 集群与 9 个模型对，未涉及异构 GPU、多跳 agent 链（A→B→C）或高并发下的调度竞争；sender 算力被占用后对其自身请求延迟的影响也未在摘要中量化。

**入选理由**：命中方向：LLM 推理与服务(76%)、Agent / 工具调用(48%)；摘要含 3 处量化结果

### 2. [FolioKV: State-Complete Prefix Reuse for Disaggregated Sparse-Attention Serving](https://arxiv.org/abs/2612.34721v1)
`2612.34721` · cs.LG、cs.DC

**综合 0.77**（规则 0.48 / LLM 0.92） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 0.80

> 稀疏注意力分离式服务的前缀复用契约，系统设计扎实、收益明确

#### 一句话
FolioKV 提出「状态完整前缀」契约，让稀疏注意力服务在 indexer 与主 KV 两组状态同时有效时才复用前缀。

#### 要解决的问题
稀疏注意力服务中，主 KV 历史还在，但用于选择历史 token 的 indexer keys 可能已被驱逐，导致引擎无法复用仍持有的前缀、只能重算。现有工作（HiSparse、UlaCache、XPool）分别解决了 KV 下沉、read plan 共享、indexer 常驻 GPU 等问题，但没有回答：在 prefill/decode 分离、会话跨阶段迁移、物理布局变化时，服务端到底必须保留哪些状态、如何按组记账。

#### 方法核心
核心是把「可复用前缀」定义为：在 indexer 与主 KV 两个状态组中，都从位置 0 连续有效，且各自独立记账；前缀终点取任一组最早缺失的位置。围绕这一契约组织请求生命周期（read / retain / relocate / reserve）：
- **SRP**：prefill 阶段按选择结果驱动 read plan 物化，整合已有 read-plan 工作，减少无效读取。
- **BAR**：增量 unpin 时按 backing 类型决定回收优先级，避免把仍被 indexer 依赖的主 KV 页先回收。
- **OMS**：decode 端按历史位置分片 indexer 状态，用 owner-mapped 紧凑布局，替代每卡复制全量 indexer。
- **PDA**：按 domain（双池）分别分配与计数，修正「物理布局已分片、但准入仍按全局名字计数」导致的错误拒绝。

#### 关键结果
GLM-5.3，两个八卡 H20 节点（prefill/decode 各一），对比调优后的 vLLM/HiSparse 基线：
- 冷启动 1M-token TTFT 降低 44.1–44.6%（主要来自 SRP）；四会话 wall time 降低 75.3–75.4%（主要来自 BAR）。
- 11 个 512K 请求在 20 GiB device-KV 预算下 makespan 降低 21.7%，基线拒绝第 11 个请求；24–28 GiB 下两者都能接纳全部 11 个时差距收窄到 5.1–5.4%。
- 20 GiB 下 12 请求两种顺序均快 16.3–16.5%。
- 收益有边界：冷启动 TTFT 交叉点在 256K–384K 之间，64–192K 反而慢 2.7–6.3%；16 请求 256K 完成型负载在一种顺序下慢 13.0%。
- 预注册 wave-2 质量筛查（286 cases / 294 rows，含 240 个改编 RULER case）在 ±0.05 内等价，作者明确声明这不是官方 benchmark 分数，也不是无损精度证明。

#### 为什么值得你关注
这是把「稀疏注意力的 indexer 状态」当作一等公民来管理的工作，直接对应 PD 分离 + 长上下文场景下的显存预算与准入控制问题：OMS 的紧凑分片 indexer 和 PDA 的分域记账，对 decode 端显存占用和可部署并发度有实际影响。BAR 揭示的「回收顺序决定能否复用」也提示，KV 管理策略本身可以成为 TTFT 的主要杠杆，而不只是容量问题。

#### 局限与疑点
- 实验规模有限：单模型（GLM-5.3）、单硬件配置（2×8 H20）、单作者，且基线包含大量双方共用的 PD 兼容性修复，FolioKV 的净增益与这些修复的耦合程度不完全清晰。
- 收益不单调：64–192K 冷启动更慢、256K 完成型负载慢 13.0%，说明机制在短前缀/高并发下可能引入额外开销，适用边界需要按负载判断。
- 质量验证是自建的 294 行筛查而非官方 benchmark，作者自己也声明不能作为无损精度证明；与 UlaCache、XPool、IndexServe 等相邻工作的定量对比在摘要中未给出。

**入选理由**：命中方向：LLM 推理与服务(100%)；摘要含 14 处量化结果

### 3. [ZipBack: Agentic LLM Serving with Lossless KV Compression and Write-Back](https://arxiv.org/abs/2612.34404v1)
`2612.34404` · cs.DC、cs.AR

**综合 0.74**（规则 0.49 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 1.00

> 主机KV层无损压缩+写回策略，缓解agent场景主机内存瓶颈

#### 一句话
ZipBack 把无损 KV 压缩嵌入 write-back 主机内存层，用固定长度编码在 GPU 空闲期压缩，以更少主机内存满足 SLO。

#### 要解决的问题
Agentic 场景下每次调用都重发增长的历史，serving 引擎靠主机内存保留 KV 以避免重算。但主机内存相对 GPU 显存不再同步增长且价格上升，还要与 LoRA adapter、offloaded experts 等共享。现有引擎默认的 write-through 让主机层成为 GPU 层的 inclusive 副本，只有超出 GPU KV pool 的那部分主机内存才真正增加有效容量，因此更早跌入 recompute regime。

#### 方法核心
- 区分两种 regime：recompute regime 下活跃会话工作集超过 GPU+主机总容量，重算主导性能崩塌；reuse regime 下工作集放得下，只剩 store/load 开销。write-through 因 inclusive 特性缩小了有效容量。
- ZipBack 基于 write-back（只存被驱逐的 KV），把无损压缩集成进写回路径，压缩/解压都在 GPU 上完成，使用固定长度编码。
- 压缩放在每次驱逐时的 GPU 空闲时间做，并对解压占用的 GPU 资源设上界，避免压缩拖慢前向。
- 固定大小 slot 让主机层能容纳 1.4x 的 token 数，同时 store/load 仍快于原生 SGLang。

#### 关键结果
在 2×RTX A5000（24GB）、Qwen3-14B-AWQ、TP 2、LMCache SWE-bench trace（665 sessions、23,356 turns）、1000 requests 的设置下：ZipBack 达到 SLO（TTFT ≤ 30s、TPOT ≤ 100ms）所需主机内存比 write-through 少 2–2.9x；reuse regime 下吞吐匹配或超过 write-back；主机层可存 1.4x token；store/load 快于原生 SGLang。摘要未给出与 write-back 在 recompute regime 下的具体内存节省数字。

#### 为什么值得你关注
主机内存正成为 agentic serving 的稀缺资源（DGX B300 上 2TB 主机内存对应 2.3TB HBM），把压缩做进 KV 分层存储直接降低单机可部署的会话数上限与内存成本。固定长度编码 + 空闲期压缩的思路对 KV 分层、offload 路径设计有可迁移性，且以约 800 行 Python/Triton 作为 HiCache 的 drop-in 替换，工程落地门槛低。

#### 局限与疑点
- 实验规模小：仅 2 张 24GB A5000、单模型 Qwen3-14B-AWQ、单一 SWE-bench trace，未验证更大模型、更长上下文或高并发下的表现。
- 压缩比与压缩算法细节在摘要中未说明，1.4x token 容量提升是否依赖特定数据分布（agentic 代码上下文）存疑。
- 对比基线只有 HiCache 的 WT/WB 与 GPU-only，未与其它 KV 压缩或 offload 方案比较；SLO 阈值直接沿用 Mooncake，是否适配该 trace 未讨论。

**入选理由**：命中方向：LLM 推理与服务(100%)、Agent / 工具调用(16%)

### 4. [StarInfer: Pooling Memory at Rack Scale for Inference in Large Scale-Up Domains](https://arxiv.org/abs/2612.35240v1)
`2612.35240` · cs.DC

**综合 0.74**（规则 0.55 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.60 · 影响力 1.00 · 清晰度 0.80

> 机架级内存池化与去重推理引擎，思路新但实验细节未给出

#### 一句话
StarInfer 在 rack-scale scale-up 域内跨 replica 池化并去重权重与 KV cache，用带宽换显存。

#### 要解决的问题
现有推理引擎把每个 replica 当作独立个体：各自存一份完整权重和 KV cache，彼此不感知，导致同一 rack 内大量重复状态占用 HBM，而 scale-up 互联带宽基本闲置。同时引擎缺少对域内并发通信的管理（优先级、head-of-line blocking），跨 replica 取状态会干扰本 replica 的正常服务。作者的核心论点是：GPU 间带宽增速已远超 HBM 容量增速，且最大模型也只占 rack 的一小部分，因此应主动在 rack 尺度做内存池化。

#### 方法核心
- **跨 replica 状态获取与去重**：replica 不再各自持有全部状态，可从 peer GPU（乃至其 host memory）拉取缺失的 KV 与权重；prefix 复用判定需跨 replica 感知，且 hybrid attention 要求 KV 与 resume 位置的 checkpoint 同时可用，二者可能分处不同 replica。
- **deadline-aware chunking**：把并发传输切块交错，按流量就绪时间与 deadline 调度，减少跨 replica 取数对本 replica 服务的干扰、压低尾延迟。
- **prefill replica 权重分片驻留**：不同 prefill replica 只保留模型权重的不同子集，缺失层从其他 replica 拉取，进一步压缩权重副本。
- **replica-aware eviction**：淘汰决策考虑 peer 上是否已有副本，避免驱逐唯一可复用 prefix；用有界请求历史 + 反向索引只重算受影响候选的分数，避免全量重打分。元数据目录每条 80 字节，相对其描述的数百 KB 状态开销可忽略。

#### 关键结果
在 GB200 NVL16 与 GB300 NVL72 两个 rack 上，服务 DeepSeek-V3.2、GLM-5.3、Kimi K3、Qwen3.8 的多 replica：长文档问答上峰值吞吐达最佳 host-memory offloading 基线的最高 6.5x，agentic coding trace 上最高 3.5x。摘要未给出延迟、显存占用绝对值等其余量化结果。

#### 为什么值得你关注
这是把「scale-up 带宽 > HBM 容量」这一硬件趋势直接转化为系统设计的典型案例：显存不再按 replica 静态切分，而是按 rack 池化，等价于用 NVLink 换有效 KV cache 容量和 batch size，对长上下文与高 prefix 复用场景的吞吐/成本影响直接。权重分片驻留 + 跨 replica 拉层，也为「单 rack 放多个大模型 replica」的部署形态提供了新路径，且与 Wide-EP、PP 等并行策略形成可对比的替代方案。

#### 局限与疑点
- 基线仅为 host-memory offloading 类系统，摘要未说明是否与 Wide-EP/PP 等替代部署做了同口径对比（正文提到有该实验，但摘要未给数字），6.5x/3.5x 的参照系偏窄。
- 收益高度依赖 workload 的 prefix 复用率与跨 replica 状态重叠度；对低复用、短请求场景，跨 replica 取数的通信开销可能反噬，摘要未给出这类负向边界。
- 实现规模达 69.9k 行 C++20/CUDA，且依赖 NVL16/NVL72 这类特定互联拓扑与 Grace NUMA host pool，可迁移性与工程复现成本存疑；摘要也未报告故障容错与传输失败时的性能退化。

**入选理由**：命中方向：LLM 推理与服务(100%)、Agent / 工具调用(44%)

### 5. [AgentENV: Scaling Execution Environments for AI Agents](https://arxiv.org/abs/2612.35218v1)
`2612.35218` · cs.DC、cs.OS

**综合 0.72**（规则 0.44 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 1.00 · 清晰度 0.80

> 微VM沙箱状态弹性，快照与恢复大幅加速，直接服务Agent推理基础设施

#### 一句话
AgentENV 用微虚拟机沙箱实现「状态弹性」，把逻辑环境状态与物理资源解耦，支撑大规模 agent rollout。

#### 要解决的问题
Agent 工作流在运行时才构造，环境状态（文件、进程、内存）跨工具调用持续演化，且资源需求在轻量检查、编译、测试、等待模型响应之间剧烈波动。传统 serverless 以「一次调用 = 一个资源分配/回收单元」为前提，环境生命周期与资源需求不再对齐，平台只能二选一：长期保留闲置资源，或承担昂贵的状态迁移开销。

#### 方法核心
- **统一增量状态表示**：磁盘与内存状态共用一套分层结构，每个沙箱有私有可写 upper 层，只继承不可变层；checkpoint 只保存 VM 上下文、脏内存页和磁盘修改，而非整镜像。
- **按需拉取而非全量下载**：沙箱可在完整磁盘/内存镜像尚未落地时启动执行，缺失数据通过 prefetch、后台拉取和前台 I/O 优先级调度补齐，不可变层在节点内跨沙箱缓存共享。
- **资源随需求伸缩**：执行中回收空闲与冷 guest 内存，并允许上层平台在长时间不活跃时暂停沙箱，把容量让给其他 rollout。
- **工程细节**：所有 ublk 设备集中在一个 daemon 用 io_uring 驱动、合并同一 artifact 的并发请求；恢复时用独立 Linux network namespace + veth 映射同一 guest IP，避免地址冲突；Firecracker 与 network namespace 用 warm pool 预热。

#### 关键结果
- 并发 snapshot 加速最高 14.3×；远程恢复及后续执行加速最高 9.16×。
- 固定内存预算下，真实 agent trajectory 的峰值 rollout 吞吐提升 8.2–42.0×，吞吐与 Docker 持平但提供 microVM 隔离。
- 已在 Moonshot AI 生产部署，服务 Kimi K3 / K3.1 训练的千万级 rollout，沙箱启动 sub-second，生产环境内存 overcommit 超过 6×。
- 工作负载刻画基于 14 天全集群生命周期遥测 + 分层 per-sandbox 采样；worker 节点为 192 CPU / 768 GiB / 100 Gbps，单沙箱中位数 2 vCPU、8 GiB 内存。

#### 为什么值得你关注
Agentic RL 的瓶颈正在从 GPU 转向「环境供给」：每个 rollout 都要一个可变、隔离、可快照的环境，而创建突发可达均值的近两个数量级。AgentENV 把内存 overcommit 做到 6× 以上、启动压到亚秒级，直接决定了单节点能并行多少条 trajectory，也就决定了 RL 采样的有效吞吐与单位成本。其「只存增量、按需取数、按活跃度回收」的思路对任何需要持久可变状态的沙箱化推理/训练基础设施都可迁移。

#### 局限与疑点
- 吞吐对比的基线是「现有 agent sandbox 平台」和 Docker，但摘要未说明具体基线系统、硬件配置与 trajectory 分布，8.2–42.0× 的区间跨度极大，说明收益高度依赖工作负载形态，泛化性存疑。
- 调度器描述为「过滤不可用/过载节点后 round-robin」，未见对状态局部性（缓存命中、镜像共享）的调度优化，高密度场景下跨节点恢复的远程 I/O 成本可能被低估。
- 生产数据来自单一部署（Moonshot AI，以 coding/terminal/tool-use 为主），且部分存储架构已被 DSec 采用，与 DSec 的能力边界和差异在摘要中未量化；对非代码类、状态变更更密集的 agent 负载是否同样成立缺少证据。

**入选理由**：命中方向：LLM 推理与服务(32%)、Agent / 工具调用(32%)

## 也值得关注

- **[0.70] [Fast and Accurate 2:4 Pruning with Per-Block Column Permutations](https://arxiv.org/abs/2612.33774v1)** — 分块列置换2:4剪枝配定制稀疏内核，精度接近非结构化剪枝
- **[0.68] [Speculative Decoding Already Knows Where Your Model Is Unsure](https://arxiv.org/abs/2612.35041v1)** — 复用投机解码接受率做不确定性估计，零成本且实验充分
- **[0.67] [Where Does Capability Go? Decomposing the Cost of Compressing LLMs into Recurrent-Depth Students](https://arxiv.org/abs/2612.34239v1)** — 系统拆解循环深度压缩的能力损失来源，消融严谨，对压缩架构有指导
- **[0.67] [Mixture of Components (MoC): Composable Models and Efficient Serving for Long-Horizon Physical AI Inference](https://arxiv.org/abs/2612.35034v1)** — 共享骨干+专用动作头的模块化模型与组件感知调度服务
- **[0.66] [LoopSync: Kinematics-Aligned Retrieval and Zero-Leakage KV Attention for Persistent Video World Models](https://arxiv.org/abs/2612.35269v1)** — 视频世界模型KV记忆与注意力修正，含FlashAttention实现与显存收益
- **[0.65] [Weight-Space Programming Doesn't Replace Thinking, But It Can Decide When to Think: Steerable Activation Nudge Decoding](https://arxiv.org/abs/2612.35187v1)** — 免训练激活引导解码，按需触发推理，显著省token
- **[0.64] [A GPU Sparse LU Solver for Small Sparse Matrices](https://arxiv.org/abs/2612.34057v1)** — GPU小稀疏矩阵LU求解器，批处理带宽利用率大幅提升
- **[0.63] [Post-Training Loops Work in Hybrid LLMs](https://arxiv.org/abs/2612.35102v1)** — 后训练即可让混合模型循环中间层，省token且KV不增，工程价值高
- **[0.63] [RepeatMem: Scope-Aware Retrieval for Scope-Complete Queries in Long-Horizon Agent Memory](https://arxiv.org/abs/2612.34253v1)** — 长程智能体记忆的范围感知检索模块，兼顾覆盖与成本
- **[0.62] [NullSlot: Open-World Modular LLMs with Hot-Swappable Parametric Extensions](https://arxiv.org/abs/2612.34879v1)** — 前缀冻结MoE加可热插拔技能适配器，免检索免重训实现技能增删与回退，工程价值明确
- **[0.62] [Laminar Latent Diffusion](https://arxiv.org/abs/2612.34917v1)** — 无超参变分框架消除潜空间坍缩，蒸馏扩散吞吐大幅领先，对生成式推理系统有潜在影响
- **[0.62] [Flexible Reveal-Orders for Reinforcement Learning of Masked Diffusion Language Models](https://arxiv.org/abs/2612.35007v1)** — 统一揭示顺序分布视角，改进掩码扩散模型RL训练目标

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [Co-Optimizing Compute and Network for Fast KV Cache Migration Across LLM Agents](https://arxiv.org/abs/2612.34363v1) | 1.00 | 0.80 | 1.00 | 1.00 | 0.80 | **0.81** |
| 2 | [FolioKV: State-Complete Prefix Reuse for Disaggregated Sparse-Attention Serving](https://arxiv.org/abs/2612.34721v1) | 1.00 | 0.80 | 1.00 | 1.00 | 0.80 | **0.77** |
| 3 | [ZipBack: Agentic LLM Serving with Lossless KV Compression and Write-Back](https://arxiv.org/abs/2612.34404v1) | 1.00 | 0.80 | 0.80 | 0.80 | 1.00 | **0.74** |
| 4 | [StarInfer: Pooling Memory at Rack Scale for Inference in Large Scale-Up Domains](https://arxiv.org/abs/2612.35240v1) | 1.00 | 0.80 | 0.60 | 1.00 | 0.80 | **0.74** |
| 5 | [AgentENV: Scaling Execution Environments for AI Agents](https://arxiv.org/abs/2612.35218v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.72** |
| 6 | [Fast and Accurate 2:4 Pruning with Per-Block Column Permutations](https://arxiv.org/abs/2612.33774v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 7 | [Speculative Decoding Already Knows Where Your Model Is Unsure](https://arxiv.org/abs/2612.35041v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 8 | [Where Does Capability Go? Decomposing the Cost of Compressing LLMs into Recurrent-Depth Students](https://arxiv.org/abs/2612.34239v1) | 0.80 | 0.80 | 1.00 | 0.80 | 0.80 | **0.67** |
| 9 | [Mixture of Components (MoC): Composable Models and Efficient Serving for Long-Horizon Physical AI Inference](https://arxiv.org/abs/2612.35034v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.67** |
| 10 | [LoopSync: Kinematics-Aligned Retrieval and Zero-Leakage KV Attention for Persistent Video World Models](https://arxiv.org/abs/2612.35269v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 11 | [Weight-Space Programming Doesn't Replace Thinking, But It Can Decide When to Think: Steerable Activation Nudge Decoding](https://arxiv.org/abs/2612.35187v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 12 | [A GPU Sparse LU Solver for Small Sparse Matrices](https://arxiv.org/abs/2612.34057v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 13 | [Post-Training Loops Work in Hybrid LLMs](https://arxiv.org/abs/2612.35102v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 14 | [RepeatMem: Scope-Aware Retrieval for Scope-Complete Queries in Long-Horizon Agent Memory](https://arxiv.org/abs/2612.34253v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.63** |
| 15 | [NullSlot: Open-World Modular LLMs with Hot-Swappable Parametric Extensions](https://arxiv.org/abs/2612.34879v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.62** |
| 16 | [Laminar Latent Diffusion](https://arxiv.org/abs/2612.34917v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.60 | **0.62** |
| 17 | [Flexible Reveal-Orders for Reinforcement Learning of Masked Diffusion Language Models](https://arxiv.org/abs/2612.35007v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.62** |
| 18 | [Rashomon Recall: What Makes a Memory System Win, Architecture or Benchmark?](https://arxiv.org/abs/2612.34986v1) | 0.60 | 0.60 | 1.00 | 0.60 | 0.80 | **0.61** |
| 19 | [Self-Reinforcing Safety Failures in LLM Agents: When Models Confirm Themselves](https://arxiv.org/abs/2612.33934v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.61** |
| 20 | [Tunnel-Taught: Mirroring Frontier Rankings in a Wind Tunnel, Then Matching Them for $5.82](https://arxiv.org/abs/2612.35076v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.60** |
| 21 | [Language-Reasoning JEPA: A Latent World Model for Planning over Language](https://arxiv.org/abs/2612.35332v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 22 | [On the Interaction of Tokens in a Dynamic Field](https://arxiv.org/abs/2612.34778v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.60 | **0.59** |
| 23 | [PAP-ACE: Intra-Round Early Stopping for Token-Efficient Reasoning in Search Agents](https://arxiv.org/abs/2612.35059v1) | 0.80 | 0.60 | 0.60 | 0.80 | 0.80 | **0.59** |
| 24 | [Motivated Chain-of-Thought and Reduced Scrutiny in LLM Judges](https://arxiv.org/abs/2612.33793v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 25 | [How Inference Changes LLMs from Black Box to White Box: Unified-Memory Prototyping, Zero-Patch vLLM and SGLang Plug-ins, and Cross-Engine Equivalence](https://arxiv.org/abs/2612.33896v1) | 0.80 | 0.60 | 0.40 | 0.60 | 0.60 | **0.58** |
| 26 | [Emergent Communication Topologies from Local Reasoning Refinements in Multi-Agent Systems](https://arxiv.org/abs/2612.34994v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 27 | [C-PCP: Correlation-Aware Proportional Critical Path Scheduling for Input-Sensitive Serverless Workflows](https://arxiv.org/abs/2612.34132v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.57** |
| 28 | [Reinforcing Memory-Based Search Agents via Retained-State Credit Assignment](https://arxiv.org/abs/2612.34425v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.57** |
| 29 | [Hierarchical Adaptive Token Offloading for Device-Edge Collaborative LLM Inference with Speculative Decoding](https://arxiv.org/abs/2612.34111v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.60 | **0.57** |
| 30 | [ORACLE: Offline Reinforcement Learning for Agentic RAG with Cost-Aware Lyapunov Control in Education](https://arxiv.org/abs/2612.34804v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.60 | **0.57** |
| 31 | [BalPRM: Balanced Multi-Domain Adaptation of Process Reward Models](https://arxiv.org/abs/2612.34913v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 32 | [T-MEM: Version-Aware Evidence Retrieval for Long-Term LLM Agent Memory](https://arxiv.org/abs/2612.34037v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 33 | [ThreadAtlas: A Provenance-Preserving Knowledge Graph Framework for Retrieval-Augmented Generation](https://arxiv.org/abs/2612.33760v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 34 | [KiroLean: Lean-Checked Contracts for Context, Memory, and Tool Use in Agent Harnesses](https://arxiv.org/abs/2612.33911v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.56** |
| 35 | [Which Memories Are Worth Consolidating? Selective Memory Consolidation for Language Model Agents](https://arxiv.org/abs/2612.33999v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 36 | [SAMPO: A Self-Adaptive Reasoning Framework for UIE via Masked Preference Optimization](https://arxiv.org/abs/2612.34791v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.55** |
| 37 | [Reasoning as Alibi: Introspective Blindness and Observer Collapse in Emergent AI Defeat Devices](https://arxiv.org/abs/2612.34295v1) | 0.40 | 0.80 | 0.80 | 0.60 | 0.60 | **0.54** |
| 38 | [Paradigm Bias in Code Generation: Diagnosing and Mitigating the Iterative-Recursive Asymmetry in LLMs with LRLBench](https://arxiv.org/abs/2612.34275v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.53** |
| 39 | [Back to the Roots? Rethinking Multilingual LLMs through Foundational Learner Vocabulary](https://arxiv.org/abs/2612.33806v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.53** |
| 40 | [ImmunoGraphBench: A Large-Scale Context Graph Benchmark for Biomedical Graph Reasoning](https://arxiv.org/abs/2612.34946v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.52** |
| 41 | [XPFN: Learning Zero-Shot Tabular Prediction and Explanation from Prior-Sampled Response Functions](https://arxiv.org/abs/2612.34571v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.52** |
| 42 | [LiveGeneBench: Evaluating Autonomous AI Agents on Prospective Human Genetic Discovery and Mechanistic Translation](https://arxiv.org/abs/2612.34691v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 43 | [CoCoTab: Learning Column Correlations to Fine-Tune Tabular Foundation Models for Insurance Classification](https://arxiv.org/abs/2612.34981v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 44 | [When Context Matters: Addressing Contextual Heterogeneity in Time Series Classification](https://arxiv.org/abs/2612.34192v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 45 | [StateVLA: Persistent 3D State Learning for Geometry-Grounded Vision-Language-Action Models](https://arxiv.org/abs/2612.34336v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.49** |
| 46 | [SOLM: Self-Organizing Lattice Memory for LLM Agents](https://arxiv.org/abs/2612.34169v1) | 0.40 | 0.60 | 0.40 | 0.40 | 0.60 | **0.49** |
| 47 | [Agentic MLLM-Centric Video Generation Operating System (Agentic Video OS): Unified Cognitive Orchestration, Composite Hidden State Trajectories, and Decoupled Projection Rendering](https://arxiv.org/abs/2612.33823v1) | 0.60 | 0.60 | 0.40 | 0.40 | 0.40 | **0.48** |
| 48 | [Spiking Integrated Diffusion Distillation with Memory Consolidation Enhancement](https://arxiv.org/abs/2612.33929v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.48** |
| 49 | [Existential Risk Misalignment in AI Delegation: Inference Failures, Communication Gaps, and Competitive Incentives](https://arxiv.org/abs/2612.33857v1) | 0.20 | 0.60 | 0.60 | 0.40 | 0.80 | **0.46** |
| 50 | [Specializing Language Models for EPANET Coding through Synthetic Data Generation and Fine-Tuning](https://arxiv.org/abs/2612.34530v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.80 | **0.46** |
| 51 | [Safe Policy Improvement From Abstracted Observations: Reliable Offline Reinforcement Learning at Scale](https://arxiv.org/abs/2612.34767v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.46** |
| 52 | [STR-Bamba: A Hybrid Encoder-Decoder Foundation Model Unifying Molecular String Representations](https://arxiv.org/abs/2612.35090v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.46** |
| 53 | [DG-HCA: Dual-Granularity Hierarchical Credit Assignment for Generative Recommendation](https://arxiv.org/abs/2612.34367v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.46** |
| 54 | [SpaCE-Eval: A Benchmark for Real-World Multi-Modal Reasoning](https://arxiv.org/abs/2612.33932v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.45** |
| 55 | [Scaling SDN Control Planes with Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2612.34458v1) | 0.40 | 0.40 | 0.40 | 0.40 | 0.60 | **0.45** |
| 56 | [SyntDiaLLM: Syntax-aware Continual Pre-training for Dialects of English](https://arxiv.org/abs/2612.33838v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.44** |
| 57 | [DriveCache: On-Board Compute Caching for Scalable Vehicular Edge Computing Networks](https://arxiv.org/abs/2612.34149v1) | 0.40 | 0.40 | 0.40 | 0.40 | 0.60 | **0.40** |
| 58 | [Improving MiniCPM5-1B Reasoning with Dual-Track Distillation, Tiny Giant, and Mosaic Decode](https://arxiv.org/abs/2612.33985v1) | 0.40 | 0.40 | 0.40 | 0.20 | 0.40 | **0.39** |
| 59 | [DRL-Powered OpenCAPWAP for Self-Healing SDWN Coverage](https://arxiv.org/abs/2612.34461v1) | 0.20 | 0.40 | 0.60 | 0.20 | 0.60 | **0.39** |
| 60 | [Physics Inspired Spatiotemporal Graph Forecasting of Monthly NO2 Across European Monitoring Stations](https://arxiv.org/abs/2612.34496v1) | 0.20 | 0.40 | 0.60 | 0.20 | 0.60 | **0.38** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

本次生成 LLM 用量：13 次调用 · 输入 35481 tokens · 输出 7145 tokens · 缓存命中 0 次。

自检：`python -m paper_radar digest --day 2026-12-21` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
