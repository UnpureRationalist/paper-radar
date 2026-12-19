# 2026-12-16 · 论文雷达

> 候选 225 篇 · 评分 225 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.DB, cs.OS · 模型：deepseek-chat · 生成于 2026-12-19 08:18

## 今日重点

### 1. [Hybrid Inference: Serving LLMs on Local GPUs with SLO-Aware Remote Offloading](https://arxiv.org/abs/2612.26123v1)
`2612.26123` · cs.DC

**综合 0.81**（规则 0.52 / LLM 0.96） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 1.00

> SLO感知混合推理路由器，本地GPU饱和时按需卸载到远端。

#### 一句话
提出 hybrid inference 问题，用 SLO 感知路由器 Nimbus 决定何时把请求 offload 到远端，兼顾延迟与成本。

#### 要解决的问题
本地 GPU 服务 LLM 时，流量突发会让固定资源成为瓶颈，排队延迟和 tail latency 飙升，导致 SLO 违约；而为了应对偶发峰值而多配硬件，又会在平时大量闲置。现有做法（如 spillover 式的 Eager offload）在本地引擎无法立即开始处理时就外溢，但缺少对「何时、哪些请求该 offload」的系统化决策，容易付出不必要的远端成本。

#### 方法核心
把问题形式化为：在满足延迟 SLO 的前提下，最小化远端成本，并证明该问题是 NP-hard。核心机制是 Certified Commitment 策略：
- 用经过校准的本地引擎 timing model 预测每个请求在本地和远端的完成时间，并随运行时状态实时更新。
- 只在预测「本地无法按时完成」时才 offload，从而尽量让本地硬件保持饱和。
- 对比两个 strawman：Eager（本地不能立即开始就 offload）和 Lazy（等到远端仍能满足 SLO 的最后一刻才 offload）。
- 工程上提供 library 与 server 两种形态，可作为 gateway 与本地引擎之间的 proxy 嵌入现有 serving stack。

#### 关键结果
在 datacenter 部署（H100 上 SGLang 跑 Qwen3.6-35B-A3B）回放 coding trace 时：相比全部本地服务，SLO 违约率从 50.3% 降到 0.23%；相比全部 offload，远端成本降低 87.3%；相比 Eager，远端成本降低 55.3%，SLO 违约少 5.4 倍（1.27% → 0.23%）。线上生产系统集成后 SLO 违约减少 7.5 倍，端到端 coding 任务完成快 2.1 倍，仅 offload 约 2% 的请求。评估覆盖三种模型、三类 GPU（H100/H200/DGX Spark）和两种引擎（SGLang/llama.cpp）。

#### 为什么值得你关注
这是把 cloud bursting 思路引入 LLM serving 的 router 层工作，直接影响「本地 + 远端」混合部署的成本结构：本地资源利用率被推到接近饱和，远端只承担真正溢出的部分。对自建推理的团队，它给出了一种不靠加卡、而靠调度决策来满足 SLO 的路径；timing model + 在线状态更新的设计也可迁移到其他需要预测排队/完成时间的调度场景。

#### 局限与疑点
- 核心收益依赖 calibrated timing model 的预测精度，但摘要与节选未说明校准方式、误差范围及模型漂移时的退化行为，这是整个方案最脆弱的假设。
- 实验以 trace 回放为主，线上结果只给出「7.5x 违约减少 / 2.1x 任务加速 / ~2% offload」的聚合数字，缺少负载分布、SLO 阈值设定和远端 provider 延迟波动的细节。
- 与 Eager/Lazy 的对比是自建 strawman，未与已有的排队/准入控制或 autoscaling 方案比较；NP-hard 结论也只说明问题难度，不构成方法优越性的证据。

**入选理由**：命中方向：LLM 推理与服务(100%)；摘要含 8 处量化结果

### 2. [CP-KV Sharding: Breaking the KV Capacity Wall in Context Parallelism for Long-Context LLM Serving](https://arxiv.org/abs/2612.26616v2)
`2612.26616` · cs.DC

**综合 0.79**（规则 0.69 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> CP下KV分片消除三层冗余，支持MLA/DSA/MTP长上下文服务。

#### 一句话
把 CP 下的持久 KV cache 从「按层切」改为「按 token 块条带化切分」，消除 HBM/HiCache/P->D 三层冗余。

#### 要解决的问题
Context Parallelism 把 query 切到各 rank 以避免 DSA Indexer 的 O(S²) 重复打分，但每个 rank 仍需看到完整 KV 历史，于是原生 CP 在所有 rank 上复制整份持久 KV cache。这种 N_cp 倍冗余在 GPU HBM（L1）、Host HiCache（L2）和 Prefill-to-Decode 传输三层级联放大，直接压缩了可承载的逻辑 token 容量。已有的 decode 向序列切分和 SGLang Layer-Split 方案要么缺少全局视角的 DSA prefill 预取，要么按层广播整层 KV pool（与序列长度无关），且与 PP、HiCache+MTP 组合受限。

#### 方法核心
核心不变量：调度器、radix prefix tree、KV 生命周期管理看到的逻辑页寻址完全不变，只把物理存储、host offload 和 PD 传输按 CP rank 切分。

- **无共识块条带化（B=16）**：把逻辑 token page 按固定块大小确定性条带化到各 rank，同时切分 MLA latent KV、DSA index_k 和 MTP draft state，不改 radix tree 和全局 layer index。
- **读路径**：rank-regularized zero-permute 组装 + 动态 scratch + 双流 layer-ahead 预取，使 intra-CP 通信量正比于活跃 prefix 长度而非总池容量，并把 AllGather 延迟藏在 NVLink 计算后面（摘要称可覆盖到 128K）。
- **正交折叠**：因为切分维度是页而非层，Host HiCache 可自动按 1/N_cp 折叠，P->D 传输对齐本地所有权，且原生兼容 PP 与 HiCache+MTP。

#### 关键结果
- HBM 容量扩展 6.68x（TP8+CP8）、3.30x（TP4xPP2+CP4，仅容量验证）；CP4 下名义 L1+L2 容量翻四倍。
- 256K–512K NIAH：L1 TTFT 降低 2.28–2.43x，L2 TTFT 最高降低 42.3%（对比 Layer-Split），所有 cold miss 场景均优于 Layer-Split。
- 多轮会话：SLA 并发提升 3.5x，峰值输出吞吐提升 2.14x（98.66% warm hit rate），基线为全 CP 的 P->D Native+HiCache。
- 摘要未给出端到端 PP 延迟数据（作者明确留作 future work）。

#### 为什么值得你关注
长上下文 MoE+MLA+DSA 服务里，CP 的算力收益一直被 KV 容量墙抵消，这篇把「切分维度选在页而非层」这个正交性做透了，直接换来 HBM 和 host DRAM 的成倍逻辑容量，对 128K–1M 场景的并发准入和 TTFT 都是实打实的成本项。更关键的是它不改 radix tree 和 layer index，意味着可以低成本接入现有 SGLang 类引擎，并与 PP、HiCache、MTP 叠加，迁移性比 Layer-Split 好。如果你在做 PD 分离 + 分层 prefix cache 的部署，这套折叠思路值得直接对照自己的 KV 布局。

#### 局限与疑点
- 实验集中在单一模型（GLM-5.3 FP8）和两个企业集群，缺少与其他 CP KV 切分方案的横向对比，Layer-Split 基线本身也被作者指出缺少 PP 和 HiCache+MTP 支持，对比公平性存疑。
- PP 组合只做了容量验证，端到端 PP 延迟未测；AllGather 隐藏到 128K 的结论在更长上下文（512K+）下是否成立，摘要未给证据。
- 多轮吞吐提升依赖 98.66% 的 warm hit rate，属于高缓存命中场景，cold miss 主导的负载下收益可能明显缩水；条带化 B=16 的消融细节在正文节选中未展开。

**入选理由**：命中方向：LLM 推理与服务(100%)、LLM 训练系统(92%)；摘要含 12 处量化结果

### 3. [RetroInferV2: A Faster and More Accurate Sparse Attention Engine via Second-Order Estimation and GPU-Centric Fused Execution](https://arxiv.org/abs/2612.25912v1)
`2612.25912` · cs.DC

**综合 0.78**（规则 0.73 / LLM 0.80） · 相关性 1.00 · 新颖性 0.60 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 稀疏注意力引擎升级：二阶估计提升精度，GPU融合执行加速缓存与注意力。

#### 一句话
RetroInferV2 用二阶注意力估计修正误差，并把缓存管理与稀疏注意力融合到 GPU 侧执行。

#### 要解决的问题
长上下文解码受 KV cache 容量与显存带宽双重制约，稀疏注意力是主要出路。RetroInfer（V1）用聚类质心做一阶估计，但只给出注意力质量的下界、忽略簇内 key 的离散度，系统性低估高方差簇；同时 LRU 缓存控制放在 CPU 侧，每层都要 CPU-GPU 往返传 cluster ID 与 block index，既拖慢轻负载场景，也阻断全路径 CUDA Graph 捕获；此外先 gather 到连续 Execution Buffer 再算注意力，多出一轮 HBM 读写。

#### 方法核心
保留 V1 的 Wave Index、三区划分与 CPU-GPU 分层内存布局，重做「选完之后」的流水线：

- **二阶估计**：对一阶估计的残差做 Taylor 展开分析，用簇内对角 key 方差做二阶修正，Meta Index 里多存一份方差即可，不需要额外取 token。
- **GPU 侧 CLOCK 缓存管理**：把 Cluster Mapping Table 和缓存控制逻辑搬到 GPU，用并行 CLOCK kernel 解析 retrieval zone 的 hit/miss，消除 host round-trip，并使全路径 CUDA Graph 捕获成为可能。
- **融合稀疏注意力 kernel**：去掉中间 Execution Buffer，单个 kernel 直接流式读取 steady tokens、方差修正后的估计元数据、GPU cache hits 与 CPU miss blocks，同时把 miss block 写入 GPU Block Cache，省掉一轮 HBM 读写。

#### 关键结果
- 与 full attention 的精度差距：RULER 上缩小超过 30%，LongBench 上缩小 80%。
- GPU 侧 CLOCK kernel 使缓存管理加速最高 7.3x；融合稀疏注意力 kernel 使注意力延迟降低最高 81.7%。
- 峰值吞吐比 V1 最高提升 67%。
- 实验环境：单机 A100 80GB（72B 模型用 8 卡按层切分）、AMD EPYC 7V12、PCIe 4.0 x16（单向 32GB/s）；模型为 Llama3.1-8B、Qwen2.5-7B、Llama3-8B-1048K、Qwen2.5-72B。

#### 为什么值得你关注
这是 training-free 路线上的系统级增量：不改模型、不重训，直接加速已有 dense checkpoint，对已有长上下文部署的可迁移性高。二阶估计只增加每簇一个方差标量，几乎零显存代价就换来精度回补，说明「估计器精度」和「系统流水线」可以分开优化再叠加。把缓存控制搬到 GPU 并打通 CUDA Graph，是 offloading 类方案里常被忽视但直接决定小 batch 延迟的一环；融合 kernel 去掉 Execution Buffer 则是对 memory-bound 解码的典型对症下药。

#### 局限与疑点
- 效率评测主要在 NIAH 上做（作者称其他数据集趋势类似但未给出），NIAH 的检索模式相对规整，未必代表多文档推理、代码编辑等真实负载下的稀疏度分布。
- 精度结论只与 V1 和 full attention 对比，未与 trainable sparse attention 方法同台；且「缩小差距 30%/80%」是相对比例，摘要未给出绝对分数与 V1 的原始差距，难以判断剩余 gap 是否仍影响下游任务。
- 二阶修正依赖簇内对角方差这一近似（忽略簇内 key 协方差），在高维、簇内结构非对角相关强的场景下修正是否仍成立，摘要未给出分析或消融。

**入选理由**：命中方向：LLM 推理与服务(48%)、内核 / 编译 / 硬件(48%)；有开源实现：microsoft/RetrievalAttention；摘要含 5 处量化结果

### 4. [PD Next: Reconciling Prefill and Decode for High-Goodput Sparse-Attention MoE Serving](https://arxiv.org/abs/2612.26609v1)
`2612.26609` · cs.DC

**综合 0.77**（规则 0.65 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 统一KV池与抢占式专家共享，调和P/D/F稀疏MoE服务。

#### 一句话
PD Next 用统一 KV 池加协议级专家抢占，让 Prefill/Decode 共享 MoE 权重而不牺牲 Decode 延迟。

#### 要解决的问题
长上下文多轮 agent 负载下，常驻 KV cache 与 MoE 权重争抢 HBM，有效 KV 容量而非 FLOPs 成为吞吐瓶颈。P/D 分离会复制一份 MoE 权重并割裂 KV 池，colocation 则让 Prefill 阻塞 Decode；已有的非池化 AFD 在高 HBM、低精度加速器上出现「容量反转」——闲置的 FFN 显存超过省下的权重，且自定义 persistent kernel 把执行路径锁死。

#### 方法核心
- **统一 KV 池**：所有 Attention 与 FFN GPU 的 HBM 通过 NVLink 汇成一个全局 KV 池，支持稀疏访问，可选挂一层独占 host-DRAM；Attention 仍隔离在专用 P/D GPU 上，因为其变长 kernel、稀疏 indexer 和并行方式与 Decode 不同。
- **协议级抢占式专家共享**：在 CUDA Graph 边界做 tile 级让出（tile-yielding Prefill）、双门 lookahead、双 microbatch Prefill，配合 `cudaStreamGraphTailLaunch`，从而不改动 MoE 库即可让 Prefill 借用 FFN 算力。
- **分析模型**：给出无量纲容量反转判据 $N_F M_{\mathrm{gpu}}/W_F > 2 + M_{\mathrm{res},F}/W_F$、Gamma-Poisson 路由专家 Roofline，以及耦合 P/D/F 稳态模型，声称在六种负载/SLA 设置下无需重新拟合即可预测。

#### 关键结果
8-GPU NVLink 单节点上：KV-bound 的 744B GLM-5.3 NVFP4（TTFT ≤10 s、TPOT ≤20 ms）相对最强 cache-aware 1P1D 基线在 AgentX 上 1.73x（对 DP8 最高 3.63x），纯 HBM 128K steady/cold-burst 扫描 1.85x/1.80x（对 1P1D+HiSparse 最高 5.46x）。weight-bound 的 1.6T DeepSeek-V4-Pro NVFP4（L2=0，1P1D 不可行）在 ≤20 ms（C=112）达 DP8+EP8 的 5.77x（Local-KV AFD 的 1.83x），≤33 ms（C=128–160）达 5.14x–5.20x（Local-KV AFD 的 2.12x–2.14x）。精度无统计显著损失。

#### 为什么值得你关注
它把「KV 容量是瓶颈」这一判断落成了可部署的系统约束：不复制 MoE 权重、不锁死推理后端（Decode 仍跑未修改的库），对高 HBM 低精度节点上的 MoE 服务是直接的显存经济学改善。容量反转判据和零重拟合稳态模型如果成立，可作为选型工具——判断某代硬件上 AFD 是否反而亏本，这比单点吞吐数字更有迁移价值。

#### 局限与疑点
- 全部实验在单台 8-GPU NVLink 节点内完成，跨节点场景（文中明确说 cross-node NIC 未使用）的 KV 池扩展性未验证。
- 对比基线以自建/改造的 AFD 与 DP8 变体为主，缺少与主流生产 serving 栈（如 vLLM/SGLang 原生 P/D）的端到端对照，1.73x 这类倍数的参照系需要打折看。
- 稳态模型声称「零重拟合」，但校准用了 16 个 isolated-Decode 与 12 个 DP8 点，且部分参数按架构类别估计；模型预测与实测的误差范围摘要未给出，判据的普适性仍待独立复现。

**入选理由**：命中方向：LLM 推理与服务(100%)、新模型结构 / 新算法(60%)；摘要含 19 处量化结果

### 5. [A Roofline Analysis of Communication in Distributed LLM Inference](https://arxiv.org/abs/2612.26201v1)
`2612.26201` · cs.PF、cs.DC

**综合 0.75**（规则 0.50 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 1.00 · 清晰度 0.80

> 把通信纳入Roofline，揭示分布式LLM推理优化空间被高估5-10倍

#### 一句话
把经典 Roofline 扩展为同时建模计算、访存与集合通信，揭示分布式 LLM 推理中被本地 Roofline 高估的优化空间。

#### 要解决的问题
经典 compute-memory Roofline 只看单卡算子，忽略了分布式推理中交付结果所必需的 All-Reduce、dispatch/combine 等集合通信。这导致本地优化（如 gate fusion 省掉一次读写）看起来收益很大，但下游仍要等通信，实际可优化空间被严重高估。现有通信 Roofline 与 phase-aware 模型又需要人工判断哪些传输在优化后仍存活、哪些访存能与通信重叠。

#### 方法核心
- 从 tensor 分片、通信模式和数据依赖推导每 GPU 的计算量、HBM 访问量与各方向端口负载，把通信纳入性能上限与瓶颈转移的判定。
- 关键洞察是「传输复用」：MoE 中同一 GPU 上多个 expert 可共享输入激活、也可在发送前合并加权和，从而改变接收端口上限；而显式 packing/layout 若必须等交换完成，相关访存就无法隐藏通信。
- 用 stage barrier 与 full overlap 的对比刻画带宽饱和阈值，量化阶段顺序对瓶颈的影响。

#### 关键结果
- Llama-8B 投影（8×GH200，25 GB/s NIC）：加入 All-Reduce 后性能上限收紧 5.1–10.4 倍，实测吞吐占上限比例从 7–15% 升至约 74%。
- Kimi-K3（8×B300，900 GB/s NVLink/方向）：发送前合并两个 expert 贡献使接收端口上限翻倍；实测吞吐超过分离返回的理论上限。单次访存口径下 HBM 上限 119.4M tokens/s/GPU，接收端口上限 17.94M tokens/s/GPU（低 6.65 倍）。
- dispatch 显式 packing/layout 下，stage barrier 使饱和所需带宽至少为 full overlap 的 3 倍；GLM 与 DeepSeek 路由 trace 回放的中位倍数为 5.07 和 4.56。
- 与 ParallelKernelBench phase rule 在 288 种组合上一致。

#### 为什么值得你关注
它给分布式推理的性能分析提供了一个可操作的判据：优化是否真的抬高上限，取决于它是否减少必须交付的通信量、以及剩余访存能否与通信重叠。这对 MoE 的 dispatch/combine 设计、expert 合并策略、以及 tensor parallel 下的 All-Reduce 排布有直接指导意义——端口带宽和阶段顺序可能比 HBM 更早成为瓶颈。

#### 局限与疑点
- 实验规模偏小：Llama-8B 仅 8 GPU、Kimi-K3 仅单节点 8 GPU，路由回放仅 4 GPU，结论向大规模多节点集群的可迁移性未验证。
- 部分结论依赖「published operator timings」而非自测端到端系统，且 Kimi-K3 的「实测超过分离返回上限」是单点 benchmark，缺少与完整推理吞吐的对照。
- 摘要与正文未给出与已有 phase-aware 模型在真实工作负载上的误差对比，模型预测上限与实际可达性能之间的差距（除 Llama 的 74% 外）缺少系统量化。

**入选理由**：命中方向：LLM 推理与服务(60%)、内核 / 编译 / 硬件(44%)；摘要含 3 处量化结果

## 也值得关注

- **[0.74] [TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models](https://arxiv.org/abs/2612.26137v1)** — 首个面向插入删除编辑的免训练KV缓存，位置重旋转+内容修正
- **[0.74] [BlinkAgent: Rethinking On-Device VLM Inference for Low-Latency Mobile GUI Agents](https://arxiv.org/abs/2612.26032v1)** — 端侧VLM GUI agent推理流水线重构，UI token压缩+单次prefill预测动作
- **[0.74] [Not All Dot Products Are Equal: The Hidden MMA Arithmetic Design Space Drives Cross-Architecture LLM Inference Gaps](https://arxiv.org/abs/2612.26952v1)** — 揭示MMA累加微架构是跨GPU低精度推理差异根源，并建仿真框架。
- **[0.70] [EvoDP: Capacity- and Prefix-Aware Decode Rank Scheduling for Disaggregated LLM Serving](https://arxiv.org/abs/2612.26085v1)** — P/D分离下容量与前缀感知的解码rank调度，降低KV流量与尾延迟。
- **[0.69] [Rethinking Latent Reasoning Methods: Latent Reasoning LLMs Have Not Taken Advantage of Token Continuity](https://arxiv.org/abs/2612.26220v1)** — VQ干预证明潜空间推理未利用token连续性，码本塌缩仍保精度
- **[0.68] [Which vLLM? Baseline Identity and Version Sensitivity in Multi-LoRA Serving Evaluations](https://arxiv.org/abs/2612.25800v1)** — 复现多LoRA服务论文的vLLM基线，揭示版本与配置敏感性。
- **[0.68] [Can Weight-Space Programming Replace GRPO for LLM Post-Training?](https://arxiv.org/abs/2612.25872v1)** — 证伪权重空间编程替代GRPO：WSP实为格式与终止修复
- **[0.68] [Recovering Tool Caches from Mutable Contexts via Projection Steering](https://arxiv.org/abs/2612.25827v1)** — Reprise：投影引导重建工具响应KV与循环状态缓存，免重算前缀
- **[0.67] [Beyond Object-Centric Explanations: A Mechanistic View of Spatial Reasoning in Vision-Language Models](https://arxiv.org/abs/2612.27517v1)** — 机制分析VLM空间推理，按头分配视觉KV预算，压缩至30%不损精度
- **[0.67] [CubeSA: Token-Level Sparse Attention for Multimodal Diffusion Transformers](https://arxiv.org/abs/2612.25814v1)** — 面向多模态DiT的token级稀疏注意力，立方体分组共享KV
- **[0.66] [EvoServe: Evolving LLM Inference Serving Systems through Recursive Self-Improvement](https://arxiv.org/abs/2612.27311v1)** — 用编码代理递归自改进自动优化LLM推理服务配置。
- **[0.65] [From Selection to Synthesis: LLM-Guided Tuning of MPI Collectives](https://arxiv.org/abs/2612.26679v1)** — LLM智能体合成MPI集合通信实现，18/18用例超越库与指南基线

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [Hybrid Inference: Serving LLMs on Local GPUs with SLO-Aware Remote Offloading](https://arxiv.org/abs/2612.26123v1) | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 | **0.81** |
| 2 | [CP-KV Sharding: Breaking the KV Capacity Wall in Context Parallelism for Long-Context LLM Serving](https://arxiv.org/abs/2612.26616v2) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.79** |
| 3 | [RetroInferV2: A Faster and More Accurate Sparse Attention Engine via Second-Order Estimation and GPU-Centric Fused Execution](https://arxiv.org/abs/2612.25912v1) | 1.00 | 0.60 | 0.80 | 0.80 | 0.80 | **0.78** |
| 4 | [PD Next: Reconciling Prefill and Decode for High-Goodput Sparse-Attention MoE Serving](https://arxiv.org/abs/2612.26609v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.77** |
| 5 | [A Roofline Analysis of Communication in Distributed LLM Inference](https://arxiv.org/abs/2612.26201v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.75** |
| 6 | [TideCache: Training-free KV Caching for Insertion-Deletion Editing in Diffusion Language Models](https://arxiv.org/abs/2612.26137v1) | 1.00 | 0.80 | 0.80 | 0.80 | 1.00 | **0.74** |
| 7 | [BlinkAgent: Rethinking On-Device VLM Inference for Low-Latency Mobile GUI Agents](https://arxiv.org/abs/2612.26032v1) | 1.00 | 0.80 | 0.80 | 1.00 | 1.00 | **0.74** |
| 8 | [Not All Dot Products Are Equal: The Hidden MMA Arithmetic Design Space Drives Cross-Architecture LLM Inference Gaps](https://arxiv.org/abs/2612.26952v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.74** |
| 9 | [EvoDP: Capacity- and Prefix-Aware Decode Rank Scheduling for Disaggregated LLM Serving](https://arxiv.org/abs/2612.26085v1) | 1.00 | 0.60 | 0.80 | 0.80 | 0.80 | **0.70** |
| 10 | [Rethinking Latent Reasoning Methods: Latent Reasoning LLMs Have Not Taken Advantage of Token Continuity](https://arxiv.org/abs/2612.26220v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.69** |
| 11 | [Which vLLM? Baseline Identity and Version Sensitivity in Multi-LoRA Serving Evaluations](https://arxiv.org/abs/2612.25800v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.68** |
| 12 | [Can Weight-Space Programming Replace GRPO for LLM Post-Training?](https://arxiv.org/abs/2612.25872v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 13 | [Recovering Tool Caches from Mutable Contexts via Projection Steering](https://arxiv.org/abs/2612.25827v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 14 | [Beyond Object-Centric Explanations: A Mechanistic View of Spatial Reasoning in Vision-Language Models](https://arxiv.org/abs/2612.27517v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.67** |
| 15 | [CubeSA: Token-Level Sparse Attention for Multimodal Diffusion Transformers](https://arxiv.org/abs/2612.25814v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.67** |
| 16 | [EvoServe: Evolving LLM Inference Serving Systems through Recursive Self-Improvement](https://arxiv.org/abs/2612.27311v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.66** |
| 17 | [From Selection to Synthesis: LLM-Guided Tuning of MPI Collectives](https://arxiv.org/abs/2612.26679v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 18 | [Agent-written tapeless adjoints: a rule-constrained writer-reviewer procedure for hand-style reverse-mode automatic differentiation in C++ and CUDA](https://arxiv.org/abs/2612.26419v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.65** |
| 19 | [Uncovering the Agentic Cost of Low-Rank Compression](https://arxiv.org/abs/2612.27611v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 20 | [Online Subspace Tracking for Kronecker Preconditioners: Partial-Refresh SOAP and Low-Rank Coupled KL-Shampoo](https://arxiv.org/abs/2612.27616v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 21 | [AstralCache: Semantic Caching via Answer Selection and Trusted Reuse with Adaptive Learning](https://arxiv.org/abs/2612.26411v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 22 | [PruneFS: Regeneration-Aware Filesystem Checkpointing for Coding Agents](https://arxiv.org/abs/2612.26545v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 23 | [Knowing the Questions before the Exam: Enabling Selective Memory in Linear Attention Layers](https://arxiv.org/abs/2612.25687v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.63** |
| 24 | [Penro Loop: The Endless Ascent Inside a Finite Context Window](https://arxiv.org/abs/2612.27532v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.63** |
| 25 | [Benchmarking the Energy of Successful AI Goals on the NVIDIA GB10: Readings, Trust and a Public Leaderboard](https://arxiv.org/abs/2612.26400v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 26 | [SeamPrune: One Visual-Token Pruner for Any Driving VLA](https://arxiv.org/abs/2612.25979v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.63** |
| 27 | [Resource Accounting for AI Verification: A Model of Memory and Link Exhaustion](https://arxiv.org/abs/2612.25954v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 28 | [Agent Arena: Large-Scale Randomized Controlled Trials for AI Evaluation](https://arxiv.org/abs/2612.27331v1) | 0.40 | 0.80 | 1.00 | 0.80 | 0.80 | **0.60** |
| 29 | [Helios: A Fast, Fresh, and Fault-Tolerant MySQL-Compatible HTAP System](https://arxiv.org/abs/2612.25710v1) | 0.60 | 0.80 | 0.80 | 0.80 | 0.80 | **0.59** |
| 30 | [ACES: Specializing Query Engines with AI Agents under Assumption Contracts](https://arxiv.org/abs/2612.26905v1) | 0.60 | 0.80 | 0.80 | 0.80 | 0.80 | **0.59** |
| 31 | [Leveraging Collective Communication to Relieve Straggler Situation in Hybrid Parallel LLM Training](https://arxiv.org/abs/2612.27662v1) | 1.00 | 0.60 | 0.40 | 0.80 | 0.60 | **0.59** |
| 32 | [Structural Limits of Parallel Search in Continuous Chain-of-Thought](https://arxiv.org/abs/2612.26327v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.60 | **0.59** |
| 33 | [My Mom Is Not Your Mom: Measuring False Merges of Context-Dependent Reference in Agent Memory](https://arxiv.org/abs/2612.25673v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 34 | [NavRSI: Navigating Multi-Objective Recursive Self-Improvement of Agent Harnesses](https://arxiv.org/abs/2612.25663v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 35 | [Remask to Repair: Efficient Test-Gated Edit-First Code Repair for Diffusion and Autoregressive Models](https://arxiv.org/abs/2612.26721v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 36 | [C-Bench: State-Conditional Rubric Compliance for Agent Trajectory Auditing](https://arxiv.org/abs/2612.25888v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 37 | [MolmoWeb2: Advancing Open Visual Web Agents with Reinforcement Learning](https://arxiv.org/abs/2612.27067v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 38 | [Loop-PNN: Recurrent Depth for Physics-Based Oscillator Networks](https://arxiv.org/abs/2612.26501v1) | 0.60 | 0.80 | 0.60 | 0.40 | 0.60 | **0.57** |
| 39 | [Rules, Not Roles: Evolving Mechanisms for Collective Search in Multi-Agent MLE](https://arxiv.org/abs/2612.28492v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.57** |
| 40 | [Context as Action: Composable Language Interventions for Time-Series World Models](https://arxiv.org/abs/2612.26681v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 41 | [EviForensics: Do Forensic Reasoners Check the Image? Evidence-Grounded Detection, Localization, and Explanation](https://arxiv.org/abs/2612.26038v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.56** |
| 42 | [ResLorB: Residual Connections with Nonlinear Low-rank Branches](https://arxiv.org/abs/2612.25762v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.56** |
| 43 | [Filter, Learn, Anchor: Verified Transition Amplification for Recursive Synthetic Data](https://arxiv.org/abs/2612.28498v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.56** |
| 44 | [ReValue: Betting Against the Majority in Prediction Markets Reduces Conformity and Improves Multi-Agent Reasoning](https://arxiv.org/abs/2612.26870v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.56** |
| 45 | [Two-Sided Excess-Risk Bounds and Scaling Properties for Pretraining with One-Block Causal Transformers](https://arxiv.org/abs/2612.25899v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.60 | **0.56** |
| 46 | [zapOS: A Framework for OS Evolution](https://arxiv.org/abs/2612.26896v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.55** |
| 47 | [ModCue: Model-Based Failure Attribution for LLM-Based Multi-Agent Systems](https://arxiv.org/abs/2612.26013v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |
| 48 | [gncSolids4Foam: A Zero-Dependency, Bitwise-Verified GPU-Native Finite Volume Solid Mechanics and Incompressible FSI Suite](https://arxiv.org/abs/2612.26766v1) | 0.40 | 0.60 | 1.00 | 0.40 | 0.80 | **0.55** |
| 49 | [Mobilizing Patient Outcome Analysis by Small Language Models](https://arxiv.org/abs/2612.27546v1) | 0.60 | 0.40 | 0.80 | 0.60 | 0.80 | **0.55** |
| 50 | [DiffuSchEd: Encoder-only Diffusion for Job Shop Scheduling in Latent Solution Space](https://arxiv.org/abs/2612.26156v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |
| 51 | [Fast Weight External Memory](https://arxiv.org/abs/2612.27029v1) | 0.80 | 0.80 | 0.40 | 0.80 | 0.60 | **0.54** |
| 52 | [CoLa-WAM: Learning Compact Task-Aware Latents for Real-Time World Action Models](https://arxiv.org/abs/2612.26488v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.54** |
| 53 | [Screen Time Is Not World Time: Two Clocks for Understanding Temporally Desynchronized Video](https://arxiv.org/abs/2612.26095v1) | 0.40 | 0.80 | 0.80 | 0.60 | 0.80 | **0.54** |
| 54 | [Scheduler-Aware Evaluation of Job Duration Prediction in HPC Scheduling](https://arxiv.org/abs/2612.27045v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.53** |
| 55 | [acumen: optimizing package-specific agentic skills](https://arxiv.org/abs/2612.27552v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.53** |
| 56 | [FieldForge: A Pretraining and Post-Training Framework for Flow-Based Crystal Generation](https://arxiv.org/abs/2612.26436v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.53** |
| 57 | [DesignAgent: Efficient and Adaptive Search Framework for Robot Morphology Design](https://arxiv.org/abs/2612.25718v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.53** |
| 58 | [Who Leads Next, and When? Adaptive Leader Management in BFT Data Management Systems](https://arxiv.org/abs/2612.27553v1) | 0.40 | 0.60 | 0.80 | 0.60 | 0.80 | **0.53** |
| 59 | [OPAQUE-Nets: Optimizing Prescriptive Analytics Queries with Constrained Neural Networks](https://arxiv.org/abs/2612.26405v1) | 0.40 | 0.60 | 0.80 | 0.60 | 0.80 | **0.52** |
| 60 | [Scalable Parallel Branch-and-Cut for Combinatorial Optimization with Linear Side Constraints via Decision Diagrams](https://arxiv.org/abs/2612.25959v1) | 0.40 | 0.60 | 0.80 | 0.60 | 0.80 | **0.52** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

自检：`python -m paper_radar digest --day 2026-12-16` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
