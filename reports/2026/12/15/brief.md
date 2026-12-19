# 2026-12-15 · 论文雷达

> 候选 285 篇 · 评分 285 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.DB, cs.OS · 模型：deepseek-chat · 生成于 2026-12-19 08:21

## 今日重点

### 1. [CoKV: Accelerating Multi-Agent Serving with KV Page Ownership](https://arxiv.org/abs/2612.23532v1)
`2612.23532` · cs.DC、cs.AI

**综合 0.81**（规则 0.61 / LLM 0.92） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 1.00 · 清晰度 1.00

> 数据并行rank共享KV页所有权，池化PCIe带宽并解耦负载均衡

#### 一句话
CoKV 让 data-parallel 各 rank 共享管理 KV cache，用全局目录加页归属权，解除调度器的 cache affinity 约束。

#### 要解决的问题
多 agent coding 负载下，每个 DP rank 私有管理 KVCache，导致前缀加载只能走单条 PCIe 链路，跨 rank 迁移则 cache miss 并退化到更慢的存储层。所有 rank 锁步执行，加载延迟会拖住整个实例，调度器被迫在 cache affinity 和计算负载均衡之间二选一。

#### 方法核心
- **目录与存储解耦**：每个 rank 维护一份一致的全局前缀目录副本，保证任意 rank 都能匹配到相同的最长缓存前缀；每个 KV page 通过确定性哈希分配唯一 owner，由 owner 跨 GPU/CPU/存储层管理。
- **带宽池化与页重分布**：owner 各自从本地内存层加载自己持有的页到 GPU，再通过 NVLink 等 scale-up 域推给执行 rank 的 compute buffer，从而把多张卡的 PCIe 带宽合起来用，且共享前缀只存一份。
- **层间异步传输**：用 PyTorch symmetric memory 分配双缓冲单层 KV staging slot 加 32-bit 信号字段，owner 以每页一个 warp 推送/拉回，执行 rank 等信号后再消费，配合 SGLang overlap scheduler 隐藏传输。
- **调度侧改造**：在 DataParallelController 加轻量 radix tree 估算 prefill 成本，用二分搜索选最大 chunk，各 rank 上报剩余 attention 成本，必要时触发 redispatch。

#### 关键结果
在 8 张 NVIDIA B200 上服务 GLM-5.3（753B，8-way DP attention + 8-way EP），使用真实 coding-agent trace，相比 SGLang HiCache 和模拟的 LMCache，prefill 吞吐最高提升 37%，95 分位 TTFT 降低 5 倍。其余评估问题（传输带宽、KV 占用与 host 流量、协调开销）摘要未给出量化结果。

#### 为什么值得你关注
这是把「KV cache 作为分布式共享资源」而非「rank 私有状态」来设计的思路，直接松开了 DP attention 下调度器的 cache affinity 枷锁，对多 agent 突发长上下文负载的尾延迟尤其关键。实现上只改了 3,700 行 Python + 340 行 CUDA，基于 SGLang 的 BasePrefixCache 接口，迁移成本相对可控；但依赖 NVLink 级 scale-up 域做页重分布，跨节点场景的适用性需要另行验证。

#### 局限与疑点
- 实验只在单节点 8 卡（B200/H200）上做，CoKV 的核心收益依赖 NVLink 重分布，多节点/跨机部署下的收益与开销未验证。
- 基线中的 LMCache 是「emulated MP Mode」而非原生支持，且 HiCache 只跑了 sticky routing（作者称受限于测试床存储带宽），对比公平性存疑。
- 摘要只给了吞吐和 TTFT 两个数字，协调开销、KV 占用、host 流量等关键成本项在摘要中无量化结果；与 HiCache 的存储层集成也明确标注为 future work。

**入选理由**：命中方向：LLM 推理与服务(100%)、Agent / 工具调用(88%)

### 2. [Where the Interconnect Time Goes in MoE Decode - from System-on-Wafer to Scale-Out Clusters](https://arxiv.org/abs/2612.24012v1)
`2612.24012` · cs.AR、cs.DC

**综合 0.77**（规则 0.63 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> MoE解码互连时间归因，给出SoW到集群的带宽/延迟优化杠杆

#### 一句话
提出 boundness 逐节点时间归因方法，把 MoE decode 的墙钟时间拆成计算/访存/传输/延迟/同步五类，并据此给出三条 fabric 选型杠杆。

#### 要解决的问题
MoE decode 的通信开销常被笼统归为「communication-bound」，但聚合通信量无法说明到底是带宽、链路延迟还是同步等待在卡性能，因此也无法判断加带宽、换拓扑还是改 dispatch 方式哪个有效。现有分析模型（GenZ、LogP 等）按算子聚合归因，缺少同步项和路由级竞争建模，看不出单节点串行化下限与路由拥塞带来的等待。

#### 方法核心
- **五类精确归因**：把每个节点的墙钟时间拆为 compute、memory、NoC transmission（带宽受限部分）、NoC latency（跳数与距离受限部分）、synchronization（等最慢对端的空闲），重叠区间用 inclusion-exclusion 归属到联合类别，保证各项之和严格等于墙钟时间。
- **trace 驱动的离散事件 fabric 仿真**：显式建模路由、链路竞争与 multicast 树，从 SoW NoC 一路重放到 rack、pod、cluster 级网络，用已发表微基准标定，并以 wafer router 实测为参照、与生产部署做交叉校验。
- **归因导出的三条杠杆**：复制 always-on shared expert 消除结构性串行瓶颈；dispatch 方式（point-to-point all-to-all / all-gather / router 级 multicast）影响传输项；speculative decoding 把延迟项摊薄到平均接受长度上。
- **带宽敏感度依赖 batch**：小 batch 下延迟主导、加宽链路收益很小；大 batch 下带宽有用，直到访存成为约束。

#### 关键结果
- 在 2 TB/s 单链路 SoW 上，batch 2048 时 8.7 ms TPOT 中有 7.3 ms 来自有限带宽 folded-torus 的各层求和（含网络相关等待）。
- 跨 fabric 对比（batch 2048）：从 300 GB/s TPU-pod 到 900 GB/s all-to-all 域，TPOT 由 35 ms 降到约 10 ms；在相同 per-node 聚合带宽下，shared bus（两条 300 GB/s）快于 full mesh（14 条 43 GB/s），说明聚合带宽不决定 TPOT；fat-tree 的 InfiniBand 层单独重放为 39 ms，对比 34 ms。
- 吞吐跨度：单个 2 TB/s SoW fabric 上为 2.0 到 167 ktoken/s。
- 杠杆效果：TPU-v4 pod（50 GB/s 链路）上复制 shared expert 与 multicast 叠加有增益，但在非阻塞 fat-tree 的 InfiniBand 层 multicast 收益很小，在单跳 NVL72 类域上 multicast 反而变差；batch 1 时两者均无效（三种配置都是 2.9 ms）。
- Speculation 在 batch 1 有增益，但 batch 4096 时一个 draft 有增益、两个持平、四个及以上变差。
- 摘要未给出量化结果的部分：各杠杆的具体百分比增益在正文节选中被截断，无法引用。

#### 为什么值得你关注
对做 prefill/decode 分离部署和 fabric 选型的团队，这套归因把「该不该加带宽」变成可判定的问题：小 batch 场景下加宽链路基本白花钱，瓶颈在延迟和同步，应该用 speculation 或复制 shared expert；大 batch 才轮到带宽和 multicast。它同时指出 MoE 层主导 fabric 时间，为 SoW 级 scale-up 与 rack 级 scale-out 的 E/D 权衡提供了量化依据。

#### 局限与疑点
- **核心 SoW 结果是仿真投影**：作者明确说明没有实测系统匹配所建模架构，64-die 堆叠 HBM SoW 的结论依赖模型外推，标定只到组件级。
- **部分结论依赖特定拓扑**：multicast 的收益在非阻塞 fat-tree 上几乎消失、在单跳域上为负，说明三条杠杆的适用边界很窄，迁移到其他 fabric 需重新归因。
- **正文节选缺失关键数字**：多处增益百分比与毫秒数被截断，无法核对各杠杆的实际幅度；且实验以 DeepSeek-V3 decode 为主，另外四个 MoE 模型仅在 SoW 上验证，跨模型泛化证据有限。

**入选理由**：命中方向：LLM 推理与服务(80%)、新模型结构 / 新算法(60%)

### 3. [Estimating LLM Serving Latency Near and Beyond the Training Data](https://arxiv.org/abs/2612.25078v1)
`2612.25078` · cs.PF、cs.DC

**综合 0.75**（规则 0.50 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 0.80 · 清晰度 0.80

> 系统研究LLM服务延迟预测在训练数据外的泛化误差与修正方法

#### 一句话
用 roofline 加学习式修正预测 LLM 服务 TPOT，并系统测量跨 GPU/模型/配置时的误差漂移。

#### 要解决的问题
为未实测过的 GPU 与模型组合做部署选型时，需要提前估计 TPOT，但公开规格算出的 roofline 只是下界，真实系统因调度、kernel launch 等开销而更慢。现有学习式修正方法（如 GenZ、KernelSight-LM、PipeWeave）大多在训练分布内验证，一旦目标 GPU、模型或部署配置偏离训练数据，误差如何变化、能否迁移，缺少系统测量。

#### 方法核心
- 以 roofline TPOT（最快 decode step + 通信 + 步间 prefill）为物理下界，在其上叠加学习式修正；对比了 calibrated roofline（拟合效率因子）、correction hybrid（XGBoost 预测 measured/roofline 比值再乘回）、direct hybrid、gradient boosting 等六种自研方法与 WattGPU、GenZ 等基线。
- 用 InferenceX 的 3,286 条公开 run 做嵌套交叉验证，按 GPU、GPU 家族、模型、attention 设计四个维度做 hold-out，量化「离训练数据越远误差越大」。
- 另采集 11 块 GPU 上的自有测量作为 ServeRoofline-Bench，分 5 批做盲测，并测试「目标 GPU 上只跑一次短测量」能否把误差压下来。
- 覆盖 GQA、latent attention、sliding-window/sparse/linear/compressed attention 及 Mamba-2 混合层等不同 KV cache 与状态结构。

#### 关键结果
- 训练分布附近：学习式方法 median TPOT 误差 11.7–12.4%，roofline 下界为 68.5%。
- 仅用 InferenceX 训练的修正，在自有测量上约 9/10 的 run 高估延迟；原因是 InferenceX 多为 4/8 卡跑大模型、远离 roofline，而自有测量多为 1/2 卡、贴近 roofline。
- 把 530 条自有 run 加入训练后，在 3 块完全未出现在训练中的 GPU 上，修正的 median 误差从 63.0% 降到 11.5%（模型在训练集中）；但在 InferenceX 的 6 个 hold-out 层级中，3 个显著降低、1 个反而升高 2.7 个百分点。
- 目标 GPU 上做一次短测量后重标定 roofline：NVIDIA GPU 上所有盲测 median 误差 <7%，AMD MI350X 上为 21.7–23.3%。
- 发布 ServeRoofline 工具，支持「无测量」和「一次测量」两种模式。

#### 为什么值得你关注
对做部署选型和容量规划的人来说，这篇给出了一个可操作的误差地图：什么时候纯 roofline 够用、什么时候必须补一次目标卡实测、跨厂商（NVIDIA→AMD）迁移会掉多少精度。它把「学习式性能模型的可迁移性」从口号变成了分层的量化结论，也提示训练数据的分布偏差（多卡大模型 vs 单卡小模型）会系统性扭曲修正方向——这对任何基于 benchmark 拟合的性能预测器都是通用警示。

#### 局限与疑点
- 自有测量规模有限（11 块 GPU、5 批），且 AMD 侧只有 MI350X 一个点，跨厂商结论的证据强度弱；加入自有数据后 InferenceX hold-out 上出现误差反升，说明数据混合的收益并不单调。
- 只预测 median TPOT，不覆盖首 token 延迟与端到端延迟（作者在附录中仅给初步估计），而排队与调度恰恰是真实服务延迟的大头。
- 方法依赖公开规格和「roofline 模型覆盖的 attention 设计」，对新架构（未建模的 attention 变体、新互联拓扑）的适用性未验证；XGBoost 超参直接沿用他人设置未调优，方法间比较的公平性存疑。

**入选理由**：命中方向：LLM 推理与服务(72%)、内核 / 编译 / 硬件(16%)；有开源实现：ymoslem/ServeRoofline；摘要含 7 处量化结果

### 4. [FlashFix: Live Failure Recovery for Distributed Training via Node Hot-Swapping](https://arxiv.org/abs/2612.24905v1)
`2612.24905` · cs.DC

**综合 0.74**（规则 0.34 / LLM 0.96） · 相关性 1.00 · 新颖性 1.00 · 严谨性 0.80 · 影响力 1.00 · 清晰度 1.00

> 用SmartNIC镜像梯度维护热备节点，故障0.4-14秒热切换恢复

#### 一句话
用 SmartNIC 镜像 reduced gradients 维持热备节点同步，故障时靠可逆优化器回滚并热替换节点，免去 checkpoint 恢复与重启。

#### 要解决的问题
现有方案把「维护训练状态」和「重启训练进程」当两个独立问题：频繁 checkpoint 能减少重算，但恢复时仍要把 TB 级训练状态（12–14 bytes/param）搬到备节点，且所有 GPU 都要等；预初始化备节点能省掉 job-wide restart，但仍需 restore checkpoint 并重算。两者叠加也消不掉状态搬运这一项，而同步训练下单个节点故障会 stall 整个 job。

#### 方法核心
- **梯度镜像而非状态搬运**：在纯/混合 data parallel 下，节点状态由「旧状态 + reduced gradients」决定，而这些梯度本来就要在训练节点间过网。SmartNIC 在 GPU 关键路径之外把 reduced gradients 转发给 standby，standby 施加同样的 optimizer update 保持同步，因此不需要每步传完整训练状态。
- **利用优化器可逆性回滚**：故障打断一个 step 会让 standby 与存活节点状态不一致。FlashFix 用 Adam/AdamW 的代数可逆性 undo 被打断的 step，让所有节点回到一致状态，再重算该 step。
- **热替换与最小化通信修复**：通过 vCCL（NCCL 之下的网络插件，RoCE 上的 RDMA transport）把故障节点的 rank 重绑到 standby，只修复受影响的 peer 连接，而不是重建整个通信组；NCCL 侧记录 communicator 初始化消息并在 standby 上 replay，恢复期间阻塞新 collective。
- **故障检测**：心跳写入共享 metadata store，同时邻居在毫秒级观察到断连并广播，加速崩溃发现。

#### 关键结果
- 六个 vision 与 language 模型上，故障恢复耗时 0.4–14.1s，比现有系统快 3.2–38×；无故障训练开销 <4%。
- goodput 建模（Meta 故障模型，6.5 failures/1000 node-days）：131K GPU 规模下 cold restart 52%、hot restart 61%、warm resume 71%，FlashFix 维持 96%。
- 即使 checkpoint 免费且每步都做，cold restart / warm resume 也只能到 63% / 89%；hot restart 因每步协调开销使训练慢 26%，无故障时 goodput 上限 79%。
- 原型约 16K 行代码，跨四层：PyTorch 2.15 扩展（530 行 CUDA kernel 实现可逆优化器 + 可恢复 dataloader）、NCCL 2.30 patch、约 8K 行 C++ 的 vCCL 插件。

#### 为什么值得你关注
这是把「备节点从冷资源变成同步副本」的思路，直接消掉了大规模训练恢复里最贵的一项——TB 级状态搬运，对 100K GPU 级 job 的 goodput 影响是数量级的（71% → 96%）。工程上值得借鉴的是它把改动下沉到 SmartNIC 和 NCCL 之下的网络插件层，对训练框架侵入有限（主要是可逆优化器 kernel 和 dataloader 位置保存），这种分层方式对自研训练栈的可迁移性较好。另外「优化器可逆性」被当作系统原语使用，这个视角本身对 checkpoint 设计和 step 级回滚有参考价值。

#### 局限与疑点
- **前提假设强**：方案依赖「纯/混合 data parallel」且梯度已经过网，对 tensor parallel / pipeline parallel 占主导的配置（梯度不在节点间做 all-reduce）是否成立，摘要与节选未说明；可逆性也只对 Adam/AdamW 这类优化器成立，SGD with momentum 或二阶方法需另行论证。
- **实验规模与基线**：恢复时间的 3.2–38× 对比未在摘要中说明基线系统与模型规模；goodput 曲线部分依赖 Meta 的故障率模型和从 8K GPU 生产 job 借用的 restart/checkpoint loading 数据，属于建模推算而非端到端实测。
- **开销与硬件依赖**：<4% 开销的具体构成（SmartNIC 镜像带宽、standby 侧 optimizer 计算）未量化；方案强依赖 SmartNIC 与 RoCE 环境，且 standby 在正常训练期间仍占用 GPU（文中提到 Alibaba 按 6% 预留），这部分闲置成本未计入 goodput 对比。

**入选理由**：命中方向：LLM 训练系统(60%)

### 5. [SafeServe: Securing LLM Agents via Introspective Serving](https://arxiv.org/abs/2612.25579v1)
`2612.25579` · cs.CR、cs.DC

**综合 0.74**（规则 0.62 / LLM 0.80） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.60 · 影响力 0.80 · 清晰度 0.80

> 在推理引擎内暴露隐藏态与页级注意力，实现在线注入防护

#### 一句话
SafeServe 把模型内部 hidden states 与 page-level attention 变成 serving 层的一等信号，在 vLLM/BigRabbit 上实现低开销的间接 prompt injection 防火墙。

#### 要解决的问题
现有运行时防御只看进出模型的文本：文本分类器不知道模型是否真的会执行注入，全历史 LLM judge 每步重读 transcript 且无法复用 KV prefix，dual-LLM/信息流方案则要求重写 agent 并限制开放式委派。更根本的是，注入信号其实已经出现在模型内部激活里，但现代推理引擎的静态 CUDA graph 和 fused attention kernel 在逐 token 输出时把这些中间状态丢掉了，导致「模型是否在抵抗、哪个输入驱动了这个动作」两个问题无法在线回答。

#### 方法核心
- **把内部状态暴露为一等信号**：在静态 CUDA graph 内运行 role-scoped probe，在 fused dense/sparse attention kernel 内捕获 page-level attention，且输出与 log-sum-exp 保持 bitwise 一致，不改引擎调度与 KV 布局。
- **信号与 KV prefix block 一起跨轮缓存**：probe 结果和 attention 归因随 KV 前缀块复用，避免每步重算。
- **可编程 guardrail 接口**：operator 通过 signals、user-defined functions、actions 组合策略，而非硬编码单一检测器。
- **在其上构建 IPI 防火墙**：prefill 阶段标记可疑 tool input → decode 阶段用 attention 把待执行动作回溯到被标记的 page → decode probe 过滤掉模型本就拒绝的情况 → 让同一模型隔离重验这些 page → 拒绝时从最长干净前缀 replay。

#### 关键结果
- ASB 攻击成功率：无防御 82.5% / 43.1%（全历史 judge 下 15.0%–18.1%）降至 6.3% / 5.0%。
- 授权任务误拦 ≤ 1.4%；顺序 benign 延迟 ≤ 1.05x；负载下保留 94%–98% 峰值吞吐。
- 32K context 下复用 86% KV blocks，恢复速度 3.7x。
- kernel 内捕获开销 <3%，而在 kernel 外重算 attention 最高达 90%。
- 消融：去掉 attention traceback 后 ASR 升至 20.6%（差于全历史 judge）；加上后仅 2.9% benign 任务会走到 judge。
- 对比基线：PIGuard 残留 32.5%–35.0% ASR、误拦 22.9%–24.3% 授权任务；masked re-execution 阻断 57.9%–61.4% 委派任务。
- 实验平台：vLLM + H100（Qwen3.5-27B 单卡；125B MoE 两路 tensor parallel），以及 BigRabbit 稀疏注意力引擎在 24GB RTX 4090 上跑 125B（MoE CPU offload）。

#### 为什么值得你关注
这是少见的把「serving 引擎内部可观测性」当作系统原语来做的工作：probe 与 attention 捕获被塞进 CUDA graph 和 fused kernel 且保持 bitwise 一致，说明在不动调度和 KV 布局的前提下做在线内省是可行的，这对任何需要运行时监控的推理系统（安全、reasoning drift、拒绝检测）都可迁移。KV block 与信号联合缓存、从最长干净前缀 replay 的设计，直接对应长上下文 agent 的显存与恢复成本问题。工程上改动量也值得注意：FlashAttention-3 mainloop 约 125 行、C++/CUDA 约 1000 行、BigRabbit 侧约 50 行 Triton。

#### 局限与疑点
- 摘要与节选未说明 ASB/AgentDojo 之外的泛化性；作者自己也指出 ASB/AgentDojo 中 tool output 里的指令几乎总是恶意，防御方可能利用这一 shortcut 直接拒绝所有外部驱动动作，因此 6.3%/5.0% 的 ASR 需要结合 PIArena 等长上下文 RAG 场景一起看才可信。
- probe 是冻结的线性分类器，依赖离线在 SEP、LLMail-Inject、WAInjectBench、PromptShield 上训练与阈值校准；换模型、换领域或遇到 adaptive attack 时阈值是否仍成立，摘要未给出证据。
- 评测模型仅两个（27B 与 125B MoE），且 125B 的 BigRabbit 结果依赖 MoE CPU offload 的单卡 4090 配置，与 H100 上的吞吐/延迟数字不可直接类比；「1.05x 延迟」「94%–98% 吞吐」的具体负载形态（并发数、序列长度分布）在节选中未展开。

**入选理由**：命中方向：LLM 推理与服务(92%)、内核 / 编译 / 硬件(16%)；有开源实现：ProjectDMX/SafeServe；摘要含 15 处量化结果

## 也值得关注

- **[0.72] [VeriTile: Machine-Checked Verification of Triton Kernels with LLM Agents](https://arxiv.org/abs/2612.23724v1)** — 用Lean形式化Triton语义并用LLM代理生成内核正确性证明
- **[0.72] [PACE: PCIe Arbitration for Co-located GPU Execution](https://arxiv.org/abs/2612.23957v1)** — 首个在共置GPU应用间仲裁PCIe带宽的系统PACE
- **[0.68] [DraftBridge: Bridging Neural Drafts and Context Reuse for Speculative Decoding](https://arxiv.org/abs/2612.23924v1)** — 将检索式草稿与神经草稿统一到共享前缀树的投机解码扩展
- **[0.67] [Asymmetric Optical Broadcast Memory: Slow Fiber for Fast Prefill](https://arxiv.org/abs/2612.24686v1)** — 光广播内存中prefill用更慢光纤反而提升每pass token数
- **[0.67] [Towards Pretraining and Scaling Pure Boolean Language Models](https://arxiv.org/abs/2612.25444v1)** — 纯布尔门Transformer预训练，无浮点权重，省72.5%显存
- **[0.67] [Tailor: Compiling Triton and PyTorch for a Configurable Open GPU](https://arxiv.org/abs/2612.25381v1)** — 为可配置开源GPU改写Triton/PyTorch lowering的编译框架
- **[0.67] [HotSwap-VLM: Adaptive Token Reactivation via Dynamic Masking for Video-LLMs Under Extreme Compute Budgets](https://arxiv.org/abs/2612.24366v1)** — 视频LLM动态冷热token掩码，极端预算下保精度提速
- **[0.67] [Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models](https://arxiv.org/abs/2612.25599v1)** — 实证分析循环Transformer各轮计算性质，并给出投机解码与KV共享优化
- **[0.66] [CoSearch: Cooperative Estimation across Memory and SSD for Graph-Based Vector Search](https://arxiv.org/abs/2612.24657v1)** — 融合内存点码与SSD边码的无偏内积估计图向量检索
- **[0.66] [SkipStop: Self-Distilling Whether and How Long to Think without a Verifier](https://arxiv.org/abs/2612.25461v1)** — 自蒸馏决定是否思考及思考长度，无需验证器，省40%token
- **[0.66] [Tacit: Learning to Learn from a Poor Gradient for Forward-Only Document Internalization](https://arxiv.org/abs/2612.23880v1)** — 前向-only元训练把文档编译进固定rank适配器，省显存
- **[0.66] [PairLens: Uncloaking the Secret Representation Space of Linearly Obfuscated LLMs](https://arxiv.org/abs/2612.24450v1)** — 利用残差线性一致性攻破混淆隐藏态的隐私防御

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [CoKV: Accelerating Multi-Agent Serving with KV Page Ownership](https://arxiv.org/abs/2612.23532v1) | 1.00 | 0.80 | 0.80 | 1.00 | 1.00 | **0.81** |
| 2 | [Where the Interconnect Time Goes in MoE Decode - from System-on-Wafer to Scale-Out Clusters](https://arxiv.org/abs/2612.24012v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.77** |
| 3 | [Estimating LLM Serving Latency Near and Beyond the Training Data](https://arxiv.org/abs/2612.25078v1) | 1.00 | 0.80 | 1.00 | 0.80 | 0.80 | **0.75** |
| 4 | [FlashFix: Live Failure Recovery for Distributed Training via Node Hot-Swapping](https://arxiv.org/abs/2612.24905v1) | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 | **0.74** |
| 5 | [SafeServe: Securing LLM Agents via Introspective Serving](https://arxiv.org/abs/2612.25579v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.74** |
| 6 | [VeriTile: Machine-Checked Verification of Triton Kernels with LLM Agents](https://arxiv.org/abs/2612.23724v1) | 1.00 | 1.00 | 0.80 | 0.80 | 0.80 | **0.72** |
| 7 | [PACE: PCIe Arbitration for Co-located GPU Execution](https://arxiv.org/abs/2612.23957v1) | 1.00 | 1.00 | 0.60 | 0.80 | 0.80 | **0.72** |
| 8 | [DraftBridge: Bridging Neural Drafts and Context Reuse for Speculative Decoding](https://arxiv.org/abs/2612.23924v1) | 1.00 | 0.60 | 0.80 | 0.80 | 0.80 | **0.68** |
| 9 | [Asymmetric Optical Broadcast Memory: Slow Fiber for Fast Prefill](https://arxiv.org/abs/2612.24686v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.67** |
| 10 | [Towards Pretraining and Scaling Pure Boolean Language Models](https://arxiv.org/abs/2612.25444v1) | 1.00 | 1.00 | 0.60 | 0.80 | 0.80 | **0.67** |
| 11 | [Tailor: Compiling Triton and PyTorch for a Configurable Open GPU](https://arxiv.org/abs/2612.25381v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.67** |
| 12 | [HotSwap-VLM: Adaptive Token Reactivation via Dynamic Masking for Video-LLMs Under Extreme Compute Budgets](https://arxiv.org/abs/2612.24366v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.67** |
| 13 | [Do Loops Count as Reasoning Steps? On the Nature of Recurrence in Pretrained Looped Language Models](https://arxiv.org/abs/2612.25599v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.67** |
| 14 | [CoSearch: Cooperative Estimation across Memory and SSD for Graph-Based Vector Search](https://arxiv.org/abs/2612.24657v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 15 | [SkipStop: Self-Distilling Whether and How Long to Think without a Verifier](https://arxiv.org/abs/2612.25461v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 16 | [Tacit: Learning to Learn from a Poor Gradient for Forward-Only Document Internalization](https://arxiv.org/abs/2612.23880v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 17 | [PairLens: Uncloaking the Secret Representation Space of Linearly Obfuscated LLMs](https://arxiv.org/abs/2612.24450v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 18 | [Zero Entropy Speculative Decoding](https://arxiv.org/abs/2612.25280v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.65** |
| 19 | [KernelRank: Benchmarking LLM Kernel Optimization for RSI Infrastructure across GPU, PPU, and NPU](https://arxiv.org/abs/2612.24105v2) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 20 | [ConciseQuant: Suppressing Redundant Reflection in Post-Training Quantization for Reasoning Models](https://arxiv.org/abs/2612.24291v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.64** |
| 21 | [CA-VAL: Can Language Models Themselves Provide Reliable Step-Level Credit Assignment Signals?](https://arxiv.org/abs/2612.23691v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 22 | [Faster Program Loading on Linux](https://arxiv.org/abs/2612.23814v1) | 0.60 | 0.80 | 0.80 | 0.80 | 1.00 | **0.63** |
| 23 | [Scaling Laws for Speech-Only Language Models](https://arxiv.org/abs/2612.24604v1) | 0.60 | 0.80 | 1.00 | 0.80 | 0.80 | **0.63** |
| 24 | [Breaking the Orchestration Monoculture: Training Generalizable LLM Agents via Multi-Orchestration RL](https://arxiv.org/abs/2612.24687v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.62** |
| 25 | [ATTRACK: Attribution-based Taint Tracking with Provable Bounds for Agent Security](https://arxiv.org/abs/2612.25451v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.62** |
| 26 | [The Fidelity-Resolution Principle: When Fine-Grained Credit Helps or Hurts Reinforcement Learning](https://arxiv.org/abs/2612.24328v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.62** |
| 27 | [Predicting Reward Hacking in RLVR Requires Accounting for Gradient Geometry](https://arxiv.org/abs/2612.24033v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.62** |
| 28 | [Graph-Looped Transformer](https://arxiv.org/abs/2612.23876v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.62** |
| 29 | [Hinge: Learning Efficient Long-Horizon Software Agents from Compaction Boundaries](https://arxiv.org/abs/2612.23859v2) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.62** |
| 30 | [T$^2$-Cache: Selective Procedural Memory Intervention for Search Agents](https://arxiv.org/abs/2612.24730v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.61** |
| 31 | [PULSE: Memory Contention-Aware Resource Orchestration for Video Analytics on a Shared AI-RAN GPU](https://arxiv.org/abs/2612.23636v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.60** |
| 32 | [jina-decision-v1: Efficient Decisions from a Token the Language Model Never Generates](https://arxiv.org/abs/2612.23866v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.60** |
| 33 | [Harness engineering as a capacity substitute for small language models on commodity hardware](https://arxiv.org/abs/2612.27703v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.59** |
| 34 | [The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures in Open Language Models](https://arxiv.org/abs/2612.24159v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.59** |
| 35 | [Done or Gone Wrong, at a Glance: An Online Judge for Closed-Loop Embodied Agents](https://arxiv.org/abs/2612.24607v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 36 | [Don't Restart the Loop: Carrying State in Looped Diffusion Language Models](https://arxiv.org/abs/2612.24815v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.58** |
| 37 | [Frames: The Prompt Cache as a Third Category of Agent Context, Beside Memory and Skills](https://arxiv.org/abs/2612.25352v1) | 0.80 | 0.80 | 0.40 | 0.80 | 0.80 | **0.58** |
| 38 | [Complete Conflict-Based Search for Multi-Agent Path Finding](https://arxiv.org/abs/2612.24166v1) | 0.40 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 39 | [RH-H3 Infinite: Real-Time and Long-Horizon Audiovisual Generation with a 33B Diffusion Transformer](https://arxiv.org/abs/2612.24571v2) | 0.80 | 0.80 | 0.60 | 0.60 | 0.40 | **0.57** |
| 40 | [Beyond-the-Window: Learning State Memory for Long-Horizo Streaming and Interactive Video Generation](https://arxiv.org/abs/2612.25314v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.57** |
| 41 | [RSI-Index: Large-Scale Evaluation Infrastructure for Recursive Self-Improvement](https://arxiv.org/abs/2612.23623v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 42 | [TraceGym: Failure-Driven Environment Synthesis for Training Terminal Agents](https://arxiv.org/abs/2612.23755v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.56** |
| 43 | [VisualReasoningGym: Adaptive and Verifiable RLVR Datasets for Compositional Reasoning Across Scientific and Natural Images](https://arxiv.org/abs/2612.24740v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.56** |
| 44 | [GraphWrite-RL: Writable Graph Control with Source-Admissible Reinforcement Learning](https://arxiv.org/abs/2612.23703v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 45 | [Discrete-to-Continuous Latent Mapping for Autoregressive Text Rendering](https://arxiv.org/abs/2612.24132v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |
| 46 | [Internalizing Sensorimotor Foresight Without Goal Images: Brain-Inspired Goal-Free Predictive JEPA Approaches Calibrated Visual Subgoal Ceilings](https://arxiv.org/abs/2612.24257v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.60 | **0.55** |
| 47 | [Measurable planning signals rarely govern action in chain-of-thought language agents](https://arxiv.org/abs/2612.24075v1) | 0.40 | 0.80 | 0.80 | 0.60 | 0.80 | **0.55** |
| 48 | [Training LLM Agents to Recover from Tool-Response Interruptions](https://arxiv.org/abs/2612.23508v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |
| 49 | [AnchorOpt: Structured Runtime Optimization in Agent Harnesses](https://arxiv.org/abs/2612.25069v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.55** |
| 50 | [Let the Signal Set the Pace: Workload-Agnostic Adaptive Sampling](https://arxiv.org/abs/2612.23904v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |
| 51 | [RuleZero: Rule-First Self-Play for Visual Reasoning](https://arxiv.org/abs/2612.23921v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.55** |
| 52 | [GeoCooker: Gain-Aware Recipe Search for Remote Sensing Vision Models](https://arxiv.org/abs/2612.23801v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |
| 53 | [Reasoning Length, Calculation Errors and Condition Dilution on WindBench](https://arxiv.org/abs/2612.24519v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.54** |
| 54 | [CIFR: Reinforcing Persona Robustness and Fidelity](https://arxiv.org/abs/2612.23695v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.54** |
| 55 | [Orderbench: A Unified Benchmark for Temporal and Causal Reasoning Across Multimodal, World-Model, and Embodied AI Systems](https://arxiv.org/abs/2612.24283v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.54** |
| 56 | [Jenga: Cheap Memory Compaction, Wherever the Blocks May Fall](https://arxiv.org/abs/2612.26051v1) | 0.40 | 0.80 | 0.80 | 0.60 | 0.80 | **0.54** |
| 57 | [FEAL: The First Exam for Agentic Laboratories](https://arxiv.org/abs/2612.25628v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.54** |
| 58 | [EvoDRL: Evolve, Distill, and Reinforce -- From Self-Evolving LLM Portfolios to Compact Students under Sparse Feedback](https://arxiv.org/abs/2612.24603v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.54** |
| 59 | [Bienenelfe-Mini: A Small Open-Weight Mixture-of-Experts Model](https://arxiv.org/abs/2612.24263v1) | 0.60 | 0.40 | 0.60 | 0.60 | 0.80 | **0.54** |
| 60 | [A Multi-Node Performance Evaluation of Shared Edge AI Inference](https://arxiv.org/abs/2612.24451v1) | 0.60 | 0.40 | 0.80 | 0.40 | 0.80 | **0.54** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

自检：`python -m paper_radar digest --day 2026-12-15` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
