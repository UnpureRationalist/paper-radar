# 2026-12-29 · 论文雷达

> 候选 190 篇 · 评分 190 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.OS · 模型：deepseek-chat · 生成于 2026-12-30 08:47

## 今日重点

### 1. [Cast: Locality-Aware Co-location for Efficient Multi-Agent LLM Serving](https://arxiv.org/abs/2612.46239v1)
`2612.46239` · cs.DC、cs.MA

**综合 0.76**（规则 0.62 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 多智能体共置调度，联合建模前缀KV复用与MoE专家共享，延迟降44%

#### 一句话
Cast 用代价模型决定哪些 agent 共置到同一 serving 实例，联合优化 prefix KV 留存、missed prefill 与 MoE 专家权重共享。

#### 要解决的问题
多 agent 系统反复调用同一 agent 并延续上下文，理论上 prefix KV 复用机会很多，但能否命中取决于同实例上其他 agent 的 KV 流量——路由到缓存所在实例并不保证 prefix 存活。更麻烦的是，被驱逐的 prefix 需要重算 prefill，在 chunked prefill 下会拉长与其他请求共享的 step，拖慢同实例上本已命中缓存的 agent 的 decoding。现有 cache-affinity 路由、program-aware 调度只优化「复用率」，没有把「谁和谁竞争缓存」以及 MoE 下的专家权重共享纳入放置目标。

#### 方法核心
- 把「agent group」定义为共置在同一 serving 实例上的 agent 集合，作为 serving 层抽象（区别于应用层 agent team），放置决策直接决定剩余 prefill 工作量与执行成本。
- 用可复用的 agent profile 构建代价模型，联合预测三件事：prefix 留存率、missed-prefill 需求、共享 step 时间；在 MoE 模型上额外计入同 agent 调用激活重叠专家带来的权重读取节省，并与缓存竞争、prefill 干扰做权衡。
- 运行时随 workload 变化自适应调整放置，同时保留可复用的 KV。
- 实现于 vLLM v0.13.0，约 6000 行 Python，扩展 router 与 KV cache manager；所有 Cast 组件跑在 CPU 上，放置评估与 profile 更新异步于 engine step。

#### 关键结果
相对 Agentix，在四个多 agent workflow 上平均 call latency 最多降低 44%，平均 job completion time 最多降低 42%。实验用 Qwen3-30B-A3B，硬件为 4×RTX A6000（DP2，每副本 EP 跨 2 GPU）与 4×RTX PRO 6000（DP4）；附录扩展到 GLM-4.7-Flash、gpt-oss-20b 与 8×RTX PRO 6000（DP8）。基线包括 vLLM least-loaded DP 路由、DualMap、Agentix、ThunderAgent。指标含 call latency / E2E JCT 的 mean 与 P99、prefix-cache hit rate、TPOT。

#### 为什么值得你关注
这是把「放置」从请求级路由提升到 agent 级共置的系统工作，且明确把 MoE 专家权重共享与 KV 缓存竞争放在同一个代价模型里权衡——对 MoE 推理服务的显存带宽瓶颈和 prefix cache 命中率是同一枚硬币的两面。对做 serving 调度的人来说，它提示 cache-affinity 路由的天花板在于「prefix 存活」而非「路由命中」，而 chunked prefill 下的 prefill/decoding 干扰应作为放置目标的一部分。实现只改 router 和 KV cache manager、CPU 侧异步运行，迁移到现有 vLLM 栈的成本看起来可控。

#### 局限与疑点
- 主实验只用了 Qwen3-30B-A3B 一个模型、4 卡规模（DP2/DP4），附录才补其他模型与 DP8；44%/42% 是相对 Agentix 单一基线的「up to」值，未给出各 workflow 的分布与均值，也未见与 DualMap、ThunderAgent 的完整对比数字。
- 评估基于回放的录制 trace（固定模型响应与工具耗时），真实 MAS 中 agent 调用间隔与上下文增长更不可预测，代价模型对分布漂移的鲁棒性未知。
- 代价模型依赖「可复用 agent profile」，冷启动阶段 profile 缺失时的行为、以及 profile 更新频率与放置抖动的权衡，摘要与正文节选均未说明；MoE 专家共享收益是否在 EP 跨卡场景下仍成立也缺少拆解。

**入选理由**：命中方向：LLM 推理与服务(100%)、Agent / 工具调用(88%)

### 2. [LegatoServe: Goodput-Optimized Serving for Real-Time Streaming Text-to-Speech](https://arxiv.org/abs/2612.46294v1)
`2612.46294` · cs.DC

**综合 0.76**（规则 0.60 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 流式TTS服务系统，分离首音频与续解码池，goodput提升4.55x

#### 一句话
把流式 TTS 的首帧生成与大批量续解码拆到独立 GPU 池，在 TTFA 与播放连续性 SLO 下提升 per-GPU goodput。

#### 要解决的问题
文本生成里 prefill 就产出首 token，PD 分离的切分点与 TTFT 天然对齐；但流式 TTS 的 prefill 只产出第一个语音帧，AR 引擎还要连续跑若干 decode step 攒够首个音频窗口，vocoder 才能出第一块可播放音频。于是 TTFA 关键路径落在 decode 内部，而 PD 分离仍把所有 decode step 放在同一池：保护首帧延迟就得限制单步时长和 batch size，放大 batch 又拖慢新请求，形成 TTFA 与吞吐的硬性权衡。现有 urgency 调度、chunked prefill、SM 空间切分都只能缓解排队，无法解开 initial 与 continuation decode 的 batch 耦合，且 SM 切分会明显损伤大 batch AR decode 效率。

#### 方法核心
- **三段式池化（P-I-C）**：把 prefill、initial-decode、continuation-decode 分到独立 GPU 池。I 池只负责攒出首个音频窗口，C 池把来自 I 的续播请求聚成大批量，两者不再共享 GPU，因此 C 的大 batch 不会推迟新请求的首帧。
- **帧边界迁移 + 音频缓冲掩盖切换**：请求在完成的帧边界跨池迁移，已缓冲的音频覆盖 handoff 延迟；I 完成首个窗口后立即把帧交给 detokenizer，TTFA 不被后续大批量拖累。
- **配套调度与放置**：profile 驱动的容量规划、按剩余时长路由 continuation、突发下的 playback-slack 调度，以及复用状态的 audio detokenizer。
- **放置由 planner 按模型特性选择**：vocoder 轻量时（Qwen3-TTS）选 monolithic 进程内 detokenization，长段落才启用 P-I-C；vocoder 重时（S2-Pro）直接走三段式。

#### 关键结果
- 24 张 NVIDIA H20、200 ms TTFA + 无卡顿播放 SLO 下，S2-Pro 短/中/混合负载上 goodput 相对优化过的 monolithic 与 AR/vocoder-split 基线最高提升 4.55x 和 2.84x。
- Qwen3-TTS 上 planner 在短到混合负载选 monolithic，避免 AR/vocoder-split 超过 4x 的 goodput 损失；超长段落启用 P-I-C 相对 monolithic 提升 1.26x。
- Drama 3（35B MoE）在 8 张 H20 上 goodput 为 monolithic 的 1.39–1.40x、AR/vocoder-split 的 1.70–1.91x。
- 干扰隔离实验：monolithic 在约 12 req/s/GPU 处越过 150 ms engine-TTFA 界；PD 分离约 18 req/s 受 RTF 约束、低于 15 req/s 撞 TTFA 界；三段式在 80.9 req/s per first-chunk GPU 下仍保持 118 ms 组合 p99 engine TTFA（不含 continuation 与 detokenizer GPU）。
- SM 切分代价：batch-16 decode 在 40 SM 上保留 82%/76% 速度，batch-256 在 72 SM 降到 73%、40 SM 降到 54%。

#### 为什么值得你关注
这是把「PD 分离的切分点必须对齐首输出延迟」这一原则推广到首输出落在 decode 内部的场景，对 omni-modal talker、流式音乐等同样「多步 decode 才出第一块可播放输出」的负载可直接迁移。工程上它给出了一个可复用的判断：vocoder/detokenizer 的计算量决定该 colocate 还是拆池，planner 按模型 profile 选放置，而不是一套架构通吃。对推理系统设计者，这直接影响 per-GPU 容量规划与 GPU 池配比，而不只是单请求延迟。

#### 局限与疑点
- 实验规模有限：主结果在 24 张 H20 上，Drama 3 仅 8 张，未给出更大集群或跨节点扩展下的表现；I-to-C 走 Mooncake RDMA，跨节点开销是否仍被音频缓冲掩盖没有量化。
- 收益高度依赖模型特性：Qwen3-TTS 上三段式反而需要 planner 主动回避，说明系统正确性依赖 profile 驱动的放置决策，profile 失准或负载分布漂移时的退化幅度摘要未给出。
- 基线为「optimized monolithic」与「AR/vocoder-split」，但未与 urgency 调度、SM 分区等共享 GPU 方案做端到端 goodput 对比（这些只在干扰隔离实验中出现），因此相对已有调度类工作的净增益边界不清。

**入选理由**：命中方向：LLM 推理与服务(100%)、新模型结构 / 新算法(32%)；有开源实现：Open-Interaction-Lab/LegatoServe；摘要含 10 处量化结果

### 3. [Moodist: GPU Collectives as CPU-Driven Compiled Plans](https://arxiv.org/abs/2612.45769v1)
`2612.45769` · cs.LG、cs.AI

**综合 0.74**（规则 0.48 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 1.00 · 清晰度 0.80

> CPU驱动编译式GPU集合通信库，GB300上显著超越NCCL

#### 一句话
moodist 用 CPU 协程编排 + 编译式通信计划替代 GPU CTA 驱动的集合通信，在 GB300 上超过 NCCL。

#### 要解决的问题
现有 GPU 集合通信库（如 NCCL）把通信带宽绑定在 GPU 资源上：每个 channel 对应一个 CTA，带宽随 channel 数增长，也就随 CTA 数、活跃连接数和 staging buffer 显存同步增长，且每个 buffer slot 都要握手。零拷贝路径虽有，但只覆盖部分 collective、依赖注册或对称内存，且仍需活跃 CTA。拓扑感知的数据搬运在每个 collective 里手工实现，权重 resharding 通常退化为 AllGather 加切片。

#### 方法核心
核心思路是把通信管理从 GPU 挪到 CPU，让数据路径不再消耗 SM 和 staging 显存。

- **CPU 编排 + 协程**：每个 process group 一个 CPU 线程，以协程方式执行 collective 的网络部分，可在运行时动态决定数据怎么搬；NVLink 域内的操作则完全在生成的内核里完成。
- **零拷贝、引擎调度传输**：每次操作只交换一次地址和 key，NIC 直接从源用户 buffer 读到目标 buffer，每个 chunk 一个信号 flag，RDMA 路径上不需要 staging buffer 和 CTA 计算。
- **编译式计划 + 即时内核生成**：collective 被编译成计划，按需生成内核，配合轻量 runtime 执行；采用 rail-aligned 的分层 collective 做拓扑感知搬运。

#### 关键结果
在 GB300 上，相对 NCCL 最快模式，各配置几何平均加速 1.44–1.98x，最高 4.98x；传输 671B 参数模型耗时 0.5 s，比 PyTorch DTensor 快 32x。摘要未给出更多量化结果（如具体 collective 类型、集群规模、消息大小分布）。

#### 为什么值得你关注
如果通信能不再占用 CTA 和 staging 显存，就意味着通信与计算可以真正解耦：省下的 SM 和显存可直接还给训练/推理内核，对 MoE 的 AllToAll、RL 后训练中的高频权重同步这类通信密集场景尤其有价值。编译式计划 + 分层拓扑搬运也提供了一条替代「每个 collective 手写拓扑优化」的工程路径，且已开源，可迁移性值得评估。

#### 局限与疑点
- **编译开销与形状敏感性**：新 shape 首次调用需 1–2 秒编译，大计划更久；对动态 shape 频繁变化的推理或 RL 场景，摊销是否成立存疑。
- **数据路径约束**：buffer chunk 两端必须连续，非连续部分要走临时 buffer 加拷贝；数据固定以 16 字节为单位且不可配置；TMA tensor map 尚未支持。
- **证据边界**：加速比是「per configuration」的几何平均，摘要未说明配置集合、集群规模与基线版本细节；与 NCCL 零拷贝/对称内存路径的对比是否公平（后者本身是 opt-in 且路径受限）需要看正文表格确认。

**入选理由**：命中方向：LLM 训练系统(64%)、内核 / 编译 / 硬件(16%)；有开源实现：facebookresearch/moodist；摘要含 5 处量化结果

### 4. [BFPS: A Bidirectional Folded Prefix Scan Context Parallelism for Linear Attention](https://arxiv.org/abs/2612.46190v1)
`2612.46190` · cs.AI

**综合 0.74**（规则 0.55 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 线性注意力zigzag上下文并行前缀扫描，通信对数深度

#### 一句话
BFPS 用双向折叠前缀扫描，在 zigzag 分区下以对数通信深度恢复线性注意力的边界状态。

#### 要解决的问题
线性注意力（如 GDN、KDA）的循环状态更新是非对角仿射变换，做 context parallelism 时每个 rank 需要前序所有 token 的边界状态。zigzag 分区虽然平衡了因果注意力负载，但每个 rank 上的两块 chunk 在序列中不连续，必须分别恢复两个不同的前缀状态。现有做法要么串行传递状态（LASP，形成依赖链），要么 AllGather 全部仿射摘要（KCP/FLA-CP，通信与存储开销大）。

#### 方法核心
把问题形式化为对 chunk 级仿射摘要的保序前缀扫描，分三阶段完成：
- **成对折叠**：相邻 rank 交换一次仿射摘要，把各自的两块 chunk 组合成连续的两-chunk 区间，从而把 zigzag 的不连续问题转成连续区间上的扫描。
- **双向并行扫描**：奇数与偶数 rank 域分别在序列的前半和后半上并发执行前缀扫描，无需重新分发 chunk。
- **一轮分发恢复**：用一轮通信把前缀分发给各 rank，恢复两个边界状态；配合 head-group pipelining 让计算与通信重叠。
理论性质：通信深度与单设备传输量均为对数级，临时存储为常数级（不随 CP size 增长）。

#### 关键结果
- 256 张 Ascend 950DT NPU、每 NPU 16K 序列长度下，KDA 算子相对 KCP 加速 2.36×（结论部分另称相对 LASP 也有加速，但正文数字缺失）。
- 1B hybrid 模型（3 层 KDA 交错 1 层 MLA）、每 NPU 1K 序列长度下，端到端训练吞吐相对 KCP 提升 49.7%。
- KDA scan 的临时显存随 CP size 增大近似保持常数。
- 摘要未给出相对 LASP 的具体加速比数字。

#### 为什么值得你关注
线性注意力 + hybrid 架构的长上下文训练正卡在 CP 的边界状态恢复上，BFPS 把 zigzag 分区与非对角转移这两个此前难以兼得的条件同时支持，且临时显存不随 CP 规模膨胀——这对显存受限的长序列训练是直接可部署的收益。对数通信深度 + head-group 流水线的组合，也提示了在非 NVIDIA 硬件（此处为 Ascend）上做 CP 通信优化的可行路径。

#### 局限与疑点
- 实验全部在 Ascend 950DT + FSDPTurbo 上完成，未给出 GPU 平台或跨硬件可迁移性证据；结论能否外推到其他互联拓扑存疑。
- 端到端吞吐只在 1B 模型、每 NPU 1K 序列长度下测得，规模偏小，缺少更大模型/更长序列的 scaling 数据。
- 对比基线中 LASP-2 因与 KCP 通信模式相同被省略，ZeCO 因依赖对角转移无法用于 KDA，实际有效基线主要是 KCP 与改造后的 LASP，基线覆盖偏窄；且摘要未报告与 No-CP 的差距，难以判断 CP 开销是否已接近可忽略。

**入选理由**：命中方向：LLM 训练系统(60%)、新模型结构 / 新算法(60%)

### 5. [CASS: Critical-Path-Aware Scheduling for Self-Speculative Decoding in Looped Language Models](https://arxiv.org/abs/2612.46493v1)
`2612.46493` · cs.AI

**综合 0.73**（规则 0.51 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 循环模型自投机解码的关键路径调度，加速2.6-6.5x

#### 一句话
CASS 为循环语言模型的自推测解码引入关键路径感知调度，按边际 GPU 延迟挑选候选批次。

#### 要解决的问题
循环语言模型靠复用共享 Transformer block 增加有效深度，但逐 token 串行递归严重拖慢自回归解码。自推测解码可跨位置、跨深度流水线化候选 token，然而无差别扩大执行批次会把算力浪费在最终被拒绝的分支上，并抬高每步延迟。作者在 32 条 LoopFill trace 中观察到 65.03% 的执行行（51,416/79,069）属于最终被拒绝的分支。

#### 方法核心
- **跨调用生命周期管理**：可逆地暂停尚无支撑的子树，保留 hidden state 与 KV cache，把后缀检索推迟到下一次可执行主链建立时，避免丢弃已算状态。
- **调用内依赖闭包选择**：候选必须连同其因果前置祖先一起评估，因为同深度的父子节点存在依赖，单独推进父节点仍会被子节点卡住。
- **关键路径代理目标**：在因果闭包下，一步关键路径收益恰好退化为节点可加的终止概率质量，因此可用快速联合批次选择，并以 profile 出的 Pre / Core / Coda CUDA Graph 成本为批次定价。
- **权衡逻辑**：只有当未来等待时间的期望减少超过当前批次扩张的边际延迟时，才值得多执行候选。

#### 关键结果
- RTX 4090 上，五个 checkpoint（Ouro-1.4B/2.6B 及其 Thinking 版本、Huginn-3.5B）相对 full-depth AR 加速 2.64×–6.48×；在全部 10 个 Main Suite / Spec-Bench 面板上比最快竞争方法高 4.8%–18.1%。
- 与最大宽度执行对比，递归计算减少 37.9%–40.9%，且四个 model–GPU 设置吞吐均提升。
- 相对 LoopFill，Graph Work 降低 32.8%–45.3%。
- RTX A6000 上 Main Suite 相对 AR 加速 7.15×。
- 引言中的对照：56 条 token 匹配的 Huginn 请求上，选择性调度比 Static W32 多 336 次串行调用，但吞吐仍高 1.80%。

#### 为什么值得你关注
循环/递归深度模型是当前新架构探索的一个方向，其解码瓶颈与标准 Transformer 不同——瓶颈在深度方向的串行依赖而非 KV cache 容量，CASS 把「调度」而非「算子」作为优化对象，对这类模型的部署吞吐有直接意义。其「依赖闭包 + 边际延迟定价」的思路也可迁移到其他带因果依赖的推测执行场景（如树状 draft、多步验证）。CUDA Graph 分角色（Pre/Core/Coda）成本建模的做法，对实际推理引擎的 graph 捕获与批次形状管理有参考价值。

#### 局限与疑点
- 仅覆盖单请求、greedy decoding、batch size 1；采样生成与多请求 continuous batching 下候选行会竞争共享 GPU 宽度桶，方法是否成立未验证，作者自己也将其列为未来工作。
- 依赖离线角色成本 profiling 与 readout 校准，且只用一步 lookahead 代理；在线校准与多步价值估计缺失，换硬件或换模型可能需要重新标定。
- 基线均为同期未发表/预印本方法（WaveFront、LoopFill、LoopSkim、CopyLoop），且对比只在两个循环模型家族、五个 checkpoint 上完成，泛化性证据有限；摘要未给出与标准 draft-model 推测解码的对比。

**入选理由**：命中方向：LLM 推理与服务(60%)、新模型结构 / 新算法(32%)；摘要含 4 处量化结果

## 也值得关注

- **[0.72] [Read Once, Loop Many: Fast Long-Context Decoding for Looped Language Models](https://arxiv.org/abs/2612.46794v1)** — 循环模型KV复用免训练，vLLM解码提速3.3倍，系统价值高。
- **[0.70] [RelaySpec: Adapting Frozen Speculative Drafters With Linear Maps](https://arxiv.org/abs/2612.46444v1)** — 冻结草稿模型线性适配新目标，投机解码复用性强，vLLM实测扎实
- **[0.70] [ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090](https://arxiv.org/abs/2612.47041v1)** — 32GB单卡跑95B模型2M上下文，自研C++/CUDA引擎
- **[0.70] [When Mismatches Overlap: Concurrent Verification for Speculative Decoding](https://arxiv.org/abs/2612.46503v1)** — 并发处理多个待决失配的投机解码验证器，直接提升草稿复用率
- **[0.69] [Draft Sparse Attention for Parallel Speculative Decoding](https://arxiv.org/abs/2612.46644v1)** — 并行投机解码的稀疏注意力草稿，复用目标模型权重免索引器
- **[0.69] [Think Long, Read Once: Reasoning Models Still Pay for the Size of Their Input](https://arxiv.org/abs/2612.46915v1)** — 揭示推理模型冻结KV缓存稀释问题，提出零增长刷新修复，系统意义强
- **[0.69] [CapsuleGQA: Group-Adaptive Attention Decoding on Multi-HBM Arm SME Servers](https://arxiv.org/abs/2612.46264v1)** — Arm SME多HBM域GQA解码协同设计，组自适应分块与调度
- **[0.68] [Seele: Towards Efficient and Scalable Lean Formalization](https://arxiv.org/abs/2612.45759v1)** — Lean4集群级构建系统，冷构建加速3-57倍，工程扎实可复现
- **[0.67] [Where Should Capacity Go? Rethinking Channel Pruning in Mixture-of-Experts Language Models](https://arxiv.org/abs/2612.46404v1)** — MoE专家内通道剪枝的容量分配解耦，精度提升9-16点
- **[0.66] [Bounded Visual-Token Memory for Streaming VLMs: Structural Priors, Granularity, and Readout Dilution](https://arxiv.org/abs/2612.47016v1)** — 流式VLM有界视觉token记忆，双预算约束下系统化实验，对长上下文推理系统有参考价值。
- **[0.66] [Structural-Content Decoupled Graph Neural Network for Efficient Web Agent World Modeling](https://arxiv.org/abs/2612.46670v1)** — 用轻量GNN做DOM变更预测替代自回归世界模型，延迟降约180倍
- **[0.64] [REDKNOT-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash](https://arxiv.org/abs/2612.46785v1)** — 跨前缀KV复用运行时，直击多agent推理成本，但摘要缺实验细节

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [Cast: Locality-Aware Co-location for Efficient Multi-Agent LLM Serving](https://arxiv.org/abs/2612.46239v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.76** |
| 2 | [LegatoServe: Goodput-Optimized Serving for Real-Time Streaming Text-to-Speech](https://arxiv.org/abs/2612.46294v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.76** |
| 3 | [Moodist: GPU Collectives as CPU-Driven Compiled Plans](https://arxiv.org/abs/2612.45769v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.74** |
| 4 | [BFPS: A Bidirectional Folded Prefix Scan Context Parallelism for Linear Attention](https://arxiv.org/abs/2612.46190v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.74** |
| 5 | [CASS: Critical-Path-Aware Scheduling for Self-Speculative Decoding in Looped Language Models](https://arxiv.org/abs/2612.46493v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.73** |
| 6 | [Read Once, Loop Many: Fast Long-Context Decoding for Looped Language Models](https://arxiv.org/abs/2612.46794v1) | 1.00 | 0.80 | 0.80 | 1.00 | 1.00 | **0.72** |
| 7 | [RelaySpec: Adapting Frozen Speculative Drafters With Linear Maps](https://arxiv.org/abs/2612.46444v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 8 | [ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090](https://arxiv.org/abs/2612.47041v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.70** |
| 9 | [When Mismatches Overlap: Concurrent Verification for Speculative Decoding](https://arxiv.org/abs/2612.46503v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 10 | [Draft Sparse Attention for Parallel Speculative Decoding](https://arxiv.org/abs/2612.46644v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.69** |
| 11 | [Think Long, Read Once: Reasoning Models Still Pay for the Size of Their Input](https://arxiv.org/abs/2612.46915v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.69** |
| 12 | [CapsuleGQA: Group-Adaptive Attention Decoding on Multi-HBM Arm SME Servers](https://arxiv.org/abs/2612.46264v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.69** |
| 13 | [Seele: Towards Efficient and Scalable Lean Formalization](https://arxiv.org/abs/2612.45759v1) | 0.80 | 0.80 | 1.00 | 0.80 | 0.80 | **0.68** |
| 14 | [Where Should Capacity Go? Rethinking Channel Pruning in Mixture-of-Experts Language Models](https://arxiv.org/abs/2612.46404v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.67** |
| 15 | [Bounded Visual-Token Memory for Streaming VLMs: Structural Priors, Granularity, and Readout Dilution](https://arxiv.org/abs/2612.47016v1) | 0.80 | 0.80 | 1.00 | 0.80 | 0.80 | **0.66** |
| 16 | [Structural-Content Decoupled Graph Neural Network for Efficient Web Agent World Modeling](https://arxiv.org/abs/2612.46670v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 17 | [REDKNOT-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash](https://arxiv.org/abs/2612.46785v1) | 1.00 | 0.80 | 0.40 | 0.80 | 0.60 | **0.64** |
| 18 | [Tandem: A Unified-Memory Dual-Engine Inference System for MiniMax-H3-Image on AMD Ryzen AI MAX+ 395](https://arxiv.org/abs/2612.46549v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.64** |
| 19 | [DCA$^{2}$: $\underline{D}$irection-$\underline{C}$orrected $\underline{A}$daptive $\underline{Ca}$che Reuse for Efficient Multimodal Diffusion Inference](https://arxiv.org/abs/2612.46222v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 20 | [Neural-to-Symbolic Web Content Extraction at Billion Scale](https://arxiv.org/abs/2612.46084v1) | 0.60 | 0.80 | 0.60 | 0.80 | 0.80 | **0.62** |
| 21 | [Reducing the Latency and Communication of Fault Tolerant Fast Matrix Multiplication Algorithms](https://arxiv.org/abs/2612.46330v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.61** |
| 22 | [Lightning Vision: A Roadmap to the Accuracy-Efficiency Frontier of Reasoning Vision-Language Models through On-Policy Distillation](https://arxiv.org/abs/2612.46155v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.61** |
| 23 | [DiTQ: Timestep-Aware Rotation-Efficient Diffusion Transformers Quantization](https://arxiv.org/abs/2612.46383v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.59** |
| 24 | [From Weight Sharing to Circuit Reuse: Enabling Silent Serial Computation in Looped Transformers](https://arxiv.org/abs/2612.46180v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.60 | **0.59** |
| 25 | [Non-Orthogonal Binary Hypercube Quantization for Discrete Visual Tokenization](https://arxiv.org/abs/2612.46560v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.60 | **0.59** |
| 26 | [Synthetic Corpus Callosum: Generative Affine Relays Beyond Plato's Key and the Rank of the World Conjecture](https://arxiv.org/abs/2612.47086v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.60 | **0.58** |
| 27 | [ARISE: AI-RAN Infrastructure Sharing and Elastic Orchestration](https://arxiv.org/abs/2612.47152v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.58** |
| 28 | [Why Do LLM Guardrails Overturn Correct Decisions? Diagnosing and Repairing Late-Layer Errors](https://arxiv.org/abs/2612.45942v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 29 | [Human-Readable Values Improve Hallucination Detection by Decision Models: A Pre-Specified Study of Tool-Result Formats for Reply Validation](https://arxiv.org/abs/2612.46346v1) | 0.60 | 0.60 | 1.00 | 0.60 | 0.80 | **0.58** |
| 30 | [Token-Efficient Reasoning in Large Language Models: Understanding, Methods, and Evaluation](https://arxiv.org/abs/2612.46268v1) | 0.60 | 0.40 | 0.80 | 0.60 | 0.80 | **0.58** |
| 31 | [BaseQuant: High-Fidelity Quantisation for Local LLM Inference](https://arxiv.org/abs/2612.45785v1) | 0.80 | 0.40 | 0.60 | 0.60 | 0.80 | **0.57** |
| 32 | [XFaaS: Cost- and Latency-Aware Placement and Fusion of FaaS Workflows across Public Clouds](https://arxiv.org/abs/2612.45959v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 33 | [Continual Self-Improvement for Personal Agents](https://arxiv.org/abs/2612.46397v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.56** |
| 34 | [MnemBound: Fragment-Faithful, Event-False Recall in Multi-Tenant Agent Memory](https://arxiv.org/abs/2612.46914v1) | 0.40 | 0.80 | 0.80 | 0.60 | 0.80 | **0.56** |
| 35 | [A Deep Dive into Privileged Critics for Agentic RL](https://arxiv.org/abs/2612.46772v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 36 | [How the storage format of methylation knowledge affects the accuracy and efficiency of AI agents](https://arxiv.org/abs/2612.46034v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 37 | [TickSSM 4: Bounded-Drive Oscillatory State Space Models for Full Limit Order Book Microstructure Forecasting](https://arxiv.org/abs/2612.47039v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.55** |
| 38 | [Same Checkpoints, Opposite Conclusions: How Evaluation Choices Shape Measured Evidence Use Across Post-Training](https://arxiv.org/abs/2612.46119v1) | 0.40 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |
| 39 | [WoRV-0: Native Robot Control with Memory and Reasoning from Simulated Demonstrations](https://arxiv.org/abs/2612.47164v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.54** |
| 40 | [Step-Opt++: Evolutionary Data Synthesis and Solver-Verified Learning for LLM-Based Optimization Modeling](https://arxiv.org/abs/2612.46786v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.53** |
| 41 | [Two Birds, One Token: A Shared Representation for Unified World Modeling and Policy Learning in Minecraft](https://arxiv.org/abs/2612.46165v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.53** |
| 42 | [Zero Wrong Actions Is Not Robustness: Multi-Objective Search for Stale-State Handoffs in LLM Agents](https://arxiv.org/abs/2612.45789v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.60 | **0.52** |
| 43 | [Physically Aware Post-Training for Diffusion-Based Protein Dynamics](https://arxiv.org/abs/2612.46024v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.52** |
| 44 | [MAS-World: Benchmarking Long-Horizon Multi-Agent Systems in a Shared Game World](https://arxiv.org/abs/2612.46738v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.52** |
| 45 | [MemResidue: Measuring Risk Propagation in Evolving Agent Memory](https://arxiv.org/abs/2612.47006v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.52** |
| 46 | [Parallel Jellyfish Merkle Tree Construction and Storage for Blockchain State Commitment](https://arxiv.org/abs/2612.47003v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.52** |
| 47 | [TydFlow 1.0: Sign-Equivariant Multi-Resolution Causal State Models with Non-Parametric Series Memory for Universal Time-Series Forecasting](https://arxiv.org/abs/2612.46161v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 48 | [Cadence: bounded two-tempo recursive self-improvement in language-model agents](https://arxiv.org/abs/2612.46053v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.51** |
| 49 | [Domain-Specific Attacks are Necessary for Measuring Agent Robustness](https://arxiv.org/abs/2612.45896v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 50 | [Beyond Attack Success Rates: Understanding and Evaluating Cross-Agent Attacks with MASRange](https://arxiv.org/abs/2612.45723v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 51 | [When the Gate Does Not Gate: Bounded Memory Injection with Normalized Direction for Vision-Language-Action Models](https://arxiv.org/abs/2612.46477v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.48** |
| 52 | [TeamworkBench: A Paradigm-Agnostic Benchmark for Multi-Agent Collaboration in Minecraft](https://arxiv.org/abs/2612.45869v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.48** |
| 53 | [SPOF-Bench: Matched-Budget Evaluation of Multi-Hop Fourth-Party Risk Across LLM Agents and System-1 Decision Models](https://arxiv.org/abs/2612.46406v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.60 | **0.48** |
| 54 | [TopoBound: From Pixel Proximity to Path Topology for Vision-Language Reasoning on Dense Maps](https://arxiv.org/abs/2612.46826v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.47** |
| 55 | [VISPO: Verification-State-Aware Policy Optimization for Reliable Multimodal Reasoning](https://arxiv.org/abs/2612.46157v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.47** |
| 56 | [Agentic IoT Benchmarking Through End-to-End Evaluation of Small-Large Model Collaboration](https://arxiv.org/abs/2612.46468v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.80 | **0.46** |
| 57 | [PATH: Policy Learning for Audio-Grounded Tool Use in Hop-Aware Agentic Retrieval-Augmented Spoken Question Answering](https://arxiv.org/abs/2612.46021v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.46** |
| 58 | [Recursive Self-Improvement for Chip Design: From AI-Assisted EDA Toward the Compute Flywheel](https://arxiv.org/abs/2612.46393v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.80 | **0.45** |
| 59 | [AoG: Uncertainty-Guided Adaptive Reasoning over Knowledge Graphs](https://arxiv.org/abs/2612.46789v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.43** |
| 60 | [Zero-Shot Evaluation of Originality in Fluent Creative Writing](https://arxiv.org/abs/2612.46127v1) | 0.20 | 0.40 | 0.40 | 0.20 | 0.60 | **0.35** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

本次生成 LLM 用量：13 次调用 · 输入 35544 tokens · 输出 7378 tokens · 缓存命中 0 次。

自检：`python -m paper_radar digest --day 2026-12-29` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
