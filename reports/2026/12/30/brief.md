# 2026-12-30 · 论文雷达

> 候选 170 篇 · 评分 170 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.OS · 模型：deepseek-chat · 生成于 2026-12-31 08:44

## 今日重点

### 1. [GGUFlash: An Inference Engine for Fast, Lossless Speculative Decoding of Quantized GGUF LLMs](https://arxiv.org/abs/2612.48743v1)
`2612.48743` · cs.CL、cs.DC

**综合 0.83**（规则 0.68 / LLM 0.92） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 0.80

> GGUF无损投机解码引擎，解决混合架构状态回滚，实测提速显著

#### 一句话
GGUFlash 为量化 GGUF 模型实现严格无损的投机解码，解决混合架构下验证破坏输出一致性的问题。

#### 要解决的问题
量化 GGUF 模型单流自回归解码受内存带宽限制，每生成一个 token 都要读一遍权重。投机解码本可分摊权重读取成本，但在现代混合架构上，并行多行验证会改变浮点归约顺序、消耗随机数，导致接近的 token 决策翻转；更严重的是，Gated DeltaNet 这类循环层会原地覆写状态，被拒绝的 draft 会污染后续 token，输出被静默改变。

#### 方法核心
- **加载时权重重排**：把混合 GGUF 量化在 load time 重打包成 tensor-core 布局，使一次权重读取同时验证 anchor token 和候选块，并放进捕获的执行图中。
- **行不变归约与确定性采样**：固定归约顺序、确定性 expert 分组、position-keyed sampling，保证输出与 block size 无关，从而做到严格无损。
- **tape-and-fold 状态回滚**：借鉴 Splash 的机制，循环层只对已接受的 token 提交状态更新，避免被拒绝的 draft 污染原地状态。
- 支持 suffix lookup 与 DFlash/DFlash 2 两种 drafter，覆盖 dense、Gated DeltaNet hybrid、MoE 三类架构，提供 CLI 与 OpenAI 兼容 server。

#### 关键结果
H100 上相对 plain llama.cpp 加速 2.96–6.21x，相对 llama.cpp 原生 DFlash(2) 加速 1.29–1.88x，长 prompt prefill 加速 2.0–3.8x（相对自身 plain decoder 为 2.16–4.40x）。在 H100、A100、RTX PRO 6000 上共 5,400 次 greedy 与随机采样运行中，输出与 plain decoding 逐 token 一致。评测覆盖三个 Qwen 模型、MT-Bench/HumanEval/GSM8K 各 80 条 prompt，context 2,048，生成 256 token。

#### 为什么值得你关注
「无损」是投机解码能否用于可复现 benchmark 和严格评测的关键门槛，这篇把浮点归约顺序和循环状态回滚这两个容易被忽略的正确性问题显式处理了，对任何在混合架构（线性注意力 + MoE）上做 block verification 的引擎都有参考价值。tape-and-fold 的回滚思路可直接迁移到其他带原地状态的架构。pip 分发 + OpenAI 兼容 server 降低了部署门槛。

#### 局限与疑点
- 仅支持单 GPU、仅覆盖三个 Qwen 模型族，多 GPU 并行与非 Qwen backbone 未支持；Blackwell（sm_120）kernel 尚未实现。
- 作者自述：顺序神经 drafting 在超过 4 条并发 27B 流时会被 plain batching 反超，说明吞吐优势只在低并发区间成立。
- 加速比不含模型加载与网络 I/O；采样一致性依赖固定 KV 精度、prefill chunking 和 64-candidate top- 预过滤等前提，换配置后是否仍无损未验证。

**入选理由**：命中方向：LLM 推理与服务(100%)、新模型结构 / 新算法(64%)；有开源实现：chi2liu/gguflash；摘要含 5 处量化结果

### 2. [GhostCake: Your GPU Doesn't Need the Recurrent State](https://arxiv.org/abs/2612.47987v1)
`2612.47987` · cs.DC

**综合 0.80**（规则 0.57 / LLM 0.92） · 相关性 1.00 · 新颖性 1.00 · 严谨性 0.80 · 影响力 1.00 · 清晰度 0.80

> 将稀疏线性注意力状态卸载到主机内存，编译生成CPU更新，吞吐大幅提升

#### 一句话
GhostCake 把稀疏线性注意力的超大 recurrent state 放到 host memory，用编译器从 GPU kernel 自动生成 CPU 原地更新，换取 decode 并发度。

#### 要解决的问题
高吞吐 decode 靠 batching 摊薄每步固定的权重读取与 kernel launch 开销，但 Sparse Delta Memory（SDM）这类稀疏线性注意力的 per-request state 可达 GB 级，留在 GPU 上直接限制 batch size、让算力闲置。已有的 KV cache offload 方案针对的是 append-only 结构，而这里每个 token 都要原地改写旧行、只碰极少数据、且依赖模型专属 GPU kernel，tradeoff 完全不同。

#### 方法核心
- **共享 decode step + 分层放置**：所有请求（GPU 上的和 host 上的）共用同一个 decode step，部分 state 留在 GPU，其余放 host memory 以换取并发度。
- **pinned CPU 线程原地更新 host 行**：CPU 线程直接改写 host 上的 state 行，并先返回 GPU 所需的输出依赖，把写回延后（deferred writes），从而把关键路径压到最短。
- **编译器派生 CPU 更新**：从每个模型已编译的 GPU kernel 直接推导出对应的 CPU 更新逻辑，保证跨层级的 bit-level 输出一致——这是让 offload 对模型透明、可迁移的关键。
- **代价模型指导拆分**：用「每 token 触碰的 state 比例」对比「链路在一步时间内能搬运的 GPU state 比例」来决定是否值得 offload，本质是把 five-minute rule 用到 batch 上。

#### 关键结果
- 消费级 GPU 上，较大的 SDM 模型 decode 吞吐提升 4.5x，较小的 SDM 模型提升 2.2x（相对全 GPU 解码）。
- 在紧 token-latency 目标、随机到达下，跑较大 SDM 模型的服务器 queueing goodput 提升 7.55x。
- 代价模型与实测吻合：SDM-7B 在 24 GB GPU 上预期 3.99、实测 3.99；SDM-1.4B 在 24 GB 上预期 1.58、实测 1.53；96 GB 上分别为 1.16/1.17 和 0.91/0.88。
- 反例：full-attention Llama-3-8B 在 4,096 token 下每 token 触碰 100% state，远超 6%（PCIe）/27%（CPU 内存带宽）的阈值，实测增益 1.00；RAM-Net-1.3B 用 1.6% 对 0.5% 阈值，offload 失败。
- CPU 侧关键路径很短：RTX 4090 上 SDM-1.4B（12+24 请求）answer compute 占 7.06 ms 中的 0.62 ms（9%），SDM-7B（2+8）占 19.67 ms 中的 0.52 ms（3%）；H20 上占每步 7%–16%。

#### 为什么值得你关注
这是把「稀疏线性注意力的 state 访问模式」变成系统优势的一个干净案例：每 token 只碰 0.2% 的 state，使得 host memory 从「慢速后备」变成「可用的并发扩容层」，直接改变长上下文服务的 batch size 上限与单卡可部署性。更值得借鉴的是编译器那条路——从 GPU kernel 自动派生 bit-exact 的 CPU 更新，避免了为每个新模型手写 offload 路径，这对快速迭代的稀疏注意力/线性注意力架构尤其重要。代价模型本身也可直接拿来做「这个模型值不值得 offload」的判据。

#### 局限与疑点
- 实验规模偏小：主结果集中在 SDM-1.4B / SDM-7B 两个模型、24 GB 与 96 GB 两档 GPU，且 4.5x/7.55x 是相对「全 GPU 解码」的对比，缺少与 SparseServe 等已有 offload 系统的端到端吞吐对比（SparseServe 只被用来校准代价模型）。
- 摘要与正文都强调 bit-level 一致性，但未给出跨层级数值误差的量化统计；「reproducing bit-level outputs」的验证范围（多少层、多少 token、是否覆盖所有 kernel 变体）不明确。
- 适用边界很窄且被作者自己承认：full attention 和 RAM-Net 这类每 token 触碰比例高的结构完全无收益，收益高度依赖「每 token 触碰 state 比例 < 链路搬运比例」这一条件；此外正文提到 RAM-Net 上代价模型高估达 39%（忽略 per-head 开销），说明模型对多头结构的外推仍不可靠。

**入选理由**：命中方向：LLM 推理与服务(64%)、新模型结构 / 新算法(44%)；摘要含 3 处量化结果

### 3. [WaveFit: Wave-Aware Split Selection for INT4 KV-Cache Decode Attention](https://arxiv.org/abs/2612.48034v1)
`2612.48034` · cs.LG、cs.DC

**综合 0.76**（规则 0.55 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 0.80 · 清晰度 0.80

> INT4 KV解码注意力波感知切分，混合长度批次内核提速2.87倍

#### 一句话
WaveFit 用更小 thread block 翻倍 wave 容量，并按序列长度做 wave-aware split 选择，提升 INT4 KV-cache decode attention 在混合长度 batch 下的并行度。

#### 要解决的问题
INT4 KV cache 理论上能把 KV 读取流量降到 1/4，但实际加速受限于 GPU 如何把工作分配到各序列上。现有 attention kernel 常把 thread block 限制在单个 execution wave 内，大 batch 混合长度场景下长序列拿不到足够并行度，短序列跑完后大量 SM 空转。FOSCAR 在 H200 的 94 个混合长度 batch 上相对 BF16 FA3 的中位加速远低于带宽理论收益，说明瓶颈在调度而非量化格式本身。

#### 方法核心
- **更小 thread block 翻倍 wave 容量**：每个 CTA 只用一个 warpgroup，把 load 与计算合并，H200 上 FP16 CTA 并发数从 264 提到 528（每 SM 4 个 CTA），INT8 与一个 FP16 变体可到 5 个 CTA/SM。
- **wave-aware split selection**：用时间模型在 wave 预算内为各序列分配 split 数，显式权衡「给长序列更多并行」与「多开一个 wave + 额外 reduction」的代价；短序列不再被盲目切分，避免把长序列的尾部推进第二个 wave。
- **复用预算**：选定预算后按比例重算 split 数，适配不同 CTA 容量变体，避免二次搜索；partial output 可原地合并以省一次 kernel launch。

#### 关键结果
- 94 个混合长度 batch 上，相对 FOSCAR 中位 kernel 加速 2.87x；中位有效 KV 带宽从 1.56 TB/s 升到 3.89 TB/s。
- 消融：仅换小 thread block 的累计加速为 1.10x，加上 wave-aware split selection 后到 2.62x，说明增益主要来自 split 选择。
- vLLM 中，长上下文填满 KV cache 时吞吐为 FOSCAR 的 1.65–1.85x。
- 全部 94 个 batch 上，相对 FP64 attention 的误差低于 Zhang FP4 最快模式。
- 另有 58 个混合长度 batch 的独立验证集（batch size 64/128）。

#### 为什么值得你关注
这是典型的「量化省下的带宽被调度吃掉」问题：INT4 KV cache 的收益上限取决于 kernel 能否把长序列摊到足够多 SM 上，WaveFit 把 split 选择从固定策略变成带代价模型的自适应决策，对长上下文 serving 的吞吐和显存/带宽利用率都有直接影响。方法本身（小 CTA + 时间模型选 split）不依赖具体量化格式，思路可迁移到其他 KV 量化方案和不同 GQA 配置。

#### 局限与疑点
- 时间模型绑定 H200 的 wave 容量和六种 GQA 配置的独立计时系数，换 GPU 需重新标定；kernel 目前仅支持 Hopper 架构，可移植性未验证。
- 对比基线中 FOSCAR 的「tuned」版本已扫 15 个固定 split 数取最优，WaveFit 仍胜出，但摘要未说明该最优 split 是逐 batch 离线搜索还是可在线获得，若需离线搜索则对比不完全公平。
- 评测集中在单层 decode attention 延迟与 vLLM 吞吐，未给出端到端生成质量或长上下文任务精度数据；混合长度 batch 由 trace 采样构造，真实线上长度分布下的收益仍需验证。

**入选理由**：命中方向：LLM 推理与服务(92%)、新模型结构 / 新算法(16%)；摘要含 5 处量化结果；包含消融实验

### 4. [AgentSession: A Session Protocol for Low-Overhead LLM Agent Serving](https://arxiv.org/abs/2612.48137v1)
`2612.48137` · cs.DC

**综合 0.74**（规则 0.54 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> agent会话协议，减少重复传输与重渲染，TTFT与线缆开销大幅下降

#### 一句话
把多轮 agent 对话变成一等 serving 对象，用 session 协议替代每轮重发全量 transcript。

#### 要解决的问题
Agent 每轮只追加几百 token，但现有 serving 接口是 request-oriented：harness 重发整段历史、gateway 重新渲染和 tokenize、引擎虽已有 prefix cache 却缺少 session 级的 delta、生命周期、准入与安全重同步契约。结果是 wire 字节、控制面开销和 KV 生命周期管理都随轮次线性膨胀，且历史被压缩或改写后缺乏确定性的回退路径。

#### 方法核心
- **协议层而非缓存层**：定义 canonical message delta（含 tool-call JSON）、ContextLease 生命周期（TTL、budget、priority、tombstone、journal、fork）和五条不变量，复用现有 prefix-cache 原语。
- **引擎原生拼接**：native 模式只发送 suffix token ids 加 session epoch/rid/offset；offset 取父 lease 已关闭 ids 加生成后缀与新 prompt 的最长公共前缀，只传 offset 之后的部分。
- **严格校验与确定性回退**：strict 模式校验本地重建与引擎 token echo；非 append-only（负 offset 或回退）永不原生续接，转为 full resync。epoch 在 full 请求、fork 分支续写、max-turn 时轮转。
- **改动极小**：核心引擎仅一行 patch 转发 session_params；流式改写与 share_history 作为 out-of-tree plugin 通过 sglang 官方 entry point 加载，默认路径走非流式原生拼接。

#### 关键结果
单张 A100 80GB、Qwen4-35B-A3B BF16、TP=1、loopback：38k 客户端 wire 降 72.2x（121.7 KB → 1.69 KB），引擎请求体降 34.1x，median TTFT 降 35.1%（390.0 → 253.2 ms）；BFCL v4 前 20 个多轮任务协议 wire 降 35.5x，252/252 delta 请求 state ok、零错误零 resync；pi 1.12.0 delta-turn wire 降 3.1–101.6x；C=1–4/12k 共享前缀 fleet 的 batch wall 降 1.70–2.52x，full-turn TTFT 降 3.51–5.55x。作者明确说明收益来自协议层，decode 与工具执行不在范围内。

#### 为什么值得你关注
这是把 agent 多轮场景的「重复传输 + 重复 tokenize + 无主 KV」问题从缓存优化提升到接口契约的尝试，且核心引擎改动只有一行，迁移成本低。对推理服务而言，它直接影响 gateway 控制面 CPU、网络字节和 KV lease 的准入/淘汰策略，是 prefix cache 之上缺失的那层 session 语义。若你的 harness 与引擎之间已有自研 delta 逻辑，这套协议可作为对照基线。

#### 局限与疑点
- **证据面窄**：单模型、单卡、单 harness，BFCL 仅前 20 题单次运行；作者自己承认轨迹发散，fresh-token 与 wall 观测不是受控加速比。
- **fleet 收益被模板预热主导**：作者明说 cold round 已复用缓存前缀，增益主要来自 template-prewarm，且排除了 template-prime 时间，C=1–4 的 1.70–2.52x 需谨慎解读。
- **生命周期管理未闭环**：硬预算超卖会引发 eviction/resync 抖动（120k 预算下 6 个 32k session 产生 9 次 eviction、零稳定存活），admission backpressure 被列为 future work；gateway 是单进程原型，内存 journal、无认证/TLS、无崩溃恢复，priority 调度未在 Qwen4 上复评。

**入选理由**：命中方向：LLM 推理与服务(60%)、Agent / 工具调用(44%)；摘要含 13 处量化结果

### 5. [How Much Speedup Is Left for Speculative Decoding on MoE Models?](https://arxiv.org/abs/2612.47734v1)
`2612.47734` · cs.AI

**综合 0.73**（规则 0.54 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 系统分析MoE投机解码加速上限，揭示专家稀疏性限制与卸载场景收益

#### 一句话
系统拆解 MoE 上 speculative decoding 的理想与实测加速差距，指出瓶颈在验证阶段专家加载而非草稿长度。

#### 要解决的问题
Speculative decoding 在 dense 模型上靠并行验证复用权重来加速，但 MoE 的稀疏性反而限制了这种复用：验证一个 block 需要加载该 block 内所有 token 选中的专家并集，草稿越长、额外专家越多，验证成本可能吞掉收益。现有研究报告的加速从大幅提升到直接变慢都有，且目标模型、drafter、部署方式各不相同，导致无法判断该优化「多预测 token」还是「降低验证成本」。

#### 方法核心
作者把问题拆成两层来测量，而不是直接比较端到端速度：
- **理想加速比**：假设 drafting 免费、所有 token 都被接受，只计验证成本，用「逐 token 串行解码时间 / 一次并行验证时间」定义上限，并在 90 组配置（3 种 block 长度、不同专家驻留、精度、上下文长度、GPU/CPU）下对比模型自身路由与「强制所有 token 选同一批专家」的对照组。
- **实测加速比**：用真实 drafter 的 acceptance length 与每轮成本对比，并通过「强制专家复用 vs 不复用」重放同一验证过程，把额外专家访问成本与拒绝 token、drafting 时间、引擎开销分离开。
- 覆盖 6 个 MoE 与 4 个 dense 目标模型，并在 llama.cpp 与 vLLM 两个引擎上重复验证，以排除单一引擎实现的影响。

#### 关键结果
- 理想设置下，MoE 在「每个 token 选自己的专家」时达到线性加速上限的 50%，「所有 token 共用专家」时 60%；两个 dense 目标为 70–78%。
- 真实 drafter 下，验证 token 数从 4 增到 8，两个目标每轮都只多产出约 1 个 token，但实测加速在 MoE 上下降 10%，在 27B dense 上上升 7%。
- 在 MoE 上自适应缩短 DFlash 草稿：专家全在 GPU 时吞吐下降 5%，专家全部 offload 时吞吐提升 45%。
- 引擎间 drafter 排名会翻转：MoE 上 llama.cpp 中 DFlash 快于 MTP，vLLM 中 MTP 更快。
- 作者建议：专家能全放 GPU 时，按目标 batch size 调 drafter 与 block 长度；部分 offload 时，优先把 GPU 显存分配给激活不同专家数最多的层。

#### 为什么值得你关注
这篇工作的价值不在提出新方法，而在给出一个可复用的诊断框架：把「理想验证上限」和「实测加速」分开测，能直接告诉你在 MoE 部署里该往 drafter 还是往验证路径投优化。对推理引擎设计尤其有用——offload 场景下缩短草稿反而提升 45% 吞吐，说明 block 长度不该是固定超参，而应与专家驻留策略联合调优；「按激活专家多样性分配显存」也是一个可直接落地的显存规划启发式。

#### 局限与疑点
- 摘要与节选未给出具体模型规模、drafter 类型、batch size 数值与硬件型号，90 组配置的结论外推到更大 MoE 或不同并行策略（如 tensor parallel）时需谨慎。
- 理想加速比依赖「drafting 免费、全接受」的假设，与真实场景差距大，其绝对值（50%/60%）更适合做相对比较而非性能预期。
- 部分结论（如 vLLM 吞吐数字、加速比具体数值）在节选中被截断，无法核对；且实验集中在 llama.cpp 与 vLLM 两个引擎，未涉及其他 serving 栈。

**入选理由**：命中方向：LLM 推理与服务(76%)、新模型结构 / 新算法(60%)

## 也值得关注

- **[0.73] [Elastic Unified-Memory Co-Packing: Bidirectional KV-Sandbox Slab Swapping and Lifecycle-Aware Admission for Local AI Agent Fleets](https://arxiv.org/abs/2612.47674v1)** — 统一内存下KV与沙箱弹性共置，实测有效但偏工程集成
- **[0.73] [ReTempo: Deadline-Aware RAG Serving with Shared Retrieval over Evolving Knowledge Bases](https://arxiv.org/abs/2612.47942v1)** — 面向截止时间的RAG服务调度，共享检索与DPU卸载，端到端提速明显
- **[0.72] [Token Arbitrage: Asymmetric Test-Time Scaling for an Efficient Agentic Serving System](https://arxiv.org/abs/2612.48596v1)** — 大小模型非对称测试时扩展的serving系统，降本34-65%
- **[0.72] [Toward Reliable RAN and Unthrottled LLM Serving for AI-and-RAN](https://arxiv.org/abs/2612.47705v1)** — RAN与LLM共享GPU的SM配额解耦，解决切换与节流
- **[0.71] [Closed-Loop Routing and Reuse-Value KV Cache Management for Disaggregated Agentic LLM Serving](https://arxiv.org/abs/2612.48021v1)** — PD分离集群中路由与分层KV缓存联合优化，面向agentic负载TTFT SLO
- **[0.70] [Boosting FP64 Linear Algebra on Intel Xeon with AMX via the Ozaki-II Scheme](https://arxiv.org/abs/2612.49098v1)** — AMX+Ozaki-II实现FP64 DGEMM 3.2x加速，内核优化扎实
- **[0.69] [Better Pass@k, Worse Decisions: Identifiability and Auditing of Verifier-Guided Selection](https://arxiv.org/abs/2612.48338v1)** — 揭示验证器选择的可识别性极限并提出审计方法，对推理服务选样有直接指导。
- **[0.69] [Characterizing and Predicting Stage Contention in Heterogeneous Vision-Language-Action Serving](https://arxiv.org/abs/2612.47940v1)** — VLA多阶段并发干扰建模与调度，服务吞吐2.62x
- **[0.68] [GenNova: Compute--State Disaggregation for Efficient LLM Serving](https://arxiv.org/abs/2612.47964v1)** — 计算与状态解耦的多轮LLM服务，吞吐提升1.2-1.3倍
- **[0.67] [Learning from Failures: Verified Edit Distillation for Diffusion Language Models](https://arxiv.org/abs/2612.48324v1)** — 扩散语言模型的编辑蒸馏后训练，利用失败修复信号，非系统类工作
- **[0.66] [Block Recurrent Full-Bandwidth Transformer](https://arxiv.org/abs/2612.47666v1)** — 块递归FBT使投机解码可并行验证，精度略降
- **[0.65] [Reasoning-Privileged Answer-First Tuning: Zero-Decode Language Models for Efficient Decision Tasks](https://arxiv.org/abs/2612.48121v1)** — 答案优先输出结构+免解码推理，对SLM服务吞吐有实际价值

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [GGUFlash: An Inference Engine for Fast, Lossless Speculative Decoding of Quantized GGUF LLMs](https://arxiv.org/abs/2612.48743v1) | 1.00 | 0.80 | 1.00 | 1.00 | 0.80 | **0.83** |
| 2 | [GhostCake: Your GPU Doesn't Need the Recurrent State](https://arxiv.org/abs/2612.47987v1) | 1.00 | 1.00 | 0.80 | 1.00 | 0.80 | **0.80** |
| 3 | [WaveFit: Wave-Aware Split Selection for INT4 KV-Cache Decode Attention](https://arxiv.org/abs/2612.48034v1) | 1.00 | 0.80 | 1.00 | 0.80 | 0.80 | **0.76** |
| 4 | [AgentSession: A Session Protocol for Low-Overhead LLM Agent Serving](https://arxiv.org/abs/2612.48137v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.74** |
| 5 | [How Much Speedup Is Left for Speculative Decoding on MoE Models?](https://arxiv.org/abs/2612.47734v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.73** |
| 6 | [Elastic Unified-Memory Co-Packing: Bidirectional KV-Sandbox Slab Swapping and Lifecycle-Aware Admission for Local AI Agent Fleets](https://arxiv.org/abs/2612.47674v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.73** |
| 7 | [ReTempo: Deadline-Aware RAG Serving with Shared Retrieval over Evolving Knowledge Bases](https://arxiv.org/abs/2612.47942v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.73** |
| 8 | [Token Arbitrage: Asymmetric Test-Time Scaling for an Efficient Agentic Serving System](https://arxiv.org/abs/2612.48596v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.72** |
| 9 | [Toward Reliable RAN and Unthrottled LLM Serving for AI-and-RAN](https://arxiv.org/abs/2612.47705v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.72** |
| 10 | [Closed-Loop Routing and Reuse-Value KV Cache Management for Disaggregated Agentic LLM Serving](https://arxiv.org/abs/2612.48021v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.71** |
| 11 | [Boosting FP64 Linear Algebra on Intel Xeon with AMX via the Ozaki-II Scheme](https://arxiv.org/abs/2612.49098v1) | 0.80 | 0.80 | 1.00 | 0.80 | 0.80 | **0.70** |
| 12 | [Better Pass@k, Worse Decisions: Identifiability and Auditing of Verifier-Guided Selection](https://arxiv.org/abs/2612.48338v1) | 0.80 | 1.00 | 1.00 | 0.80 | 0.80 | **0.69** |
| 13 | [Characterizing and Predicting Stage Contention in Heterogeneous Vision-Language-Action Serving](https://arxiv.org/abs/2612.47940v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.69** |
| 14 | [GenNova: Compute--State Disaggregation for Efficient LLM Serving](https://arxiv.org/abs/2612.47964v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.60 | **0.68** |
| 15 | [Learning from Failures: Verified Edit Distillation for Diffusion Language Models](https://arxiv.org/abs/2612.48324v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.67** |
| 16 | [Block Recurrent Full-Bandwidth Transformer](https://arxiv.org/abs/2612.47666v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.66** |
| 17 | [Reasoning-Privileged Answer-First Tuning: Zero-Decode Language Models for Efficient Decision Tasks](https://arxiv.org/abs/2612.48121v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.65** |
| 18 | [SingVL-S1: Unified Multimodal Decision Models with Efficient Shared-Prefix Parallel Inference](https://arxiv.org/abs/2612.47735v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.65** |
| 19 | [SLA-IF: Low-Precision Sparse-Linear Attention for Video Generation](https://arxiv.org/abs/2612.48284v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.65** |
| 20 | [Can Deliberative Thinking Replace Ground-Truth Verifiers? Compiling Verification Compute into Weights for Zero-Label Self-Evolution](https://arxiv.org/abs/2612.48423v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.64** |
| 21 | [BrowSA: Semantic Aware Sparse Attention for Web Agents with KV cache packing](https://arxiv.org/abs/2612.47797v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.64** |
| 22 | [Scaling by Stacking: From Repository History to ML System Design Tasks](https://arxiv.org/abs/2612.47838v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 23 | [From Pretrained LLMs to Industrial Generative Retrieval: Adaptation, Personalization, and Efficiency](https://arxiv.org/abs/2612.48404v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.62** |
| 24 | [CREST: Self-Evolving LLMs via Reference-Solution-Free Optimization Environments](https://arxiv.org/abs/2612.47817v1) | 0.60 | 0.80 | 0.60 | 0.80 | 0.80 | **0.62** |
| 25 | [vCRIS: Cross-Layer Residual Signals for Runtime Safety Control in Large Language Models](https://arxiv.org/abs/2612.48215v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.62** |
| 26 | [ProtoGuard: Safe and Token-Efficient LLM Agent Interaction Through Formal Protocols](https://arxiv.org/abs/2612.48936v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.60** |
| 27 | [Letting LLMs' Own Predictions Guide Context Compression through Attention Write Projections](https://arxiv.org/abs/2612.48986v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.60** |
| 28 | [ShotAlign: Improving Prompt Format Robustness with Activation Steering](https://arxiv.org/abs/2612.48282v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.60** |
| 29 | [Multi-Turn FlowBalance: Outcome-Grounded Self-Improvement for Interactive Agents](https://arxiv.org/abs/2612.48151v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 30 | [Between Randomness and Meaning - Random projections are better than Self-Supervised Pretraining more often than you think](https://arxiv.org/abs/2612.48837v1) | 0.40 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 31 | [P$^{4}$Bench: Proof-Carrying, Publicly Verifiable, and Privacy-Preserving LLM Evaluation via Zero-Knowledge Proofs](https://arxiv.org/abs/2612.47714v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 32 | [Pretraining and Fine-Tuning Behaviour Language Models for Goal-Conditioned Control](https://arxiv.org/abs/2612.48956v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 33 | [Meta-Rubrics: Learning to Discover Rubrics at Deployment for Efficient Task Adaptation](https://arxiv.org/abs/2612.49083v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.57** |
| 34 | [Unsure or Undecided?](https://arxiv.org/abs/2612.47999v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 35 | [EviMap: Measured Evidence as Memory for Self-Improving LLM Agent Harnesses](https://arxiv.org/abs/2612.48915v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 36 | [Beyond Raw Simulation FPS: Durable Multi-Solver Physics-State Production on Multi-GPU Nodes](https://arxiv.org/abs/2612.48625v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.60 | **0.56** |
| 37 | [AIGENT: AI Governance Enforcement via Non-Invasive Classification of Machine Learning Workloads](https://arxiv.org/abs/2612.48724v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 38 | [A Stitch in Time: Can Small Models Catch LLM Agent Errors Before They Become Failures?](https://arxiv.org/abs/2612.47830v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 39 | [What Must an Agent Know Before Switching Tools? Certified Recovery after Partial Batch Execution](https://arxiv.org/abs/2612.47799v1) | 0.40 | 0.80 | 0.80 | 0.40 | 0.60 | **0.56** |
| 40 | [Flow Map Credit Assignment for Diffusion Reinforcement Learning](https://arxiv.org/abs/2612.48168v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.55** |
| 41 | [Preserving Action Supervision in Long Agent Trajectories with Summary--Witness Compression](https://arxiv.org/abs/2612.47560v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.55** |
| 42 | [Force-guided flow matching unlocks transition-state kinetics for heterogeneous catalyst discovery](https://arxiv.org/abs/2612.48191v1) | 0.40 | 0.80 | 0.80 | 0.40 | 0.80 | **0.54** |
| 43 | [MICAR-bench: Multi-scenario Intelligent Cockpit Agent Reasoning Benchmark](https://arxiv.org/abs/2612.48363v1) | 0.40 | 0.40 | 0.80 | 0.40 | 0.80 | **0.52** |
| 44 | [SAGA: Self-Improving Agents with Guarantees under Adversarial Validation](https://arxiv.org/abs/2612.47508v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 45 | [Harnessing mmWave Language Models to Reason over Long-Horizon Human Behavior](https://arxiv.org/abs/2612.48125v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 46 | [Understanding Hidden-State Structure for Latent Communication in Multi-Agent LLMs](https://arxiv.org/abs/2612.49102v1) | 0.60 | 0.60 | 0.80 | 0.40 | 0.60 | **0.50** |
| 47 | [VisuoSelf: Embodied Self-Recognition via Visuomotor Contingencies](https://arxiv.org/abs/2612.48206v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.49** |
| 48 | [VTETree: Mitigating Tool Unawareness of VLM-Based Agents via Visual-Centric Tool-Evidence Tree](https://arxiv.org/abs/2612.47801v1) | 0.60 | 0.60 | 0.60 | 0.40 | 0.60 | **0.48** |
| 49 | [When Does a Tool-Using Agent Probe Again? A Falsifiable Black-Box Test of Circuit-Breaker Behavior in a Single-Configuration Pilot](https://arxiv.org/abs/2612.48064v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.48** |
| 50 | [Entity-Centric Exploration through Latent Dynamics for Visual Reinforcement Learning](https://arxiv.org/abs/2612.47771v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.47** |
| 51 | [Viability Is Not Enough: Performance-Bounded Residual Safety Contracts for Cooperative Autonomous Storage](https://arxiv.org/abs/2612.47810v1) | 0.20 | 0.60 | 0.80 | 0.40 | 0.60 | **0.46** |
| 52 | [Task-Bound, Claim-Rich Authentication for Agent-to-Agent Communication](https://arxiv.org/abs/2612.48473v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.44** |
| 53 | [Contrastive Strategy Geometry,Soft-Prompt Conditioning, and Fail-Closed Routing for Multilingual Jailbreak Defense](https://arxiv.org/abs/2612.48416v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.43** |
| 54 | [Continual In-Domain Pre-training of Transformers to solve domain-specific NLP Tasks](https://arxiv.org/abs/2612.48396v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.43** |
| 55 | [Closing the OR-Library instances of the 0-1 Multidimensional Knapsack Problem with 30 constraints and 250 variables by parallel resolution search](https://arxiv.org/abs/2612.48590v1) | 0.20 | 0.40 | 0.80 | 0.20 | 0.80 | **0.42** |
| 56 | [FinixDoc 2.0: Reliable Parsing and Evidence-Grounded Understanding of Financial Documents](https://arxiv.org/abs/2612.47992v1) | 0.40 | 0.40 | 0.40 | 0.40 | 0.60 | **0.42** |
| 57 | [Vibe Trading: Natural-Language Strategy Generation with Deterministic Execution Guardrails](https://arxiv.org/abs/2612.48039v1) | 0.40 | 0.40 | 0.40 | 0.40 | 0.60 | **0.41** |
| 58 | [From Mixed Readings to Reliable NO2 Estimates: Mechanism-Informed Historical Contribution Modeling for Mobile Sensor Calibration](https://arxiv.org/abs/2612.48127v1) | 0.20 | 0.40 | 0.60 | 0.20 | 0.60 | **0.37** |
| 59 | [Return on Technology: A TOGAF-Aligned Reference Architecture for AI-Enabled Digital Twins and Green Energy-as-a-Service](https://arxiv.org/abs/2612.47982v1) | 0.20 | 0.40 | 0.40 | 0.20 | 0.60 | **0.35** |
| 60 | [StreamDNA: Zero-Retrain Scaling, Activity-Normalized Plasticity, and Event-Driven Metabolic Digital Phylogeny from a 1-KB Two-Cell Genome](https://arxiv.org/abs/2612.47639v1) | 0.20 | 0.40 | 0.40 | 0.20 | 0.40 | **0.34** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

本次生成 LLM 用量：13 次调用 · 输入 35878 tokens · 输出 7492 tokens · 缓存命中 0 次。

自检：`python -m paper_radar digest --day 2026-12-30` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
