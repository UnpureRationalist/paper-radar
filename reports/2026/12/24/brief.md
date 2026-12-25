# 2026-12-24 · 论文雷达

> 候选 190 篇 · 评分 190 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.OS · 模型：deepseek-chat · 生成于 2026-12-25 08:17

## 今日重点

### 1. [Rivus: Out of HBM? Serving Infinite Remote CPU KV Cache at Local GPU Speed](https://arxiv.org/abs/2612.40458v1)
`2612.40458` · cs.DC、cs.LG

**综合 0.85**（规则 0.64 / LLM 0.96） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 1.00

> 远程CPU KV缓存近GPU速度，消除分页碎片并重叠传输，TTFT大幅降低

#### 一句话
Rivus 把远程 CPU DRAM 上的 KV cache 以接近本地 GPU 的速度供给推理，靠源端主动推送消除 RDMA 碎片与传输延迟。

#### 要解决的问题
长上下文多轮会话中，KV cache 体积远超 GPU HBM 容量，生产系统把主机 DRAM 池化为远程 L3 层。但现有远程 KV 池（Mooncake、LMCache、FlexKV 等）面临两难：PagedAttention 的分散小块直接走 RDMA 会打爆 NIC；先整块拉回本地 DRAM 再逐层加载，又让远程传输无法与 prefill 计算重叠，导致远程命中带来 1.7–2.8 倍 prefill 减速。系统只能靠把请求路由到持有前缀的节点来规避，但这会在热点节点排队、冷节点 GPU 闲置。

#### 方法核心
核心转变是把远程节点从「被动内存」改成「主动源端推送」，解耦 CPU 内存布局、网络传输粒度和逐层 GPU 执行：

- **消除 RDMA 碎片**：源端 CPU 侧先做 gather，把 PagedAttention 的分散块聚合成大块传输，避免每层小块变成独立 RDMA 请求。
- **逐层传输与 prefill 计算重叠**：源端按层推送，接收端在计算前几层时后台接收后续层，远程传输不再需要等整块落地。
- **减少对 GPU 前向执行的干扰**：数据面运行时用持久化的 per-rail gather 线程与 RDMA 提交线程，配合离线 profiler 调好的线程数/暂存环大小，控制对 GPU 的干扰。
- **集群级调度**：在计算重叠窗口内，按「刚好按时完成」的最小带宽调度并发传输（KV load/offload、prefill-to-decode），并扩展控制面支持这类主动传输。

#### 关键结果
- 全部 KV cache 放在远程 CPU 内存时，在 16K–128K prefix、2K–8K extend、66.7–98.5% cache hit rate 条件下，达到本地 GPU 性能的 95.4–99.7%。
- 在 GLM-5.3、DeepSeek-V4-Pro、Llama 4 Maverick 上，相对 Mooncake、LMCache、FlexKV 三个基线，TTFT 最多降低 19.9x，在匹配 TTFT 下 prefill-heavy 吞吐最多提升 3.13x。
- 实现约 10K 行代码（4.5K Python + 5.5K C++），基于 Mooncake 构建，通过约 500 行 Python 接入 SGLang。

#### 为什么值得你关注
这是对「KV cache 分层存储」这条路线的一次关键补强：如果远程 DRAM 命中能跑到本地 GPU 的 95%+，那么 HBM 容量就不再是长上下文服务的硬约束，集群可以更激进地做负载均衡而不必担心远程命中惩罚，直接改变容量规划与节点调度的成本模型。源端主动推送 + 逐层重叠的思路，对任何需要跨节点搬运大块、细粒度数据（如 MoE 专家权重、多模态特征）的系统都有可迁移性。

#### 局限与疑点
- 95.4–99.7% 的性能保持是在给定 cache hit rate（66.7–98.5%）下测的，命中率下降时远程传输量上升，该结论的适用边界未在摘要中说明。
- 依赖离线 profiler 针对特定 CPU/GPU/NUMA/LLC/NIC 拓扑调参并生成 YAML profile，跨硬件迁移时的调参成本与鲁棒性存疑。
- 与 Mooncake 的差异主要在数据面范式（被动拉取 vs 主动推送），但摘要未给出与 Mooncake 在相同硬件、相同命中率下的逐项消融，难以判断 19.9x TTFT 提升中有多少来自调度策略、多少来自传输机制本身。

**入选理由**：命中方向：LLM 推理与服务(100%)、内核 / 编译 / 硬件(44%)；摘要含 8 处量化结果

### 2. [The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache](https://arxiv.org/abs/2612.40502v1)
`2612.40502` · cs.LG、cs.CL

**综合 0.82**（规则 0.55 / LLM 0.96） · 相关性 1.00 · 新颖性 1.00 · 严谨性 0.80 · 影响力 1.00 · 清晰度 1.00

> 跨层共享2KB int4 KV码并融合内核直接注意力，压缩64-72倍且几乎无损

#### 一句话
把每 token 全部层的 K/V 压成一个共享 2KB int4 码，在 Triton kernel 里直接对码做 attention，不还原 bf16。

#### 要解决的问题
长上下文推理的瓶颈是 KV cache 容量与 HBM 带宽，而非算力：Qwen3-4B 单 token 的 bf16 K/V 占 147KB，24GB GPU 只能放 4 条 32k 并发序列。现有路线各有硬伤——per-layer 量化（KIVI、KVQuant）不利用跨层冗余；token eviction 会丢掉后续 query 需要的上下文；跨层压缩（KVTC、PiedPiperKV）要么必须先解压回 bf16，要么逐层重建 K/V，解码反而更慢。

#### 方法核心
- **共享码 + 深度局部切片**：所有层的 K/V 归一化到统一尺度后压进同一个 2KB int4 码，每层只读其中一段 cyclic ring-buffer 切片，因此单层访存比 bf16 低 2.67x，且摘要称该切片读取「zero approximation」。
- **把 decoder 折进 attention**：因为从码解码是线性的，Pass 1 把 key decoder 折进 query 直接对码打分，Pass 2 用 attention 权重对码加权平均后只做一次 value decoder，全程不 materialize K/V。作者将其定位为 MLA 的 post-hoc、跨层 int4 推广，可套在任意预训练 GQA 模型上且不改权重。
- **离线自蒸馏训练**：冻结全部模型权重，只用单卡几小时训练轻量线性 encoder/decoder，以 self-distilled KL healing 对齐原模型输出分布。
- **与 eviction 正交**：保留首尾 sink/recent token 为精确值，其余 token 压缩，因此可直接叠加 SnapKV。

#### 关键结果
- 精度：Qwen3-4B 上 8-task LongBench 保留 bf16 的 99.32%，32k RULER 为 97.1%；叠加 50% SnapKV 后达 1KB/token（144x）且为 99.37%。Llama-3.1-8B-Instruct 上 LongBench 98.83%，32k RULER 与 bf16 持平。
- 速度：单张 24GB L4、32k 上下文，matched batch 下端到端比 FlashDecoding bf16 快 1.05–1.13x（Qwen3-0.6B 为 1.44x）；attention 部分比逐层重建 K/V 快 7.9–9.0x。
- 容量：Qwen3-4B 可跑 64 条并发 32k 序列（2.05M cached tokens，峰值吞吐 2.01x，bf16 在此 batch 下 OOM）；Llama-3.1-8B 为 32 条（1.02M tokens，5.25x）。
- 消融：在 80 条 32k arXiv copy prompt 上，同字节预算下 PQ、StreamingLLM、Lexico 式稀疏编码、KIVI-2 的检索 NLL 损失均明显大于本方法（具体数值在正文中被截断）。

#### 为什么值得你关注
这是把「KV cache 压缩」从存储问题推进到 kernel 问题的一个干净样本：不还原 bf16、把线性 decoder 折进 attention 的两趟计算，是让压缩真正换来带宽收益的关键，而不是压缩后解压再算。对推理系统而言，它同时给出 drop-in 的 HF Cache backend 和 fused Triton decode kernel，且与 eviction 正交，意味着可以按显存预算自由组合压缩率与淘汰率。若「任意 GQA 模型 + 冻结权重 + 单卡数小时」的设定成立，迁移成本远低于需要重训或改架构的方案。

#### 局限与疑点
- **prefill 无收益**：编码时仍需算精确 prefill attention，prefill 延迟与 bf16 持平（仅峰值显存下降），收益只体现在 decode 与并发容量上。
- **固定开销与短 prompt 不友好**：codec 参数在 Qwen3-4B 上为数十 MB 量级，需跑够一定 token 数才摊平，摘要明确说对 sub-3k 单条 prompt 不划算；每步读取也有固定 MB 级开销。
- **证据边界**：post-RoPE 编码使精度被限制在 healed horizon 内，扩到 128k 需重设离线训练；32B–70B 模型与 reasoning trace 均未验证；端到端加速仅 1.05–1.13x，且 eager `model.generate()` 仍有 Python dispatch 开销，主要卖点（21–32x batch）依赖 bf16 直接 OOM 这一对比条件。

**入选理由**：命中方向：LLM 推理与服务(100%)、LLM 训练系统(32%)；摘要含 17 处量化结果

### 3. [TokenBox: Reusing Vision Tokens for Fast and Efficient VLM Serving](https://arxiv.org/abs/2612.40534v1)
`2612.40534` · cs.DC、cs.CV

**综合 0.78**（规则 0.53 / LLM 0.92） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 0.80 · 清晰度 1.00

> 视觉token与KV缓存联合管理，VLM服务TTFT降45%，系统扎实

#### 一句话
TokenBox 把 vision tokens 与 KV cache 一起存储并联合调度，让 VLM 服务在并发下复用重复帧的视觉计算。

#### 要解决的问题
视频 agent 场景下大量请求反复读取同一批帧，而「materialization」（解码+vision encoder）可占 TTFT 的 80%。现有系统靠 KV cache 和 embedding cache 复用，但前者太大（InternVL3.5-8B 一小时视频 135.9 GB，压缩后仍 19.6 GB）在并发下被频繁驱逐，且两者都绑定特定 prompt 前缀或特定模型，还分属独立存储池、互不协同。

#### 方法核心
TokenBox 把 vision tokens 作为一等缓存对象，与 KV cache 共存于同一存储池，并按请求把帧分成三类路径：
- **KV hit**：前缀匹配且 KV 在库，取回 KV；同时用 vision tokens 重算前段 KV，与后段 KV 传输重叠，切分点（recompute boundary）由调度器按链路与算力速度选择以最小化 TTFT。
- **token hit**：KV 不可用（前缀不同或被驱逐）但 vision tokens 在库，直接取 tokens 并 prefill，跳过解码与 vision encoder。
- **miss**：正常 materialization，并在关键路径外回写 tokens 与 KV。
- 存储容量在两类缓存间随负载动态划分，而非预先固定。

#### 关键结果
集成进 vLLM，在四个视频 workload 上：平均 TTFT 最多降低 45.6%，goodput 最高为最佳基线的 1.9x，达到相同 hit rate 所需存储容量最多减少 7x。案例研究中，LMCache 下 KV cache 仅服务 13.0% 的重读帧、embedding cache 53.2%，miss 占 TTFT 的 74.5%；KV hit 的 TTFT 中 61.9% 花在传输上。

#### 为什么值得你关注
这是把「视觉侧中间表示」当作可跨 prompt、跨模型复用的缓存层来做系统设计，直接对应视频 agent 这类高并发、高重复读的推理负载，收益落在 TTFT 和单位存储的 goodput 上。对做 serving 的人来说，值得借鉴的是「KV 传输与 token 重算重叠」这一调度思路，以及把两类缓存放进同一容量池联合分配的做法——这比单独优化任一缓存更贴近真实并发行为。

#### 局限与疑点
- 摘要与节选只给出相对基线的百分比，未说明四个视频 workload 的具体构成、并发规模、硬件配置与绝对 TTFT 数值，难以判断 45.6% 在何种负载强度下成立。
- 跨模型复用依赖「per-model map」把 vision tokens 映射到不同模型，但摘要未说明当两个模型使用不同 vision encoder 时的处理方式与精度损失，跨模型复用的适用边界不清。
- 对比基线主要是 vLLM + LMCache 这一套栈，未与跨前缀 KV 复用、跨模型 KV 迁移等已有工作做直接对比，因此「token 复用优于 KV 复用」的结论强度有限。

**入选理由**：命中方向：LLM 推理与服务(100%)、新模型结构 / 新算法(16%)；摘要含 3 处量化结果

### 4. [Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms](https://arxiv.org/abs/2612.40290v1)
`2612.40290` · cs.DC

**综合 0.78**（规则 0.67 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 首个将亚立方矩阵乘法系统化用于LLM训练推理，含量化误差补偿与融合优化

#### 一句话
首个把 Strassen-like 亚立方 matmul 接入 LLM 训练与推理的系统，含量化误差控制、算子融合与通信重叠。

#### 要解决的问题
cuBLAS/CUTLASS 等立方 matmul 库已接近硬件峰值吞吐，想再提速只能换算法复杂度更低的亚立方算法。但亚立方 matmul 的额外加减法会放大低精度（16/8/4-bit）下的舍入误差，且现有 LLM 引擎的融合、通信重叠等优化都是围绕立方算法设计的，直接替换 kernel 会丢掉大量性能。

#### 方法核心
- **量化误差控制**：针对亚立方 matmul 相比立方 matmul 在更小量化类型下误差被放大的问题，提供专门的量化技术来压低误差，同时仍走 GPU 低精度 tensor core。
- **算子融合**：重新设计亚立方 matmul 与后续非线性激活、量化操作的融合方式，而不是照搬立方算法的融合方案。
- **通信重叠**：优化亚立方 matmul 与分布式通信的重叠；亚立方算法本身还带来立方算法没有的优化空间。
- **权重和缓存**：缓存权重的求和项（sub-cubic 算法需要的 input-sum），并像 KV cache 一样管理，避免重复计算。
- 实现上 kernel 基于 SubCuber，推理引擎扩展 vLLM，训练引擎扩展 PyTorch FSDP，支持 prefill-decode 分离、continuous batching 和 LoRA。

#### 关键结果
在 H200 上对三个模型（Qwen 2.5 72B W16A16、Qwen 3.5 27B W8A8、Muse Spark 816B W4A16）评测：训练时间相比 PyTorch FSDP 最多降低 12%；prefill 的 P90 延迟相比 vLLM 最多降低 28%，decode 最多降低 10%；benchmark 精度下降「可忽略」（摘要未给出具体精度数字）。

#### 为什么值得你关注
这是把算法级复杂度收益真正落到 LLM 系统栈的工作：如果亚立方 matmul 能在低精度下保持精度，它提供的是不依赖硬件迭代的额外算力杠杆，对训练成本和推理延迟都有直接意义。权重求和缓存与 KV cache 统一管理的思路，也提示了亚立方算法会引入新的显存/状态管理问题，值得在系统设计时提前考虑。

#### 局限与疑点
- 收益幅度有限（训练 12%、decode 10%），且只在 H200 上、三个模型上验证，缺少与其它亚立方实现或不同硬件（如 H100、消费级 GPU）的对比。
- 精度结论只有「negligible reduction」的定性描述，摘要未给出具体 benchmark 名称与数值，W4A16 这类极低精度下的误差控制是否稳健存疑。
- 依赖 SubCuber 的 CUDA kernel 与特定递归层数选择（1/2 级 Strassen-Winograd），可迁移性和对 matmul 形状的敏感性未在摘要中说明；Muse Spark 816B 仅用于推理，训练侧证据只覆盖两个较小模型。

**入选理由**：命中方向：LLM 推理与服务(100%)、内核 / 编译 / 硬件(44%)；摘要含 4 处量化结果

### 5. [PlateauTree: Hardware-Tile-Aligned Draft-Tree Speculative Decoding on Ascend NPUs](https://arxiv.org/abs/2612.40521v1)
`2612.40521` · cs.DC、cs.AR

**综合 0.77**（规则 0.64 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 面向昇腾NPU的硬件瓦片对齐草稿树投机解码，解决混合注意力与状态快照开销

#### 一句话
在 Ascend NPU 静态图上实现硬件 tile 对齐的 draft-tree 投机解码，零调度器改动、无损、可自动关闭。

#### 要解决的问题
树状投机解码理论上比线性链接受更多 token，但在生产级静态图（ACL Graph）里几乎不加速：统一扩树会跨过 Cube MatMul 的离散 tile 台阶并触发 MoE expert fanout；分支验证与静态 paged-KV、GDN 递归状态更新冲突；逐节点快照 GDN 状态在中等 batch 下就吃掉数十 GB HBM。现有做法要么在 eager 原型里有效、要么在真实 serving 约束下收益反转。

#### 方法核心
- **按硬件台阶定树预算**：先刻画 Ascend 950DT 的 Cube tile plateau、非对齐尾块惩罚、MoE expert fanout 和 AIV FP32 GDN 算力下限，合成闭式 breakeven 模型，再用 confidence-gated Comb-16 树（CONF_GATE=0.85）把树宽卡在 plateau 内，而不是均匀扩树。
- **只读验证 + 单次提交**：用只读 Split-KV FAV3/FIA attention（覆盖 global 与 sliding-window 层）避免写入被拒分支的 KV，再用单次 launch 的 accepted-only KV commit 消除 compaction。
- **GDN 树验证放进片上**：通用 ragged GDN 树验证完全在 256 KB Unified Buffer 内完成（BV=128，另有 BV=64 两寄存器 comb 回退），不再做全状态快照。
- **图内 drafting**：zero-rewind 的 Pass-0 MTP 与单 launch 融合 Triton DFlash2 树构建，无 host 同步；同时支持 T=0 贪心与 T>0 无损随机采样。

#### 关键结果
- GDN replay 的 HBM 占用相比 state snapshot 最多降低 63.8x；比并发的 RecoverSSM-Tree 快 1.16x–1.31x。
- 在强线性投机基线上，GDN-free 的 Muse Glimmer 1.5 30B 端到端吞吐最高 +15.7%（c=1–16），c=16 时 +14.9%；75%-GDN 的 Qwen3.8-27B 最高 +6.0%。
- 提供 TREE_MODE=auto 门控，在树不占优的区间（如 MoE Qwen4-35B-A3B、纯 attention Qwen3-8B、FP8 下受 FP32 GDN 限制的场景）自动关闭，开销为零。

#### 为什么值得你关注
这是少见的把「硬件 tile 台阶 + 静态图约束 + 混合注意力状态」三者一起建模的投机解码工作，breakeven 模型和 auto 门控比单纯的树算法更有迁移价值——同样的思路可直接用于判断其他 NPU/GPU 上树投机是否值得开。GDN 树验证塞进 UB、只读 Split-KV 加单次 commit 这两个 kernel 级手段，对任何带 recurrent state 的混合架构推理栈（Mamba/GDN + paged attention）都适用。代码已提交 vllm-ascend 上游 PR，落地路径清晰。

#### 局限与疑点
- 全部实验在单一硬件 Ascend 950DT、TP=1 下完成，未给出多卡 tensor parallel 或跨平台（GPU）验证，结论的硬件可迁移性未知。
- 收益高度依赖模型结构：GDN-free 模型 +15.7%，而 75%-GDN 模型只有 +6.0%，MoE 与纯 attention 模型直接落到 auto 关闭区间，说明适用面比标题暗示的窄。
- 摘要与正文节选中多处关键数字（如各模式下的具体 tok/s、TPOT、HBM 绝对值）在表格里被截断或缺失，无法核对 +15.7% 等数字对应的基线配置与测量条件；且对比对象 RecoverSSM-Tree 是并发工作，其实现细节与调优程度未说明。

**入选理由**：命中方向：LLM 推理与服务(76%)、内核 / 编译 / 硬件(48%)；摘要含 9 处量化结果

## 也值得关注

- **[0.77] [Everett: Exact and Efficient State Restoration for Autoregressive World Models](https://arxiv.org/abs/2612.40198v1)** — 世界模型精确KV回滚推理系统，直击服务核心痛点
- **[0.76] [TorchSpec: A Framework for Disaggregated Speculative Decode Training](https://arxiv.org/abs/2612.40677v1)** — 解耦投机解码训练与目标推理，流式隐藏状态省存储，工程价值高
- **[0.73] [PanPipe: Generalized Sequence Pipeline Parallelism across Attention Mechanisms for Long-Context LLM Training](https://arxiv.org/abs/2612.40826v1)** — 跨注意力机制的序列流水并行，1M上下文提速1.45倍省显存
- **[0.73] [Rill: Reclaiming Memory from Live Agent MicroVMs](https://arxiv.org/abs/2612.40713v1)** — Agent微VM内存回收系统，大页压缩与按需恢复，实测收益显著
- **[0.72] [RSI-Scale: Evolving Agentic Data Synthesis Systems at Scale in Minutes](https://arxiv.org/abs/2612.40527v1)** — 集群调度策略在线JIT演化加快速CPU模拟器，分钟级完成RSI迭代
- **[0.71] [SURCO: Survivor Compensation for Recurrent State Pruning of State Space Models](https://arxiv.org/abs/2612.40980v1)** — SSM循环状态剪枝后的幸存者补偿，闭式最小二乘重加权，免训练且无解码开销
- **[0.71] [REFORGE: \underline{Re}thinking KV Management \underline{for} Efficient \underline{Ge}nerative Recommendation Serving](https://arxiv.org/abs/2612.40988v1)** — 生成式推荐服务中区分action/item KV的混合缓存与重算，联合优化NPU配置
- **[0.70] [HyLin: Modality-Aware Hybrid Attention for Efficient Long-Context Vision-Language Models](https://arxiv.org/abs/2612.41283v1)** — 模态感知混合注意力，长上下文VLM与视频DiT的线性化方案
- **[0.69] [CDLM-Solver: Continuous Diffusion Language Models Can Generate One Thousand Tokens in 16 Steps](https://arxiv.org/abs/2612.41338v1)** — 免训练扩散采样器，16步生成1024 token，推理加速45倍，直接利好LLM推理系统
- **[0.69] [Good Readers Can Be Poor Writers: KV Cache Reuse in Looped Language Models](https://arxiv.org/abs/2612.41143v1)** — 循环Transformer的KV缓存读写解耦分析，含vLLM实现与显著加速
- **[0.68] [Closing the Quantization Gap at Runtime: Online Error Compensation and Dynamic Precision for MoE Speculative Decoding](https://arxiv.org/abs/2612.40254v1)** — MoE自投机解码的运行时误差补偿与动态精度，诊断出专家输出误差为主因
- **[0.68] [KVSteer: Configuration-Aware Mixed-Precision KV Cache Allocation for Sparse MoE Models](https://arxiv.org/abs/2612.40477v1)** — MoE混合精度KV分配按功能反馈搜索，发现局部误差不可靠

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [Rivus: Out of HBM? Serving Infinite Remote CPU KV Cache at Local GPU Speed](https://arxiv.org/abs/2612.40458v1) | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 | **0.85** |
| 2 | [The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache](https://arxiv.org/abs/2612.40502v1) | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 | **0.82** |
| 3 | [TokenBox: Reusing Vision Tokens for Fast and Efficient VLM Serving](https://arxiv.org/abs/2612.40534v1) | 1.00 | 0.80 | 1.00 | 0.80 | 1.00 | **0.78** |
| 4 | [Faster Inference and Training of Large Language Models using Strassen-like Matrix Multiplication Algorithms](https://arxiv.org/abs/2612.40290v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.78** |
| 5 | [PlateauTree: Hardware-Tile-Aligned Draft-Tree Speculative Decoding on Ascend NPUs](https://arxiv.org/abs/2612.40521v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.77** |
| 6 | [Everett: Exact and Efficient State Restoration for Autoregressive World Models](https://arxiv.org/abs/2612.40198v1) | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 | **0.77** |
| 7 | [TorchSpec: A Framework for Disaggregated Speculative Decode Training](https://arxiv.org/abs/2612.40677v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.76** |
| 8 | [PanPipe: Generalized Sequence Pipeline Parallelism across Attention Mechanisms for Long-Context LLM Training](https://arxiv.org/abs/2612.40826v1) | 1.00 | 0.80 | 1.00 | 0.80 | 0.80 | **0.73** |
| 9 | [Rill: Reclaiming Memory from Live Agent MicroVMs](https://arxiv.org/abs/2612.40713v1) | 1.00 | 0.80 | 1.00 | 1.00 | 0.80 | **0.73** |
| 10 | [RSI-Scale: Evolving Agentic Data Synthesis Systems at Scale in Minutes](https://arxiv.org/abs/2612.40527v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.72** |
| 11 | [SURCO: Survivor Compensation for Recurrent State Pruning of State Space Models](https://arxiv.org/abs/2612.40980v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.71** |
| 12 | [REFORGE: \underline{Re}thinking KV Management \underline{for} Efficient \underline{Ge}nerative Recommendation Serving](https://arxiv.org/abs/2612.40988v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.71** |
| 13 | [HyLin: Modality-Aware Hybrid Attention for Efficient Long-Context Vision-Language Models](https://arxiv.org/abs/2612.41283v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 14 | [CDLM-Solver: Continuous Diffusion Language Models Can Generate One Thousand Tokens in 16 Steps](https://arxiv.org/abs/2612.41338v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.69** |
| 15 | [Good Readers Can Be Poor Writers: KV Cache Reuse in Looped Language Models](https://arxiv.org/abs/2612.41143v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.69** |
| 16 | [Closing the Quantization Gap at Runtime: Online Error Compensation and Dynamic Precision for MoE Speculative Decoding](https://arxiv.org/abs/2612.40254v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.68** |
| 17 | [KVSteer: Configuration-Aware Mixed-Precision KV Cache Allocation for Sparse MoE Models](https://arxiv.org/abs/2612.40477v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.68** |
| 18 | [Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning](https://arxiv.org/abs/2612.41432v1) | 0.80 | 1.00 | 0.80 | 0.80 | 0.80 | **0.67** |
| 19 | [LiveDraft: Speculative Revision for Streaming Vision-Language Inference](https://arxiv.org/abs/2612.40183v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 20 | [DuetQ: Jointly Optimizing Codebooks and Assignments for Low-Bit Post-Training Quantization](https://arxiv.org/abs/2612.41241v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.65** |
| 21 | [Does the Denoising Trajectory Reveal the Source of Uncertainty in Diffusion Language Models?](https://arxiv.org/abs/2612.40478v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.60** |
| 22 | [Memory Is Not Permission: Guarding Tool Calls Driven by Agent Long-term Memory](https://arxiv.org/abs/2612.40629v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 23 | [LS-JEPA: Learning Long Short-Term Dynamics for Fast Latent Planning](https://arxiv.org/abs/2612.40732v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 24 | [Shared Sparse Semantic IDs for Autoregressive and Parallel Generative Recommendation](https://arxiv.org/abs/2612.41137v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 25 | [SocietyFold: Adaptive Multi-Scale Simulation with a Social World Model](https://arxiv.org/abs/2612.41259v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 26 | [Ramulus: A Multi-Agent System for Sustained Research, from First Idea to Closure](https://arxiv.org/abs/2612.41435v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 27 | [SQCAD: Lifecycle-Aware Authorization for Scope-Qualified Persistent Memory in Long-Term Agents](https://arxiv.org/abs/2612.40302v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 28 | [Self Decision Distillation: From Token Prediction to Jev-Like Typed Decision Making](https://arxiv.org/abs/2612.41022v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.60 | **0.58** |
| 29 | [A Queue-Theoretic Framework for High-Throughput Computed Tomography](https://arxiv.org/abs/2612.40873v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.57** |
| 30 | [WorldPACE: Physically Aligned Post-Training for Reliable World Modeling](https://arxiv.org/abs/2612.40834v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 31 | [RUA-R1: Scaling Reinforcement Learning across Heterogeneous Simulators for Robot-Use Agents](https://arxiv.org/abs/2612.41437v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.60 | **0.55** |
| 32 | [WAM Beats VLA on Most Tasks in a Controlled Comparison](https://arxiv.org/abs/2612.41454v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |
| 33 | [Do What You Say: Towards Verifiable Reasoning for Scientific Editing](https://arxiv.org/abs/2612.40379v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.54** |
| 34 | [RSI-Galaxy: Evolve, Scale and Internalize Harness for General Agents](https://arxiv.org/abs/2612.41368v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.60 | **0.54** |
| 35 | [ORIGIN-0: Embracing Action-Centric Physical AI Pretraining](https://arxiv.org/abs/2612.40796v1) | 0.60 | 0.80 | 0.40 | 0.60 | 0.60 | **0.53** |
| 36 | [Beyond Consensus: Anchoring Self-Evolving Reasoning in Code Execution](https://arxiv.org/abs/2612.40227v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.52** |
| 37 | [Smooth Joint Importance Weight Clipping for Off-Policy Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2612.40390v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.52** |
| 38 | [CCV: Compositional Consensus Verification for Multimodal Geometry Reasoning](https://arxiv.org/abs/2612.40941v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 39 | [Parrot: Pareto-Guided Search for Compositional Perturbation Testing of Deep Learning Systems](https://arxiv.org/abs/2612.41227v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 40 | [Scalable Benchmarking of Large Language Model Errors of Omission in Longitudinal Electronic Health Records](https://arxiv.org/abs/2612.40628v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 41 | [Beyond target-score optimization: safety-gated recursive self-improvement of clinical AI agents](https://arxiv.org/abs/2612.41292v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 42 | [Chain-of-Thought Helps Multimodal LLMs See Through Degraded Images](https://arxiv.org/abs/2612.40152v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 43 | [WEDex: Can Frontier Models Control Two Dexterous Hands in the Real World?](https://arxiv.org/abs/2612.40532v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 44 | [Calibrated Refusal Optimization for Multimodal Tool-Use Agents](https://arxiv.org/abs/2612.40753v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 45 | [MemAnchor: Memory-Anchored Denoising for Video World Models](https://arxiv.org/abs/2612.40151v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 46 | [MO-GEPA: Pareto-Aware Multi-Objective Search in Reflective Text Evolution](https://arxiv.org/abs/2612.41428v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.50** |
| 47 | [Text-to-SQL, Chain-of-Thought, graph-based reasoning, semantic parsing](https://arxiv.org/abs/2612.40646v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.49** |
| 48 | [Coordinated Denoising Stabilizes Cooperation in Diffusion Multi-Agent Reinforcement Learning](https://arxiv.org/abs/2612.40912v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.48** |
| 49 | [Constrained Chunking: Online Policy Optimization for Contact-Rich Manipulation via Inference-Time Refinement](https://arxiv.org/abs/2612.40531v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.48** |
| 50 | [What Matters Under a Token Budget? An Empirical Study of Conversational Memory Retrieval](https://arxiv.org/abs/2612.40094v1) | 0.60 | 0.40 | 0.60 | 0.40 | 0.60 | **0.48** |
| 51 | [Scout: Knowledge-Grounded, Telemetry-Gated Multi-Agent Bug Finding for a Production DBMS](https://arxiv.org/abs/2612.40654v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.46** |
| 52 | [Lambda Meta Genesis: A Self-Programming Agent Framework with Scoped Procedural Memory](https://arxiv.org/abs/2612.40671v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.45** |
| 53 | [Data-Centric Reward Model Debiasing via Annotation Auditing](https://arxiv.org/abs/2612.40318v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.45** |
| 54 | [SAN: Style-Adaptive Zero-Shot Coordination via Dynamic Partner Inference](https://arxiv.org/abs/2612.40925v1) | 0.20 | 0.60 | 0.60 | 0.20 | 0.60 | **0.44** |
| 55 | [MAC-Nav: Multi-Agent Collaborative Navigation via Text-Based Reasoning Trace Sharing](https://arxiv.org/abs/2612.40565v1) | 0.20 | 0.40 | 0.60 | 0.20 | 0.60 | **0.42** |
| 56 | [GCL-MAD: Graph-Guided Conflict Localization for LLM Multi-Agent Debate](https://arxiv.org/abs/2612.41017v1) | 0.40 | 0.60 | 0.40 | 0.40 | 0.60 | **0.42** |
| 57 | [Information-Preserving Subgraph Learning with Mamba for Scalable Traffic Speed Prediction](https://arxiv.org/abs/2612.40837v1) | 0.40 | 0.40 | 0.40 | 0.20 | 0.60 | **0.39** |
| 58 | [Scalable Deterministic and Agentic Investigation of FAERS Pharmacovigilance Safety Signals in Hematologic Cancers](https://arxiv.org/abs/2612.41316v1) | 0.20 | 0.40 | 0.60 | 0.20 | 0.60 | **0.37** |
| 59 | [Recursive Self-Improvement of Agentic Systems for Spacecraft Rendezvous Trajectory Design](https://arxiv.org/abs/2612.40340v1) | 0.20 | 0.40 | 0.60 | 0.20 | 0.60 | **0.37** |
| 60 | [Aircraft Conceptual Design Chat (ACDC): An Agentic GraphRAG Framework Bridging Requirements and Design](https://arxiv.org/abs/2612.40937v1) | 0.20 | 0.40 | 0.60 | 0.20 | 0.60 | **0.37** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

本次生成 LLM 用量：13 次调用 · 输入 35810 tokens · 输出 7471 tokens · 缓存命中 0 次。

自检：`python -m paper_radar digest --day 2026-12-24` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
