# 2026-12-11 · 论文雷达

> 候选 269 篇 · 评分 269 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.DB, cs.OS · 模型：deepseek-chat · 生成于 2026-12-19 08:32

## 今日重点

### 1. [Unison: Unifying Weight Synchronization and Weight Offloading for LLM RL Post-Training via CXL Memory Pool](https://arxiv.org/abs/2612.18092v1)
`2612.18092` · cs.DC、cs.AR

**综合 0.84**（规则 0.61 / LLM 0.96） · 相关性 1.00 · 新颖性 1.00 · 严谨性 0.80 · 影响力 1.00 · 清晰度 1.00

> 用CXL内存池统一RL后训练的权重同步与卸载

#### 一句话
把权重同步从「传输」改成「共享」：用一份 CXL memory pool 同时充当 offload 层和权重共享层，trainer 原地更新，rollout 按需读自己的 shard。

#### 要解决的问题
RL post-training 中 trainer 与 rollout worker 分居不同 GPU，每步更新后都要同步权重；NVIDIA 报告 DeepSeek-V3 在 256 GPU 上权重同步占 RL step 时间的 29.4%，Meta 报告生产负载中 GPU 因同步停顿最高达 27%。现有 broadcast / P2P / store 三类方案都在做「传输」：broadcast 把完整 tensor 发给每个 rank（TP/EP 下大部分字节是读者不需要的），P2P 依赖预先构建的 transfer plan（破坏训练与 rollout 的隔离、无法弹性扩缩），store 则要求 trainer 额外发布一份权重副本。同时训练侧为省显存把权重 offload 到 CPU DRAM，导致权重同步还要搬运这些已 offload 的字节。

#### 方法核心
核心主张是「weight synchronization 是 weight sharing 问题，不是 weight transfer 问题」：在 CXL memory pool 中只保留一份权重，同时作为 trainer 的 offload tier 和 rollout 的共享 tier。

- **原地更新 + 按需读取**：trainer 直接在 pool 中原地更新权重，rollout worker 只读自己 tensor shard 对应的部分，不需要建通信组、不需要预定的 transfer plan，因此天然支持 worker 加入或改变并行度。
- **稀疏同步**：只读发生变化的元素。作者实测三个 LLM 每步仅 0.9%–2.2% 的 bf16 参数发生变化（引用的 NeMo-DCR 为 0.6–1.2%），但变化元素分散——1.5B 模型 GRPO 下 0.4% 元素变化却覆盖 83% 的 4KB block，所以无法按 block 粒度跳过。
- **绕开稀疏同步的三重开销**：传统稀疏方案需要保留旧权重副本以检测变化、跨 trainer worker gather 变化、并额外一轮通信告知变化数量（接收 buffer 无法预分配）；Unison 通过共享池和 change set 规避这些。
- **工程接入**：扩展 veRL 的 FSDP2 训练引擎（optimizer state offload 到 pool）、checkpoint 引擎（写权重与 change set）、vLLM 的 weight transfer 引擎（读取）；dense 路径复用 `load_weights` 以保留 weight fusion 与量化，不改 RL 算法和推理。

#### 关键结果
在 4 主机、每机 2 张 RTX PRO 6000 Blackwell（96GB）、512GB DRAM、通过 XConn XC50256 CXL switch 共享 5.5TB CXL pool 的真实集群上评估。相比 SOTA weight transfer 系统：full weight synchronization 在 400 Gbps RDMA 下最快缩短 4.0x，200 Gbps RDMA 下 5.2x；sparse weight synchronization 分别最快 7.8x 和 109x。Unison 端到端不使用 NIC 带宽。摘要未给出 RL step 时间、pool 内存占用、训练质量与 CXL 成本效益的具体数字（正文列出了这些问题但节选中无结果）。

#### 为什么值得你关注
这是把「权重同步」从通信问题重构为内存层级问题的思路：一份共享副本同时消掉 offload 副本和同步副本，直接省显存与带宽，并且因为不需要 transfer plan，rollout 侧的弹性扩缩和并行度变更不再需要重规划——这对 RL post-training 的部署形态（trainer/rollout 解耦、异构并行）影响很直接。稀疏同步在低带宽（200 Gbps）下收益远大于高带宽（109x vs 7.8x），说明该方案的价值随网络条件变差而放大，对成本敏感集群有吸引力。接入方式只改三个接口、不动 RL 算法与推理，迁移成本看起来可控。

#### 局限与疑点
- **规模偏小**：4 主机、8 张 GPU 的集群，模型规模在节选中只提到 1.5B 和「三个 LLM」，与引言中引用的 256 GPU / DeepSeek-V3 场景差距很大；CXL pool 的带宽与延迟在更大规模、更多并发读者下是否仍成立，摘要未给出证据。
- **依赖特定硬件**：结论建立在真实 CXL switch + 5.5TB pool 上，且关闭了 DDIO、pool 地址空间设为 non-cacheable；没有 CXL 硬件的集群无法复现，CXL 与 RDMA 的成本对比虽被列为评估问题但节选中无数据。
- **基线公平性存疑**：Unison 完全不使用 NIC 带宽，而基线跑在 400/200 Gbps RDMA 上，加速比中混入了「换了一条物理通路」的贡献，不完全是同步机制本身的收益；此外 sparse 路径的 109x 是在 200 Gbps 下取得，需看 dense 与 sparse 各自相对基线的分解数据才能判断机制贡献。

**入选理由**：命中方向：LLM 训练系统(76%)、数据 / 存储 / 系统(44%)；摘要含 4 处量化结果

### 2. [Downshift: Workload-Adaptive LLM Serving with Dynamic KV Precision](https://arxiv.org/abs/2612.18060v1)
`2612.18060` · cs.DC、cs.LG

**综合 0.79**（规则 0.61 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 1.00 · 清晰度 0.80

> 把KV数据类型当作运行时可调系统原语，动态降精度抗突发

#### 一句话
Downshift 把 KV cache 的数据类型变成运行时可调的系统原语，在显存压力下原地降精度以避免抢占。

#### 要解决的问题
现有 serving engine 在启动时固定一种 KV 数据类型，并把 decode kernel 和 CUDA graph 针对它特化；突发流量或长生成导致 KV pool 中途耗尽时，只能抢占（preempt）或 offload 正在运行的请求，造成停顿。固定低精度缓存虽能减少抢占，但轻载时也损失输出质量，且算术强度升高可能先撞上 decode 延迟上限。

#### 方法核心
核心论点是 KV 数据类型同时决定「显存上限」和「计算上限」，两者交汇的 ridge point 随 GPU、负载和显存预算变化，固定 dtype 最多只对一种场景最优。
- **嵌套 INT8 格式**：通过丢弃低位比特，在单个 decode step 内原地释放显存块，无需重算或搬运。
- **混合精度 attention kernel**：让整个 batch 在同一 CUDA graph 下继续 decode，不因部分请求降精度而打断图执行。
- **压力消退后回升**：新写入的 KV page 用更高精度，精度随负载双向调整。
- **可选 deferred verification**：用空闲算力把临时 token 与 INT8 base 对照校验，保证输出与 INT8 一致。

#### 关键结果
在 RTX PRO 6000、H100、H200 上，覆盖 5 个模型、3 种负载：相比静态 FP8 KV 和 BF16 KV，SLO miss rate 分别降低 54% 和 89%。agentic 负载（Qwen3-8B）下，相同 host-memory 预算内 SLO miss rate 从 FP8 offloading 的 27% 降到 1%。突发与轻载交替时，开启 deferred verification 可保持 INT8 输出质量，99.6% 请求满足 SLO。摘要未给出吞吐或显存占用的绝对数值。

#### 为什么值得你关注
这是把「精度」从部署期配置变成调度期决策的思路，直接作用于 KV cache 这一推理显存的主要消耗项，对长生成、reasoning、agentic 这类 KV 需求不可预测的负载尤其相关。它绕开了抢占和 host offload 两条代价高昂的路径，且以 vLLM 0.26 为实现基础，工程可迁移性较强。ridge point 随硬件漂移的论点，也提示集群级、异构 GPU 场景下 dtype-aware 调度是一个尚未被利用的维度。

#### 局限与疑点
- 所有实验都在单 GPU 上完成，最大模型仅 8B，未验证多卡 tensor parallel 或更大模型下 KV 压力与 kernel 行为是否一致。
- 摘要与结论均未给出与「动态精度」之外其他基线（如 chunked prefill、更激进的 offload 策略）的对比，54%/89% 的降幅缺少参照系。
- 降精度本身会损失质量，deferred verification 只在「突发与轻载交替」场景报告了 99.6% SLO，持续高压下该机制是否仍成立、额外算力开销多大，摘要未说明。

**入选理由**：命中方向：LLM 推理与服务(100%)、内核 / 编译 / 硬件(32%)；摘要含 6 处量化结果

### 3. [Qwen4-35B-A3B on One H100: A Deployment-Centric Analysis of a Hybrid Linear/Sparse-Attention Mixture-of-Experts Model](https://arxiv.org/abs/2612.17856v1)
`2612.17856` · cs.PF、cs.DC

**综合 0.76**（规则 0.70 / LLM 0.80） · 相关性 1.00 · 新颖性 0.40 · 严谨性 1.00 · 影响力 0.80 · 清晰度 0.80

> 单H100上混合线性/稀疏注意力MoE模型的部署实测与引擎对比

#### 一句话
在单张 H100 NVL 上系统测量 Qwen4-35B-A3B 的四种引擎部署表现，量化 MTP、KV 精度与并发对吞吐和能耗的影响。

#### 要解决的问题
Qwen4-35B-A3B 用 Gated DeltaNet 线性注意力、稀疏注意力、256-expert MoE、20.5 GB n-gram 嵌入表和内置 MTP 头，改变了显存与算力的分布方式。厂商只公布了 B300/GB200/H200 上的吞吐，而想在单张 H100 上部署的团队面临几个没有答案的问题：模型能否装下、能服务多少并发、四个引擎该选哪个、内置 MTP 草稿头是否划算、以及功耗受限时的每 token 成本。

#### 方法核心
- 在单张 H100 NVL（94 GB HBM3、400 W 功耗上限）上，对 vLLM、SGLang、TokenSpeed、llama.cpp 四个引擎各跑 MTP 开/关，覆盖固定长度与对话两类负载，并发 1–64，每格三次重复。
- 将 20.5 GB n-gram 表放在 host memory，GPU 侧权重为 39.7 GB；对 vLLM 配置做单因子消融，并扫描 prompt 长度至 256K token，同时记录显存、GPU 功耗与能耗。
- 关键观察是：并发上限不只由模型决定，还取决于各引擎的池记账与 admission 策略；MTP 的收益随负载类型和草稿深度变化，而非单调。

#### 关键结果
- vLLM 在所有测量设置下吞吐最高：单用户对话 355 output tokens/s，64 并发时达 4,050 tokens/s，能耗降至每百万 output token 27 Wh；高并发下 GPU 触及 400 W 功耗上限。
- MTP 在 vLLM、SGLang、TokenSpeed 上把单用户速度提升 15–88%，在 llama.cpp 上无收益；高负载下对话负载受益、固定长度负载吞吐下降；默认 3 个 draft token 在任何测量格中都不比 2 个更快。
- KV cache 精度（NVFP4/FP8/BF16）对 vLLM decode 吞吐只影响几个百分点，但 NVFP4 prefill 比 FP8 慢 5–9%，其池可容纳的 token 数是 BF16 的 2.1 倍。
- 共享前缀负载下 prefix caching 在 64 并发时吞吐提升 2.5 倍；单请求 decode 速度在 256K token prompt 内保持平坦。

#### 为什么值得你关注
这是少见的、面向单一 GPU SKU 的部署侧系统测量，直接回答了「混合线性注意力 + 稀疏注意力 + 大嵌入表」这类新结构在真实引擎里的显存与并发边界：n-gram 表放 host memory 后权重仅 39.7 GB，但并发瓶颈转移到引擎的 admission 策略，这对容量规划比模型参数量更有指导意义。MTP 收益随负载反转、draft 深度 2 优于 3、NVFP4 KV 在 Hopper 上 decode 无损但 prefill 变慢，都是可直接迁移到其他混合注意力模型 serving 配置的经验。全部脚本与原始日志公开，便于随引擎版本复现。

#### 局限与疑点
- 单一 GPU SKU（H100 NVL，PCIe、400 W），作者明确不声称 SXM 数字；且所有引擎均为模型发布一周内的 day-0 构建，其中两个是 nightly，引擎排名可能随内核与默认 flag 变化。
- 引擎间并非等配置对比：KV dtype（BF16/NVFP4/F16）、MTP 深度（2 或 3）、GDN state 精度与并发上限各不相同，llama.cpp 还跑 GGUF Q8_0 而非 FP8，因此其行同时改变了权重格式、引擎与 n-gram 存储，无法归因到单一因素。
- 负载为合成或替代数据（WikiText-103 强制输出长度、ShareGPT 镜像而非 ShareGPT_V3），speculative acceptance 可能与自然回复不同；长上下文与 prefix caching 仅覆盖 vLLM，prefix caching 只测了所有请求共享同一 8K 前缀的最佳情况；能耗仅计 GPU 板级计数器，不含 host CPU/DRAM 及 n-gram 表的 gather 流量；未验证各配置的精度保持，三次重复共享同一服务器实例，置信区间不含启动间波动。

**入选理由**：命中方向：LLM 推理与服务(100%)、新模型结构 / 新算法(92%)；有开源实现：divakar-yadav/qwen4-h100-serving；摘要含 9 处量化结果

### 4. [Just Redefine the Portal: Freeing Agent Context Management from Prefix-Cache Awareness](https://arxiv.org/abs/2612.19499v2)
`2612.19499` · cs.AI

**综合 0.76**（规则 0.53 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 1.00 · 清晰度 0.80

> 用token级可见性控制解耦上下文编辑与前缀缓存，显著降低重算开销

#### 一句话
PORTAL 用 token 级可见性掩码替代物理删改历史，让 agent 上下文管理不再破坏 prefix cache。

#### 要解决的问题
多轮 agent 的上下文管理需要裁剪、恢复、压缩历史 prompt，但任何对历史 token 的物理编辑都会打断 prefix 匹配，触发整段重算。现有 harness 因此被迫采用 prefix-aware 启发式（延迟裁剪、只改尾部），代价是保留无关内容——既污染注意力、降低推理质量，又让 KV cache 变长、显存与 attention 开销上升。

#### 方法核心
核心思路是把「删掉 token」改成「保留 token 但让它不可见」，从而让 prompt 前缀在 token 序列上永远不变。

- **无状态可见性接口**：harness 发送未改动的完整 prompt 加一条二值 visibility 序列，engine 侧只对可见 token 做 attention，prefix 复用不受影响。
- **共享 two-color radix tree**：把标准全注意力原语和 visibility control 统一到同一棵 radix tree，避免为可见性单独维护一套缓存结构。
- **paged KV 与 token 级掩码的粒度对齐**：引入 pool-scoped `view_req_to_token` 表，用零拷贝 tensor view 在同一物理 KV pool 上切换逻辑 page size，不改 FA3 kernel 即可支持 token 级可见性，并把两条执行路径都纳入 CUDA Graph。
- **可见性感知的缓存管理**：把 GPU HBM 驱逐与 radix tree 删除解耦，不可见 token 的 KV 可被稀疏加载/驱逐而不破坏前缀连续性；hybrid 模型只对 FullComponent 生效，MambaComponent 保持完整。

#### 关键结果
在 SGLang 上、四个模型（Qwen3-Coder-30B-A3B 及三个 hybrid 模型）与真实 trace 下：cache hit rate 维持约 98%，pass rate 持平或更高；uncached prefill 减少 63.3%–86.0%；相对 re-prefill 加速 1.60×–2.45×，相对 AKV 加速 1.62×–18.12×；TPOT 开销 <0.6%。

#### 为什么值得你关注
这是把「上下文管理」和「prefix caching」两个原本互相拉扯的层解耦的接口级方案，改动落在 serving protocol 而非模型侧，对已有 SGLang 栈是增量集成，且对 hybrid（GDN/Mamba）和 sparse-attention 模型都给出了适配路径。对推理系统而言，它把「裁剪历史」从缓存失效的代价变成了几乎零成本的掩码操作，直接影响 agent 长会话场景的 prefill 成本与显存占用。

#### 局限与疑点
- 与 AKV 的 1.62×–18.12× 对比存在配置不对等：AKV 被限制在 HBM-only、无 HiCache L2、不支持 hybrid 模型，摘要也承认另做了 HBM-only 对齐配置，但正文未给出对齐后的数字，跨系统加速比需谨慎看待。
- 评测集中在四个（加附录一个）模型和真实 trace 上，摘要未说明 trace 规模、会话长度分布与并发水平，98% hit rate 是否在更长上下文、更高并发下成立未知。
- 可见性掩码仍要求 engine 对不可见 token 做跳过判断，且 hybrid 模型的 recurrent 层无法被掩码，意味着在 GDN/Mamba 占比高的模型上收益会被摊薄——摘要未给出按层类型拆分的收益数据。

**入选理由**：命中方向：LLM 推理与服务(80%)、内核 / 编译 / 硬件(48%)

### 5. [DartMoQP: A Unified Framework for Mixed-Precision Quantization and Pruning of Mixture-of-Experts Models](https://arxiv.org/abs/2612.18252v1)
`2612.18252` · cs.AI、cs.CL

**综合 0.75**（规则 0.66 / LLM 0.80） · 相关性 0.80 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 将剪枝视为0-bit量化，统一MoE混合精度量化与剪枝

#### 一句话
把 0-bit 剪枝当作一种普通位宽，与量化在同一代理损失空间里统一定价，再用动态规划给 MoE 的 micro-expert 分配位宽预算。

#### 要解决的问题
MoE 参数量大，压缩是刚需，但现有方法把量化和剪枝当成两个独立目标：要么把 0-bit 当作离散搜索候选却没有连续失真模型，要么用权重空间的二阶代理（如 Hessian）来定价，而这类代理依赖静态权重基，一旦遇到随机旋转和向量量化（如 TurboQuant）就失效。在 <2 bpw 的超低位宽下，这些方法会把无用的神经元留在 1 bit 而不是剪掉，导致精度崩塌。

#### 方法核心
- **0-bit 进入候选位宽集合**：把「把单元权重置零」视为量化到唯一码字，其代价与量化误差同属一个重建误差空间，因此剪枝不再有独立身份，而是和 1–4 bit 一起在同一预算下竞争。
- **0-bit 代价的两种获取方式**：直接置零测量，或利用量化损失在对数域近似为二次函数（摘要称跨神经元/专家/层的 R² 稳定高于 0.99）外推到 0 bit，无需额外前向开销；摘要称框架对这两种选择都稳健。
- **量化器匹配的敏感度度量**：GPTQ 用其 Hessian-aware 损失；TurboQuant 因随机旋转使权重 MSE 失效，改用输入流形感知的内积损失，恢复旋转下的敏感度可区分性。
- **精确动态规划分配**：在 micro-expert 粒度（每个 expert 切成 8 个）上做全局 DP 搜索位宽分配，0.5–3.0 bpw 连续目标均可覆盖。

#### 关键结果
- 在 5 个 MoE 模型（DeepSeek-v1-MoE、DeepSeek-v2-Lite、Moonlight、OLMoE-7B、Qwen3-30B-A3B）上，0.5–3.0 bpw 范围内取得 SOTA。
- 1.0 bpw 时，IPE-TQ-DP 在 5 个模型中 4 个取得最高平均分，多数从 0.30–0.39 提升到 0.47–0.63；Qwen3-30B-A3B 达 0.63；DeepSeek-v1-MoE 上以 0.521 略低于自家 GPTQ-DP 的 0.523。
- 1.5 bpw：Qwen3-30B-A3B 平均 0.72；DeepSeek-v2-Lite 平均 0.61 vs CAMERA-TQ-DP 的 0.60，C4 PPL 12.61 vs 14.22。
- 2.0 bpw：Qwen3-30B-A3B 平均 0.757（MMLU 0.763），DeepSeek-v2-Lite 0.667。
- 与 MxMoE 在 DeepSeek-v2-Lite 上对比：WikiText-2 PPL 6.32 vs 6.98，下游平均 0.67 vs 0.61，存储 5.212 vs 5.400 GiB。
- 额外收益：被剪单元不产生量化参数开销（无 scale/zero point/codebook），同 raw bpw 下总存储更低；混合精度分配还降低了 TurboQuant 随机旋转带来的 seed 相关 PPL 波动。

#### 为什么值得你关注
这是把「剪枝 = 0-bit 量化」真正落到分配器层面的一次干净实现：0-bit 代价来自量化器自身的失真-码率曲线，而不是权重空间的二阶近似，因此对旋转类/向量量化后端天然兼容，这对部署 TurboQuant 这类新量化范式的推理栈有直接价值。micro-expert 粒度 + 精确 DP 意味着位宽分配可以细到专家内部，配合剪枝单元零元数据开销，在同等 raw bpw 下实际显存占用更低。摘要还提到有原型推理 kernel 和部署方案，若属实，对超低位宽 MoE 的端到端可部署性有参考意义。

#### 局限与疑点
- 全部实验在单张 RTX 5090（32GB）上完成，模型最大到 30B-A3B，未验证更大规模 MoE（如百 B 级以上）下 DP 分配的开销与收益是否保持。
- 校准集固定为 WikiText-2，且 0-bit 代价的对数域二次拟合（R²>0.99）是在代表性 per-row 与向量量化器上观察到的，换量化器或换分布是否仍成立，摘要未给出反例或边界条件。
- 与 CAMERA-TQ-DP 的对比中，CAMERA 只贡献重要性准则，搜索、micro-expert 重分组和 0-bit 候选均为本文所有，因此该对比主要隔离敏感度度量的作用，而非与完整 CAMERA 方法的公平比较；GEMQ 在 1 bpw 崩塌也部分源于其本身不支持 0-bit 与专家内剪枝，属于能力差异而非纯方法优劣。

**入选理由**：命中方向：LLM 推理与服务(88%)、新模型结构 / 新算法(60%)；有开源实现：zzningxp/DartMoQ；已被 AAAI 接收

## 也值得关注

- **[0.75] [Beyond the Reward Curve: Profiling and Predicting the Systems Cost of RL Post-Training](https://arxiv.org/abs/2612.19411v2)** — 系统刻画并预测RL后训练的系统成本，超越奖励曲线
- **[0.75] [No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference](https://arxiv.org/abs/2612.18018v1)** — 自动将任意PyTorch模型转为增量推理并下沉到vLLM/SGLang
- **[0.75] [KCert: A Verified Optimizing Compiler for GPU Kernels](https://arxiv.org/abs/2612.18795v1)** — 经Rocq验证的MLIR GPU内核优化编译器，保证内存安全与等价
- **[0.74] [Treecode Attention: Multipole Far-Field Approximations for Sub-Linear Long-Context LLM Decoding on GPUs](https://arxiv.org/abs/2612.18616v1)** — 借鉴N体多极展开做免训练树码注意力，亚线性长上下文解码
- **[0.73] [How Far Can Draft Trees Go? Establishing and Approaching the Throughput Oracle in Speculative Decoding](https://arxiv.org/abs/2612.18604v1)** — 首次给出投机解码树构造的吞吐上界Oracle及可复用树组合
- **[0.71] [Beyond the Gate: Contribution-Aware Expert Skipping for MoE LLMs](https://arxiv.org/abs/2612.18209v1)** — 用贡献度估计替代门控分数做MoE专家跳过，含Triton融合内核
- **[0.70] [Consolidating Specialized Drafters for Multi-Domain Speculative Decoding](https://arxiv.org/abs/2612.19412v1)** — 用模型合并整合多领域专用draft模型以共享投机解码
- **[0.70] [Separating Weight-Derived and Activation-Dependent Components of Adjacent-Layer KV Dependencies for KV Cache Compression](https://arxiv.org/abs/2612.18227v1)** — 将相邻层KV依赖分解为权重静态映射与激活动态修正做免校准压缩
- **[0.69] [OpenAssembler: Customized Machine Learning Compilation and Whole-Model Execution](https://arxiv.org/abs/2612.18701v1)** — 开源SM80原生汇编器替代ptxas，端到端生成SASS执行
- **[0.68] [ReCast: Error-Compensating Weight Shaping for Ultra-Low-Bit Quantization](https://arxiv.org/abs/2612.19368v1)** — 块级权重整形补偿跨块量化误差的超低比特量化方法
- **[0.67] [QiMeng-KernelAgent: Closing the Feedback-Action Loop for High-Performance Kernel Generation](https://arxiv.org/abs/2612.18369v2)** — 用PlanDSL显式建模并行结构，闭合性能反馈与优化动作的循环
- **[0.66] [SLA: Sample- and Layer-Adaptive Acceleration for Multimodal In-Context Learning Models](https://arxiv.org/abs/2612.18674v1)** — M-ICL免训练加速：样本级路由+层自适应视觉token剪枝

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [Unison: Unifying Weight Synchronization and Weight Offloading for LLM RL Post-Training via CXL Memory Pool](https://arxiv.org/abs/2612.18092v1) | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 | **0.84** |
| 2 | [Downshift: Workload-Adaptive LLM Serving with Dynamic KV Precision](https://arxiv.org/abs/2612.18060v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.79** |
| 3 | [Qwen4-35B-A3B on One H100: A Deployment-Centric Analysis of a Hybrid Linear/Sparse-Attention Mixture-of-Experts Model](https://arxiv.org/abs/2612.17856v1) | 1.00 | 0.40 | 1.00 | 0.80 | 0.80 | **0.76** |
| 4 | [Just Redefine the Portal: Freeing Agent Context Management from Prefix-Cache Awareness](https://arxiv.org/abs/2612.19499v2) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.76** |
| 5 | [DartMoQP: A Unified Framework for Mixed-Precision Quantization and Pruning of Mixture-of-Experts Models](https://arxiv.org/abs/2612.18252v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.75** |
| 6 | [Beyond the Reward Curve: Profiling and Predicting the Systems Cost of RL Post-Training](https://arxiv.org/abs/2612.19411v2) | 1.00 | 0.60 | 1.00 | 0.80 | 0.80 | **0.75** |
| 7 | [No More Engine Support Required: Turning Any PyTorch Model into Fast LLM Inference](https://arxiv.org/abs/2612.18018v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.75** |
| 8 | [KCert: A Verified Optimizing Compiler for GPU Kernels](https://arxiv.org/abs/2612.18795v1) | 1.00 | 1.00 | 0.80 | 1.00 | 0.80 | **0.75** |
| 9 | [Treecode Attention: Multipole Far-Field Approximations for Sub-Linear Long-Context LLM Decoding on GPUs](https://arxiv.org/abs/2612.18616v1) | 1.00 | 1.00 | 0.80 | 0.80 | 0.80 | **0.74** |
| 10 | [How Far Can Draft Trees Go? Establishing and Approaching the Throughput Oracle in Speculative Decoding](https://arxiv.org/abs/2612.18604v1) | 1.00 | 1.00 | 0.80 | 0.80 | 0.80 | **0.73** |
| 11 | [Beyond the Gate: Contribution-Aware Expert Skipping for MoE LLMs](https://arxiv.org/abs/2612.18209v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.71** |
| 12 | [Consolidating Specialized Drafters for Multi-Domain Speculative Decoding](https://arxiv.org/abs/2612.19412v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 13 | [Separating Weight-Derived and Activation-Dependent Components of Adjacent-Layer KV Dependencies for KV Cache Compression](https://arxiv.org/abs/2612.18227v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 14 | [OpenAssembler: Customized Machine Learning Compilation and Whole-Model Execution](https://arxiv.org/abs/2612.18701v1) | 1.00 | 1.00 | 0.60 | 0.80 | 0.60 | **0.69** |
| 15 | [ReCast: Error-Compensating Weight Shaping for Ultra-Low-Bit Quantization](https://arxiv.org/abs/2612.19368v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 16 | [QiMeng-KernelAgent: Closing the Feedback-Action Loop for High-Performance Kernel Generation](https://arxiv.org/abs/2612.18369v2) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.67** |
| 17 | [SLA: Sample- and Layer-Adaptive Acceleration for Multimodal In-Context Learning Models](https://arxiv.org/abs/2612.18674v1) | 1.00 | 0.60 | 0.80 | 0.80 | 0.80 | **0.66** |
| 18 | [SplitFT: Device-Server Pipeline Parallelism for Heterogeneity-Aware Split Federated Fine-Tuning](https://arxiv.org/abs/2612.17989v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 19 | [RedRSI-RL: Recursive Self-Improvement of Post-Training Infrastructure via Memory-Driven Evolving Workflows and Runtime Co-Design](https://arxiv.org/abs/2612.18215v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.60 | **0.66** |
| 20 | [Elements to Blocks: Extending RISC-V Vector Memory Operations for Efficient Indexed-Block Accesses](https://arxiv.org/abs/2612.18491v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.66** |
| 21 | [Silent Miscompilation and Prompt Injection in LLM-Based Compiler Optimization: A Case Study](https://arxiv.org/abs/2612.19294v1) | 0.80 | 0.80 | 0.80 | 0.80 | 1.00 | **0.65** |
| 22 | [DECODE: Decoupling Unpredictable Content from Drift in Self-Distillation for Long Autoregressive Video Generation](https://arxiv.org/abs/2612.18615v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 23 | [SurvGL: Dynamic Distributional Forecasting of Remaining Generation Length in Large Language Models](https://arxiv.org/abs/2612.18160v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 24 | [Boosting FP64 Linear Algebra on Apple Silicon with GPU Neural Accelerators via the Ozaki-II Scheme](https://arxiv.org/abs/2612.18788v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.64** |
| 25 | [Breaking the Wall: Unifying Heterogeneous Edge Accelerators into Pipeline Parallelism for Collaborative LLMs Fine-tuning](https://arxiv.org/abs/2612.17900v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.64** |
| 26 | [Pretraining Loss Landscape Predicts Downstream Task Performance of Instruction-tuned and Quantized Large Language Models](https://arxiv.org/abs/2612.18699v2) | 0.60 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 27 | [Convergence-Aware Temporal Exit for Efficient Spiking Neural Network Inference](https://arxiv.org/abs/2612.18185v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.63** |
| 28 | [Promptly Crashed: Systematic Crash Consistency Testing for LLM Agents](https://arxiv.org/abs/2612.18011v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 29 | [ResGate: A Category Firewall for Selectively Serving Abliterated Language Models](https://arxiv.org/abs/2612.18498v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 30 | [PolySplat: Workload-Regime-Aware Rasterization for 3D Gaussian Splatting](https://arxiv.org/abs/2612.18148v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.63** |
| 31 | [RefCompiler: Compiling Declarative Specifications over Opaque Data References for Tool-Augmented LLM Agents](https://arxiv.org/abs/2612.18054v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.62** |
| 32 | [Budget-Distribution Reinforcement Learning (BDRL)](https://arxiv.org/abs/2612.18022v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.61** |
| 33 | [HarnessKG: Evolving Hypergraph Memory for LLM Context Engineering](https://arxiv.org/abs/2612.19018v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.61** |
| 34 | [ActiViM: From Visual Compression to Active Memory for Long-Horizon Agents](https://arxiv.org/abs/2612.18158v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.60** |
| 35 | [Phoenix: Cooperative CPU-GPU Scheduling with Automatic Deadline Discovery for Reliable Physical AI Pipelines](https://arxiv.org/abs/2612.19468v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.60** |
| 36 | [RedRSI-Serve: A Trustworthy, High-Efficiency, and Self-Evolving Multi-Agent RSI System for Production LLM Serving](https://arxiv.org/abs/2612.18163v1) | 0.80 | 0.60 | 0.40 | 0.60 | 0.60 | **0.59** |
| 37 | [RSI-Compass: An Extensible Framework for Evaluating Autonomous Research, Self-Improvement, and Recursive Self-Improvement](https://arxiv.org/abs/2612.18769v1) | 0.60 | 0.80 | 0.60 | 0.80 | 0.80 | **0.59** |
| 38 | [Beyond Recall: A Fine-Grained Multimodal Benchmark for Agent Memory across Images, Videos, and Documents](https://arxiv.org/abs/2612.18117v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.59** |
| 39 | [Coordinating RL Agents through Scalable Inference-Time Search](https://arxiv.org/abs/2612.18577v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.58** |
| 40 | [EvaMM: Relational Evidence Access in Multimodal Memory for Long-Video Reasoning](https://arxiv.org/abs/2612.18196v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 41 | [EATS: Energy-Aware Tile Selection for Intermittent Inference](https://arxiv.org/abs/2612.18039v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 42 | [Sphota-240M Technical Report: Meaning-First Language Modelling at Sub-Billion Scale](https://arxiv.org/abs/2612.19228v2) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.57** |
| 43 | [ReCaP: Resumable Code as Policy with On-Demand LLM Recovery](https://arxiv.org/abs/2612.17848v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.57** |
| 44 | [The Commitment Tail: Do In-Flight LLM Requests Need Rescue When an Edge Digital Twin Goes Stale?](https://arxiv.org/abs/2612.19471v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 45 | [FABLoc: Forward Alarm Triggering and Backward Error Localization for Online Auditing of Multi-Agent Systems](https://arxiv.org/abs/2612.17924v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 46 | [Beyond Outcome: Trajectory-Driven Prompt Optimization via Multi-Dimensional Rewards](https://arxiv.org/abs/2612.18356v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 47 | [Sample-Wise Optimisation Geometry for Discovering Domain Specialists Around Pretrained Models](https://arxiv.org/abs/2612.18021v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.60 | **0.56** |
| 48 | [Diagnosing Outer Step Computation in Tiny Recursive Models](https://arxiv.org/abs/2612.19236v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.60 | **0.56** |
| 49 | [CHARMED: Coordinating Harnesses and Agentic Retrieval for Medication Recommendation](https://arxiv.org/abs/2612.17860v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |
| 50 | [When Do Explicit Verifier Verdicts Help LLM Agents? Evidence Quality and Repair in Self-Correction](https://arxiv.org/abs/2612.19424v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |
| 51 | [Position: A Blueprint for the Reflect-Abstract-Integrate Architecture for Agent Self-Evolution from Production Failures](https://arxiv.org/abs/2612.19200v1) | 0.60 | 0.60 | 0.40 | 0.60 | 0.80 | **0.55** |
| 52 | [PLAMI: Efficient Robot Agents for Long-Horizon Manipulation](https://arxiv.org/abs/2612.19034v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.54** |
| 53 | [Mitigating Overfitting in Recursive Self-Improvement via Information-Theoretic and Calibrated Semantic Verification](https://arxiv.org/abs/2612.19209v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.54** |
| 54 | [R3Trace: Inspectable Long-Context Reasoning with Evidence Attribution](https://arxiv.org/abs/2612.18709v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.54** |
| 55 | [Reliability for Analytics Agents: One-Hop Retrieval, Deterministic Computation, and Single-Source Truth Maintenance](https://arxiv.org/abs/2612.19310v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.54** |
| 56 | [Auditing Acceptance-Curve Transfer for MTP Serving Under a Joint Latency Objective](https://arxiv.org/abs/2612.18125v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.60 | **0.53** |
| 57 | [PMI-OE: Propagating Decision Uncertainty to Final Outcomes in Multi-Step LLM Systems](https://arxiv.org/abs/2612.17799v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.53** |
| 58 | [LiveSpace: Online Spatial Memory and Real-Time Reasoning for Streaming Spatial Intelligence](https://arxiv.org/abs/2612.18693v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.53** |
| 59 | [How Humans Could Tame AI Agents: Contract-Based, Ontology-Grounded and Verifiable Governance of LLM Agents](https://arxiv.org/abs/2612.18321v1) | 0.40 | 0.80 | 0.60 | 0.60 | 0.80 | **0.53** |
| 60 | [Dynamic Task Offloading in Edge Computing Based on Dependency-Aware Reinforcement Learning](https://arxiv.org/abs/2612.18893v1) | 0.40 | 0.40 | 0.80 | 0.40 | 0.80 | **0.52** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

自检：`python -m paper_radar digest --day 2026-12-11` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
