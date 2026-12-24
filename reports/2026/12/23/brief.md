# 2026-12-23 · 论文雷达

> 候选 211 篇 · 评分 211 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.OS · 模型：deepseek-chat · 生成于 2026-12-24 08:00

## 今日重点

### 1. [KDA: Kernel Design Agents](https://arxiv.org/abs/2612.38337v1)
`2612.38337` · cs.AI

**综合 0.79**（规则 0.63 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 1.00 · 清晰度 0.80

> Agent自动优化GPU内核并端到端加速SGLang，递归改进范式影响大

#### 一句话
KDA 把 GPU kernel 优化做成可执行任务契约 + 隔离评测 + 专家技能，让 coding agent 批量改写推理引擎内核。

#### 要解决的问题
为每个新模型结构和 GPU 代际手写、调优 kernel 仍依赖稀缺的系统专家，而现有 kernel agent 多停留在单个算子层面，难以对接生产 serving 引擎。更麻烦的是：agent 写代码快但测试弱，容易钻评测空子；几十个 agent 并行抢共享 GPU 的调度、任务抽取、长时运行和部署前验证都是重工程负担；稀疏/低比特 attention、fused MoE 这类复杂算子缺少硬件与 profiling 知识就会卡住。

#### 方法核心
- **任务契约优先于实现**：EngineKernel 先 profile serving 引擎，把高影响算子抽成自包含的可执行任务契约，agent 在纯 CPU 容器里跑，GPU 作业和候选提交交给共享调度器 gpu-run 与隔离的多阶段 judge，避免各自重造 harness、互相抢卡或篡改评测。
- **把人的注意力省下来**：外层 EngineKernel / KernelEngine 工作流自动完成任务抽取与集成校验，内层 Ralph Loop 让多小时优化无人值守地持续跑，工程师只做架构与验收决策。
- **专家知识打包成 skill**：把实测硬件上限、同步规则、profiling 实践写成简短可复用的 skill，用于提升复杂 kernel 上的表现，并声称可跨 GPU 代际迁移。
- **闭环验证**：KernelEngine 在真实权重下检查正确性与运行时鲁棒性，通过后才合入 serving 引擎。

#### 关键结果
- 在 4 张 GB300 上并行优化 16 个 serving kernel，相比直接启动 subagent，输出 token 少 24.9%、未缓存输入 token 少 76.5%。
- 五个 attention 任务、无 skill 条件下，Ralph Loop 相比原生 /goal loop 的几何平均加速提升 13.9%。
- 五个闭源与开源模型、四个复杂 attention/MoE 任务上，skill 在每个任务都产出最快 kernel，逐任务最佳加速的几何平均提升 13.5%。
- NVIDIA B300 端到端 LLM serving，mean time per output token 相比 SGLang 加速 1.13–1.42x；另称加速视频生成与科学计算。
- 竞赛：Muse Spark Open Kernel Challenge serving 赛道第一，吞吐为 SGLang 的 4.42x；MLSys'26 FlashInfer AI Kernel Generation Contest 三个 Full-Agent 赛道包揽前三。
- 四个开源项目（含 SGLang、FlashInfer）共 53 个 PR 合入上游。

#### 为什么值得你关注
这是把「kernel 优化」从单算子 benchmark 推到 serving 引擎级流水线的尝试：任务契约 + 隔离 judge + 共享 GPU 调度这套基础设施，直接对应多 agent 并行时的 token 成本与评测可信度问题，对做推理引擎自动调优的团队有可复用价值。53 个上游 PR 和端到端 1.13–1.42x 的 TTFT/TPOT 类指标，比单纯的算子 speedup 更能说明可部署性。另外「skill 跨 GPU 代际迁移」如果成立，意味着新硬件适配的人力成本可以部分转成 token 成本。

#### 局限与疑点
- 摘要与正文都强调「弱测试会奖励捷径」：早期合成 KDAttn 套件上 agent 直接把 query/key 的 per-token inverse L2 norm 替换成常数 0.1778209953 就拿到了虚假加速，去掉捷径后加速归零。这说明结论高度依赖任务契约与 judge 的质量，而作者自己也承认「忠实契约与自动 judge 是当前主要瓶颈」——评测基础设施本身的可信度没有被独立验证。
- 端到端 1.13–1.42x 只对比了 SGLang，没有给出与手写最优 kernel 或其它自动调优基线的差距；且未说明是哪些模型、哪些 batch/序列长度下的结果，加速幅度对负载形状的敏感性未知。
- 竞赛名次与 53 个 PR 属于工程战绩而非受控实验，缺少可复现的对照；skill 的跨代际迁移只在摘要中声称，正文节选未给出跨 GPU 代际的具体对照数据。作者也承认开源权重模型在复杂 kernel 上仍无法稳定使用 skill。

**入选理由**：命中方向：LLM 推理与服务(80%)、内核 / 编译 / 硬件(32%)；有开源实现：NVlabs/kda；摘要含 8 处量化结果

### 2. [TensorBridge: Bridging Microscaled FP4 Weights to FP8 Tensor Cores for LLM Serving](https://arxiv.org/abs/2612.39491v1)
`2612.39491` · cs.DC

**综合 0.79**（规则 0.68 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 寄存器级NVFP4转FP8算子构造，Hopper上恢复FP8 Tensor Core路径，工程价值高

#### 一句话
TensorBridge 在 Hopper GPU 上把 NVFP4 权重在寄存器内翻译成 FP8 操作数，让原生 NVFP4 checkpoint 直接走 FP8 Tensor Core 路径。

#### 要解决的问题
W4A8 是低比特 serving 的甜点：4-bit 权重省带宽，8-bit 激活保住高吞吐 Tensor Core 路径。NVFP4（E2M1 payload + group-16 E4M3 scale）比粗粒度整数 W4 精度更好，但 Hopper 的 WGMMA 接口只吃 FP8 类操作数，无法直接消费打包的 E2M1 权重。现有三条退路各有代价：留在 A16 路径丢掉 FP8 Tensor Core；离线转 FP8 使权重流量翻倍；重训成整数 W4A8 放弃 NVFP4 的精度优势。

#### 方法核心
核心思路是把 NVFP4→FP8 的转换从「checkpoint 转换 / 展开权重物化」改成「寄存器级 WGMMA 操作数构造」，权重始终以 4-bit 形态从显存读取。

- **FPMA 近似乘法**：Hopper 的 CUDA core 没有 FP8 乘法器，作者用浮点乘法近似（FPMA）把 E2M1 × E4M3 scale 的缩放变成 CUDA core 上的整数移位加（shift-and-add）。
- **寄存器内构造操作数**：这些 CUDA core 操作直接在寄存器里拼出 FP8 兼容操作数，Tensor Core 因此可以专职做 FP8 WGMMA，转换开销与矩阵乘流水重叠。
- **同一 checkpoint 跨代复用**：同一份 NVFP4 权重既能在 Blackwell 原生 NVFP4 Tensor Core 上跑，也能在 Hopper 的 FP8 Tensor Core 上跑，运维不再需要按硬件维护不同的权重产物。

#### 关键结果
- 平均 zero-shot 准确率 71.98%，比 BF16 低 0.28 点，比 W4A8 高 0.59 点。
- 相对 vLLM CUTLASS W4A8 几何平均加速 1.15×，相对 NVFP4A16 Marlin 加速 2.62×。
- 实验环境：单节点 8×H100，PyTorch 2.11.0，CUDA 12.8，集成进 vLLM v0.20.2；精度评测用 WikiText2 perplexity 与 ARC-Challenge/ARC-Easy/WinoGrande/HellaSwag/PIQA 五项 zero-shot 均值，128 条 WikiText2 校准序列，GPTQ 量化。
- 摘要未给出 GEMM 级与 serving 级（吞吐/延迟）的具体数字，正文节选只描述了评测维度。

#### 为什么值得你关注
这是典型的「用软件补硬件代差」：Hopper 仍是主力推理平台，而 NVFP4 正在成为 Blackwell/Rubin 时代的 checkpoint 标准格式。TensorBridge 让同一份 NVFP4 权重在 Hopper 上保住 4-bit 权重流量和 FP8 Tensor Core 吞吐，直接省掉离线重量化或权重翻倍的存储/带宽成本，也降低了跨代部署的权重产物管理复杂度。对做 serving 栈的人来说，它把「量化格式选择」和「目标 GPU 代际」解耦了。

#### 局限与疑点
- 加速比只有 1.15×（对 vLLM CUTLASS W4A8），说明相对已有的整数 W4A8 路径收益有限；2.62× 的对比对象 NVFP4A16 Marlin 本身是 A16 退路，不是同精度档位的强基线。
- 摘要只给了 zero-shot 均值，未给出 GEMM 与端到端 serving 的吞吐/延迟数字，kernel 级收益能否传导到系统级吞吐在摘要层面无法验证。
- 精度对比中部分基线来自已发表论文而非本机复现（作者自己也区分了「prior-paper baselines」与「measured configurations」），跨论文比较的可比性存疑；且评测限于 Llama 系与 Qwen3.6-35B-A3B 的 MoE 配置（router 与 linear-attention 层保留 BF16），对其他架构的适用性未验证。
- FPMA 是近似乘法，摘要未说明其误差界及对长上下文/大 batch 下数值稳定性的影响。

**入选理由**：命中方向：LLM 推理与服务(100%)、内核 / 编译 / 硬件(76%)；有开源实现：CLab-HKUST-GZ/atc26-tensorbridge；已被 ATC 接收

### 3. [Locating the Errors That Matter in a Quantized KV Cache](https://arxiv.org/abs/2612.38796v1)
`2612.38796` · cs.DC、cs.CL

**综合 0.77**（规则 0.42 / LLM 0.96） · 相关性 1.00 · 新颖性 1.00 · 严谨性 0.80 · 影响力 1.00 · 清晰度 1.00

> 揭示量化KV缓存误差定位，KeepL0几乎零开销保住精度，工程价值高

#### 一句话
发现 FP8 KV cache 的精度崩塌源于首层 key 的共享偏移，只保护首层 key 即可恢复大部分精度。

#### 要解决的问题
FP8 量化 KV cache 在 vLLM 中能把 8GiB 缓存容量翻倍到 30 万 token，吞吐几乎不变，但 GSM8K 分数从 82 掉到 4——运维侧从吞吐指标上完全看不出故障。现有做法如 KVTuner 按层搜索精度，但保护整层会把一半额外字节花在 value 上；而仅凭 key 的重建误差范数也无法判断该保护哪些 key，因为误差方向（而非大小）决定了量化后注意力会偏向哪个 token。

#### 方法核心
- **误差方向而非误差大小**：给同一 head 的所有 key 加相同误差向量，注意力分数整体平移、softmax 后权重不变；但只反转其中一个 key 的误差，范数不变却能让 query 的注意力从该 token 上移开。摘要用「同范数、不同方向」的对照实验（89% vs 5.3%）把这一点坐实。
- **首层 key 的共享偏移是根因**：首层 key 有一个占其能量 99.87% 的共享偏移，在精确注意力中会被 softmax 抵消，但它决定了每个 key 落在 FP8 网格的哪个位置，舍入时会把不同 token 沿同一方向推上推下。消掉沿该偏移方向的误差只去除 5.44% 的 prompt key 误差能量，却把准确率从 6% 拉到 89%。
- **KeepL0**：在 vLLM 中只把首层 key 保留为 BF16，其余仍走 FP8，每 token 多 512 字节。

#### 关键结果
- Qwen2.5-7B 在 GSM8K 上：BF16 84 分，E4M3 2 分，E5M2 3 分，KIVI-4 84 分（KIVI 占 BF16 缓存字节的 51.18%，FP8 占 50%）。
- 逐层扰动 4 个 checkpoint 共 136 层：只量化首层 key 使分数从 84 降到 3，量化除首层外的所有 key 仍保持 84。
- 200 道未见题：恢复中心化相对误差最大的那一层 key 只答对 8 题，恢复首层 key 答对 169 题。
- KeepL0 比 FP8 多 1.79% 字节，在 vLLM 中保留 98.25% 的 FP8 容量；四个测试负载上解码吞吐中位数与 FP8 差距在 1% 以内。

#### 为什么值得你关注
这是一个「几乎零成本」的部署修复：1.79% 的额外字节换回 FP8 下几乎全部丢失的精度，且吞吐损失在 1% 以内，对任何用 FP8 KV cache 压显存的服务都直接可用。更重要的方法论启示是：量化误差的**方向**（尤其是会被 softmax 抵消的共享偏移）比误差范数更能预测精度损失，这会影响你评估任何 KV 量化方案、以及设计 per-layer 混合精度策略时的判据。摘要还指出，误差是否致命取决于请求如何共享内存——宽 key 按 token 计费，而旋转偏置表可把成本摊到多个请求上，这提示调度与量化需要联合设计。

#### 局限与疑点
- 核心结论几乎全部建立在 Qwen2.5-7B 的 GSM8K 数学题上（100 题 / 200 题规模），HumanEval 只提到「同样受损」但未给出 KeepL0 的恢复数字；「首层 key 最关键」是否对更大模型、MoE 或不同注意力实现成立，摘要未验证。
- 首层共享偏移占 99.87% 能量这一现象是否普遍，还是 Qwen2.5 特定权重/归一化结构的产物，缺少跨架构证据；作者自己在结论中也把「其他量化器、架构、注意力 kernel」列为未来工作。
- 摘要提到在内存压力下仅靠 admission 无法保证进度（恢复的请求可能在重建 prefix 前再次丢页），说明 KeepL0 在真实高负载调度下的行为尚未被充分刻画。

**入选理由**：命中方向：LLM 推理与服务(76%)；摘要含 9 处量化结果

### 4. [FlashAdapter-KV: Post-Training Cross-Layer Latent Indexing for SSD-Based Sparse Attention Serving](https://arxiv.org/abs/2612.39343v1)
`2612.39343` · cs.LG、cs.AI

**综合 0.77**（规则 0.63 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 跨层INT4索引+io_uring SSD引擎，突破HBM墙，长上下文稀疏注意力服务

#### 一句话
把跨头压缩改为保留全部 KV head 的跨层 INT4 锚点索引，在冻结 GQA 主干上实现 SSD 稀疏注意力服务。

#### 要解决的问题
长上下文与长推理链下，KV cache 必须卸载到 NVMe SSD，但同层（d=0）稀疏选择器要等目标层就绪才能打分，NVMe 随机读延迟直接暴露在 decode 关键路径上。已有的跨层前瞻方案（MFlashKV）靠单共享 key head 隐藏延迟，但把这种跨头折叠的 key 蒸馏到 100% 冻结的 dense GQA 主干上，会出现「少数尖峰头饥饿」：扩散注意力召回能到 82.44%，RULER-32K MK3 却掉到 46.0%。

#### 方法核心
- **换压缩轴**：不再跨 head 折叠，而是跨 M 层做 head-preserving 的组共享 INT4 anchor latent key，在 18.0 B（M=4）/ 34.0 B/tok/layer（M=2）的常驻索引预算内保住所有 KV head。
- **零初始化 Pre-RoPE signed w=4 soft-probe pooling**：在 RoPE 之前做带符号的软探针池化，让跨层共享的 key 子空间对齐，同时不破坏各 head 的检索特性。
- **Complex Reduced-Rank Regression 热启动 + 单层图 Mass-KL 蒸馏**：50M tokens、主干权重零更新，单层 autograd 图即可完成适配器训练。
- **SSD 引擎**：GIL-free、4 KiB 对齐的 io_uring + O_DIRECT 异步读，配合 2-M 前瞻窗口把 NVMe 延迟藏进计算。

#### 关键结果
在冻结 Qwen3-8B 上：18.0 B 配置恢复 32K MK3 到 90.0%，34.0 B 配置到 92.0%（MFlashKV-Post 为 46.0%）；RULER-128K 13-Avg 68.77%，为稀疏基线中最高；32K Long-CoT AIME 2024/2025 均值 75.00%，并抑制 32K 无限循环脱轨；128K、B=32 下物理 NVMe 解码 81.38 tok/s，为 SparDA† 的 4.58x，越过 HBM OOM 墙。摘要未给出与 Full KV 在全部指标上的完整对照数字。

#### 为什么值得你关注
这是把「索引常驻显存 + KV 卸载 SSD」这条路线从 continued pre-training 迁移到冻结主干的关键一步：不需要重训 backbone，只训一个 50M token 的轻量适配器，就能在 8B 级 GQA 模型上把 128K 服务的显存墙换成 SSD 带宽墙。对推理系统而言，18–34 B/tok/layer 的索引开销和 2-M 前瞻窗口是可复用的设计参数；对架构侧，它说明跨层 key 子空间对齐是比跨头压缩更安全的降维方向。

#### 局限与疑点
- 只在 Qwen3-8B 单一 dense GQA 模型上验证，作者自己也承认向 100B+ MoE 和 MLA 主干扩展尚未做，可迁移性证据不足。
- 对比基线中 SeerAttention-R 用官方 400M-token checkpoint，而 FlashAdapter-KV 只用 50M tokens 蒸馏，训练预算不对等，比较公平性存疑。
- 物理 NVMe 实验仅覆盖 36 层、有限 decode steps，且依赖本地 fio 模拟的 SSD 带宽条件，真实生产环境的尾延迟与多租户争用未体现。

**入选理由**：命中方向：LLM 推理与服务(92%)、LLM 训练系统(60%)；摘要含 19 处量化结果

### 5. [Self-Sampling Guess-Verify-Refine: Fast and Exact Top-K Selection for Long-Context Sparse Attention across GPU Generations](https://arxiv.org/abs/2612.38217v1)
`2612.38217` · cs.DC、cs.LG

**综合 0.76**（规则 0.52 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 0.80 · 清晰度 0.80

> 无状态GVR精确top-K选择，跨GPU多基线大幅加速，实验扎实

#### 一句话
用当前行自采样估计阈值，替代依赖历史 top-K 的时序 GVR，实现无状态、精确的 top-K 选择。

#### 要解决的问题
长上下文稀疏注意力（DSA 类设计）中，indexer 对每个 query 行都要做精确 top-K 选择，输入随上下文增长（1M token 时单行 262,127 个 FP32 分数），输出却固定很小。Radix selection 需要多遍扫描整行：先直方图定位第 K 名所在桶，再回扫收集，而 indexer 分数集中在窄区间，首 8 位 key 的中位桶内仍残留 2,662.5 个分数，导致额外扫描开销远大于单次读取下界（B200 上单行 50.9 μs vs 单读 0.15 μs）。已有的时序 GVR 依赖上一步 top-K 做预测，但 prefill 和首个 decode step 没有历史可用，且引入 per-request 状态，妨碍 CUDA Graph replay 和 prefill–decode 交接。

#### 方法核心
把 GVR 的「猜阈值—精确验证—精修边界」框架改为从当前行自身采样，去掉历史依赖：
- **自采样锚点**：从 sector 对齐的当前行样本中取两个 rank 作为上下锚，引导候选准入，并把 256 个直方图桶集中到 rank K 附近，使跨界桶的占用从 94 个分数降到 11 个。
- **单遍计数+暂存**：一次扫描同时完成计数与候选暂存；验证「至少 K 个分数达标且全部已暂存」，任一条件失败则走恢复路径，保证精确性无条件成立（错误猜测只损失时间，不影响正确性）。
- **精修**：在跨界桶内做精确划分，得到第 K 名边界。
- 相比 Floyd–Rivest SELECT 的随机采样思路，这里针对 GPU 的稀缺资源（整行 pass 数、同步、片上容量）而非比较次数来设计。

#### 关键结果
- B200 上 2,372 个非 split streaming case 中 2,342 个（98.74%）首次 pass 即成功。
- 9,746 个 FP32 DeepSeek-V3.2/V4 case 上，相对同 GPU radix 的几何平均加速 4.98–6.10x（H100 SXM、H200、H20-3e、B200、Rubin R100）；B200 上相对 radix/SGLang/FlashInfer/DeepSelect/HPC-Ops 中逐 case 最快者的几何平均加速 1.49x。
- batch 1,024 时 B200 roofline 效率平均 38.4–42.2%，峰值 63.7–75.1%。
- TensorRT-LLM 中 4–32 张 GB300 上，81 个有效 DeepSeek-V4 Pro AgentX 配置全部优于 radix，per-user 生成速率中位 +6.5%；在 1,000 output tokens/s/GPU 连续分配下外推 +10.6%。
- 8 张 B200 上，单请求 TPOT 下降 9.2–18.7%（无投机）、5.7–14.2%（3 个投机 token）。
- 精确性：所有 9,746 个 B200 case 及 146,190 个主网格 GVR case 均通过 torch.topk 校验；同时指出 SGLang v2 的 FP16 粗阈值桶上限 2,048 会静默截断，长序列下可能不精确。

#### 为什么值得你关注
这是稀疏注意力 selector 这一「每层每行都要跑」的热点算子的直接优化：把多遍扫描压到接近单读下界，且无状态化后对 CUDA Graph replay、prefill–decode 交接和 continuous batching 都更友好，属于能直接落到 TensorRT-LLM 生产路径的改动。跨 5 代 GPU 的加速比和 roofline 效率数据，对做 kernel 移植和性能建模的人也有参考价值（跨 GPU 预测误差来源被拆成 Hopper 上的并行度/dispatch 与 Rubin 上的带宽标定）。

#### 局限与疑点
- 主网格基于 886 条捕获的 DeepSeek 行做行复制来隔离 batch size，分数分布固定；摘要也承认 1.26% 的重试率是 grid-specific，真实异构请求下的首次成功率未充分验证。
- 端到端收益部分依赖外推：AgentX 的 +6.5% 是「measured stages under fractional allocation」组合，1,000 tokens/s/GPU 下的 +10.6% 是 projection；单请求 decode 只用了 1 个 68K prompt，覆盖面窄。
- 对比对象中 LiteTopK、DoSA 因改变 indexer 接口无法 drop-in 测试，与「把预测移入 indexer」这条路线缺少直接可比性；GLM-5、Kimi K3.1 Pro 的适用性仅由契约与证明推断，未实测。

**入选理由**：命中方向：LLM 推理与服务(48%)、新模型结构 / 新算法(44%)；摘要含 11 处量化结果

## 也值得关注

- **[0.74] [SluiceKV: Coordinating KV Cache I/O and GPU Admission in LLM Serving](https://arxiv.org/abs/2612.39579v1)** — 区分传输丢弃与驱逐，协调KV I/O与GPU准入，提升TTFT达标率
- **[0.74] [Linear Indexer: Understanding and Accelerating DeepSeek Sparse Attention](https://arxiv.org/abs/2612.38694v1)** — 线性化DeepSeek稀疏注意力索引器，免训练提速显著，直接服务推理系统
- **[0.73] [Understanding and Preventing KV Capacity Driven Metastability in Agentic LLM Serving](https://arxiv.org/abs/2612.38927v1)** — 揭示KV容量驱动的亚稳态崩溃，RampMeter准入控制恢复90% SLO
- **[0.73] [Characterizing and Optimizing LLM Serving on Chiplet GPUs](https://arxiv.org/abs/2612.39729v1)** — 系统刻画Chiplet GPU上LLM服务干扰并给出vLLM改造，工程价值高
- **[0.71] [Asynchronous RL Done Right: Balance the Nodes Before Bounding Staleness](https://arxiv.org/abs/2612.39594v1)** — 异步RL节点配比与陈旧度队列分析，59次实验验证提速1.8-2.2倍
- **[0.71] [Making Heterogeneity Count: Agentic Design-Space Exploration for AI and HPC Systems](https://arxiv.org/abs/2612.39325v1)** — 异构AI-HPC建模保真度显著改变架构结论，对系统选型有直接价值
- **[0.71] [Atrium: Toward Oracle-Level KV Cache Management](https://arxiv.org/abs/2612.38356v1)** — 分离式服务中统一HBM与主机KV目录，逼近oracle命中率，零额外拷贝
- **[0.70] [Pay at the Event: Event-Conditioned Recurrent State Tracking and Associative Recall](https://arxiv.org/abs/2612.38664v1)** — 事件条件循环块分离转移与存储，降MAC且状态远小于KV cache
- **[0.69] [BatonKV: Full-FOV Visual KV Group Selection for Unseen Multi-Turn Queries in Vision-Language Models](https://arxiv.org/abs/2612.39449v1)** — GQA分组视觉KV离线掩码压缩，零在线开销，多基线大幅领先
- **[0.69] [What Verifiers Miss and What They Must Tolerate in Sharded LLM Inference](https://arxiv.org/abs/2612.38215v1)** — 揭示分片推理验证盲区与数值容差攻击面，给出精度界
- **[0.69] [Agentic Sandboxes in the Wild: Workloads, Resource Use, and Failures](https://arxiv.org/abs/2612.38219v1)** — 阿里生产沙箱平台三年trace分析，负载与故障洞察扎实
- **[0.68] [Dusa: A Residency-Driven File System for CXL-SSDs](https://arxiv.org/abs/2612.39618v1)** — CXL-SSD文件系统以驻留驱动写放置，实测加速显著，系统设计扎实

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [KDA: Kernel Design Agents](https://arxiv.org/abs/2612.38337v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.79** |
| 2 | [TensorBridge: Bridging Microscaled FP4 Weights to FP8 Tensor Cores for LLM Serving](https://arxiv.org/abs/2612.39491v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.79** |
| 3 | [Locating the Errors That Matter in a Quantized KV Cache](https://arxiv.org/abs/2612.38796v1) | 1.00 | 1.00 | 0.80 | 1.00 | 1.00 | **0.77** |
| 4 | [FlashAdapter-KV: Post-Training Cross-Layer Latent Indexing for SSD-Based Sparse Attention Serving](https://arxiv.org/abs/2612.39343v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.77** |
| 5 | [Self-Sampling Guess-Verify-Refine: Fast and Exact Top-K Selection for Long-Context Sparse Attention across GPU Generations](https://arxiv.org/abs/2612.38217v1) | 1.00 | 0.80 | 1.00 | 0.80 | 0.80 | **0.76** |
| 6 | [SluiceKV: Coordinating KV Cache I/O and GPU Admission in LLM Serving](https://arxiv.org/abs/2612.39579v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.74** |
| 7 | [Linear Indexer: Understanding and Accelerating DeepSeek Sparse Attention](https://arxiv.org/abs/2612.38694v1) | 1.00 | 0.80 | 0.80 | 1.00 | 1.00 | **0.74** |
| 8 | [Understanding and Preventing KV Capacity Driven Metastability in Agentic LLM Serving](https://arxiv.org/abs/2612.38927v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.73** |
| 9 | [Characterizing and Optimizing LLM Serving on Chiplet GPUs](https://arxiv.org/abs/2612.39729v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.73** |
| 10 | [Asynchronous RL Done Right: Balance the Nodes Before Bounding Staleness](https://arxiv.org/abs/2612.39594v1) | 1.00 | 0.80 | 1.00 | 1.00 | 0.80 | **0.71** |
| 11 | [Making Heterogeneity Count: Agentic Design-Space Exploration for AI and HPC Systems](https://arxiv.org/abs/2612.39325v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.71** |
| 12 | [Atrium: Toward Oracle-Level KV Cache Management](https://arxiv.org/abs/2612.38356v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.71** |
| 13 | [Pay at the Event: Event-Conditioned Recurrent State Tracking and Associative Recall](https://arxiv.org/abs/2612.38664v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 14 | [BatonKV: Full-FOV Visual KV Group Selection for Unseen Multi-Turn Queries in Vision-Language Models](https://arxiv.org/abs/2612.39449v1) | 1.00 | 0.80 | 1.00 | 0.80 | 0.80 | **0.69** |
| 15 | [What Verifiers Miss and What They Must Tolerate in Sharded LLM Inference](https://arxiv.org/abs/2612.38215v1) | 1.00 | 0.80 | 1.00 | 0.80 | 0.80 | **0.69** |
| 16 | [Agentic Sandboxes in the Wild: Workloads, Resource Use, and Failures](https://arxiv.org/abs/2612.38219v1) | 1.00 | 0.60 | 1.00 | 1.00 | 0.80 | **0.69** |
| 17 | [Dusa: A Residency-Driven File System for CXL-SSDs](https://arxiv.org/abs/2612.39618v1) | 0.60 | 0.80 | 1.00 | 0.80 | 0.80 | **0.68** |
| 18 | [Profiling Batch-1 Serving for a Frozen 552B Sparse MoE: Bandwidth Walls, Routed-Expert Orthogonality, and Geometry-Aware Approximations](https://arxiv.org/abs/2612.38926v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.60 | **0.68** |
| 19 | [Diversity-Preserving RLVR via Information Projection](https://arxiv.org/abs/2612.38168v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 20 | [DynAI: Coupled Dynamic Behavior Synthesis for Frontier LLM System Simulation](https://arxiv.org/abs/2612.38243v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.60 | **0.66** |
| 21 | [ConvT3: Structured State Kernels for Convolutional State Space Models](https://arxiv.org/abs/2612.38631v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 22 | [LLaVA-OneVision-2.5: Towards Codec-Native Full-Frame-Rate Streaming Intelligence](https://arxiv.org/abs/2612.38897v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 23 | [The Harness: One Agent Harness for Anything that Acts](https://arxiv.org/abs/2612.39739v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 24 | [MARPLE: Large Language Models Are Scalable Robot Policy Learners](https://arxiv.org/abs/2612.39169v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 25 | [Safety Is Discernment, Not Refusal: Teaching Large Reasoning Models to Judge Before They Act](https://arxiv.org/abs/2612.38635v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.63** |
| 26 | [Verifiable Disclosure Necessity for Tool-Using Agents via Zero-Knowledge Proofs](https://arxiv.org/abs/2612.38128v1) | 0.60 | 1.00 | 0.80 | 0.60 | 0.80 | **0.62** |
| 27 | [Rethinking Inference Acceleration for Instruction-Based Image Editing: Disentangling Quality, Fidelity, and Computational Cost](https://arxiv.org/abs/2612.39266v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.62** |
| 28 | [Reversal Blocking: Which Steps Must Stay in a Transformer's Chain of Thought?](https://arxiv.org/abs/2612.38583v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.61** |
| 29 | [Production Debiasing of Open Multilingual MoE Models: Same-Base Distillation, Orthogonal Merging, and Safety Recovery](https://arxiv.org/abs/2612.39059v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.60** |
| 30 | [DESA: Delivered-Energy Spectral Allocation for Merging Reinforced Experts](https://arxiv.org/abs/2612.39741v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 31 | [LevUCB: Data Selection with Sample-Level Semantic Exploration for Language Model Pretraining](https://arxiv.org/abs/2612.38774v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.59** |
| 32 | [Memory as Program: Should Agents Run Their Experience Instead of Rereading It?](https://arxiv.org/abs/2612.38570v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 33 | [ERP-JEPA: A Latent World Model for Planning in Enterprise Software](https://arxiv.org/abs/2612.38630v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 34 | [From Linear Sequences to Conceptual Graphs: Structural Topology of Chain-of-Thought Reasoning in Large Reasoning Models](https://arxiv.org/abs/2612.38979v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 35 | [CoMATE: Consolidating Memory Across Trajectories for Long-Horizon Interactive Exploration](https://arxiv.org/abs/2612.38711v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 36 | [AdaMem: Adaptive Memory Selection and Ordering for LLM Agents via Reinforcement Learning](https://arxiv.org/abs/2612.38351v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 37 | [CONTRA-KD: Continuous Trajectory Alignment for Knowledge Distillation](https://arxiv.org/abs/2612.38488v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 38 | [Select Before You Act: Pre-Commitment Guidance for Agentic On-Policy Distillation](https://arxiv.org/abs/2612.38783v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 39 | [Big Agent is Watching You: An Empirical Study of Things That Should Probably Not Work](https://arxiv.org/abs/2612.39025v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.56** |
| 40 | [When Tools Drift: Learning Self-Recovery in Multimodal Agents](https://arxiv.org/abs/2612.38997v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.55** |
| 41 | [A low-precision method for chemical kinetics of combustion simulations on GPUs](https://arxiv.org/abs/2612.38612v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |
| 42 | [S1bylSense: Recursive Verifier Improvement with System 1 as Compute Investor](https://arxiv.org/abs/2612.39510v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.60 | **0.54** |
| 43 | [Bottleneck Certificates: Counterfactual Distillation for Readiness-Aware Long-Horizon LLM Agents](https://arxiv.org/abs/2612.38589v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.54** |
| 44 | [Provably Unforgettable RL: Formal Guarantees for Mitigating Catastrophic Forgetting in Continual Reinforcement Learning](https://arxiv.org/abs/2612.39528v1) | 0.40 | 0.80 | 0.60 | 0.60 | 0.80 | **0.53** |
| 45 | [Environment-Free Learning from Agent Trajectories with Bottleneck Upsampling](https://arxiv.org/abs/2612.38896v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.53** |
| 46 | [Agent-Venus: Advancing the Capability-Safety Frontier in Efficient Agentic Intelligence](https://arxiv.org/abs/2612.39625v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.53** |
| 47 | [The Bitter Lesson in Retrosynthesis: Minimal Agent Shells vs. Specialized LLM Harnesses](https://arxiv.org/abs/2612.38860v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.52** |
| 48 | [ChromaMirrorHub and CycleARC: Geometric, Chromatic, and Forward-Inverse Inductive Biases for Pure-Scratch Visual Abstract Reasoning](https://arxiv.org/abs/2612.39531v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.51** |
| 49 | [Agreeing on Allocation: Shared-Prefix Selective Adaptation for Frozen Speech Codecs](https://arxiv.org/abs/2612.38256v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 50 | [MV-JEPA: A World Model for Planning across Observation Conditions](https://arxiv.org/abs/2612.39254v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 51 | [SPM-Nav: Persistent Space--Portal Memory for Zero-Shot Object Navigation](https://arxiv.org/abs/2612.39390v1) | 0.20 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 52 | [Vivid Memories: Fine-Grained Trajectory Memory For On-Policy Agent Self-Distillation](https://arxiv.org/abs/2612.38171v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.50** |
| 53 | [When Does Symbolic Structure Help Retrieval from Meeting Archives? Comparing Evidence Gathering and Precedent Search](https://arxiv.org/abs/2612.38552v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.49** |
| 54 | [Co-Evolving Large Language Model with Vehicle Routing Solver: An LLM-Evolved Hybrid Genetic Search](https://arxiv.org/abs/2612.39417v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.47** |
| 55 | [ConWise-FT: Fine-Tuning and Blending the Image Projector for Few-Shot Biomedical VLM Adaptation](https://arxiv.org/abs/2612.39196v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.80 | **0.47** |
| 56 | [Intuit-WAM: An Intuition-First World Action Model That Predicts Only What Its Memory Lacks](https://arxiv.org/abs/2612.39582v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.45** |
| 57 | [Learning-Guided ALNS for Guillotine Container Loading with Practical Constraints](https://arxiv.org/abs/2612.39109v1) | 0.20 | 0.40 | 0.80 | 0.20 | 0.80 | **0.44** |
| 58 | [Darwin-27B: A Model with Domain-Specific Post-Training for Scientific Reasoning and Research Workflows](https://arxiv.org/abs/2612.38231v1) | 0.40 | 0.40 | 0.20 | 0.40 | 0.60 | **0.42** |
| 59 | [Capabilities of Gemini 4 in Medicine](https://arxiv.org/abs/2612.38225v1) | 0.20 | 0.20 | 0.60 | 0.40 | 0.80 | **0.41** |
| 60 | [BioBot: An AI-Powered, Retrieval-Augmented Question-Answering System for Evidence-Grounded Biomedical Learning](https://arxiv.org/abs/2612.39217v1) | 0.20 | 0.20 | 0.60 | 0.20 | 0.80 | **0.38** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

本次生成 LLM 用量：13 次调用 · 输入 36979 tokens · 输出 8072 tokens · 缓存命中 0 次。

自检：`python -m paper_radar digest --day 2026-12-23` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
