# 2026-12-31 · 论文雷达

> 候选 141 篇 · 评分 141 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.OS · 模型：deepseek-chat · 生成于 2027-01-01 08:59

## 今日重点

### 1. [MXFP4-BP211: Zero-Overhead Progressive Bit-Plane Decomposition for Per-Request Precision Scaling on Unified-Memory Blackwell MoEs](https://arxiv.org/abs/2612.50342v1)
`2612.50342` · cs.LG、cs.AR

**综合 0.81**（规则 0.67 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 0.80 · 清晰度 0.80

> MXFP4渐进位平面布局实现零开销按请求精度缩放，实测数据扎实

#### 一句话
MXFP4-BP211 把原生 MXFP4 权重转置成三个位平面，实现零额外内存的按请求 2/3/4-bit 精度切换。

#### 要解决的问题
在统一内存工作站集群上服务万亿参数 MoE 时，超过一半的 routed experts 驻留在 host memory 并经 NVLink-C2C 流式读取，带宽成为瓶颈。作者审计 96 个真实 expert 后测得 block-32 无损条件熵下限为 3.6400 bpw，说明无损 2-3 bpw 压缩不可行，而双份存储又会撑爆 host RAM——因此需要一种不增加存储、但能按请求降精度的方案。

#### 方法核心
- **位平面转置**：把原生 OCP E2M1 nibble 拆成三个互不重叠的平面 `[hi2 | mid1 | fine1]`，分别对齐 64 KiB page 与 128 B cache line，使不同精度模式只读所需平面，避免读入无用位。
- **寄存器级解包**：用 5 条 SWAR 操作把位平面直接还原成 Blackwell FP4 Tensor Core 可消费的格式（SM103 tcgen05 / SM120 mxf4），不经过中间 buffer。
- **零额外开销的精度切换**：2/3/4-bit 三档共享同一份存储，额外 RAM、磁盘、CUDA graph 均为 0，per-mode scale 仅占 0.52 MiB HBM；4-bit 档可 0-ULP 无损恢复，并支持向 HBM 热层提升。
- **混合 batch 安全**：warp 级 mixed-batch max 处理同一 batch 内不同精度请求共存的情况。

#### 关键结果
- 质量：n=16 真实 expert（48 个矩阵）上，balanced（3.04 bpw）相对 L2 误差比独立 3-bit p3-trick-vm 低 7.3%（0.215648 vs. 0.232577），同时保持 0-ULP 4-bit 恢复。
- 微基准：fast（2.04 bpw）在 GB300 NVLink-C2C 上达 1.94x（98.0% 带宽上限），RTX PRO 6000 PCIe Gen5 上 1.979x（99.9% 上限），从 1,647 GB/s GDDR7 读取时比 flat MXFP4 快 1.40x-1.61x；0 spills，16/16 kernel 通过。
- 端到端：双 GB300 部署 2.78T Kimi-K3.1-Pro（1M KV，973/973 请求，0 错误），cold 64K prefill 相对 BP211 high 提升 +64.9%（balanced）与 +81.0%（fast），cold TTFT 降低 2.07x；decode KLD 随精度单调变化（T=1：0.0081 → 0.0106 → 0.0243）。
- 负面结果：C=1 cold-prose decode 基本持平（59.81 vs. 66.89 tok/s），作者归因于未融合的 launch 开销与 speculative acceptance 敏感性。

#### 为什么值得你关注
这是少见的把「精度可调」做成存储布局问题而非重训练/重打包问题的方案：同一份权重文件同时服务 2/3/4-bit，对统一内存 MoE 推理的显存/内存预算和 NVLink-C2C 带宽压力是直接收益，且 4-bit 档 0-ULP 可恢复意味着可以安全地把它当作热层缓存。位平面 + SWAR 解包的思路对任何需要按请求切换量化精度的 serving 栈都有可迁移性，不限于 Blackwell。

#### 局限与疑点
- 质量验证规模偏小：误差对比只用了 n=16 个 expert（48 个矩阵），端到端 KLD 也只在一个模型、一套部署上测得，缺少与其他量化方案的横向基线。
- 作者自陈的适用边界很窄：纯 GDDR7 场景下 bp211_high 的三流加载 + SWAR 反而比单流 flat MXFP4 慢，此时 flat 更优；mixed-batch 会保守地把共享步骤升到高精度，精度分桶 batching 尚未实现。
- 单流 cold-prose decode 没有收益（59.81 vs. 66.89 tok/s），说明收益集中在 prefill 与 TTFT，decode 路径的 launch 开销尚未解决；此外 fast 模式的 64K prefill 数据是在有背景流量（solo_all=false）下测的，作者称其为保守下界，但这也意味着该数字的可复现性存疑。

**入选理由**：命中方向：内核 / 编译 / 硬件(100%)、LLM 推理与服务(48%)；有开源实现：ebfio/mxfp4-bp211；摘要含 18 处量化结果

### 2. [Tangra: Adaptive Bidirectional Activation Compression for Attention-FFN Disaggregated MoE Serving](https://arxiv.org/abs/2612.50965v1)
`2612.50965` · cs.DC、cs.AI

**综合 0.79**（规则 0.69 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> AFD MoE服务中双向自适应激活压缩，按步动态选精度，工程价值高

#### 一句话
Tangra 在 Attention-FFN 分离（AFD）的 MoE 服务中，按方向和按 serving step 动态选择边界激活精度，以压缩跨池通信。

#### 要解决的问题
AFD 把 attention 和 FFN 放在不同 GPU 池，每层 MoE 的激活都要跨池往返，通信成为主要瓶颈。现有激活压缩要么只压前向（如 Step-3、DeepEP 的 FP8 前向），要么用单一静态精度；但前向与返回方向对量化误差的容忍度不对称（且敏感方向随模型变化），同时边界负载在 decode-only 与 mixed step 之间波动可达 32×，静态精度无法同时兼顾延迟与质量。

#### 方法核心
- **双向独立精度**：Riptide 编解码器为前向和返回分别配置位宽（如 6/8、6/6），而不是一个全局精度。
- **零开销切换**：attention 侧的编码/解码融合进已有的 residual-add 和 RMSNorm kernel；Hadamard 旋转的逆在加载时折叠进 FFN 输入权重，因此换精度不需要改权重、也不需要额外 kernel。
- **在线速率控制**：按 step bucket 剖析各精度组合的延迟，在用户给定的质量预算内选延迟最小的精度对；decode step 通过 CUDA graph 回放对应模式。
- **格式统一**：所有精度共用同一旋转格式和同一套折叠权重，这是能逐 step 切换的前提。

#### 关键结果
- 固定精度 Riptide 相对 BF16：median TPOT 最多降低 2.2×，输出 token 吞吐最多提升 2.03×；多数设置下端到端精度无统计显著退化。
- 相对 DeepEP 前向 FP8 codec：8 bit 下 median TPOT 最多降低 1.42×，6 bit 下最多 1.76×。
- 在生产对话 trace（DS-MoE-16B）上，速率控制器延迟在固定 6-bit 传输的 4% 以内，同时把校准后的质量代价降低 7.8×。
- 评估覆盖 5 个模型（DS-V2-Lite、DS-MoE-16B、Qwen3-30B、Qwen3.6-35B、Mixtral）与 ShareGPT/LongBench/Azure trace 等工作负载。

#### 为什么值得你关注
AFD 是当前 MoE 推理部署的主流拆分方式之一，跨池通信直接决定 TPOT 和吞吐上限；这篇工作把「压缩」从静态配置变成按 step 的在线决策，且通过权重折叠把切换成本压到可忽略，工程上可直接迁移到 vLLM AFD 插件这类栈。对做推理系统的人来说，它给出了一个可复用的思路：把量化格式设计与 kernel 融合、权重预处理绑定，才能让动态精度真正落地而不是停留在算法层。

#### 局限与疑点
- 摘要称「多数设置下无统计显著精度退化」，但未给出具体精度数字与置信区间细节，质量结论的强度依赖附录中的 PPL 校准（预算 0.11 由该校准的中位半宽反推），存在自洽性风险。
- 使用整数 INT6/INT8 而非 FP8，部分原因是 H1/H2 硬件不支持原生 FP8；在支持 FP8 的平台上，相对 DeepEP 的优势是否保持需要看 H3 上的对比，而摘要只给了聚合数字。
- 控制器需要在线剖析每个 step bucket 的延迟，且 decode step 依赖 CUDA graph 回放；在负载分布剧烈变化或 mixed step 占比高的场景下，bucket 划分与预热开销的影响未被摘要量化。

**入选理由**：命中方向：LLM 推理与服务(100%)、新模型结构 / 新算法(60%)；有开源实现：CASL-UMD-CS/tangra

### 3. [Fenjue & Sharinga: Dual-Loop Verifiable Recursive Self-Improvement for Extreme Single-Stream and Multi-Concurrency LLM Serving](https://arxiv.org/abs/2612.50314v1)
`2612.50314` · cs.DC

**综合 0.76**（规则 0.69 / LLM 0.80） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.60

> SGLang上单流/多并发统一引擎加自动化RSI优化工厂，实用但表述庞杂

#### 一句话
在 vanilla SGLang 上以零侵入方式统一单流与高并发 MoE 推理，并用可验证递归自改进流水线自动生成 CUDA/SASS 优化。

#### 要解决的问题
交互式推理与 agentic 工具链让单流解码延迟和集群吞吐同等关键，但生产部署仍把裸金属单流 runtime 与通用 serving engine 割裂开。稀疏 MoE（如 DeepSeek-V4.1-Flash）的单流解码速度受限于每轮验证 token 数与端到端 step latency 的比值，而现有调优缺乏内核内可见性、多 rank 集合通信 profiling 和明确的硬件代价契约，导致大量盲调。

#### 方法核心
- **零侵入统一引擎**：以 additive、default-off 的 JIT CUDA 扩展叠加在 Apache-2.0 vanilla SGLang 上，不改动 40 个 base layer 权重（Delta NLL = 0.0），关闭 Python dispatch hook 即可 bit-for-bit 还原 stock SGLang。
- **单流加速组合**：硬件 PDL relay、五分支 Device Burst Graphs、冻结骨干的双轮循环 drafting（DLoop），以及精确的 pigeonhole BlockAmax-Skip 剪枝（稀疏 indexer 的 KV-score 读取减少 87%）。
- **并发与能耗调度**：固定功耗上限下的 batch-gated energy-first dispatch，使同一引擎从 BS=1 平滑扩展到高并发与长上下文。
- **Dual-Loop 可验证 RSI 工厂**：离线 X-Ray 诊断 + 常驻虚拟内存 crucible（约 16 ms 仅置 flag 的重置、无需 graph recapture，亚分钟级 bit-exact 筛选，默认关闭的二进制等价性检查），人类只定义物理模型、架构与验证契约，Agent 合成全部 CUDA/SASS 与引擎优化代码。

#### 关键结果
- 在 1,500+ 个 GPU 实测候选上，将六个模型家族的短到中等上下文 BS=1 bring-up 压缩到 1.5–3 天（完整上下文长度与多 BS 矩阵覆盖需 3–7 天），并排除了六种方案。
- vanilla TP8+EP1 SGLang 上，checkpoint 1017 在公开 benchmark 上保持精度。
- T=1.0 时，单个无损 1214 引擎在 open chat/code（BS=1）达 1.4k–2.1k tok/s，Fixed8k 达 3.25k tok/s，950K-token 上下文下达 1.83k tok/s；BS=64 时纯 decode 聚合吞吐达 14.3k–21.2k tok/s。
- 单独的 TP4 测试中，每 token 能耗从 BS=1 到 BS=64 下降 9.2 倍。

#### 为什么值得你关注
这篇工作直接针对 MoE serving 中「单流延迟 vs 集群吞吐」的工程分裂，给出了不改权重、可 bit-exact 回退的增量式改造路径，对推理引擎的可部署性和回滚安全性有实际参考价值。其 RSI 工厂把内核调优从人工盲调转为可验证的自动搜索，若能迁移到其他模型家族，可能显著压缩新模型 bring-up 的人力成本。BlockAmax-Skip 与 DLoop 这类机制也提示了稀疏 KV 与 speculative decoding 在系统层的组合空间。

#### 局限与疑点
- 绝对 step latency、SM-wave 拐点和恒定 TDP 阈值都依赖其八卡平台与 DeepSeek-V4.1-Flash 拓扑，换硅片或换模型必须重测，结论的可迁移性未被验证。
- 公开精度只在 checkpoint 1017 上锚定，1214 的 0-ULP 与 gates 是另一套证据；统一 1M 引擎上 post-capture SASS OFF-vs-ON 的独立 delta、以及 M0 与非 DLoop stock SGLang 的对比仍属未完成项，缺少关键基线。
- 头条 tok/s 区间依赖高接受率的 coding/WebDev 负载与 post-`</think>` blueprint 扩展，开放式高熵 chat 与翻译主要只受益于 step latency 下降；且报告严格限定无损范围，有损 speculative 预设不在结论内。

**入选理由**：命中方向：LLM 推理与服务(100%)、推理 / RL / 测试时计算(60%)；摘要含 13 处量化结果

### 4. [Supervise What You Certify: Stop-Harm Prediction for Early Stopping in Reasoning Models](https://arxiv.org/abs/2612.50663v1)
`2612.50663` · cs.AI、cs.LG

**综合 0.74**（规则 0.34 / LLM 0.96） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 1.00

> 直接监督stop-harm事件做推理早停，带风险认证，省25-38%token

#### 一句话
直接监督「停止导致本可答对却答错」事件，让早停预测目标与认证风险对齐。

#### 要解决的问题
推理模型常在已经答对后继续生成冗余 chain of thought，早停能省算力但会带来精度损失。现有 learned stopper 的监督目标（当前答案正确性、与完整推理答案一致、后续答案稳定性等）并不直接刻画 lost-correct 事件——即停止时答错、但完整推理本可答对。而认证所约束的正是这一事件的概率，监督目标与认证损失不一致，导致在给定风险预算下可省的 token 被浪费。

#### 方法核心
- 把每个 checkpoint 上的 lost-correct 事件定义为 stop harm，并在该 checkpoint 直接监督它；在一致的 stop-and-answer 协议下，实际停止点上的标签等于请求级 lost-correct loss（Proposition 1），因此训练目标与认证所控风险对齐。
- 离线阶段用同一轨迹上成对的「停止结果」与「完整推理结果」训练一个轻量 predictor，推理模型保持冻结；目标同时在 checkpoint 级和请求级（取轨迹中最低 harm 分数）施加监督。
- 在线阶段只读正常解码的 hidden states，当预测分数持续低于经 Learn-then-Test 认证的阈值时停止；在独立请求上认证，可在 i.i.d. 假设下以置信度 1-δ 保证精度下降不超过 α。
- 理论部分证明：即使对当前正确性、答案一致、后续稳定性、参考成功等 proxy 分数取 Bayes 最优，也可能把 stop-harm 概率不同的状态合并，任何仅基于分数的后处理都无法恢复这一区分。

#### 关键结果
在 Qwen3-4B、DeepSeek-R1-Distill-Qwen-7B、Qwen3-14B 三个模型和 MATH500、GSM8K、AIME 2024、AIME 2025、GPQA Diamond 五个基准上，生成 token 减少 25.4–38.3%，平均精度下降 0.27–0.73 分，单请求加速 1.71–1.77×。训练/校准数据来自 MATH 训练集（1,400 训练 + 700 校准），其中四个基准是零目标域数据的直接迁移。

#### 为什么值得你关注
早停是推理服务降本最直接的杠杆之一，这篇的价值在于把「学什么」和「认证什么」对齐：监督目标直接等于认证所约束的 lost-correct 风险，使风险预算能被更充分地兑换成 token 节省，而不是被 proxy 目标的信息损失吃掉。方法只加一个读 hidden states 的轻量 probe、模型冻结、在线开销小，且认证框架给出可部署的风险保证，对推理 serving 的 SLA 设计有直接参考意义。

#### 局限与疑点
- 认证保证依赖 i.i.d. 采样假设，且校准集与 MATH500 同分布；其余四个基准是直接迁移，摘要未说明在这些分布外任务上认证阈值是否仍然有效。
- 实验规模偏小：三个 4B–14B 级模型、训练集仅 1,400 题，未涉及更大模型或 MoE 结构，可迁移性证据有限。
- 摘要未给出与 LearnStop 等认证类基线的逐项数值对比，也未说明 probe 的额外显存/延迟开销，1.71–1.77× 加速是否已扣除该开销不明确。

**入选理由**：命中方向：推理 / RL / 测试时计算(44%)、LLM 训练系统(16%)

### 5. [PassFlow: Serving Looped LMs One Pass at a Time](https://arxiv.org/abs/2612.49994v1)
`2612.49994` · cs.DC、cs.AI

**综合 0.74**（规则 0.57 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 循环Transformer分布式服务系统，按层调用切分并逐pass调度，思路新颖

#### 一句话
PassFlow 把循环 Transformer 的每次 pass 当作独立调度单元，按层调用切分到多 GPU，一次只跑一个 pass。

#### 要解决的问题
Looped LM 用共享层块反复迭代来换参数效率，但每次 pass 都要维护独立的 attention history，KV cache 随 pass 数线性膨胀。现有并行方案要么在每次 pass 上重复 collective（TP/EP），要么在 prefill 后被迫二选一：每层做 partial attention 归约，或把整个 KV 状态搬到单卡。同时 token-synchronous batching 让 pass 数少的请求被 pass 数多的请求拖住。

#### 方法核心
核心洞察是：既然各 pass 共享权重，那 attention history 就可以按 pass 分散到不同 GPU，而计算可以跨不同 depth 混批。
- **按 layer invocation 切分**：区分「物理层」和「展开模型中的一次调用（visit）」，把 unrolled 模型按 visit 分配到 GPU，每个 GPU 只保留自己在 prefill 阶段建起来的 KV cache。
- **一次一个 pass 的调度**：解码时各 GPU 在本地把「已就绪的 pass」凑成 batch，不需要跨卡同步整个 token 的深度。
- **pass-fungible 执行**：不同请求、不同 pass 数可以共享同一个 batch，缓解深度异构下的等待。

#### 关键结果
- 四 pass Dory、256K prompt、8×H20：解码速度是带分布式 cache 的 elastic sequence parallelism 的 2.07×，但首 token 延迟多 18.2%。
- 混合深度 Dory 负载：两 pass 请求的中位 per-token 延迟相比「padding 到最大深度」的 token-synchronous batching 降低 83%。
- 内存对比：64 个并发 64K 请求下，8 路 TP 在 8×H20 上耗尽显存，而 DP 为 57.9 GiB/GPU。
- 基线代价：256K prompt 下 LoongServe 风格方案要么每 decode step 做 192 次 collective，要么搬 23 GiB KV 状态。

#### 为什么值得你关注
这是把「循环深度」从模型属性变成调度属性的尝试——同一套权重下，服务端可以按请求动态分配 compute budget，这对 agent 类长会话、多轮追加前缀的场景直接对应显存与并发数的取舍。它给出的 placement 思路（复制 core 而非切分 core，让请求尽量本地完成 pass）对任何「权重共享但状态不共享」的结构都有迁移价值，也提示了 looped LM 的 serving 瓶颈不在算力而在 KV 状态的分布方式。

#### 局限与疑点
- 实验规模有限：全部在单机 8×H20 + NVSwitch 上完成，跨节点、跨机架网络下的 collective 与 KV 迁移成本未被验证；100B/300B MoE 配置用的是合成权重，只测了参数足迹而非真实精度行为。
- 正确性证据偏弱：作者自己承认小规模测试「不建立全尺度等价性」，且 256K 运行中 ESP-InPlace 与 PassFlow 在第三个 greedy token 上就出现分歧（归因于 sliding-window buffer 被覆盖的 bug），计时结果是在不假设输出一致的前提下报告的。
- 首 token 延迟劣化 18.2% 未给出解释与优化路径，对 prefill 主导的短请求场景可能抵消解码收益；与已有 pipeline/sequence sharding 方案的差异主要靠「不重复通信」这一论点支撑，缺少在同等显存预算下的公平对比。

**入选理由**：命中方向：LLM 推理与服务(92%)、新模型结构 / 新算法(32%)

## 也值得关注

- **[0.71] [Timetable: Serving LLM Agents with Efficiency Contexts](https://arxiv.org/abs/2612.49771v1)** — 用eCtx预测agent动作时长做KV缓存延迟驱逐与调度，切中痛点
- **[0.70] [Fast Tokens, Slow Agents: Diagnosing and Eliminating Harness Bottlenecks in Visual-Feedback Coding Agents](https://arxiv.org/abs/2612.50341v1)** — 系统诊断视觉反馈编码agent的harness瓶颈，含SGLang与硬件A/B，工程价值高
- **[0.69] [Prefill-Only Inference-Cost Attacks and Defenses in Reasoning RAG via Conflict-Induced Hesitation](https://arxiv.org/abs/2612.50090v1)** — RAG推理成本攻击与防御，prefill信号加速奖励，偏安全非系统
- **[0.68] [PanAgretti: A Panel-Scale Computing Substrate for Agentic AI Serving](https://arxiv.org/abs/2612.49614v1)** — 面板级异构计算基板，光互连与KV迁移优化，解码加速显著
- **[0.68] [DLeap: Scaling Parallel Speculative Decoding via Conditional Context Retrieval](https://arxiv.org/abs/2612.49871v1)** — 块并行草稿加条件上下文检索，兼顾并行与因果，动态验证截断
- **[0.67] [DChord: Schema-Aware Speculative Decoding for Structured Generation](https://arxiv.org/abs/2612.49951v1)** — schema感知投机解码，只预测字段值并注入结构，提升并发接受长度
- **[0.67] [Across the Beam, Along the Path: Learning to Survive Beam Search in Generative Recommendation](https://arxiv.org/abs/2612.49878v1)** — 针对beam search剪枝的训练目标，24设置全胜并有线上A/B验证
- **[0.66] [Sapience: A Hybrid Architecture for Long-Context Reasoning and Continual Learning](https://arxiv.org/abs/2612.51130v1)** — 可替换reader加版本化存储，长上下文与持续学习，实验扎实但表述冗长
- **[0.65] [ReCast: Compressing Recurrent Checkpoints with Three Inputs](https://arxiv.org/abs/2612.49620v1)** — 用卷积三输入预测循环矩阵压缩checkpoint，存储降40%且精度保持
- **[0.64] [PAREX: Gold-Free Answer-Preserving Early Exit for Reasoning Models](https://arxiv.org/abs/2612.50363v1)** — 无金标早退框架，在线轨迹预测器加阈值控制，降低推理模型服务开销
- **[0.64] [Curbing Reward Hacking in AI Agent Swarms Performing Knowledge Work: Evidence From Swarms of up to 100,000 Agents](https://arxiv.org/abs/2612.49975v1)** — 大规模智能体群体奖励黑客传播机制与监控成本实验，系统性强
- **[0.64] [IAU: Assisting the CPU for Next-Generation Multi-Million-IOPS NVMe SSDs](https://arxiv.org/abs/2612.49615v1)** — 片上I/O助手卸载NVMe队列处理，SPDK吞吐近2倍

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [MXFP4-BP211: Zero-Overhead Progressive Bit-Plane Decomposition for Per-Request Precision Scaling on Unified-Memory Blackwell MoEs](https://arxiv.org/abs/2612.50342v1) | 1.00 | 0.80 | 1.00 | 0.80 | 0.80 | **0.81** |
| 2 | [Tangra: Adaptive Bidirectional Activation Compression for Attention-FFN Disaggregated MoE Serving](https://arxiv.org/abs/2612.50965v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.79** |
| 3 | [Fenjue & Sharinga: Dual-Loop Verifiable Recursive Self-Improvement for Extreme Single-Stream and Multi-Concurrency LLM Serving](https://arxiv.org/abs/2612.50314v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.60 | **0.76** |
| 4 | [Supervise What You Certify: Stop-Harm Prediction for Early Stopping in Reasoning Models](https://arxiv.org/abs/2612.50663v1) | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 | **0.74** |
| 5 | [PassFlow: Serving Looped LMs One Pass at a Time](https://arxiv.org/abs/2612.49994v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.74** |
| 6 | [Timetable: Serving LLM Agents with Efficiency Contexts](https://arxiv.org/abs/2612.49771v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.71** |
| 7 | [Fast Tokens, Slow Agents: Diagnosing and Eliminating Harness Bottlenecks in Visual-Feedback Coding Agents](https://arxiv.org/abs/2612.50341v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.70** |
| 8 | [Prefill-Only Inference-Cost Attacks and Defenses in Reasoning RAG via Conflict-Induced Hesitation](https://arxiv.org/abs/2612.50090v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.69** |
| 9 | [PanAgretti: A Panel-Scale Computing Substrate for Agentic AI Serving](https://arxiv.org/abs/2612.49614v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.68** |
| 10 | [DLeap: Scaling Parallel Speculative Decoding via Conditional Context Retrieval](https://arxiv.org/abs/2612.49871v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.68** |
| 11 | [DChord: Schema-Aware Speculative Decoding for Structured Generation](https://arxiv.org/abs/2612.49951v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.67** |
| 12 | [Across the Beam, Along the Path: Learning to Survive Beam Search in Generative Recommendation](https://arxiv.org/abs/2612.49878v1) | 0.80 | 0.80 | 1.00 | 0.80 | 0.80 | **0.67** |
| 13 | [Sapience: A Hybrid Architecture for Long-Context Reasoning and Continual Learning](https://arxiv.org/abs/2612.51130v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.60 | **0.66** |
| 14 | [ReCast: Compressing Recurrent Checkpoints with Three Inputs](https://arxiv.org/abs/2612.49620v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.65** |
| 15 | [PAREX: Gold-Free Answer-Preserving Early Exit for Reasoning Models](https://arxiv.org/abs/2612.50363v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 16 | [Curbing Reward Hacking in AI Agent Swarms Performing Knowledge Work: Evidence From Swarms of up to 100,000 Agents](https://arxiv.org/abs/2612.49975v1) | 0.60 | 0.80 | 1.00 | 0.80 | 0.80 | **0.64** |
| 17 | [IAU: Assisting the CPU for Next-Generation Multi-Million-IOPS NVMe SSDs](https://arxiv.org/abs/2612.49615v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 18 | [PURGE: Extreme MoE Pruning via Joint Reconstruction with Functional Token Weighting](https://arxiv.org/abs/2612.50731v1) | 0.80 | 0.60 | 0.60 | 0.80 | 0.80 | **0.63** |
| 19 | [Tikhonov Adapters: Backpropagation-Free Adaptation of Large Language Models via Self-Distillation](https://arxiv.org/abs/2612.49813v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.62** |
| 20 | [LDIS: Efficient Long-Context Training Data Synthesis via Interleaved Study](https://arxiv.org/abs/2612.49969v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.61** |
| 21 | [Understanding the Principles and Techniques of Efficient LLM Inference](https://arxiv.org/abs/2612.51084v1) | 0.80 | 0.40 | 0.80 | 0.60 | 0.80 | **0.61** |
| 22 | [Robust-RSI: Fault Repair in Autonomous Model Training for Recursive Self-Improvement](https://arxiv.org/abs/2612.50976v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.61** |
| 23 | [OmniPlex-RL: Context Compaction for Native Omni-Modal Agentic Reinforcement Learning](https://arxiv.org/abs/2612.50992v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.60** |
| 24 | [Sign-Symmetric Perturbation Credit for RLVR: Reward-Free Neutrality and Conflict Reasoning Without CoT Grading](https://arxiv.org/abs/2612.51113v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.60 | **0.60** |
| 25 | [Peacodec: Automatic Compressor Discovery with AI](https://arxiv.org/abs/2612.51042v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 26 | [Understanding State Tracking in Multimodal LLMs: A Study of Final-State Sufficiency in Graph Reasoning](https://arxiv.org/abs/2612.51117v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 27 | [Free a Few, Lock the Rest: Fast Rescheduling under Dense Plant Rules with LLM-Written Selectors](https://arxiv.org/abs/2612.50905v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 28 | [Verifiable autonomous experimentation across virtual and physical laboratories](https://arxiv.org/abs/2612.50691v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 29 | [EasyMem: Making Long-Term Conversational Memory Easier for Smaller Language Models](https://arxiv.org/abs/2612.50633v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 30 | [Decision Boundaries and Selective Risk in Reasoning Verification](https://arxiv.org/abs/2612.50972v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 31 | [SingGuard-RSI: A Unified Policy-Adaptive Decision Guardrail with Co-Evolving Harness](https://arxiv.org/abs/2612.49854v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 32 | [Decision instability beyond retrieval metrics in consolidated agent memory](https://arxiv.org/abs/2612.49782v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 33 | [Hidden Tokenization Tax in Masked Diffusion Language Models](https://arxiv.org/abs/2612.50054v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.57** |
| 34 | [A Memory-Efficiency Evaluation Framework for GPU-Based CFD Solvers: Theoretical Lower Bounds, Cost Modeling, and Guided Optimization](https://arxiv.org/abs/2612.49712v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 35 | [LaFree World Model: Label-Free Pretraining for Action-Conditioned JEPA World Models](https://arxiv.org/abs/2612.51122v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 36 | [Forgetting Is the Easy Part: What Continual Learning Actually Requires, from Corrections to Shared Memory](https://arxiv.org/abs/2612.51103v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 37 | [SuperMem: Omni-Native Super-Hypergraph Memory for LLM Agents](https://arxiv.org/abs/2612.51000v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 38 | [When Memory Misleads: Learning Task-Conditioned Applicability for Reliable Conversational Memory](https://arxiv.org/abs/2612.50226v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |
| 39 | [Verifying the Verifiers: A Calibrated Audit of 15 Agent Benchmarks](https://arxiv.org/abs/2612.50941v1) | 0.40 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |
| 40 | [Global Connectivity in Implicit Graphs via Independent Local Computations: The Gaussian Moat Problem at Trillion-Prime Scale](https://arxiv.org/abs/2612.50591v1) | 0.40 | 0.80 | 1.00 | 0.40 | 0.80 | **0.55** |
| 41 | [Forecasting Short-Budget Reasoning Accuracy: Grid Artifacts, Extrapolation Limits, and Readout Sensitivity](https://arxiv.org/abs/2612.50924v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.54** |
| 42 | [The Quality Cost of Training Temporal Node Embeddings Without Cross-Shard Communication](https://arxiv.org/abs/2612.50335v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.54** |
| 43 | [RePT: Re-targeted Post-Training for Multi-Agent Traffic Simulation](https://arxiv.org/abs/2612.49958v1) | 0.20 | 0.60 | 0.80 | 0.40 | 0.80 | **0.54** |
| 44 | [XTwin: A Zero-Middleware Governance and Reliability Microkernel for Always-On LLM Agents](https://arxiv.org/abs/2612.50241v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.54** |
| 45 | [The Materials Scientist Agent: Reinforcement Learning for Crystal Discovery](https://arxiv.org/abs/2612.50434v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.54** |
| 46 | [ReThink: Hierarchical Recurrent Thinking for Autonomous Research](https://arxiv.org/abs/2612.50127v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.54** |
| 47 | [RegBench: Source-Grounded Benchmarks for Regulatory Cross-Reference Reasoning](https://arxiv.org/abs/2612.49873v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.54** |
| 48 | [Remember What Matters: On-Demand Memory for Long-Horizon Robotic Manipulation](https://arxiv.org/abs/2612.49986v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 49 | [The Turandot Protocol for Self-Renewing Reasoning Benchmarks](https://arxiv.org/abs/2612.50506v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.49** |
| 50 | [More Than Meets the Eye: Measuring Logical Reasoning Beyond a Single Accuracy](https://arxiv.org/abs/2612.50908v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.49** |
| 51 | [Physical RSI Gym: An Evaluation Framework for Physical Recursive-Self-Improvement](https://arxiv.org/abs/2612.50975v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.49** |
| 52 | [Frozen LLMs Meet Radio: Unifying Signal Cognition and Wireless Sensing](https://arxiv.org/abs/2612.49949v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.48** |
| 53 | [FRAC: Global-Local Evidence Fusion With Relation-Aware Signed Residual Correction for Low-Altitude Referring Remote Sensing Image Segmentation](https://arxiv.org/abs/2612.50793v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.47** |
| 54 | [LLM Reasoning within Hierarchical Task Planning for UAV Teams under Unreliable Communication](https://arxiv.org/abs/2612.50345v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.45** |
| 55 | [Retrieval Is Not Enough: Rethinking Retrieval-Augmented Generation for Agentic High-Level Synthesis Optimization](https://arxiv.org/abs/2612.49805v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.43** |
| 56 | [CAPRE: Counterfactual-Augmented Path-Based Reasoning for Extrapolative Link Prediction on Temporal Knowledge Graphs](https://arxiv.org/abs/2612.50890v1) | 0.20 | 0.60 | 0.60 | 0.40 | 0.60 | **0.43** |
| 57 | [Ontology World Models](https://arxiv.org/abs/2612.50332v1) | 0.40 | 0.60 | 0.40 | 0.40 | 0.60 | **0.42** |
| 58 | [What Expert Tasks Teach Inkling: Reinforcement Learning for Professional Work](https://arxiv.org/abs/2612.49801v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.42** |
| 59 | [Progress-Aware Action Generation and Selection for Web Agents](https://arxiv.org/abs/2612.49652v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.42** |
| 60 | [LFO-BTG: A Symbolic Connection Approach for Decoupling Probabilistic VLM Planning and Execution via First-Principles Skills and Typed Behavior Trees](https://arxiv.org/abs/2612.50728v1) | 0.20 | 0.40 | 0.40 | 0.20 | 0.60 | **0.37** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

本次生成 LLM 用量：13 次调用 · 输入 35250 tokens · 输出 7554 tokens · 缓存命中 0 次。

自检：`python -m paper_radar digest --day 2026-12-31` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
