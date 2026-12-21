# 2026-12-18 · 论文雷达

> 候选 225 篇 · 评分 225 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.OS · 模型：deepseek-chat · 生成于 2026-12-21 08:01

## 今日重点

### 1. [Joint Runtime Optimization of Expert Count and Precision for Efficient On-Device MoE Inference](https://arxiv.org/abs/2612.31103v1)
`2612.31103` · cs.DC、cs.CL

**综合 0.80**（规则 0.71 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 端侧MoE联合优化专家数与精度，实测提速显著，系统贡献扎实

#### 一句话
在端侧 MoE 推理中，按 token 与层联合优化专家数量与每专家精度，在共享平均 bit 预算下降低存储 I/O。

#### 要解决的问题
MoE 模型参数量超出移动设备内存，必须把专家权重放在二级存储上按需读取，存储 I/O 成为解码主瓶颈：在 Jetson Orin Nano 上，4-bit 专家权重下 I/O stall 占解码延迟的 84.8%，即使加缓存仍占 72.7%，一层前瞻 oracle prefetch 也只降到 62.8%。现有 expert skipping 与 mixed-precision quantization 分别减少激活专家数和单专家体积，但二者在运行时随输入变化的权衡基本未被联合探索。

#### 方法核心
核心是把「激活几个专家」和「每个专家用几位」放进同一个平均 bit 预算里，逐 token、逐 MoE 层在线决策，直接削减需要从存储读入的权重体积，而不是只靠缓存/预取掩盖 I/O。

- **calibration-aware error prediction**：用校准数据预测候选配置的误差，从而在不实际执行专家的情况下评估配置，避免为搜索付出额外计算与 I/O。
- **phase-aware sensitivity estimation**：区分不同阶段（如 prefill/decode）的敏感度，据此决定 bit 在 token 与层之间如何分配。
- **online budget control**：在线维持共享的平均 bit 预算，使精度分配随输入自适应漂移而非固定策略。
- 实现上扩展 llama.cpp 支持运行时配置选择与 storage-backed 专家执行；Jetson 上配置 kernel 与专家执行走 CUDA，Pixel 11 上走 CPU 后端（5 线程绑性能核、NEON BCQ kernel 单算子执行混合精度专家、UFS direct I/O 读入 host 内存缓存）。

#### 关键结果
- 相对 uniform 4-bit：解码加速 2.45–4.15x，每 token 解码能耗降低 49.9–73.8%，平均精度损失 1.31–3.02 pp（相对 BF16）。
- 相对「经验优化固定专家数 + 动态精度分配」：同等 bit 预算下四个 benchmark 平均精度高 2.52–5.20 pp；结论部分另给出 GSM8K 与 MBPP 上平均 +5.61 pp、可比精度下解码延迟平均降 25.0%。
- 相对 MoE-APEX：两台设备平均解码加速 2.25x，生成类 benchmark 精度仅低 1.44 pp，每 token 解码能耗低 50.7%。
- 质量表（Qwen3-30B-A3B，四 benchmark 平均）：8–10 bit 预算下 75.28（损失 1.71）对 Static-+DPA 的 72.01（4.98）；10–12 bit 下 75.68（1.31）对 73.17（3.83）；24–32 bit 组中 MoE-APEX 为 76.71（0.29），uniform 4-bit 为 76.38（0.62），BF16 为 77.00。

#### 为什么值得你关注
端侧 MoE 的瓶颈是「读多少字节」而非「算多少 FLOPs」，这篇把专家数与精度作为同一预算下的联合控制变量，等于把 I/O 体积本身变成可调资源，与缓存/预取是正交的收益来源，对内存受限设备的可部署性直接相关。误差预测「不执行专家即可评估配置」这一点，若成立则把在线搜索的开销压到可接受范围，是可迁移到其他 offloading 系统的设计模式。评测覆盖 Jetson Orin Nano 与 Pixel 11 两类平台（GPU 与 CPU 后端），比纯 GPU 仿真更接近真实端侧约束。

#### 局限与疑点
- 主实验只围绕 Qwen3-30B-A3B 一个模型，校准数据仅 4 篇 C4 文档（8,192 token）、质量用 32 篇 held-out C4 文档的 teacher-forced KL 衡量；结论中「跨不同 MoE 架构与内存容量」的扩展性在摘要与节选中没有给出具体数字，证据强度有限。
- 与 MoE-APEX 的对比是「2.25x 加速换 1.44 pp 精度下降」，属于不同工作点的取舍而非同精度支配；且 MoE-APEX 在 24–32 bit 组精度（76.71）高于本文方法所在组的最好值（75.68），跨预算组的比较需要谨慎解读。
- 摘要称「平均精度损失 1.31–3.02 pp」，但表中 8 bit 组为 3.02、10–12 bit 组为 1.31，区间端点对应的是不同 bit 预算，读者容易误读为同一配置下的波动范围；另外误差预测与在线预算控制的运行时开销在节选中未量化。

**入选理由**：命中方向：LLM 推理与服务(60%)、新模型结构 / 新算法(60%)；摘要含 5 处量化结果

### 2. [Reducing KV Cache Restoration Stalls in LLM Serving](https://arxiv.org/abs/2612.29939v1)
`2612.29939` · cs.DC

**综合 0.79**（规则 0.56 / LLM 0.92） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 1.00 · 清晰度 1.00

> 定位KV恢复三大停顿并协同CPU/DMA/SM，TTFT大幅下降

#### 一句话
Perry 通过协调 CPU、DMA 引擎与 SM 的 KV cache 恢复路径，消除恢复与推理重叠时的三类 stall。

#### 要解决的问题
现有做法（vLLM 用 DMA 引擎、Strata 用 SM copy kernel）试图把 KV cache 从 CPU 内存恢复到 GPU 的过程与推理重叠，但实测发现恢复反而拖慢推理：长上下文请求下 TTFT 分别达到理想零恢复时间的 24× 和 7.5×。根因有三：页级小拷贝的提交开销阻塞 CPU 侧调度、模型输入小拷贝在 DMA 引擎上被 GB 级 KV 传输队头阻塞、SM 侧 copy kernel 与推理争抢 SM/L2/显存带宽（实测推理慢 36%）。

#### 方法核心
Perry 的核心思路是「按延迟敏感度拆分数据通路」，而不是简单地把恢复挪到某个硬件单元上：
- **DMA-bypass kernel**：把每步必需的、体量很小的模型输入拷贝改由 SM 执行，绕开 DMA 引擎，使其不再排在批量 KV 传输后面。
- **stage-then-scatter**：先把整块 KV 连续搬到 GPU 的 staging buffer（每 block 一个 DMA 请求，而非每 page 一个），再用轻量 scatter kernel 在 GPU 本地把页放到最终的非连续目标位置，从而压缩 CPU 侧提交开销。
- **最小化 SM 占用**：SM 只承担输入拷贝和本地 scatter 两件轻活，大流量搬运仍交给 DMA 引擎，避免与推理争抢 SM 与带宽。

#### 关键结果
在 Qwen2.5 (7B, 单 H100) 与 Phi-3 (14B, 双 H100 + tensor parallel 2, 340 GB CPU 内存 offload) 上，相对 SOTA 方法：mean TTFT 降低 15%–96%，mean E2E 延迟降低 5%–92%，同时达到可用 PCIe 带宽的 95%。实现约 1K 行 Python（含 Triton 写的两个新 kernel），基于 vLLM。

#### 为什么值得你关注
KV offload 到 CPU 内存是长上下文 serving 扩容显存的主流手段，这篇工作指出「重叠即可隐藏延迟」的假设在页级非连续布局下并不成立，并给出了一个低侵入（1K 行、基于 vLLM）的修复路径。对做推理系统的工程师，DMA 引擎队头阻塞和 SM 侧带宽争抢这两个诊断本身就有复用价值，可直接用于审视自家 offload 路径的 stall 归因。

#### 局限与疑点
- 实验规模有限：仅两个 7B/14B 模型、单机 1–2 张 H100，未涉及更大模型、多节点或 MoE 场景，结论向生产级集群的可迁移性未验证。
- 对比基线只有 vLLM 与 Strata，且「理想零恢复时间」是构造出来的参照而非真实系统；摘要未说明是否与其它 KV offload 方案（如分层缓存、预取调度类工作）做过对比。
- 摘要未给出 scatter kernel 引入的额外 GPU 本地拷贝开销与 staging buffer 显存占用的量化权衡，参数敏感性只在正文 §VI-D 提及，摘要层面无法判断 staging buffer 大小对显存预算的实际影响。

**入选理由**：命中方向：LLM 推理与服务(100%)、Agent / 工具调用(16%)；摘要含 5 处量化结果

### 3. [Hardware-Aware Language Model Quantization for a Many-Core AI Inference Accelerator](https://arxiv.org/abs/2612.31117v1)
`2612.31117` · cs.AI

**综合 0.74**（规则 0.62 / LLM 0.80） · 相关性 1.00 · 新颖性 0.60 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 面向多核加速器的全栈量化优化，格式设计空间纳入搜索，工程性强

#### 一句话
把量化格式设计纳入硬件约束联合优化，在 1088 核 RISC-V 边缘加速器上实现 3.3–4.3x 权重压缩与 24–67% decode 加速。

#### 要解决的问题
边缘加速器出货后无法随模型迭代刷新硅片，性能收益只能从算法侧挖。但现有 PTQ 工作普遍把「存储位宽」当作显存占用和推理速度的共同代理，忽略了格式解码要经过 kernel、编译器调度和存储层次——同一格式在不同 datapath 上的代价可能完全不同。作者指出，在 ET-SoC-1 上 BPE 仅变化 0.25，decode 速度和权重误差就分别波动 1.6x 和 3.3x，说明「选格式」和「跑得快」必须一起优化。

#### 方法核心
把量化当作整个 inference stack 的联合优化问题，而非单纯最小化量化误差。

- **格式设计空间显式建模**：用 group size、scale 数据类型、是否带 zero-point、element 数据类型（均匀网格 / codebook）四个维度刻画 block 量化格式，覆盖 GGUF 家族、K-quant 层次 scale、MXFP/NVFP4/BFP 等标准格式以及自定义构造，并把「格式本身」作为搜索变量。
- **硬件与运行时约束前置**：把加速器原生支持的数据格式、计算单元、ISA，以及 runtime/compiler 施加的结构约束一起纳入可行集筛选——例如 LUT 查表、多指令解包、FP8 scale 算术在目标核上的实际开销。
- **算法侧两条路线**：mixed-precision 分配与 codebook-based 量化，在 4B–35B 的 dense 与 MoE 模型上评估。
- **以 Pareto 前沿为目标**：同时优化 accuracy、存储占用、吞吐，而不是只压量化误差。

#### 关键结果
在 1088 核 RISC-V 的 ET-SoC-1 上，相对等存储量的 llama.cpp K-quant，decode 加速分别为 38%（Qwen3.5-35B-A3B）、67%（Qwen3.5-4B）、24%（Llama-3.1-8B）；相对 BF16 的权重显存压缩为 4.3x、3.7x、3.3x；平均精度差距在 1 个点以内。评估覆盖 WikiText-2/C4 perplexity、ARC-Challenge/HellaSwag，以及 MMLU-Redux、GSM8K、MATH-500、GPQA Diamond、MBPP+ 等推理任务。

#### 为什么值得你关注
这篇的价值不在某个新量化算法，而在把「格式—datapath—runtime」三元组当作一等公民：它给出的证据是，同一 BPE 下不同格式的 decode 时间可以差出 1.5–2x（如 Q4_K 的 1.47 vs Q4_0 的 1.00，Q3_K 甚至 2.17），这意味着在非 GPU 的 many-core / 数据流加速器上，照搬 GPU 生态的量化格式会白白损失吞吐。对做边缘部署和自定义加速器的人来说，这套「先筛硬件可行格式、再谈精度」的流程可以直接迁移到自己的 ISA 和 kernel 栈上。

#### 局限与疑点
- **基线单一**：加速比只对比了 llama.cpp 的 K-quant，没有与同平台上的其他推理栈或原生低精度路径对比，无法判断 24–67% 中有多少来自格式选择、多少来自 kernel/编译器实现差异。
- **硬件高度特化**：结论建立在 ET-SoC-1 的 1088 核 RISC-V + 自定义协调指令之上，格式排序「在一个平台成立不保证在另一个平台成立」——作者自己也承认这点，因此可迁移的是方法论而非具体格式选择。
- **精度口径偏松**：「within one point of mean accuracy」是跨多个 benchmark 的平均值，摘要未给出逐任务的最差退化幅度，对精度敏感场景（如 GPQA、MATH-500）的风险不可见；此外 42 页正文含 30 张表，但摘要未说明 mixed-precision 与 codebook 两条路线各自的贡献拆分。

**入选理由**：命中方向：LLM 推理与服务(100%)、内核 / 编译 / 硬件(60%)；摘要含 12 处量化结果

### 4. [Spec-MK: Fusing the Draft and Target Models of Speculative Decoding in One Persistent MegaKernel](https://arxiv.org/abs/2612.30452v1)
`2612.30452` · cs.DC

**综合 0.72**（规则 0.49 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 将草稿与验证融合进单个持久MegaKernel，单卡投机解码提速1.3-1.5x

#### 一句话
把 speculative decoding 的验证、接受判定、KV 修正与 drafting 融进单 GPU 一次 persistent MegaKernel 启动，让 draft 与 target 并行重叠。

#### 要解决的问题
SGLang、vLLM 等主流框架里，下一轮 drafting 依赖当前验证结果，draft 与 target 只能串行执行；而 SSD 这类重叠方案要求两个模型分居两张 GPU，跨卡通信在毫秒级延迟敏感场景会吃掉收益。单卡上做并行又卡在三处：MegaKernel 指令队列必须在 launch 前固定，但分支结果要到验证末尾才知道；SM 分配不当会让融合反而慢于串行；EAGLE3 的 drafting 依赖 target 隐藏层特征，强行提前并行可能拉低接受率。

#### 方法核心
- **指令预布局 + kernel 内判定**：一步的有效结果数量有限（K=3 时最多 2×(K+1)=8 种停止位置×是否 fallback 组合），因此在队列尾部预置一条可跳过的 fallback chain，并按停止位置预先填好下一步输入包（root token、KV base 地址等）；GPU 在 kernel 内读判定结果决定是否跑 fallback，host 只负责读结论并发起下一次 MegaKernel。
- **切窗填充**：用 sweet-spot 公式收窄 target 的 SM 分配，腾出连续窗口，再把 draft 算子切成匹配窗口大小的 slice 塞进去；放置优先选 target 正在等其他 SM 的时段，并考虑后续算子可吸收的延迟，最终算子宽度与 slice 尺寸靠两模型同跑实测选定。
- **关键路径解耦**：找出 target 在等什么，消除插入工作占用窗口尾部 SM、以及关键步骤被分到错误 SM 造成的延迟，把插入工作的调度开销压到噪声水平。

#### 关键结果
单张 NVIDIA B200、batch size 1、短上下文、每链 3 个 draft token、单层 EAGLE3 draft：五个 workload 上相对 SGLang 加速 1.24–1.33×，相对 vLLM 加速 1.32–1.55×（原始与业务微调 Qwen3-1.7B）。业务数据集同构建消融中，target 与 draft 串行的 MegaKernel 基线仅为 SGLang 的 1.02×，融合并行在其上再带来 1.24×，端到端相对 SGLang 1.27×、相对 vLLM 1.51×。指令预布局与窗口调度在全部五个 workload 上均有提升；预置候选链在高命中率的业务 workload 上进一步降延迟，但在四个命中率较低的公开 benchmark 上关掉候选链反而更快。

#### 为什么值得你关注
这是把「单卡内 draft/target 并行」从依赖双卡通信的方案拉回到单 GPU 的工程路径，直接关系到延迟敏感部署（在线推荐、广告改写这类毫秒级场景）的可行性与单卡成本。MegaKernel 内做分支判定 + 预布局输入包的做法，对任何「launch 前无法确定执行路径」的融合 kernel 都有可迁移性；而「候选链在高命中率下才划算」这一消融结论，说明这类优化必须按 workload 命中率开关，不能默认全局启用。

#### 局限与疑点
- 全部结果集中在 batch size 1、短上下文、K=3、单层 EAGLE3 draft 的单一配置，未给出更大 batch、长上下文或更深 draft 下的表现，适用边界很窄。
- 加速比相对 SGLang/vLLM 的基线是「同 GPU 同 draft 模型」的 speculative decoding，但摘要未说明基线是否已启用各自的重叠或 CUDA Graph 优化，1.24–1.33× 的净收益来源不够清晰。
- 候选链预置在四个公开 benchmark 上反而变慢，说明该设计对命中率高度敏感，论文未给出命中率阈值或自适应开关机制；此外 EAGLE3 隐藏层依赖被削弱后的接受率变化，摘要也未量化。

**入选理由**：命中方向：LLM 推理与服务(92%)；包含消融实验

### 5. [Sandswap: Compute-Disk Decoupled tinyVM Pooling for Millisecond AI Agent Sandboxes](https://arxiv.org/abs/2612.29884v1)
`2612.29884` · cs.DC、cs.AI

**综合 0.71**（规则 0.38 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 1.00 · 清晰度 0.80

> 计算-磁盘解耦tinyVM池，沙箱切换降至毫秒级，直接解决agent沙箱延迟痛点

#### 一句话
Sandswap 把 agent 沙箱拆成无状态 tinyVM 与可热插拔的 SandFS，用 virtio-fs 换盘替代整机 resume，把沙箱切换压到毫秒级。

#### 要解决的问题
AI agent 在两次秒级 LLM 调用之间只做毫秒级工作（trace 中独占工具执行仅 0.30 s，文件读写 1.1–1.3 ms），但现有有状态沙箱（E2B 约 570 ms、Agent Substrate <500 ms）每次都要 resume 整个 microVM。结果是超过 99% 的计算时间花在状态切换而非 agent 实际工作上，沙箱启动延迟成为 agent 循环的主要开销。

#### 方法核心
核心思路是把「计算槽位」和「磁盘状态」解耦：tinyVM 不是缩小版 microVM，而是无持久磁盘、硬件隔离的执行槽，常驻时只有一个 PID 1 Warden，agent 的 rootfs（SandFS）通过 virtio-fs 热插拔进去。

- **常驻干净池**：预先维护一批干净的 tinyVM，避免每次从零启动，切换时只需换挂载的 SandFS。
- **换盘而非换机**：agent 状态全部落在 SandFS 上，计算侧保持无状态，因此可以跨 agent 复用同一个 tinyVM。
- **异步换出**：swap-out 走异步路径（约 3.1 ms），不阻塞前台请求。
- **四层隔离栈**：摘要提到用四层隔离保证多 agent 共享槽位时的安全性，但具体分层未在摘要中展开。

#### 关键结果
- Warm gateway P95：0.88–0.96 ms；cold P95：1.99–2.19 ms；异步 swap-out 约 3.1 ms。
- 单 tinyVM 理想调度下最高 183 次复用/s，真实流量下 50–100 agent 复用/s。
- 裸机 Claude Code trace 中，6 次沙箱调用总开销 8.2 ms，均值 1.37 ms/次，占 agent 循环 <0.1%。
- 对比基线为 E2B（约 570 ms）与 Agent Substrate（<500 ms）的已发表参考数字，非本文实测。

#### 为什么值得你关注
如果 agent 沙箱的切换成本从数百毫秒降到 1 ms 量级，agent 循环的瓶颈就真正回到 LLM 推理本身，这对高频工具调用型 agent 的端到端延迟和单机可承载的并发 agent 数都有直接影响。compute-disk 解耦 + 无状态执行槽的思路也可迁移到 RL rollout、代码执行评测等需要大量短生命周期隔离环境的场景，显存/内存侧则省掉了每个 agent 常驻一份 VM 状态的开销。

#### 局限与疑点
- 这是 technical report，且 arXiv 页面显示全文仅 11 KB，机制细节（尤其四层隔离栈、安全边界）很可能描述不足；隔离性主张缺少攻击面或逃逸测试证据。
- 对比数字（E2B 570 ms、Agent Substrate <500 ms）来自已发表参考值而非同环境实测，硬件、负载、测量口径是否可比存疑；183 次/s 是「理想调度」下的上限，真实值 50–100 次/s 的区间跨度也较大。
- 端到端验证只有一条 Claude Code trace 和 6 次沙箱调用，样本量极小；virtio-fs 热插拔在大规模并发、多 agent 共享槽位时的争用与尾延迟未在摘要中给出。

**入选理由**：命中方向：Agent / 工具调用(44%)、新模型结构 / 新算法(16%)；有开源实现：ChaoyiHuang/sandswap；摘要含 13 处量化结果

## 也值得关注

- **[0.70] [Obligo: Serving Hybrid LLM Agents via Recovery Obligations](https://arxiv.org/abs/2612.30793v1)** — 以恢复义务做混合LLM agent准入控制，提升goodput与SLO达成
- **[0.70] [CueKernel: Ahead-of-Time Scheduling for Real-Time Action-Conditioned World Models](https://arxiv.org/abs/2612.30404v1)** — 持久化GPU大内核与提前调度，显著加速世界模型推理
- **[0.70] [No Expert Left Behind: Calibrating MoE Quantization from the Router Itself](https://arxiv.org/abs/2612.29854v1)** — 从路由器权重合成校准token，解决MoE量化专家饥饿问题
- **[0.70] [MappedAttention: Grouping Similar Keys into Virtual Pages for Sparse Attention](https://arxiv.org/abs/2612.30315v1)** — 免训练稀疏注意力路由器，虚拟页分组+NVFP4键，百万上下文解码提速1.39x
- **[0.69] [Incoherent Feedback: Eliminating Residual-Stream Massive Activations in Orthogonalized Pretraining](https://arxiv.org/abs/2612.31016v1)** — 定位残差流巨激活的反馈环，用零参数Hadamard旋转消除，量化收益显著
- **[0.69] [Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving](https://arxiv.org/abs/2612.31105v1)** — 复用固定形状padding做投机验证，保确定性同时大幅降延迟
- **[0.69] [iMS Priority: A Resilient Scheduler for Chains of Intelligent Microservices](https://arxiv.org/abs/2612.29803v1)** — vLLM中跨调用调度LLM agent链，图编码预测剩余时间分级队列
- **[0.69] [QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding](https://arxiv.org/abs/2612.31275v1)** — 多候选投机解码的精确最优顺序验证，接受率提升6-14%，理论扎实
- **[0.67] [DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models](https://arxiv.org/abs/2612.30417v1)** — 块内自回归解码分离并行编码与精确发射，1B/16B可调测试时算力
- **[0.67] [Learning the Optimized Transformer Structure from Generalized Residual Constrained Training](https://arxiv.org/abs/2612.30579v1)** — 率失真约束训练中学习结构，训练推理提速并省显存
- **[0.66] [QHub : A Cost-Efficient Model Hub for Quantized Models](https://arxiv.org/abs/2612.29813v1)** — 利用跨精度冗余存共享量化基+残差，按需重建，显著降存储成本
- **[0.66] [DAMG: Difficulty-Aware Model Growth for Efficient Large Language Model Pre-Training](https://arxiv.org/abs/2612.30244v1)** — 难度感知的模型增长预训练框架，直接服务LLM训练效率

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [Joint Runtime Optimization of Expert Count and Precision for Efficient On-Device MoE Inference](https://arxiv.org/abs/2612.31103v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.80** |
| 2 | [Reducing KV Cache Restoration Stalls in LLM Serving](https://arxiv.org/abs/2612.29939v1) | 1.00 | 0.80 | 0.80 | 1.00 | 1.00 | **0.79** |
| 3 | [Hardware-Aware Language Model Quantization for a Many-Core AI Inference Accelerator](https://arxiv.org/abs/2612.31117v1) | 1.00 | 0.60 | 0.80 | 0.80 | 0.80 | **0.74** |
| 4 | [Spec-MK: Fusing the Draft and Target Models of Speculative Decoding in One Persistent MegaKernel](https://arxiv.org/abs/2612.30452v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.72** |
| 5 | [Sandswap: Compute-Disk Decoupled tinyVM Pooling for Millisecond AI Agent Sandboxes](https://arxiv.org/abs/2612.29884v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.71** |
| 6 | [Obligo: Serving Hybrid LLM Agents via Recovery Obligations](https://arxiv.org/abs/2612.30793v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 7 | [CueKernel: Ahead-of-Time Scheduling for Real-Time Action-Conditioned World Models](https://arxiv.org/abs/2612.30404v1) | 1.00 | 0.80 | 1.00 | 0.80 | 0.80 | **0.70** |
| 8 | [No Expert Left Behind: Calibrating MoE Quantization from the Router Itself](https://arxiv.org/abs/2612.29854v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 9 | [MappedAttention: Grouping Similar Keys into Virtual Pages for Sparse Attention](https://arxiv.org/abs/2612.30315v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 10 | [Incoherent Feedback: Eliminating Residual-Stream Massive Activations in Orthogonalized Pretraining](https://arxiv.org/abs/2612.31016v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.69** |
| 11 | [Padding-Aware Adaptive Speculative Decoding for Efficient Deterministic LLM Serving](https://arxiv.org/abs/2612.31105v1) | 1.00 | 0.60 | 0.80 | 0.80 | 0.80 | **0.69** |
| 12 | [iMS Priority: A Resilient Scheduler for Chains of Intelligent Microservices](https://arxiv.org/abs/2612.29803v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.69** |
| 13 | [QuotaAccept: Exact and Optimal Sequential Verification for Multi-Candidate Speculative Decoding](https://arxiv.org/abs/2612.31275v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.69** |
| 14 | [DiffAR: Intra-Block Autoregressive Decoding for Efficient Diffusion Language Models](https://arxiv.org/abs/2612.30417v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.67** |
| 15 | [Learning the Optimized Transformer Structure from Generalized Residual Constrained Training](https://arxiv.org/abs/2612.30579v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.67** |
| 16 | [QHub : A Cost-Efficient Model Hub for Quantized Models](https://arxiv.org/abs/2612.29813v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.66** |
| 17 | [DAMG: Difficulty-Aware Model Growth for Efficient Large Language Model Pre-Training](https://arxiv.org/abs/2612.30244v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 18 | [COGENT: Co-Evolving a Privileged Information Generator with Student Feedback for On-Policy Self-Distillation](https://arxiv.org/abs/2612.30374v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.65** |
| 19 | [Learn in Space: On-Policy Distillation via Spatial Divergence for Vision-Centric Reasoning](https://arxiv.org/abs/2612.30065v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.65** |
| 20 | [InScribe: Internalizing Scaffolds through Agentic Reinforcement Learning](https://arxiv.org/abs/2612.30546v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 21 | [VideoTBA: Building Time Budget Awareness into Long-Video Reasoning Agents](https://arxiv.org/abs/2612.30006v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 22 | [Do World-Action Models Need Dense World Context? Progressive Sparse Forcing for Action DiTs](https://arxiv.org/abs/2612.30683v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 23 | [Thinking Fast When You Have No Time: Training Reasoning LLMs Under Time Constraints](https://arxiv.org/abs/2612.29871v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.64** |
| 24 | [Frequencies Rank, Probabilities Allocate: Calibrated Draft Trees for Drafter-Free Speculative Decoding](https://arxiv.org/abs/2612.31111v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.64** |
| 25 | [Decentralized Agent Swarms: How Do Agents Communicate and Coordinate?](https://arxiv.org/abs/2612.31265v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 26 | [Branch where it Matters: Adaptive Beam Search for Efficient Agentic Search](https://arxiv.org/abs/2612.30423v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.63** |
| 27 | [SnapWeave: Cross-Snapshot Page Sharing for Agent Sandboxes](https://arxiv.org/abs/2612.30388v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 28 | [AIEHalide: Compiling Halide to Spatial NPU Dataflow with Constrained Autoscheduling](https://arxiv.org/abs/2612.30896v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.63** |
| 29 | [Where to Recompute: Learning Recoverability for Compute-Efficient LLM Reasoning](https://arxiv.org/abs/2612.30824v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.60 | **0.63** |
| 30 | [Contextual Credit Diffusion for LLM Post-training](https://arxiv.org/abs/2612.30570v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.62** |
| 31 | [KKT-DPO: Direct Preference Optimization with Optimality-Derived Per-Prompt $β$](https://arxiv.org/abs/2612.30260v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.62** |
| 32 | [Conformal Preference Weighting for Label-Noise-Robust Direct Preference Optimization](https://arxiv.org/abs/2612.30959v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.61** |
| 33 | [Training-Free Speedup for Retrieval-Augmented Generation with Staged Parallel Speculation](https://arxiv.org/abs/2612.30830v1) | 0.80 | 0.60 | 0.60 | 0.80 | 0.80 | **0.61** |
| 34 | [Polyphonic Agents: Scaling Multi-Agent Automated Discovery with Directive Divergence and Selective Convergence](https://arxiv.org/abs/2612.30761v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.60** |
| 35 | [Quantifying the Divergence Between Operation-Based Complexity Metrics and Measured Energy Consumption in Edge Inference](https://arxiv.org/abs/2612.30823v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.59** |
| 36 | [FedQuota: Budgeted Private Selective Voting for Heterogeneous Federated Distillation](https://arxiv.org/abs/2612.30132v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 37 | [SparseDFlash: Dynamic Context Retrieval for Long-Video Speculative Decoding](https://arxiv.org/abs/2612.30324v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.59** |
| 38 | [DYNAMO: An Elastic Architecture for Acceleration of Emerging AI Workloads](https://arxiv.org/abs/2612.30573v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.60 | **0.58** |
| 39 | [SOCR: Applying CPU and Cluster Scheduling Strategies to Recursive Self-Improvement Workflow](https://arxiv.org/abs/2612.30126v1) | 0.80 | 0.60 | 0.40 | 0.60 | 0.60 | **0.58** |
| 40 | [ASPECT: Agent-Specific Parameter-Efficient Core Tuning for Multi-Agent LLM Workflows](https://arxiv.org/abs/2612.30585v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 41 | [EventVLA: Where Actions Meet the World](https://arxiv.org/abs/2612.29910v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 42 | [Learning to Resist Poisoned Memories: An Empirical Analysis](https://arxiv.org/abs/2612.30670v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.56** |
| 43 | [Beyond Codebook Uniformity: Triplet-Level Metrics and Triplet-Driven Semantic IDs for Generative Retrieval](https://arxiv.org/abs/2612.30455v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 44 | [TrieDecision: A Hierarchically Decoupled Architecture for Open-Set Multimodal Decisions](https://arxiv.org/abs/2612.30851v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.53** |
| 45 | [Confidence Coordination: Adaptive Decomposition and Execution of Long-Horizon Tasks](https://arxiv.org/abs/2612.29807v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.53** |
| 46 | [Limits of Architecture-Level Metrics for Characterizing OS Behavior in SPEC CPU2026 and CPU2017](https://arxiv.org/abs/2612.29818v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.53** |
| 47 | [UREA: Read Like a Chemist, Commit Like a Compiler](https://arxiv.org/abs/2612.30952v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.52** |
| 48 | [CulturalSynth: Bridging the WEIRD Gap for More Equitable Cross-Cultural Opinion Predictions](https://arxiv.org/abs/2612.31127v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.52** |
| 49 | [Think Smarter, Focus Wisely: Adaptive Cognitive Allocation for LLM Reasoning](https://arxiv.org/abs/2612.31065v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.51** |
| 50 | [Neuro-Symbolic AI-Augmented BIM Framework for View-Conditioned Element Selection](https://arxiv.org/abs/2612.29801v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 51 | [Where Should Observations Enter? Dual-Path Integration for Continuing Sensing with Recurrent Gaussian States](https://arxiv.org/abs/2612.31009v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 52 | [Syxplain: A language-model agent system for interpretable equation discovery with symbolic regression](https://arxiv.org/abs/2612.31030v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.48** |
| 53 | [When Does Contrastive Distillation Help? Contrastive Learning Strategy and Student Architecture in Dialogue Summarization](https://arxiv.org/abs/2612.30771v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.47** |
| 54 | [ACRL: Structured Multi-Context Reinforcement Learning for Complex Coverage Path Planning](https://arxiv.org/abs/2612.30074v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.47** |
| 55 | [SpatialAfford: Unified Spatial Context Parsing for 3D Affordance Grounding](https://arxiv.org/abs/2612.30950v1) | 0.20 | 0.60 | 0.60 | 0.40 | 0.80 | **0.46** |
| 56 | [AION: Agentic Intent-Driven Orchestration for AI-Native 6G](https://arxiv.org/abs/2612.30927v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.46** |
| 57 | [Ask Less, Ask Right: Evaluating Multi-Turn History Taking in Single- and Multi-Specialty Clinical LLM Agents](https://arxiv.org/abs/2612.30413v1) | 0.20 | 0.40 | 0.80 | 0.40 | 0.80 | **0.45** |
| 58 | [RIGI-1: Hill-Climbing Medicine](https://arxiv.org/abs/2612.30445v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.44** |
| 59 | [Evaluating Cultural Knowledge and Reasoning in LLMs Through Persian Allusions](https://arxiv.org/abs/2612.30536v1) | 0.20 | 0.40 | 0.60 | 0.20 | 0.80 | **0.42** |
| 60 | [A scalable architecture for learning economic world models](https://arxiv.org/abs/2612.31123v1) | 0.40 | 0.60 | 0.20 | 0.40 | 0.60 | **0.41** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

本次生成 LLM 用量：13 次调用 · 输入 35680 tokens · 输出 7669 tokens · 缓存命中 0 次。

自检：`python -m paper_radar digest --day 2026-12-18` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
