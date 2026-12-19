# 2026-12-12 · 论文雷达

> 候选 120 篇 · 评分 120 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.DB, cs.OS · 模型：deepseek-chat · 生成于 2026-12-19 08:30

## 今日重点

### 1. [NexTron: Next-Generation Training Engine for Frontier Models](https://arxiv.org/abs/2612.20313v1)
`2612.20313` · cs.CL、cs.DC

**综合 0.79**（规则 0.63 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 1.00 · 清晰度 0.80

> RAM-centric训练引擎，突破HBM容量限制，支持2.8T模型百万上下文

#### 一句话
NexTron 把持久模型状态放到 host RAM、HBM 只留计算工作集，用软件解耦训练规模与 GPU 显存。

#### 要解决的问题
混合精度 + Adam 训练每参数需约 16 字节状态（半精度权重/梯度、FP32 主权重、两个 FP32 优化器动量），万亿参数模型光状态就达数十 TB，远超单卡 HBM。现有做法靠 model parallelism 或 ZeRO 式分片把状态塞进 HBM，代价是 batch size、context length 和计算效率被挤压；在 MoE 上更糟——为装下模型引入的并行反而增加通信、加剧负载不均，并行度不等于速度。

#### 方法核心
核心判断是：训练所需的内存远大于任一时刻实际使用的内存，因此这是「放置问题」而非「精度问题」。
- 持久状态（权重、梯度、优化器动量）常驻 host RAM，GPU HBM 只保留当前计算的工作集，模型容量主要由主机内存而非显存决定。
- runtime 把数据搬运和状态更新与 GPU 计算重叠，掩盖 host↔device 传输开销。
- 省下的 HBM 直接换成更大的 batch、更少的 recomputation、更长的 context，从而提升吞吐。
- 声称 GPU-agnostic：同一引擎覆盖 NVIDIA H100/H200 与 AMD MI325X。

#### 关键结果
- 14 个开源 dense 与 MoE 模型，4B–2.8T 参数，8–224 张 H100：BF16 下最高 54.9% MFU；MoE 预训练扩到 224 卡时达线性吞吐的 97.5%；2.8T 参数 Kimi-K3.1-Pro 在百万 token context 下完成全参数训练。
- 同模型对比：per-GPU 吞吐为 NVIDIA 已发布最快 Megatron Bridge 的 1.13–6.6×（含一组使用 FP8 矩阵乘的配置），为 Megatron Core 与 DeepSpeed ZeRO-3 的 3.35–21.4×。
- 8 张 AMD MI325X：45.6% MFU，为 ROCm + Megatron 的至多 4.44×，且是自身在 8 张 H200 上吞吐的 1.22–1.67×；MI325X（256 GB HBM）上单卡 595.7 TFLOPS。
- 在线 RL：同 16 卡下 GRPO 迭代吞吐为 veRL 与 Miles 的 1.3–3.3×（Qwen3.8-27B）；GRPO + vLLM rollout 在 8 个模型、至多 96 卡上演示。

#### 为什么值得你关注
如果 host RAM 真能承担持久状态且搬运被计算掩盖，那么「显存不够就加卡」的扩容逻辑会被改写：同样的 GPU 预算可以跑更大模型、更大 batch、更长 context，直接改变预训练与 RL 后训练的成本曲线。对 MoE 尤其关键——减少为装下模型而引入的并行度，等于同时削减通信与负载不均，这是当前 MoE 训练的主要瓶颈之一。跨 NVIDIA/AMD 的同一引擎也降低了迁移成本。

#### 局限与疑点
- 摘要与正文均未给出 host↔device 带宽占用、PCIe/NVLink 拓扑要求与 CPU 侧内存开销；RAM-centric 方案的可行性高度依赖主机内存容量与互连带宽，这些是判断能否复现的关键，却缺失。
- 对比基线多为「已发布的 Megatron Bridge 运行」而非同环境实测，且图注提到对 MoE 模型使用了「proxy mapping」，模型规模对齐方式可能影响 1.13–6.6× 这一区间的可信度。
- 2.8T 模型百万 token context 的结论未说明是否全量训练、是否依赖特定并行配置或 offload 组合；RL 部分只在 Qwen3.8-27B、16 卡规模验证，向更大规模与更多算法（非 GRPO）的外推证据不足。

**入选理由**：命中方向：LLM 训练系统(100%)、LLM 推理与服务(48%)；摘要含 11 处量化结果

### 2. [ScaleShift: Shifting Block Scales to Accelerate Decode Attention on NVFP4 KV Caches](https://arxiv.org/abs/2612.20134v1)
`2612.20134` · cs.LG、cs.DC

**综合 0.78**（规则 0.67 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> NVFP4 KV cache解码注意力内核优化，消除反量化与softmax瓶颈

#### 一句话
把 NVFP4 KV cache 的 block scale 从逐元素反量化挪到 MMA 部分结果与 softmax 概率上，消除 decode attention 的 SM 侧瓶颈。

#### 要解决的问题
在 Blackwell 上用 4-bit NVFP4 KV cache 后，decode attention 的访存时间被压缩，反而暴露出 SM 上的两个计算瓶颈：一是反量化必须让每个 key/value 经 SMEM→寄存器→TMEM 再进 Tensor Core，数据搬运与地址计算成为主要开销；二是 softmax 维护 running maximum，需要跨 warp 归约与反复 rescale，依赖链频繁 stall。结果是 4-bit cache 的带宽利用率反而低于 8-bit/16-bit，加速比远不及流量削减幅度。

#### 方法核心
- **反量化改为「搬 scale 不搬数据」**：原始 E2M1 的 K/V 直接送入 mixed-precision MMA，K 的 block scale 作用在每块部分结果上，V 的 scale 折叠进 attention 概率，数学上等价于逐元素反量化后再做矩阵乘，但绕开了寄存器中转路径。
- **softmax 改为「搬 scale 不搬 max」**：固定最大值，不再每 tile 更新 running max，改用 2 的幂次概率 scale 调整 FP8 可表示范围，溢出时上调该 scale，再由 MMA 的 block-scaling 输入还原。
- 两项改动都作用在 attention 计算结构本身，而非指令级优化，因此与现有 kernel 的算术优化路线正交。

#### 关键结果
B200 上相对 trtllm-gen 的 NVFP4 decode attention 最高加速 1.50x，达到峰值内存带宽的 93%；集成进 vLLM 后在三个模型上 decode step 最高加速 1.23x，decode-heavy 负载端到端吞吐提升 1.15x，reasoning 与 long-context benchmark 精度与 trtllm-gen 相当。摘要未给出具体模型名、benchmark 名称与绝对精度数字。

#### 为什么值得你关注
这是一个典型的「量化把瓶颈从 HBM 推到 SM」的案例：当 KV cache 降到 4-bit，继续优化访存收益递减，必须重构计算数据流。对推理引擎而言，它说明 NVFP4 KV cache 的收益能否兑现取决于 kernel 是否消除寄存器中转与跨 warp 归约，而不是格式本身；对 kernel 作者，它给出了一个可迁移的思路——把 block scale 从元素级后移到 MMA 累加与 softmax 概率上。

#### 局限与疑点
- **GQA 组大小敏感**：softmax 开销随 query group size 增长，作者自述对 MLA（所有 query head 共享一个 latent KV head）不适用且预期收益有限，因此结论只覆盖 GQA 场景，未覆盖当前主流的长上下文 MLA 模型。
- **对比基线单一**：加速比只相对 trtllm-gen 的 NVFP4 kernel，未与 FP8 KV cache 或 2-bit 方案做端到端对比，也未说明 1.15x 吞吐提升对应的 batch、上下文长度与硬件配置细节。
- **精度证据偏弱**：仅称「与 trtllm-gen 相当」，未给出具体 benchmark 数值或误差幅度；固定最大值 + 2 的幂次 scale 在极端 outlier 分布下的行为缺少分析。

**入选理由**：命中方向：LLM 推理与服务(92%)、内核 / 编译 / 硬件(80%)；有开源实现：bosungan/ScaleShift；摘要含 4 处量化结果

### 3. [LegoMPS: Transparent Multi-Tenant GPU Sharing with CUDA-Error Isolation and Elastic Resource Reallocation](https://arxiv.org/abs/2612.19616v1)
`2612.19616` · cs.DC

**综合 0.72**（规则 0.50 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 透明多租户GPU共享，支持CUDA错误隔离与弹性SM重分配

#### 一句话
LegoMPS 用「split-context」把 CUDA 上下文的所有权与执行命运解耦，实现秒级 SM 弹性重分配且隔离 CUDA 故障。

#### 要解决的问题
把 latency-sensitive (LS) 推理和 best-effort (BE) 批处理混部到同一张 GPU 上，需要同时满足两个条件：SM 容量能在秒级响应突发流量，且一个租户的 CUDA 故障不能波及邻居。现有 NVIDIA 原语只能二选一：MPS 动态复用但所有客户端共享同一 failure domain，一个 context-fatal 错误会杀掉健康 peer；MIG 和静态 SP-MPS 能隔离切片，但 SM 切分比例被永久锁死。摘要指出，静态 SP-MPS 在 A100 混部实验中损失 20–52% 吞吐，LS p99 延迟上升。

#### 方法核心
根因是 CUDA context 把资源所有权（分配、已加载 module、stream）和故障爆炸半径绑在一起。LegoMPS 拆开这两者：

- **split-context 执行**：应用保留一个私有的非 MPS host context 持有 buffer 和 handle，kernel 则在可替换的 executor context 中执行，这些 executor 位于预热好的 SP-MPS tier 内。调整 SM 份额退化为用户态跨 tier 路由，无需改 GPU kernel，只需最多 <10 LOC 的 host SLO hook。
- **消除中间层开销**：不走 IPC 代理，而是把 packet 直接写入导出的 executor queue；跨 tier 共享一个 globals heap 和单一只读指令 buffer，避免每个 tier 重复加载机器码；tier 切换用 two-phase drain 协调。
- **封堵逃逸故障**：load-time SASS sealing、分离 DMA copy queue、把 nvidia-uvm 扩展到 Open-Module GPU，并给 executor 配 raw-syscall guardian。

#### 关键结果
A100 上：CUDA Graphs 与原生差距在 1% 以内；eager PyTorch 为原生 0.91–1.01x（对比 legacy-cuDNN 原生上的 forwarding 为 1.28–3.57x，默认原生最高 5.71x）；跨 tier 代码内存保持平坦。未调优的动态路由达到 95.7–98.5% 突发 SLO attainment；在 A100、RTX 4500 Ada、RTX 3090 上各 18/18 次故障与 kill 下存活推理均无损坏输出。摘要未给出 BE 吞吐的绝对数值。

#### 为什么值得你关注
这是把「弹性」和「隔离」从硬件原语层面解耦的一次系统级尝试：SM 重分配变成用户态路由，意味着混部调度器可以在秒级粒度上做 LS/BE 份额调整，而不必付出 context switch 的毫秒级停顿或静态切片的吞吐损失。对推理集群而言，直接对应 GPU 利用率与 p99 延迟的权衡；对训练侧，BE 批处理任务可以安全地填进 LS 推理的空闲 SM。另外，它依赖对 nvidia-uvm 的 driver patch 和 SASS sealing，属于深度绑定 NVIDIA 驱动栈的方案，可迁移性需要评估。

#### 局限与疑点
- **驱动侵入性**：实现依赖 Linux NVIDIA driver 610.43.02 上的 Open-Module nvidia-uvm 三个 patch，以及按 GPU 型号（A100/3090/4500 Ada）手工映射 channel ring、doorbell、QMD 布局。驱动升级或换卡型的维护成本未量化。
- **基线公平性存疑**：LithOS 是闭源的，作者用「tuned re-implementation」替代；TGS/Orion/LithOS 都不支持 CUDA Graphs，Graph-SLO 对比只能拿 LegoMPS-eager 去比，这一组对比的说服力有限。
- **工作负载规模**：主实验是 4 组 LS+BE 配对、单卡 PCIe A100，用 BurstGPT 秒级 trace 回放而非真实集群 trace（作者自己说明 Alibaba 类数据集粒度太粗）。多卡、多租户、长时间稳定性未验证。

**入选理由**：命中方向：内核 / 编译 / 硬件(60%)、LLM 推理与服务(32%)；摘要含 5 处量化结果

### 4. [CKKStream: Memory-Efficient Fully Homomorphic LLM Inference via Quantized Plaintext Streaming](https://arxiv.org/abs/2612.19702v1)
`2612.19702` · cs.CR、cs.AI

**综合 0.70**（规则 0.58 / LLM 0.76） · 相关性 0.80 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.60 · 清晰度 0.80

> 量化明文流式FHE推理，权重存储降8-57倍，单卡跑8B解码

#### 一句话
把公开权重的 CKKS 明文按需流式重建，并按层/头编译非线性域，让 8B 模型 FHE 推理塞进单张消费级 GPU。

#### 要解决的问题
CKKS 推理中，公开权重经编码和 RNS 展开后会膨胀到数百 GB（最接近的基线报告 8B 模型 694 GB 明文），远超加速器显存；而常规低比特量化压缩的是源张量，压不到编码后的膨胀部分。另一瓶颈是非线性算子：softmax、SiLU、RMSNorm 只能用多项式近似，现有系统对整个网络只拟合一个最宽区间，导致每层都为从未出现的极值付出多项式次数和乘法深度，深度耗尽后被迫频繁 bootstrapping，而 bootstrapping 主导延迟。

#### 方法核心
核心思路是把「公开模型 FHE 推理」重新表述为 checkpoint compilation：凡能从公开权重和固定公开探针集推导的东西，都在部署前一次性解决。

- **量化明文流式存储**：权重明文以降低的 scale 编码，pre-RNS 系数存成有符号 16-bit 容器；只在用到某个权重时，才按当前 level 现场重建所需的 RNS–NTT limbs。同态线性层收到的仍是标准全 scale 明文，算子本身不变。
- **按层/头编译非线性域**：softmax、SiLU、RMSNorm 各自拥有独立的编译域，只覆盖该层/该头实际产生的范围，而不是全网最宽范围。摘要称这把 normalization 深度压到 14，softmax normalization 压到 2 次 bootstrapping。
- **旋转密钥共享**：枚举所需 Galois 旋转量，每个旋转量只保留最高调用 level 的一份密钥，在线性层与 bootstrapping 之间复用，避免密钥材料重复存储。

#### 关键结果
- 编码权重存储从基线报告的 694 GB 降到 12.1–85.9 GB，即 8.1x–57.5x 缩减。
- 完整 32 层 LLaMA-3.1-8B decoder stack 可在 32 GB 的 NVIDIA RTX 5090 上运行；单层 online-decoding 微基准中，冷启动 host 权重 I/O 时间最多降低 4.9x。
- 在 A100-80GB 上对 32 层取平均，per-layer decoder 延迟比最快的已有 GPU 系统高 25%。
- 四个存储精度档位下，MRPC 上复现全部 PyTorch 决策，WikiText-2 上 98–99% 的窗口选中明文 next token，word-level perplexity 代价 1.5–2.5 点。
- 延迟分解显示 bootstrapping 占单步 60.0%，流式投影降到 5.3%。

#### 为什么值得你关注
这是把 FHE 推理从「能不能跑」推进到「能不能部署」的一步：显存/存储瓶颈的解法不是改密码学原语，而是把权重表示和 RNS 展开解耦、按需物化，这个「延迟展开」的思路对任何需要把大权重塞进小显存的加密或非加密推理都有借鉴价值。同时它明确了当前 FHE LLM 的真实成本结构——bootstrapping 占 60%，说明后续优化空间在 bootstrap 原语而非线性层，这对判断该方向何时可实用很关键。

#### 局限与疑点
- **延迟并未改善**：per-layer 延迟比最快基线高 25%，作者自己也承认这是「优化部署足迹而非延迟」的系统；摘要中 4.9x 的 I/O 加速只是单层冷启动微基准，不能外推为端到端收益。
- **评估范围窄**：端到端只覆盖英文文本、最长 512 token 的单次 next-token 32 层前向；多 token 误差累积、更强分布偏移、更长上下文、以及 80 层 LLaMA-3.1-70B 均未测试。98–99% 的 token 一致率是在这一受限设定下取得的。
- **精度换深度的取舍**：SiLU 用孤立精度换乘法深度，靠 MRPC 和 WikiText-2 的端到端门控来验证；这种「用下游任务通过率背书近似误差」的做法在分布外输入上是否稳健，摘要未给出证据。

**入选理由**：命中方向：LLM 推理与服务(44%)、数据 / 存储 / 系统(32%)；已被 AAAI 接收；摘要含 8 处量化结果

### 5. [Dynamic Model Placement for Edge LLM Inference: Benefits and Operating Limits](https://arxiv.org/abs/2612.19725v1)
`2612.19725` · cs.AI

**综合 0.70**（规则 0.43 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 边缘LLM动态模型放置的经济价值与运行边界分析

#### 一句话
刻画边缘 LLM 动态模型放置的经济价值与适用边界，给出何时值得换模型、何时不如静态部署或简单 autoscaling。

#### 要解决的问题
容量受限的边缘 GPU 集群要同时服务多个 LLM，而各模型的需求峰值在时间上不同步：为每个模型各自预留峰值容量会浪费 GPU，但把 GPU 从一个模型挪给另一个模型需要重新加载权重，会占用网络带宽、产生加载费用，并在加载期间损失推理容量。现有工作（如作者此前的 Green-LLM 框架）用二值放置、未显式建模 per-instance 加载开销，因此无法判断动态放置到底在什么条件下划算。

#### 方法核心
把动态放置、请求路由、云端 offload 和能耗管理建成一个联合优化问题，显式计入实例级加载成本与加载期间的推理容量损失，再用滚动时域（rolling-horizon）算法在线协调。

- **理论刻画**：对池化 GPU 资源做分析，导出容量阈值——在什么 GPU 数量下动态放置能比静态放置更省卡地扛住模型需求峰值；并给出充分经济条件，说明云端 offload 节省何时能覆盖加载费与容量损失成本。
- **决策变量**：每个决策周期决定各边缘节点上各 LLM 保留/新部署多少实例（一个实例可占多卡），受 GPU 库存与加载带宽约束；请求在平均网络时延预算内路由，剩余需求按 per-request 价格 offload 到云。
- **实现**：MILP 用 Gurobi 求解，规模随系统维度多项式增长但 NP-hard；四类原始 workload 上控制器平均摊销运行时间为每 15 分钟周期 0.31–0.60 s（含预测、建模、优化、状态更新）。

#### 关键结果
- 在周期聚合 GPU 需求与初始状态完全相同的条件下，模型需求的时间变化使动态放置相对静态放置的**中位 hindsight 成本节省从不足 6% 提升到超过 26%**。
- 在观测到的周期需求下，对达到 95% 平均边缘服务算力的最小测试机队规模，**前一日静态放置需要多 20–50% 的 GPU**。
- 地理资源池化会**削弱**动态放置的价值；加载开销与需求观测延迟会限制可实现节省，在某些运行区间内更简单的 autoscaling 策略反而更优。
- 校准数据：H100 80GB 上 Qwen2.5-72B（BF16，2 卡 TP）加载 313.05 s、Coder-32B（FP8）141.60 s、7B 113.45 s，均在一个周期内完成；云价 $4.79/H100-h（50% 利用率），加载费 $0.10/实例。

#### 为什么值得你关注
这篇论文的价值不在新算法，而在给「多模型共享边缘 GPU 池」这件事划出了经济边界：它量化了权重加载时间（百秒级）和加载费如何吃掉换模型的收益，并指出地理池化、观测延迟会进一步压缩收益空间——这直接决定了边缘推理服务该做动态放置还是静态预留 + autoscaling。对做推理系统容量规划的人来说，20–50% 的 GPU 需求差异和「简单策略在部分区间更优」的结论，比任何吞吐数字都更能指导部署决策。

#### 局限与疑点
- **实验是 trace-driven 仿真而非真实部署**：容量与加载时间在 2 张 H100 上校准，但整体评估是 4 节点、3 区域的模拟回放，真实网络带宽竞争、加载期间的服务质量退化未被直接验证。
- **成本模型高度依赖假设**：加载费固定 $0.10/实例、云价固定 $4.79/H100-h、电价与碳价为合成 profile，电池初始 SOC 50% 且不计终端恢复与残值——这些参数会直接改变「动态放置是否划算」的结论，摘要未给出敏感性分析的范围。
- **基线对比不完整**：主要对比是「静态放置」和「简单 autoscaling」，缺少与更精细的在线调度/预测式扩容基线的比较；且部分 trace（WildChat、BurstGPT）的平滑使用了最多 30 分钟的未来到达信息，对在线场景偏乐观。

**入选理由**：命中方向：LLM 推理与服务(76%)、内核 / 编译 / 硬件(16%)

## 也值得关注

- **[0.68] [LightWeave: A Unified Physics-to-Workload Infrastructure for Photonics-Empowered AI Systems at Scale](https://arxiv.org/abs/2612.19758v1)** — 光子AI系统从器件到分布式负载的统一建模基础设施
- **[0.68] [Can Video Generation Models Really Learn to Reason?](https://arxiv.org/abs/2612.19990v1)** — 系统证明视频生成模型后训练无法真正学会推理，泛化边界清晰。
- **[0.67] [KeyTree: Efficient RL Post-Training for Interactive Robot World Models with Adaptive Prefix Trees](https://arxiv.org/abs/2612.19717v1)** — 用物理感知前缀树共享KV cache加速世界模型RL后训练，9倍提速且真机成功率提升
- **[0.67] [SpecSched: A Coordinated Speculative Decoding Control Plane for Multi-Agent Workflows on Edge GPUs](https://arxiv.org/abs/2612.19820v1)** — 面向多智能体工作流的投机解码全局预算调度控制面
- **[0.65] [EASE: Guiding Vision-Language-Action Model Quantization with Execution-Aware Sensitivity](https://arxiv.org/abs/2612.19715v1)** — 面向VLA的混合精度量化，用执行感知敏感度指导层精度分配。
- **[0.63] [When Step-Level Gains Vanish: Serving Limits of Self-Speculative Decoding and Conditional Recurrence in a Hybrid Block-Diffusion MoE](https://arxiv.org/abs/2612.19754v2)** — 自投机解码步级收益在真实轨迹中消失的负面结果分析
- **[0.63] [No Compromise: Performance and Verification in a Certified C Compiler through Typed SSA Refinement](https://arxiv.org/abs/2612.19713v1)** — VessaCC：基于类型化SSA的认证C编译器，性能逼近LLVM O1
- **[0.63] [FuseCorrect: Beyond Pointwise Recovery for Layer-Pruned LLMs via Causal Token-Graph Unrolling](https://arxiv.org/abs/2612.19916v1)** — 层剪枝后因果token图修正器，参数少20-49倍却更优，直接服务LLM压缩
- **[0.63] [Beyond Loop Escape: Recurrent Horizon Truncation and the Limits of Feature Hijacking in LLM Weight-Space Editing](https://arxiv.org/abs/2612.19633v1)** — 揭示权重编辑两类机制，提出截断循环衰减视界可跨规模提升推理。
- **[0.62] [Probe-Guided Reinforcement Learning for Vision-Language Models](https://arxiv.org/abs/2612.20130v1)** — 用冻结模型激活探针作token级奖励，低成本RL缓解VLM幻觉
- **[0.62] [Marlin: Adaptive Sampling for Systems Optimization](https://arxiv.org/abs/2612.20049v1)** — 面向系统优化的方差与成本感知采样搜索，解决测量噪声导致的选择偏差。
- **[0.61] [In-Place Weight-Space Surgery for Learned Cardinality Estimators Under Long-Tail Errors and Data Drift](https://arxiv.org/abs/2612.19953v1)** — 零梯度权重手术修复学习型基数估计器，免重训且无推理开销

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [NexTron: Next-Generation Training Engine for Frontier Models](https://arxiv.org/abs/2612.20313v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.79** |
| 2 | [ScaleShift: Shifting Block Scales to Accelerate Decode Attention on NVFP4 KV Caches](https://arxiv.org/abs/2612.20134v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.78** |
| 3 | [LegoMPS: Transparent Multi-Tenant GPU Sharing with CUDA-Error Isolation and Elastic Resource Reallocation](https://arxiv.org/abs/2612.19616v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.72** |
| 4 | [CKKStream: Memory-Efficient Fully Homomorphic LLM Inference via Quantized Plaintext Streaming](https://arxiv.org/abs/2612.19702v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.70** |
| 5 | [Dynamic Model Placement for Edge LLM Inference: Benefits and Operating Limits](https://arxiv.org/abs/2612.19725v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 6 | [LightWeave: A Unified Physics-to-Workload Infrastructure for Photonics-Empowered AI Systems at Scale](https://arxiv.org/abs/2612.19758v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 7 | [Can Video Generation Models Really Learn to Reason?](https://arxiv.org/abs/2612.19990v1) | 0.60 | 0.80 | 1.00 | 0.80 | 1.00 | **0.68** |
| 8 | [KeyTree: Efficient RL Post-Training for Interactive Robot World Models with Adaptive Prefix Trees](https://arxiv.org/abs/2612.19717v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.67** |
| 9 | [SpecSched: A Coordinated Speculative Decoding Control Plane for Multi-Agent Workflows on Edge GPUs](https://arxiv.org/abs/2612.19820v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.67** |
| 10 | [EASE: Guiding Vision-Language-Action Model Quantization with Execution-Aware Sensitivity](https://arxiv.org/abs/2612.19715v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 11 | [When Step-Level Gains Vanish: Serving Limits of Self-Speculative Decoding and Conditional Recurrence in a Hybrid Block-Diffusion MoE](https://arxiv.org/abs/2612.19754v2) | 0.80 | 0.60 | 0.80 | 0.40 | 0.60 | **0.63** |
| 12 | [No Compromise: Performance and Verification in a Certified C Compiler through Typed SSA Refinement](https://arxiv.org/abs/2612.19713v1) | 0.60 | 0.80 | 1.00 | 0.80 | 0.80 | **0.63** |
| 13 | [FuseCorrect: Beyond Pointwise Recovery for Layer-Pruned LLMs via Causal Token-Graph Unrolling](https://arxiv.org/abs/2612.19916v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 14 | [Beyond Loop Escape: Recurrent Horizon Truncation and the Limits of Feature Hijacking in LLM Weight-Space Editing](https://arxiv.org/abs/2612.19633v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.63** |
| 15 | [Probe-Guided Reinforcement Learning for Vision-Language Models](https://arxiv.org/abs/2612.20130v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.62** |
| 16 | [Marlin: Adaptive Sampling for Systems Optimization](https://arxiv.org/abs/2612.20049v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.62** |
| 17 | [In-Place Weight-Space Surgery for Learned Cardinality Estimators Under Long-Tail Errors and Data Drift](https://arxiv.org/abs/2612.19953v1) | 0.60 | 0.80 | 1.00 | 0.60 | 0.80 | **0.61** |
| 18 | [Knowing When to Stop: Risk-Controlled Internal Stopping for Vision-Language-Action Policies](https://arxiv.org/abs/2612.19947v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.61** |
| 19 | [The Safety Tax Squeeze: Autonomous Post-Training Agents Pass Safety Gates but Forgo Robustness to Unseen Attacks](https://arxiv.org/abs/2612.19734v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.61** |
| 20 | [AI Agent Governance with Formal Verification](https://arxiv.org/abs/2612.19882v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.61** |
| 21 | [Online Habit Compilation with Sublinear Epistemic Wakeups under Non-Stationary Dynamics](https://arxiv.org/abs/2612.20085v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.60 | **0.60** |
| 22 | [Fast Agent-native Filesystem Recovery via Dependency-Guided Rollback with Lancet](https://arxiv.org/abs/2612.19986v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.60** |
| 23 | [ToolRoute: QoS-Aware Context Routing for Agent-as-a-Service Runtimes](https://arxiv.org/abs/2612.19969v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.60** |
| 24 | [Understanding Complementarity Among Process Reward Models](https://arxiv.org/abs/2612.19505v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.59** |
| 25 | [Learning Libraries of Scheduling Heuristics with Verifiable Rewards](https://arxiv.org/abs/2612.20271v1) | 0.80 | 0.80 | 0.60 | 0.80 | 0.80 | **0.59** |
| 26 | [ByzPy: A Scalable Multi-Backend Actor System for Byzantine-Robust Learning](https://arxiv.org/abs/2612.20311v2) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 27 | [Autonomous Self-Optimization of a Variable-Loop Transformer](https://arxiv.org/abs/2612.19950v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.58** |
| 28 | [DocRLVR: Self-Supervised Reinforcement Learning with Verifiable Rewards for Long Document Understanding](https://arxiv.org/abs/2612.19987v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 29 | [Beyond Graph Vocabulary: Embedded Token Flow for Graph Foundation Models](https://arxiv.org/abs/2612.19690v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.57** |
| 30 | [Deletion Tuning for JEPA World Models: Subtractive Adaptation for Robot Control](https://arxiv.org/abs/2612.20225v2) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.56** |
| 31 | [Beyond Correctness: Benchmarking and Improving API-Level Efficiency in LLM-Generated Code](https://arxiv.org/abs/2612.19722v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 32 | [PoFormer: Recurrent Pointer Addressing for Length Generalization](https://arxiv.org/abs/2612.19518v2) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.55** |
| 33 | [Collaborative Token Reduction with Reconstruction Distillation for Vision Transformer](https://arxiv.org/abs/2612.19728v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.55** |
| 34 | [Light the Corners: Slot-Memories Control Information Highways over Loops](https://arxiv.org/abs/2612.19736v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.54** |
| 35 | [Sys0.5: Decoupling Action Generation from Physical Execution for Dexterous Manipulation](https://arxiv.org/abs/2612.19876v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.53** |
| 36 | [MCP-Web: Effortlessly Exposing Frontend State, Actions, and UIs as Tools to AI Agents at Scale](https://arxiv.org/abs/2612.19621v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.53** |
| 37 | [Pose Is Not All You Need: Task-Adaptive Perception Routing and Conformal Distillation for Animal Behavior](https://arxiv.org/abs/2612.20160v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.60 | **0.53** |
| 38 | [PPE: Pragmatic proofs of execution integrity](https://arxiv.org/abs/2612.20312v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.53** |
| 39 | [Joint Token Reduction and Resource Allocation for Collaborative Vision Transformer Inference over Wireless Edge Networks](https://arxiv.org/abs/2612.23070v1) | 0.60 | 0.60 | 0.60 | 0.40 | 0.80 | **0.52** |
| 40 | [Agentic Continual Pre-training for Data Science Agents](https://arxiv.org/abs/2612.20062v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.52** |
| 41 | [Kerf: Paired Evaluation of Early Stopping and Trajectory-Specific Timing in Reasoning Models](https://arxiv.org/abs/2612.19764v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.60 | **0.52** |
| 42 | [CARTA: Composing and Preserving Relational Structure for Deep-Search Training](https://arxiv.org/abs/2612.20124v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.52** |
| 43 | [Debate, Distill, Deploy: LLM-Generated Product Titles in Web-Scale E-Commerce Advertising](https://arxiv.org/abs/2612.19625v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.51** |
| 44 | [Are We Testing the Target or the Stub? A Study of LLM-Generated Fuzz Harnesses for Autonomous Driving Software Stack](https://arxiv.org/abs/2612.19864v1) | 0.40 | 0.80 | 0.80 | 0.60 | 0.80 | **0.51** |
| 45 | [Yimao: Goal-Centered Agents for Long-Horizon Tasks in Open Environments](https://arxiv.org/abs/2612.19732v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 46 | [ReCoIL: Recognition-Control Inertia in Looped Language Models](https://arxiv.org/abs/2612.20316v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.60 | **0.50** |
| 47 | [A Constraint-Aware Decision Framework for Resource-Efficient SLM Fine-Tuning](https://arxiv.org/abs/2612.19580v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.50** |
| 48 | [When Conditions Change: Measuring Target-Set Robustness in Visual Grounding](https://arxiv.org/abs/2612.19959v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.50** |
| 49 | [Compact Buffers for Population Protocols: Phase Clocks, Ranking, Leader Election, and More](https://arxiv.org/abs/2612.19843v1) | 0.20 | 0.80 | 1.00 | 0.40 | 0.80 | **0.50** |
| 50 | [LAP: Learning-Augmented Partitioning for Accelerating Global Optimization of Nonconvex QCQPs](https://arxiv.org/abs/2612.20131v1) | 0.40 | 0.60 | 0.80 | 0.60 | 0.80 | **0.49** |
| 51 | [Hide It All, Prove It Anyway: OPAL, a Function-Hiding, Anytime-Valid Zero-Knowledge Proof of Model Ownership](https://arxiv.org/abs/2612.20280v1) | 0.40 | 0.80 | 0.80 | 0.40 | 0.60 | **0.49** |
| 52 | [Prediction, Symmetry, and Causal Interventions in a Tic-Tac-Toe Transformer](https://arxiv.org/abs/2612.20090v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.48** |
| 53 | [QoSkill: Unifying Skill Selection and Execution for QoS-Aware LLM Agents](https://arxiv.org/abs/2612.19887v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.48** |
| 54 | [Navigating the Tropics with a Certificate: Sustainable-Rate Shields for Max-Plus Reinforcement Learning](https://arxiv.org/abs/2612.19992v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.60 | **0.48** |
| 55 | [Symbolic Harness: A Topology-Agnostic Derive-and-Reason Framework for Analog Design](https://arxiv.org/abs/2612.19545v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.48** |
| 56 | [Instance-Weighted Fractional Hypertree Width: Choices, Separations, Hardness, and Approximation](https://arxiv.org/abs/2612.20273v1) | 0.20 | 0.80 | 1.00 | 0.40 | 0.80 | **0.48** |
| 57 | [EgoShift: Bounding the Action-Only Shortcut in Egocentric Spatial Updating for Vision-Language Models](https://arxiv.org/abs/2612.20218v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.48** |
| 58 | [ChemVerse: Benchmarking Scientific Discovery within Random Worlds](https://arxiv.org/abs/2612.19752v1) | 0.40 | 0.80 | 0.60 | 0.40 | 0.80 | **0.47** |
| 59 | [Resource-Bounded Adaptive AI for Fraud Detection: Prevalence-Aware Retraining under Delayed Supervision](https://arxiv.org/abs/2612.19729v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.60 | **0.47** |
| 60 | [An Ontology Extension for Reproducible Workflow Energy and Carbon Accounting](https://arxiv.org/abs/2612.20123v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.80 | **0.47** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

自检：`python -m paper_radar digest --day 2026-12-12` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
