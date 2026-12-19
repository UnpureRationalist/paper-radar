# 2026-12-17 · 论文雷达

> 候选 269 篇 · 评分 269 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.DB, cs.OS · 模型：deepseek-chat · 生成于 2026-12-19 09:43

## 今日重点

### 1. [NuXS: Efficient Execution of Adaptive-Compute MoEs](https://arxiv.org/abs/2612.27681v1)
`2612.27681` · cs.LG、cs.DC

**综合 0.82**（规则 0.55 / LLM 0.96） · 相关性 1.00 · 新颖性 1.00 · 严谨性 1.00 · 影响力 1.00 · 清晰度 0.80

> null专家实现自适应计算，内核与EP跳过空路由，接近FLOP理想

#### 一句话
NuXS 让预训练 MoE 通过 null expert 实现自适应计算，并把稀疏性真正转化为训练与推理的 wall-time 收益。

#### 要解决的问题
标准 top-K 路由给每个 token 固定分配 K 个 expert，即使引入输出为零的 null expert，现有 MoE 系统仍按全部路由槽位调度计算、对齐和通信。null 路由使每个 expert 平均收到的 token 更少，GEMM 更小、tile padding 占比更高，expert parallel 下设备间真实计算量也更不均衡，导致 wall-time 收益远落后于 FLOP 下降。

#### 方法核心
- **null-cycling 转换**：在预训练 MoE 每层 router 增加一行 null 权重，复用已训练 expert 继续训练；提供 data-free 和 calibrated 两种初始化，使模型从可用状态起步而非从零学 null 路由。
- **null-aware 训练与推理 kernel**：路由、expert 计算、反向传播和 expert-parallel 规划都只针对当步真实路由数，同时保持静态 shape 以支持 CUDA Graph replay。
- **null-aware expert parallelism**：按真实路由而非全部槽位做负载均衡，通信阶段直接跳过 null 分配。
- 推理侧对齐、expert kernel 与通信均排除 null assignment，覆盖有/无 expert parallel 两种部署形态。

#### 关键结果
- 50% null 分配下，32K token 训练时 MoE 层延迟降低 35.2%；serving 16 token 以上时 FP8 降低 34.1–39.6%，BF16 降低 39.3–43.6%，对应 FLOP 理想值为 43.6%。
- 序列长度 ≥4K 时，serving 层在 71 个 FP8 layer shape（10 个公开模型）上达到 FLOP 理想 null 节省的中位数 87–90%，在 73 个 BF16 layer shape（12 个公开模型）上达到 91–95%。
- 35B MoE、75% null 目标下，calibrated null-cycling 经 1,000 步继续训练 NTP loss 为 0.49，零初始化 null 行为 0.90；50% 目标下 null routing 与继续 top-8 训练的 0.46 持平，真实路由数约为一半。

#### 为什么值得你关注
自适应计算长期卡在「FLOP 降了但延迟没降」，NuXS 把 null 路由从模型概念落到 kernel 与通信层，直接关系到 MoE 推理的吞吐、显存带宽利用和 expert parallel 的负载均衡。对已有预训练 MoE 只需加一行 router 即可改造，迁移成本低，且静态 shape 兼容 CUDA Graph，具备实际部署可行性。

#### 局限与疑点
- 质量验证仅限单个 35B MoE、1,000 步继续训练和 NTP loss 单一指标，缺少下游任务评测与更大规模/更多模型的泛化证据。
- 延迟收益主要在 ≥4K 序列、≥16 token 的 serving 场景报告，短序列或小 batch 下 tile padding 与 kernel launch 开销是否抵消收益未说明。
- 与 SonicMoE、MoonEP 等已有系统的对比以「扩展其策略」表述，未给出直接的端到端基线对照，实际增益中多少来自 null-aware 机制、多少来自底层系统本身不够清晰。

**入选理由**：命中方向：LLM 训练系统(48%)、LLM 推理与服务(48%)；摘要含 12 处量化结果

### 2. [Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference](https://arxiv.org/abs/2612.28329v1)
`2612.28329` · cs.DC、cs.LG

**综合 0.79**（规则 0.70 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 将MoE all-reduce与CPU专家计算重叠，实测解码提速3-4%，工程价值明确

#### 一句话
把 MoE 的 all-reduce 提前到 CPU 专家计算期间执行，让 GPU 不再等 CPU 才做归约。

#### 要解决的问题
Hybrid CPU–GPU 推理中，CPU 专家是 decode 小 batch 下最慢的一环。现有 TP 实现（SGLang、AdaOffload）先把 CPU 专家输出加到某个 rank 的 partial 上再做 all-reduce，导致 all-reduce 排在 CPU 之后、卡在关键路径上。摘要指出，在 Qwen3-235B-A22B FP8、4 GPU、每层 128 个专家中 40 个在 GPU 的配置下，这一等待在 batch size 1 时每 MoE 层耗 19.0 µs，占每 token 时间的 3.8%。

#### 方法核心
利用加法可交换性重排求和顺序：GPU 侧先归约，CPU 项最后加。
- GPU partials 在 CPU 专家计算的同时先做 all-reduce，不再等 CPU 返回。
- CPU 侧把专家输出和一个 completion word 写入每块 GPU 显存，各 GPU 等待该 word 后自行加上 CPU 项。
- decode step 仍可录进单个 device graph；另设自适应开关，大 batch 时退回原有顺序。
- 实现为约 1,680 行 SYCL/PyTorch 扩展（Level Zero），SGLang 侧约 110 行集成加约 50 行控制逻辑。

#### 关键结果
- Qwen3-235B-A22B FP8，4 块 Intel Arc Pro B60，每层 128 专家中 40 个在 GPU，固定路由回放：batch size 1 时每输出 token 时间缩短 3.6%（四轮均衡测量），回收 MoE all-reduce 成本的 92%；2 和 4 请求时分别缩短 2.5% 和 1.5%；24 个 GPU 专家、模型自身路由时缩短 3.2%。
- Qwen3-30B-A3B，每层 128 专家中 24 个在 4 GPU（模拟切分），两台 Xeon 主机：CPU 专家步骤之外节省 4.3% 和 5.9%。
- 2–6 GPU 微基准：单 token 每 MoE 层省 7.4–15.1 µs；而把 CPU 输出在 GPU 间 broadcast 的方案没有收益。
- 0.5 req/s 服务：中位 inter-token latency 缩短 5.3%（三轮 4.5–6.4%），但 p99 每轮都变长（中位 +3.8%），原因未查明；GSM8K 分数在三轮测量分辨率内不变。

#### 为什么值得你关注
这是对 hybrid 推理关键路径的一次低成本重排：不改层函数、不改数值语义，只改求和顺序和同步方式，就能把 all-reduce 藏进 CPU 专家计算窗口，对显存受限、必须把专家放 CPU 的部署直接省 token 时间。它同时给出了清晰的适用边界——收益取决于 CPU 分支是否覆盖 GPU 分支加 all-reduce，因此主要落在 batch size 1 这类 pipeline 无法切分的场景；大 batch 靠自适应开关退回原顺序。对做 TP + CPU offload 的推理系统，这是一个可迁移到其他 collective 后端的同步模式。

#### 局限与疑点
- 收益幅度小（3.6%、3.2%、4.3–5.9%），且 235B 实验用固定路由回放保证各臂工作量一致，与真实路由分布下的表现可能有差距；30B 的 4 GPU 切分是模拟的。
- p99 延迟在每轮都变差（中位 +3.8%）且作者明确说原因未找到，这对在线服务是实质性风险，不能只看中位数。
- 微基准用代理进程替代 CPU 专家、用已知 partial 和精确 fp32 求和，属于合成验证；且只在 Intel Arc + Level Zero/SYCL 栈上实现，向 NVIDIA/AMD 生态的可迁移性未验证。

**入选理由**：命中方向：LLM 推理与服务(100%)、LLM 训练系统(60%)；有开源实现：siju/xpu-kt-early-reduction；摘要含 16 处量化结果

### 3. [Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving](https://arxiv.org/abs/2612.29390v1)
`2612.29390` · cs.LG、cs.DC

**综合 0.78**（规则 0.53 / LLM 0.92） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 0.80

> 揭示前缀缓存抖动稳定性阈值，证明并验证准入控制可恢复命中

#### 一句话
证明 LLM agent 服务中 prefix cache 存在稳定性阈值，超过 all-miss 吞吐就会 thrashing，并用并发会话上限做 admission control 消除崩溃。

#### 要解决的问题
多轮 agent 每轮重发增长的历史，依赖 GPU prefix cache 跳过重复 prefill；一旦并发工作集超出 KV pool，活跃前缀在 follow-up 到达前就被驱逐，hit 变 miss，队列变长又进一步加剧驱逐，形成自我锁定的 thrashing。现有 FCFS 调度在负载超过 cache-disabled 吞吐后没有任何机制阻止这种崩溃。

#### 方法核心
- 在 FCFS/LRU 排队模型下证明：稳定性阈值恒等于 all-miss 容量，与 hit 成本无关；低于阈值 follow-up 命中，高于阈值命中消失、队列线性增长。
- 用细粒度降载实验定位恢复边界，并用实测深队列速度交叉验证该阈值。
- 提出并发会话上限（session cap）做无损门控排队，以及过载中途暂停活跃会话的 pausing cap 来恢复已崩溃引擎。
- 扩展到多副本：指出 load-aware escape routing 会把 surge 级联到所有副本，而 per-replica 的池规模上限 n* 可在任意负载下消除崩溃。

#### 关键结果
- 1 分钟 200 会话 surge 下，30/30 次 7B/8B 初始运行、8/8 次 A40 运行出现持续 thrashing；中位会话延迟放大 20.8–35.4×，未缓存 prefill token 增加 9.5–25.9×，SLO goodput 降至基线的 0.03。
- 把 200 会话摊到 10 或 30 分钟仍崩溃（各 8/8）；4-GPU TP4 32B 上 8 次 surge 全部丢失 hit（5 次满足队列增长规则），基线保持命中。
- 恢复边界定位在 all-miss 速率的 1.0055×（区间 [0.9709, 1.0371]），与实测深队列速度给出的 1.019 吻合。
- 并发上限在 30/30 次 burst 运行中保住高命中；中途 pausing cap 在 A100 9/9、10/10，A40 7/7、8/8，TP4 32B 4/4 恢复命中。
- 四副本 escape routing 使 400 会话 surge 级联到全部 4 个副本（3/3），中位延迟放大 13.7×、未缓存 prefill 7.8×；per-replica cap 32 在 3/3 中保持集群级命中。
- 校准模拟器在 70% warm capacity 下跑公开 diurnal trace，6–72%（原生 12–78%）的时间处于崩溃，Poisson 仅 0.1%；静态 cap 在全部 12,735 次运行中消除崩溃。

#### 为什么值得你关注
这是把「KV cache 命中率」从性能优化问题提升为服务稳定性问题的工作：它给出一个可操作的容量规划规则——并发会话数必须按 all-miss 吞吐和工具等待时间定上限，否则 prefix cache 会从加速器变成崩溃放大器。对推理引擎的 admission control、多副本路由策略（避免 load-aware 逃逸级联）以及 agent 服务的 SLO 保障都有直接影响，且结论不依赖具体模型规模。

#### 局限与疑点
- 理论模型与真实引擎存在差距：引擎会复用部分前缀、在 decode 期间驱逐、刷新等待前缀并做 preemption（vLLM 在每次崩溃 surge 中都触发），Theorem 1(ii) 仅在 keep mode 首次准入下成立，且未建模 decode 步的内存增长。
- 阈值定位只在 300k token 池上完成，原生池未解决；A40 上 200k token 的边界未被夹住，且队列斜率 0.502 与 all-miss 的对应关系偏弱。
- 主要证据来自合成 workload（随机 token、无共享前缀）和 500 条 SWE-bench Verified 轨迹的 replay，其中 replay 的恢复实验仅 1/5 成功；摘要与正文对「摘要未给出量化结果」之外的部分结论（如 shedding/parking 的 goodput 优势）只给了方向性描述，缺少具体数值。

**入选理由**：命中方向：LLM 推理与服务(92%)、Agent / 工具调用(28%)；摘要含 5 处量化结果

### 4. [TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models](https://arxiv.org/abs/2612.28716v1)
`2612.28716` · cs.DC、cs.AR

**综合 0.78**（规则 0.66 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> CPU专家与GPU逐位一致，保住前缀缓存，混合服务吞吐提升显著

#### 一句话
TwinCore 让 CPU 上的冷 MoE expert 与 GPU Tensor Core 逐位一致，从而保住 prefix cache 复用。

#### 要解决的问题
显存紧张时把冷 expert offload 到 CPU 可以省掉 PCIe 传输，但标准 CPU kernel 的浮点运算顺序与 GPU Tensor Core 及 fused activation 存在细微差异，导致 greedy 解码轨迹漂移。一旦某个 token 分叉，后续所有 GPU prefix cache 全部失效，即使最终答案仍然正确。作者在 Qwen4-35B-A3B-FP8 上做了 364 个任务的审计，常规 CPU 执行改变了 234 条轨迹和 7 个判定结果——聚合准确率掩盖了这种漂移，而恢复生成的真实代价被隐藏了。

#### 方法核心
核心思路不是「让 CPU 算得准」，而是「让 CPU 算得和 GPU 一模一样」，把 bit-exact 当作 cache 复用的前提条件。

- **纵向 AVX2 精确 kernel**：把输出通道映射到 AVX2 lane 上，按 GPU Tensor Core 与 fused-activation 的原生算术顺序累加，而不是按 CPU 习惯的横向归约，从而复现相同的舍入路径。
- **单一 host 权重布局**：CPU 与 GPU 共用同一份 host 侧权重排布，避免为 CPU 单独复制和重排权重，省掉显存与预处理开销。
- **eligibility gate + 原地 GPU 恢复**：用门控判断哪些 step 可以走 CPU 路径，并在 VRAM 上限内做原地恢复，保证不超显存预算。

#### 关键结果
- Qwen4-35B-A3B-FP8 与 Qwen3-Omni-30B-A3B-Instruct 的 BF16 text thinker 上，所有 eligible step 的 logits 与原生 GPU 逐位一致。
- FP8、batch 16、15 GiB：156.1 tok/s，为 GPU staging 的 2.10x，保留常规 hybrid 吞吐（159.7 tok/s）的 97.8%；在线服务吞吐中位数提升 +45.78%。
- BF16、23 GiB：相对 staging 达 2.34x。
- 共享池 vLLM 多轮对话（BF16，batch 8）：prefix 复用从 114 提升到 272 tokens/request，首个可见 token 时间下降 41.81%（首 token 吞吐 1.72x）。

#### 为什么值得你关注
这是把「数值确定性」当成系统级资源来设计的一个样本：bit-exact 直接决定了跨 tier 的 KV/prefix cache 能否复用，而 cache 复用又直接决定多轮对话的首 token 延迟和显存成本。对做 MoE 推理部署的人来说，它提示了一条不靠增加显存、而靠对齐算术路径来换取 cache 命中率的路线；同时「单一 host 布局 + 原地恢复」的组合对 VRAM 受限场景的工程实现有直接参考价值。

#### 局限与疑点
- **结论高度依赖前提**：作者自己指出，端到端 cache 收益依赖共享 native prefix pool 和确定性参考执行；并且 Qwen4 默认短历史够不到 2,112-token 的 page，fused resident query 只剩 0.45 ms，sparse attention 在 2,052 token 处可能变化——部署前需要先验证参考确定性与 cache 粒度，说明收益并非普适。
- **实验范围窄**：只在两个模型（Qwen4-35B-A3B-FP8、Qwen3-Omni 的 BF16 thinker）上验证，且是 preprint，缺少与其它 offload 方案（如常规 hybrid、GPU staging 之外的基线）的系统对比。
- **bit-exact 的适用边界未说明**：摘要未交代该精确性是否依赖特定 GPU 架构/Tensor Core 代际与驱动版本，换硬件后是否仍成立存疑；也未给出 CPU 侧算力开销与并发扩展性的量化数据。

**入选理由**：命中方向：LLM 推理与服务(92%)、新模型结构 / 新算法(60%)；摘要含 10 处量化结果

### 5. [Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents](https://arxiv.org/abs/2612.28038v1)
`2612.28038` · cs.CL、cs.AI

**综合 0.76**（规则 0.39 / LLM 0.96） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 1.00

> 前缀缓存下上下文编辑调度，LazySweep近最优且省成本

#### 一句话
把 agent 上下文编辑的时机建模为「租金-买断」问题，提出 LazySweep 在线调度规则，逼近事后最优。

#### 要解决的问题
Agent 每轮都重读完整上下文，prefix caching 让缓存命中的 token 便宜 10–50x，但一旦编辑上下文（如把旧 tool result 换成 stub），stub 之后的所有内容都要重算，缓存前缀失效。现有 harness 的编辑频率基本是手设常数（每步、每三步、超过 5k/100k token），不随 cache miss 价格变化，且已有证据互相矛盾：有研究报告 masking 让 coding agent 成本减半，也有研究报告比不编辑更贵。已有按缓存定价的规则（Self-GC、CADOC）只与固定启发式比较过，从未与事后最优调度对比。

#### 方法核心
把「标记死内容」和「何时清除」解耦，清除时机变成一个价格随时间变化的 rent-or-buy 问题：

- **租金**：死掉的 token 留在 prompt 里，每次调用都要付一次 cache read 费用。
- **价格**：清除它需要重算 stub 之后保留的全部内容，付一次性的 recompute 溢价。
- **LazySweep**：累计已付租金达到当前清除价格时，执行一次 sweep。对 full sweep 给出 $2(1+\eta)$-competitive 保证（$\eta$ 为周期内价格涨幅），稳态下损失仅为二阶项。
- 同时计算事后最优调度作为标尺，用于衡量各类规则与最优的差距。

#### 关键结果
- 在 7,215 个 session、7 种价格比上，LazySweep 始终在事后最优的 6.8% 以内；按各价格比调参的固定调度最多偏离 13.5%；CADOC 的规则在结果乱序死亡时最多多花 19.4%。
- 在 SWE-bench Verified 上 5 次预注册 live run：LazySweep 解决的 issue 数与 eager masking、overflow-only sweeping 相差在 2 个百分点内，而 eager masking 的 input 成本是 1.6–2.3x。
- 摘要未给出其他量化结果（如绝对成本、吞吐数字）。

#### 为什么值得你关注
这是直接作用于推理成本的一层调度策略：agent 场景下 input token 远超 output（文中引用 Codex 131:1、Copilot 中位调用 275:1），prefix cache 命中率是生产 agent 的首要指标，而编辑时机决定了命中率能保住多少。结论对部署有直接可操作性——缓存折扣 10x 以上时不要每步编辑，几十次调用的 session 干脆不编辑；否则用已付租金决定时机。这套 rent-or-buy 框架也可迁移到任何「前缀失效代价 vs 保留冗余代价」的缓存管理问题。

#### 局限与疑点
- 证据主体是录制轨迹回放，live 验证只覆盖两个开源模型、两个 Python 仓库，未涉及 frontier 模型或其他语言；9 个 trace 集里 7 个是 coding agent，其中 4 个共享同一研究的任务，存在分布偏斜。
- 价格模型假设缓存持续整个 session 且按 token 计费，忽略了用户轮次间的空闲导致缓存丢失（此时 sweep 免费）的情形；引擎模型只针对单 GPU、单 stream 校准。在显存压力下结论会反转：模拟中 CADOC 平均更便宜，eager masking 在引擎上先完成，共享 GPU 的 live 测试中 eager masking 按引擎计数反而更便宜——而 LazySweep 只做了回放，其运行份额对压力变化适应慢。
- 最坏情况保证只覆盖 full sweep，稳态分析假设 session 均匀，LazySweep+ 无最坏情况保证；且「标记」被当作给定输入，CADOC 的 commit 规则是在去掉 retrieval cards、capacity guards 和 eligibility rule 后运行的，对比可能不完全公平。

**入选理由**：命中方向：LLM 推理与服务(44%)、数据 / 存储 / 系统(44%)；摘要含 5 处量化结果

## 也值得关注

- **[0.74] [Cov-EPLB: Covariance-Aware Expert Parallel Load Balancing](https://arxiv.org/abs/2612.28972v1)** — 用二阶协方差做EP负载均衡，直击瞬时straggler，已进vLLM
- **[0.73] [SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts](https://arxiv.org/abs/2612.28051v1)** — 解耦提议与验证的RL rollout，显著降训练成本
- **[0.73] [SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads](https://arxiv.org/abs/2612.28884v1)** — 无状态精确GPU分词器，批处理与在线请求共服务，工程价值高
- **[0.73] [Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression](https://arxiv.org/abs/2612.27765v1)** — 提出续写感知的KV压缩失真度量，混合精度分配有理论支撑
- **[0.72] [FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search](https://arxiv.org/abs/2612.28755v1)** — GPU图搜索候选流分片架构，消除串行瓶颈，HPCA级实验扎实
- **[0.71] [Contention-Aware On-Device LLM Inference with Quality-Predicted KV Cache Compression](https://arxiv.org/abs/2612.27983v1)** — 端侧LLM与共运行程序争用感知运行时，质量预测门控KV压缩
- **[0.71] [DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces](https://arxiv.org/abs/2612.28874v1)** — 解耦GPU发起通信与RNIC控制接口，FPGA实现，MoE推理延迟有改善
- **[0.70] [Composable and Exact Context Parallelism for Million-Token LLM Training](https://arxiv.org/abs/2612.28227v1)** — 百万token训练上下文并行的模块化契约与组合正确性，系统价值高
- **[0.70] [Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs](https://arxiv.org/abs/2612.28028v1)** — 负载自适应裁剪test-time search预算，服务层SLO保障
- **[0.70] [On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score](https://arxiv.org/abs/2612.28503v1)** — 揭示稀疏注意力预填充的位置偏置并给出无位置先验选择器
- **[0.70] [ToolKV: Turning Tool Waits into Scheduling Opportunities for Programmatic Tool-Calling Agents](https://arxiv.org/abs/2612.27994v1)** — 利用工具等待期做KV缓存调度，vLLM/LMCache实现，服务时间降34-48%
- **[0.70] [What Do Additional Agents Buy? A Controlled Comparison of Single- & Multi-Agent Systems](https://arxiv.org/abs/2612.28759v1)** — 受控对比显示新模型下优化单智能体可匹配或超越多智能体，成本更低

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [NuXS: Efficient Execution of Adaptive-Compute MoEs](https://arxiv.org/abs/2612.27681v1) | 1.00 | 1.00 | 1.00 | 1.00 | 0.80 | **0.82** |
| 2 | [Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference](https://arxiv.org/abs/2612.28329v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.79** |
| 3 | [Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving](https://arxiv.org/abs/2612.29390v1) | 1.00 | 0.80 | 1.00 | 1.00 | 0.80 | **0.78** |
| 4 | [TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models](https://arxiv.org/abs/2612.28716v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.78** |
| 5 | [Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents](https://arxiv.org/abs/2612.28038v1) | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 | **0.76** |
| 6 | [Cov-EPLB: Covariance-Aware Expert Parallel Load Balancing](https://arxiv.org/abs/2612.28972v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.74** |
| 7 | [SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts](https://arxiv.org/abs/2612.28051v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.73** |
| 8 | [SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads](https://arxiv.org/abs/2612.28884v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.73** |
| 9 | [Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression](https://arxiv.org/abs/2612.27765v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.73** |
| 10 | [FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search](https://arxiv.org/abs/2612.28755v1) | 0.80 | 0.80 | 1.00 | 0.80 | 0.80 | **0.72** |
| 11 | [Contention-Aware On-Device LLM Inference with Quality-Predicted KV Cache Compression](https://arxiv.org/abs/2612.27983v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.71** |
| 12 | [DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces](https://arxiv.org/abs/2612.28874v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.71** |
| 13 | [Composable and Exact Context Parallelism for Million-Token LLM Training](https://arxiv.org/abs/2612.28227v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.70** |
| 14 | [Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs](https://arxiv.org/abs/2612.28028v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 15 | [On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score](https://arxiv.org/abs/2612.28503v1) | 1.00 | 0.80 | 0.80 | 0.80 | 1.00 | **0.70** |
| 16 | [ToolKV: Turning Tool Waits into Scheduling Opportunities for Programmatic Tool-Calling Agents](https://arxiv.org/abs/2612.27994v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 17 | [What Do Additional Agents Buy? A Controlled Comparison of Single- & Multi-Agent Systems](https://arxiv.org/abs/2612.28759v1) | 0.80 | 0.80 | 1.00 | 0.80 | 0.80 | **0.70** |
| 18 | [DeciTrain: Scheduling Decentralized LLM Training with Specialized Decision Models](https://arxiv.org/abs/2612.28692v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 19 | [Gated Delta Hyper-Connections: Separating Residual Mixing from State Retention](https://arxiv.org/abs/2612.29156v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 20 | [RouteSizer: Sizing Wide Expert Parallelism from Routing Statistics in Mixture-of-Experts Inference](https://arxiv.org/abs/2612.28236v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.67** |
| 21 | [ESPA: An Efficient and Secure Personal Assistant Powered by Trillion-Parameter Models on Consumer Devices](https://arxiv.org/abs/2612.29160v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.67** |
| 22 | [StallRelay: Separating Stall Detection from Recovery in Distributed Training](https://arxiv.org/abs/2612.27823v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.67** |
| 23 | [Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs](https://arxiv.org/abs/2612.28783v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 24 | [Joint Discrete Diffusion](https://arxiv.org/abs/2612.29437v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 25 | [When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving](https://arxiv.org/abs/2612.29041v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.60 | **0.65** |
| 26 | [Harvest Early, Cool Late: Thermal-Aware LLM Co-Serving for Tool-Calling Agents on Fanless Devices](https://arxiv.org/abs/2612.28004v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.64** |
| 27 | [Building Agentic Inference Platforms: The Case for Storage](https://arxiv.org/abs/2612.29155v1) | 0.80 | 0.60 | 0.40 | 0.80 | 0.80 | **0.63** |
| 28 | [VDRA: Value Dispersion-Guided Rollout Allocation for Segment-level Policy Optimization](https://arxiv.org/abs/2612.28305v1) | 0.80 | 0.80 | 0.80 | 0.60 | 0.80 | **0.63** |
| 29 | [Count the constraints, not the tests: verifier diversity in reinforcement learning from execution feedback](https://arxiv.org/abs/2612.29096v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.63** |
| 30 | [Training at the Capability Frontier: Self-Improving Search Agents via Policy-Guided Task Synthesis](https://arxiv.org/abs/2612.28290v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.61** |
| 31 | [LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding](https://arxiv.org/abs/2612.28261v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.61** |
| 32 | [IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation](https://arxiv.org/abs/2612.28156v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.60** |
| 33 | [Inference Scaling](https://arxiv.org/abs/2612.27736v1) | 0.80 | 0.60 | 0.60 | 0.80 | 0.60 | **0.60** |
| 34 | [Losing Track of Sources: Measuring and Preventing Revocation Errors in Agent Memory Systems](https://arxiv.org/abs/2612.28144v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 35 | [Beyond Stage Isolation: Cross-Stage Encoder Reuse and I/O--Compute Orchestration for Open-Loop VLA RL Post-Training](https://arxiv.org/abs/2612.28239v1) | 0.80 | 0.60 | 0.40 | 0.60 | 0.60 | **0.58** |
| 36 | [NebulaGuard: A Unified Content-Safety and Action-Risk Guardrail for Mobile GUI Agents](https://arxiv.org/abs/2612.27884v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 37 | [From Linguistic Information Density to Pretraining Efficiency: Evidence from Chinese-English Parallel Texts](https://arxiv.org/abs/2612.28351v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 38 | [MemDirector: Instance-Conditioned Policy Routing for Adaptive Long-Term Memory Management](https://arxiv.org/abs/2612.29028v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.57** |
| 39 | [CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness](https://arxiv.org/abs/2612.29399v1) | 0.40 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 40 | [SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation](https://arxiv.org/abs/2612.29342v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 41 | [COBIR: Adaptive Intervention-Mode Routing for Cost-Efficient Reasoning](https://arxiv.org/abs/2612.28357v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.55** |
| 42 | [Forging Obstacles into Reasoning via Guided Exploration](https://arxiv.org/abs/2612.27975v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.60 | **0.55** |
| 43 | [Merge Once, Then Distill: Rethinking When to Use Expert Weights in Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2612.28478v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.55** |
| 44 | [Pine Voice 1.0: Real-Time Reasoning for Complex Tasks](https://arxiv.org/abs/2612.28768v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.54** |
| 45 | [Project Alicization Technical Report: Building ALICE, a Modular Full-Duplex AI Companion with Long-Term Memory and Expressive Speech](https://arxiv.org/abs/2612.28911v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.54** |
| 46 | [Closed-Loop Post-Training of Flow-Matching Policies for Autonomous Driving](https://arxiv.org/abs/2612.29249v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.53** |
| 47 | [TwinEnv-Bench: Beyond Greenhouse Sandboxes via Counterfactual Evaluation of Reactive and Proactive Environment Adaptation in Software Agents](https://arxiv.org/abs/2612.28863v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.52** |
| 48 | [Substrate Before Synthesis: Facts, Abstractions, Perspectives, and Goals as a Provenance-Typed Memory for Agent Continuity](https://arxiv.org/abs/2612.28614v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.52** |
| 49 | [Policy-Guided Latent Subgoal Learning for Hierarchical Offline Multi-Agent Goal-Conditioned Reinforcement Learning](https://arxiv.org/abs/2612.28626v1) | 0.20 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 50 | [Decision-Process Cards: Rethinking How RL Claims Are Reported](https://arxiv.org/abs/2612.27947v1) | 0.40 | 0.60 | 0.40 | 0.60 | 0.80 | **0.50** |
| 51 | [RTLStrategist: Task-Adaptive and Revisable Workflow Strategies for Multi-Agent RTL Generation](https://arxiv.org/abs/2612.28436v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.49** |
| 52 | [Paired int8 Secure Aggregation for Blockchain-Auditable BLE Federated Learning](https://arxiv.org/abs/2612.28331v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.60 | **0.49** |
| 53 | [AutoGGO: LLM-Driven Auto Discovery of Guidance Graph for Lifelong Multi-Agent Path Finding](https://arxiv.org/abs/2612.27881v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.49** |
| 54 | [AI-Powered Text-to-SQL System for Large Databases](https://arxiv.org/abs/2612.28376v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.80 | **0.48** |
| 55 | [LexBench-Web-Fetch: A Live-Web Content Acquisition Benchmark for Agent-Oriented Browsers and Web Tools](https://arxiv.org/abs/2612.28703v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.80 | **0.47** |
| 56 | [Street to Earth: Image Geo-localization with Earth Embedding Fields](https://arxiv.org/abs/2612.28734v1) | 0.20 | 0.60 | 0.60 | 0.40 | 0.80 | **0.47** |
| 57 | [TriLoupe: A Self-Evolving Multimodal Reasoning Agent for Hierarchical Taxonomic Identification and Discovery](https://arxiv.org/abs/2612.29210v1) | 0.40 | 0.60 | 0.40 | 0.40 | 0.60 | **0.45** |
| 58 | [Chemically Grounded Agentic Molecular Structure Elucidation from Experimental NMR Data](https://arxiv.org/abs/2612.28288v1) | 0.20 | 0.60 | 0.60 | 0.20 | 0.60 | **0.44** |
| 59 | [AdMuse Video: A Video Agent for End-to-End Advertising Video Production](https://arxiv.org/abs/2612.28881v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.44** |
| 60 | [HCG-MoE: A Harsanyi Coalition Game Framework for Multimodal Sentiment Analysis](https://arxiv.org/abs/2612.29280v1) | 0.20 | 0.40 | 0.60 | 0.20 | 0.60 | **0.38** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

LLM 用量：13 次调用 · 输入 35060 tokens · 输出 7540 tokens · 缓存命中 0 次。

自检：`python -m paper_radar digest --day 2026-12-17` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
