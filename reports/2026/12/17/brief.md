# 2026-12-17 · 论文雷达

> 候选 269 篇 · 评分 269 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.DB, cs.OS · 模型：deepseek-chat · 生成于 2026-12-19 08:40

## 今日重点

### 1. [NuXS: Efficient Execution of Adaptive-Compute MoEs](https://arxiv.org/abs/2612.27681v1)
`2612.27681` · cs.LG、cs.DC

**综合 0.82**（规则 0.55 / LLM 0.96） · 相关性 1.00 · 新颖性 1.00 · 严谨性 1.00 · 影响力 1.00 · 清晰度 0.80

> null专家实现自适应计算MoE，内核与EP均跳过空路由

#### 一句话
NuXS 把预训练 MoE 转成带 null expert 的自适应路由，并让训练/推理内核只处理真实路由，把稀疏度变成实际 wall-time 收益。

#### 要解决的问题
标准 top-K 路由给每个 token 固定分配 K 个 expert，无法按输入调整计算量；而自适应路由（null expert）虽然能减少 FLOPs，但现有 MoE 系统仍按全部路由槽位调度工作，null 分配照样占位。更麻烦的是，null 路由让每个 expert 平均收到的 token 变少，GEMM 更小、算术强度更低，padding 占比上升，expert parallel 下设备间负载也更不均衡——所以 wall-time 收益远落后于 FLOP 削减。

#### 方法核心
- **null-cycling 转换**：在预训练 MoE 每层 router 上只加一行 null 行，复用已训练好的 expert 继续训练，让模型学会按 token 分配计算量。提供三种初始化：两种 data-free（从现有 router 权重推导），一种 calibrated（用训练数据拟合到指定稀疏目标）。
- **null-aware 训练与推理内核**：路由、expert 计算、反向传播都按当步真实路由数缩放，跳过 null 分配；同时保持静态 shape 以支持 CUDA Graph replay。
- **null-aware expert parallelism**：按真实路由而非路由槽位做设备间负载均衡，并把 null 分配排除在通信之外；推理侧在有/无 EP 两种模式下都让对齐、expert kernel 和通信跳过 null。

#### 关键结果
- 50% null 分配下，MoE 层延迟在训练（32K tokens）降低 35.2%；serving 在 16 tokens 以上时 FP8 降低 34.1–39.6%、BF16 降低 39.3–43.6%，而 FLOP 理想值为 43.6%。
- 序列长度 ≥4K 时，serving 层在 71 个 FP8 layer shape（10 个公开模型）上实现 FLOP 理想 null 节省的中位数 87–90%，在 73 个 BF16 layer shape（12 个公开模型）上为 91–95%。
- 35B MoE、75% null 目标下，calibrated null-cycling 经 1,000 步继续训练达到 NTP loss 0.49，零初始化 null 行为 0.90；50% 目标下 null 路由 loss 0.46，与继续 top-8 训练持平，但真实路由约为一半。

#### 为什么值得你关注
这是少见的把「自适应计算」从 FLOP 账本落到 kernel 与通信层的系统工作：静态 shape + CUDA Graph 兼容意味着可以直接接入现有 serving 栈，而 null-aware EP 解决了自适应路由下最容易被忽略的负载均衡与通信浪费。对已部署的预训练 MoE，只需加一行 router 就能开启，迁移成本低；对推理成本敏感的团队，这是把稀疏度兑现成吞吐的直接路径。

#### 局限与疑点
- 延迟收益主要在 ≥4K 序列、≥16 tokens 的 serving 场景和 32K 训练场景给出，短序列/小 batch 下的收益边界未在摘要中说明。
- 质量验证集中在 35B 模型、1,000 步继续训练和 NTP loss 单一指标，缺少下游任务评测，也未与从头训练 null expert 的基线对比。
- 摘要未说明 null-aware EP 在真实多机通信拓扑下的扩展性数据，也未给出与 SonicMoE、MoonEP 等已有系统的直接对比。

**入选理由**：命中方向：LLM 训练系统(48%)、LLM 推理与服务(48%)；摘要含 12 处量化结果

### 2. [Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference](https://arxiv.org/abs/2612.28329v1)
`2612.28329` · cs.DC、cs.LG

**综合 0.79**（规则 0.70 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 将MoE all-reduce提前到CPU专家计算期间，隐藏CPU延迟

#### 一句话
把 MoE 的 GPU all-reduce 提前到 CPU expert 计算期间执行，让 CPU 输出最后再叠加，从而把 CPU 从 all-reduce 关键路径上摘掉。

#### 要解决的问题
Hybrid CPU–GPU 推理把放不进显存的 expert 放到 host CPU 上算，但 tensor parallel 下每层 MoE 的 all-reduce 必须等 CPU 输出先加到某个 rank 的 partial 上才能开始，于是 all-reduce 被最慢的 CPU 拖住。现有 overlap 手段只能把 collective 和 GPU 计算重叠，而这里 GPU 恰恰在空等 CPU；双 micro-batch 流水线又需要至少两个请求，且把 CPU 步骤和 hand-off 成本翻倍。

#### 方法核心
利用加法顺序无关这一事实，把「GPU partials 之和」与「CPU 输出」拆成两步：
- GPU 侧在 CPU expert 计算期间先完成 partials 的 all-reduce，不再等 CPU。
- host 在 CPU 步骤结束后把 CPU 输出和一个 completion word 写入每个 GPU 的显存，各 GPU 自旋等待后本地相加。
- 整个 decode step 仍能录进单个 device graph；另设 adaptive switch，按 batch size 阈值在 early reduction 与原有顺序之间切换，大 batch 保留旧路径。
- 实现为约 1,680 行 SYCL/PyTorch Level Zero 扩展加约 110 行 SGLang 集成，接口与单 GPU hand-off 保持一致。

#### 关键结果
- 4×Intel Arc Pro B60，Qwen3-235B-A22B FP8，每层 128 个 expert 中 40 个在 GPU、路由固定回放：batch size 1 时 time per output token 缩短 3.6%（四轮均衡），回收了 MoE all-reduce 成本的 92%；2 和 4 请求时分别缩短 2.5% 和 1.5%；24 个 GPU expert 且用模型自身路由时缩短 3.2%。
- Qwen3-30B-A3B（24/128 expert，模拟切分，两台 Xeon host）：CPU expert 步骤之外节省 4.3% 和 5.9%。
- 2–6 GPU microbenchmark：单 token 每 MoE 层省 7.4–15.1 µs；而把 CPU 输出在 GPU 间 broadcast 的方案没有收益。
- 0.5 req/s 服务：median inter-token latency 缩短 5.3%（三轮 4.5–6.4%），但 99th percentile 每轮都变长（中位 +3.8%），原因未查明；GSM8K 分数在三次运行的精度内无变化。

#### 为什么值得你关注
这是把「通信顺序」而非「通信量」当作优化对象的一个干净案例：不改层函数、不改数值语义，只靠重排加法顺序就把 CPU 从 collective 关键路径上移除，对显存受限、必须 CPU offload 的 MoE 部署直接降低单请求延迟。它的收益条件（CPU 步骤长于 GPU 分支）也给出了一个可迁移的判据：只要 host 侧是慢分支，early reduction 就成立，而 host reduction（host 端求和后写回）在 token 数增大时反而更慢，说明该设计天然只适合小 batch。adaptive switch 的思路对混合部署的调度策略有参考价值。

#### 局限与疑点
- 收益幅度偏小且高度依赖场景：端到端只有 1.5–5.9%，且明确只在 batch size 1 附近成立，2 请求时理想流水线反而更优，适用边界很窄。
- 99th percentile 延迟在每一轮都变差（中位 +3.8%）且作者自述原因未找到，这对在线服务是实质性风险，不能只看 median。
- 实验平台单一（Intel Arc Pro B60 + Xeon，SYCL/Level Zero 路径），Qwen3-30B-A3B 那组还是「emulated split」，且 235B 的主结果用了固定路由回放而非真实路由；换到 NVIDIA/NVLink 或真实路由分布下，completion word 轮询与 host 写显存的成本结构可能完全不同，结论未必迁移。

**入选理由**：命中方向：LLM 推理与服务(100%)、LLM 训练系统(60%)；有开源实现：siju/xpu-kt-early-reduction；摘要含 16 处量化结果

### 3. [Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving](https://arxiv.org/abs/2612.29390v1)
`2612.29390` · cs.LG、cs.DC

**综合 0.78**（规则 0.53 / LLM 0.92） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 0.80

> 揭示前缀缓存抖动阈值并给出准入控制方案

#### 一句话
证明 prefix cache 命中无法抬高 FCFS 下的稳定吞吐阈值，并给出会话并发上限与准入控制来防止 KV-cache thrashing。

#### 要解决的问题
多轮 LLM agent 每轮重发增长中的上下文，依赖 GPU prefix cache 跳过重复 prefill；一旦请求速率超过引擎的 all-miss（cache 关闭）吞吐，稳态服务就必须靠高 KV-cache 命中率维持。现有 FCFS 调度下，短时流量尖峰会把活跃会话的 KV 前缀提前驱逐，命中变全量 prefill miss，队列变长又进一步加剧驱逐，形成自我锁定的 thrashing 陷阱。作者要回答的是：命中到底能不能把稳定阈值推到 all-miss 容量之上，以及用什么准入控制能避免这种崩溃。

#### 方法核心
- **把问题形式化为 FCFS/LRU 排队模型**：在模型中证明稳定阈值恒等于 all-miss 容量，与 hit cost 无关——低于阈值时 follow-up 命中，高于阈值时命中消失、队列线性增长。这把「prefix cache 提升吞吐」的直觉限定在了阈值以下。
- **用受控实验定位崩溃与恢复边界**：在 SGLang/vLLM 上注入 200 会话的 1 分钟尖峰，观察命中率、队列与延迟；再用细粒度降载切点把恢复边界定位到 all-miss 速率的 1.0055×（区间 [0.9709, 1.0371]），与实测深队列速度给出的 1.019 吻合。
- **并发上限作为准入控制**：用无损 gate 排队（不拒绝）限制并发会话数，或在过载中途暂停活跃会话、排空后自动释放，从而保住命中；模型在 processor sharing 下给出池规模上限 n* 可在任意速率下消除崩溃。
- **多副本层面的路由问题**：load-aware escape routing 会把尖峰级联到全部副本，改为每副本独立 gate 才能把命中保持在集群范围。

#### 关键结果
- 尖峰后崩溃：30/30 初始 7B/8B 运行、8/8 A40 运行出现持续 thrashing；中位会话延迟放大 20.8–35.4×，未缓存 prefill token 放大 9.5–25.9×，SLO goodput 降至基线的 0.03。把 200 会话摊到 10 或 30 分钟仍会崩溃（各 8/8）；4-GPU TP4 32B 上 8/8 尖峰运行丢失命中（5 个满足队列增长判据），基线保持命中。
- 并发上限：30/30 尖峰运行保住高命中区间；过载中途暂停在 A100 9/9 与 10/10、A40 7/7 有效运行与 8/8、TP4 32B 4/4 上恢复命中。
- 多副本：4 副本 A100 上 escape routing 使 400 会话尖峰级联到全部 4 个副本（3/3），中位延迟放大 13.7×、未缓存 prefill 放大 7.8×；每副本 cap 32 在 3/3 中保持集群范围命中。
- 模拟器在 70% warm capacity 下跑公开 diurnal trace，全天 6–72%（native 12–78%）时间处于崩溃，Poisson 仅 0.1%；静态 capping 在全部 12,735 次运行中消除崩溃。
- 代价：在给定负载下，capping 的 on-time 完成数是 active-session shedding、latency shedding、parking 的 0.65、0.74、0.78 倍。

#### 为什么值得你关注
这是把 prefix cache 从「性能优化」重新定位为「稳定性约束」的工作：它说明在 FCFS 下 prefix cache 不能提高系统容量上限，只能降低单位请求成本，因此推理引擎的 admission control 必须按 all-miss 容量而非 warm 容量来设计并发上限，否则一次分钟级尖峰就能让服务在数小时内持续退化。对多副本部署，它还指出 load-aware 逃逸路由在过载时是放大器而非保护机制，per-replica gate 才是正确粒度——这直接影响 agent serving 的 SLO 保障与容量规划方式。

#### 局限与疑点
- **模型与引擎的差距**：定理 1 是渐近结论，没有给出崩溃发生时间的界；vLLM 的 preemption 顺序下定理 1(ii) 只在 keep mode 的首次准入成立、part (i) 可能失效，且未建模 decode 阶段显存增长。阈值定位只在 300k token 池上完成，native pool 未解决，A40 上 200k token 未被 bracket。
- **工作负载真实性不足**：引擎侧到达与 token 长度是合成的，会话来自单一 agent 且无客户端 backoff；replay 上 12 小时内只有 1/5 运行恢复命中；diurnal trace 结论来自模拟器而非真实部署。
- **cap 证书与 goodput 的张力**：300k token 下 cap 20 只在低于某速率时被证明，parking/headroom 救援不在证明范围内；且 capping 的 on-time goodput 明显低于 shedding/parking，说明「无损排队」并非最优策略，实际部署需要在拒绝与延迟之间做取舍。硬件矩阵也

**入选理由**：命中方向：LLM 推理与服务(92%)、Agent / 工具调用(28%)；摘要含 5 处量化结果

### 4. [TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models](https://arxiv.org/abs/2612.28716v1)
`2612.28716` · cs.DC、cs.AR

**综合 0.78**（规则 0.66 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> CPU专家与GPU Tensor Core逐位一致，保住前缀缓存

#### 一句话
TwinCore 让 CPU 冷专家计算与 GPU Tensor Core 逐位一致，从而保住 GPU prefix cache 的复用。

#### 要解决的问题
显存紧张时把 MoE 冷专家 offload 到 CPU 可以省掉 PCIe 传输，但标准 CPU kernel 的浮点运算顺序与 GPU Tensor Core 及 fused activation 存在细微差异。这种差异会改变 greedy 解码轨迹，使已缓存的 GPU prefix 失效——摘要提到在 364 个任务的审计中，常规 CPU 执行改变了 234 条轨迹和 7 个判定结果。聚合准确率掩盖了这种漂移，而恢复生成的真实代价被忽略。

#### 方法核心
核心思路是把「数值一致性」当作一等公民，而不是事后对齐。
- **垂直 AVX2 精确 kernel**：把输出通道映射到 AVX2 lane 上，按 GPU Tensor Core 与 fused-activation 的原生算术顺序复现，使 CPU 侧 pre-sampling logits 与部署 GPU 逐位相同。
- **单一 host 权重布局**：CPU 与 GPU 共用同一份 host 权重排布，避免权重重复存储和运行时 repack。
- **eligibility gate + 原地 GPU 恢复**：在 VRAM 上限内判断哪些 step 可走 CPU 路径，必要时在 GPU 上原地恢复，保证显存不超限。
- 端到端 cache 收益依赖共享的 native prefix pool 与确定性参考执行，即一致性是前提而非副产品。

#### 关键结果
- Qwen4-35B-A3B-FP8 与 Qwen3-Omni-30B-A3B-Instruct 的 BF16 text thinker 上，每个 eligible step 的 logits 与原生 GPU 逐位一致。
- FP8、batch 16、15 GiB：156.1 tok/s，为 GPU staging 的 2.10x，保留常规 hybrid 吞吐（159.7 tok/s）的 97.8%；在线服务吞吐中位数提升 +45.78%。
- BF16、23 GiB：相对 staging 达 2.34x。
- 共享池 vLLM 多轮对话（BF16、batch 8）：prefix 复用从 114 提升到 272 tokens/request，首个可见 token 时间降低 41.81%（首 token 吞吐 1.72x）。

#### 为什么值得你关注
对显存受限的 MoE 部署，这条路线把「CPU offload 会破坏 prefix cache」从架构约束变成了可工程化解决的问题，直接关系到多轮对话场景的 TTFT 与缓存命中率。逐位一致性的要求也提示：任何跨设备混合执行（CPU/GPU、不同 kernel 实现）在启用 prefix cache 或投机解码前，都需要先做数值确定性验证，否则缓存收益会被静默吞掉。共享 host 布局省掉一份权重拷贝，对 host 内存同样紧张的场景有实际价值。

#### 局限与疑点
- 摘要只给出两个模型（Qwen4-35B-A3B-FP8、Qwen3-Omni-30B-A3B 的 BF16 thinker）的结果，且均为 Qwen 系列，跨架构（如不同 attention/MoE 实现、非 Qwen 的 Tensor Core 路径）的可迁移性未验证。
- 结论自陈适用边界很窄：Qwen4 默认短历史够不到 2,112-token 的 page，fused resident query 只剩 0.45 ms，稀疏 attention 在 2,052 tokens 处可能变化——意味着收益高度依赖 cache 粒度与参考实现的确定性，部署前需逐项 qualify。
- 逐位一致性的代价是 kernel 必须绑定具体 GPU 的 Tensor Core 算术顺序，换卡或换 CUDA/cuBLAS 版本可能需要重新对齐；摘要未给出这种绑定带来的维护成本或性能余量。

**入选理由**：命中方向：LLM 推理与服务(92%)、新模型结构 / 新算法(60%)；摘要含 10 处量化结果

### 5. [Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents](https://arxiv.org/abs/2612.28038v1)
`2612.28038` · cs.CL、cs.AI

**综合 0.76**（规则 0.39 / LLM 0.96） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 1.00

> 前缀缓存下上下文编辑的最优调度，LazySweep近最优且省1.6-2.3倍输入成本

#### 一句话
把 agent 上下文编辑的时机建模为「租金 vs 买断」问题，提出 LazySweep 调度规则，逼近事后最优。

#### 要解决的问题
LLM agent 每步重读全上下文，prefix caching 让缓存命中 token 便宜 10–50x，但 harness 替换旧 tool result 会改变前缀，迫使其后所有内容重算。何时编辑目前是手设常数（每步、每 3 步、超 5k token 等），且证据互相矛盾：有研究报告 masking 让 coding agent 成本减半，也有工作发现滑动窗口/裁剪比不编辑更贵。已有按缓存定价的规则（Self-GC、CADOC）只与固定启发式比较，从未与事后最优调度对照。

#### 方法核心
- 把「标记（哪些内容已死）」与「清扫（何时删除）」解耦，清扫变成价格随时间变化的 rent-or-buy 问题：死 token 留在 prompt 里每次调用都付一次 cache-read 租金，清扫则一次性支付保留尾部全部重算的溢价。
- 先算出事后最优调度作为标尺，再提出 LazySweep：累计已付租金达到当前清扫价格时才清扫一次。
- 理论保证：全量清扫下为 $2(1+\eta)$-competitive（$\eta$ 为周期内价格涨幅），稳态下损失仅为二阶项；LazySweep+ 无最坏情况保证。
- 结论性建议：缓存折扣 ≥10x 时不要每步编辑，几十次调用的会话干脆不编辑；否则让已付租金决定时机。

#### 关键结果
- 7,215 条会话、7 种价格比下：LazySweep 始终在最优的 6.8% 以内；按各价格比调参的固定调度最多偏离 13.5%；CADOC 规则在结果乱序死亡时最多贵 19.4%。
- SWE-bench Verified 上 5 次预注册 live run：LazySweep 解题数与 eager masking、overflow-only sweeping 相差 2 个百分点以内，而 eager masking 的 input 成本高 1.6–2.3x。
- 摘要未给出绝对成本/吞吐数字，也未给出与事后最优的 live 对比。

#### 为什么值得你关注
这是直接作用于推理成本的调度层工作：不改模型、不改内核，只改「何时让 prefix cache 失效」，就能在同等解题率下把 input 成本压到 eager masking 的 1/1.6–1/2.3。对 agent harness 与 serving 侧都有可迁移性——租金/买断的框架可以直接接入按 token 计费的缓存定价，且给出了「缓存折扣越大越不该频繁编辑」这一反直觉但可操作的工程准则。

#### 局限与疑点
- 证据主体是录制轨迹回放，live 验证只覆盖两个开源模型、两个 Python 仓库，未涉及 frontier 模型或其他语言；9 个 trace 集里 7 个是 coding agent，其中 4 个共享同一研究的任务，样本多样性存疑。
- 价格模型假设缓存贯穿整个会话、按 token 计费，忽略了用户轮次间的空闲导致缓存失效（此时清扫免费）的情形；引擎模型只对单 GPU 单流校准，在共享 GPU / 显存压力下结论反转（CADOC 平均更便宜、eager masking 更早完成），而 LazySweep 在该场景仅做过回放且自适应慢。
- 标记被当作给定输入，未评估标记质量的影响；CADOC 的 commit 规则是在剥离 retrieval cards、容量守卫与 eligibility 规则后运行的，对比是否公平存疑；最坏情况界只覆盖全量清扫，LazySweep+ 无保证。

**入选理由**：命中方向：LLM 推理与服务(44%)、数据 / 存储 / 系统(44%)；摘要含 5 处量化结果

## 也值得关注

- **[0.76] [SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts](https://arxiv.org/abs/2612.28051v1)** — 解耦rollout提议与验证，小模型提议大幅降训练时间
- **[0.74] [Cov-EPLB: Covariance-Aware Expert Parallel Load Balancing](https://arxiv.org/abs/2612.28972v1)** — 用专家共激活协方差做EP负载均衡，抑制二阶抖动
- **[0.73] [Composable and Exact Context Parallelism for Million-Token LLM Training](https://arxiv.org/abs/2612.28227v1)** — 百万token训练的可组合精确上下文并行，系统级核心贡献
- **[0.73] [SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads](https://arxiv.org/abs/2612.28884v1)** — 无状态精确GPU分词器，兼顾批量与在线低延迟
- **[0.73] [Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression](https://arxiv.org/abs/2612.27765v1)** — 以续写可观测失真指导KV缓存混合精度压缩
- **[0.72] [FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search](https://arxiv.org/abs/2612.28755v1)** — warp分片候选流架构缓解GPU图搜索串行瓶颈
- **[0.71] [Graft: Scaling Gaussian Splatting Training through Gradient Factorization](https://arxiv.org/abs/2612.28181v1)** — 梯度分解+主机卸载调度，3DGS训练提速3.27倍
- **[0.71] [DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces](https://arxiv.org/abs/2612.28874v1)** — 解耦GPU发起通信与RNIC控制接口的CORD机制
- **[0.71] [Let It Go: Reliable Online Evolution of System Policies with Humans Out of the Loop](https://arxiv.org/abs/2612.28558v1)** — 无人在环的在线LLM策略演化运行时，形式化校验+沙箱+回退。
- **[0.70] [Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs](https://arxiv.org/abs/2612.28028v1)** — 按负载弹性裁剪test-time search预算的服务层
- **[0.70] [On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score](https://arxiv.org/abs/2612.28503v1)** — 揭示稀疏注意力预填充的位置偏置并给出无位置先验选择器
- **[0.70] [ToolKV: Turning Tool Waits into Scheduling Opportunities for Programmatic Tool-Calling Agents](https://arxiv.org/abs/2612.27994v1)** — 利用工具调用等待期做KV缓存调度，降低服务时延34-48%

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [NuXS: Efficient Execution of Adaptive-Compute MoEs](https://arxiv.org/abs/2612.27681v1) | 1.00 | 1.00 | 1.00 | 1.00 | 0.80 | **0.82** |
| 2 | [Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference](https://arxiv.org/abs/2612.28329v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.79** |
| 3 | [Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving](https://arxiv.org/abs/2612.29390v1) | 1.00 | 0.80 | 1.00 | 1.00 | 0.80 | **0.78** |
| 4 | [TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models](https://arxiv.org/abs/2612.28716v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.78** |
| 5 | [Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents](https://arxiv.org/abs/2612.28038v1) | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 | **0.76** |
| 6 | [SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts](https://arxiv.org/abs/2612.28051v1) | 1.00 | 1.00 | 0.80 | 1.00 | 0.80 | **0.76** |
| 7 | [Cov-EPLB: Covariance-Aware Expert Parallel Load Balancing](https://arxiv.org/abs/2612.28972v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.74** |
| 8 | [Composable and Exact Context Parallelism for Million-Token LLM Training](https://arxiv.org/abs/2612.28227v1) | 1.00 | 1.00 | 0.80 | 1.00 | 0.80 | **0.73** |
| 9 | [SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads](https://arxiv.org/abs/2612.28884v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.73** |
| 10 | [Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression](https://arxiv.org/abs/2612.27765v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.73** |
| 11 | [FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search](https://arxiv.org/abs/2612.28755v1) | 0.80 | 0.80 | 1.00 | 0.80 | 0.80 | **0.72** |
| 12 | [Graft: Scaling Gaussian Splatting Training through Gradient Factorization](https://arxiv.org/abs/2612.28181v1) | 1.00 | 0.80 | 1.00 | 0.80 | 1.00 | **0.71** |
| 13 | [DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces](https://arxiv.org/abs/2612.28874v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.71** |
| 14 | [Let It Go: Reliable Online Evolution of System Policies with Humans Out of the Loop](https://arxiv.org/abs/2612.28558v1) | 1.00 | 1.00 | 0.80 | 1.00 | 0.80 | **0.71** |
| 15 | [Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs](https://arxiv.org/abs/2612.28028v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 16 | [On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score](https://arxiv.org/abs/2612.28503v1) | 1.00 | 0.80 | 0.80 | 0.80 | 1.00 | **0.70** |
| 17 | [ToolKV: Turning Tool Waits into Scheduling Opportunities for Programmatic Tool-Calling Agents](https://arxiv.org/abs/2612.27994v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 18 | [DeciTrain: Scheduling Decentralized LLM Training with Specialized Decision Models](https://arxiv.org/abs/2612.28692v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 19 | [ESPA: An Efficient and Secure Personal Assistant Powered by Trillion-Parameter Models on Consumer Devices](https://arxiv.org/abs/2612.29160v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.80 | **0.67** |
| 20 | [StallRelay: Separating Stall Detection from Recovery in Distributed Training](https://arxiv.org/abs/2612.27823v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.67** |
| 21 | [REINFORCE-K: Stable Asynchronous RL with KL-Regularized Importance Sampling](https://arxiv.org/abs/2612.27713v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 22 | [Contention-Aware On-Device LLM Inference with Quality-Predicted KV Cache Compression](https://arxiv.org/abs/2612.27983v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.66** |
| 23 | [Chigusa: Efficient Multiprogramming for Local Generative AI Applications with Cooperative Runtimes](https://arxiv.org/abs/2612.27712v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 24 | [Gated Delta Hyper-Connections: Separating Residual Mixing from State Retention](https://arxiv.org/abs/2612.29156v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 25 | [Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs](https://arxiv.org/abs/2612.28783v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 26 | [Joint Discrete Diffusion](https://arxiv.org/abs/2612.29437v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 27 | [When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving](https://arxiv.org/abs/2612.29041v1) | 1.00 | 0.80 | 0.60 | 0.80 | 0.60 | **0.65** |
| 28 | [RouteSizer: Sizing Wide Expert Parallelism from Routing Statistics in Mixture-of-Experts Inference](https://arxiv.org/abs/2612.28236v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.60 | **0.65** |
| 29 | [What Do Additional Agents Buy? A Controlled Comparison of Single- & Multi-Agent Systems](https://arxiv.org/abs/2612.28759v1) | 0.60 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 30 | [SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation](https://arxiv.org/abs/2612.29342v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 31 | [Agent Concurrency Beyond Paging: Lifecycle-Level Memory Management for Fleets of Claude Code Sessions](https://arxiv.org/abs/2612.27996v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 32 | [Curse of Corpus: Do Models Reason Beyond Counting and Composition?](https://arxiv.org/abs/2612.29403v1) | 0.60 | 0.80 | 1.00 | 0.80 | 0.80 | **0.64** |
| 33 | [CuVerFlo: An Agentic Harness for Generating Formally Verified Rust CUDA Kernels](https://arxiv.org/abs/2612.29125v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 34 | [Harvest Early, Cool Late: Thermal-Aware LLM Co-Serving for Tool-Calling Agents on Fanless Devices](https://arxiv.org/abs/2612.28004v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.64** |
| 35 | [Building Agentic Inference Platforms: The Case for Storage](https://arxiv.org/abs/2612.29155v1) | 0.80 | 0.60 | 0.40 | 0.80 | 0.80 | **0.63** |
| 36 | [Generative Verification of Evolving Code States for Early Feedback and RL Rewards](https://arxiv.org/abs/2612.29253v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.63** |
| 37 | [Count the constraints, not the tests: verifier diversity in reinforcement learning from execution feedback](https://arxiv.org/abs/2612.29096v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.63** |
| 38 | [When Predicting the Environment Hurts Control: Loss Normalization and Target Alignment in Multi-Turn LLM Agents](https://arxiv.org/abs/2612.28456v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.62** |
| 39 | [WAMology: What Matters in World Action Modeling](https://arxiv.org/abs/2612.29375v1) | 0.60 | 0.80 | 1.00 | 0.80 | 0.80 | **0.62** |
| 40 | [LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding](https://arxiv.org/abs/2612.28261v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.61** |
| 41 | [Teach What the Student Can Execute: Executable Privileged Distillation for Multi-Turn Whole-Slide Agents](https://arxiv.org/abs/2612.28253v1) | 0.60 | 0.80 | 1.00 | 0.60 | 0.80 | **0.61** |
| 42 | [SWELSP: Symbol-Indexed Navigation for Efficient Coding Agents](https://arxiv.org/abs/2612.29124v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.60** |
| 43 | [CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness](https://arxiv.org/abs/2612.29399v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 44 | [ReAdam: Reformulating Adam for Low-bit Quantization](https://arxiv.org/abs/2612.29311v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.59** |
| 45 | [Beyond Stage Isolation: Cross-Stage Encoder Reuse and I/O--Compute Orchestration for Open-Loop VLA RL Post-Training](https://arxiv.org/abs/2612.28239v1) | 0.80 | 0.60 | 0.40 | 0.60 | 0.60 | **0.58** |
| 46 | [autonuma_ext: Memory Protection Keys as an Immediate Signal for Extensible NUMA Balancing](https://arxiv.org/abs/2612.28865v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.58** |
| 47 | [VDRA: Value Dispersion-Guided Rollout Allocation for Segment-level Policy Optimization](https://arxiv.org/abs/2612.28305v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.58** |
| 48 | [IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation](https://arxiv.org/abs/2612.28156v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.58** |
| 49 | [WeLA: Everything as Evidence for Local Personal Agents](https://arxiv.org/abs/2612.28175v1) | 0.80 | 0.80 | 0.60 | 0.60 | 0.80 | **0.57** |
| 50 | [From Linguistic Information Density to Pretraining Efficiency: Evidence from Chinese-English Parallel Texts](https://arxiv.org/abs/2612.28351v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 51 | [Forging Obstacles into Reasoning via Guided Exploration](https://arxiv.org/abs/2612.27975v1) | 0.60 | 0.80 | 0.60 | 0.60 | 0.80 | **0.57** |
| 52 | [ReSoccer: Learning Generalized Humanoid Soccer Skills via Human-in-the-Loop Recursive Improvement](https://arxiv.org/abs/2612.28589v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.57** |
| 53 | [Merge Once, Then Distill: Rethinking When to Use Expert Weights in Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2612.28478v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.57** |
| 54 | [MemDirector: Instance-Conditioned Policy Routing for Adaptive Long-Term Memory Management](https://arxiv.org/abs/2612.29028v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.57** |
| 55 | [Training Recipes Leak Through Behavioral Fingerprints in Text-to-Image Diffusion Models](https://arxiv.org/abs/2612.29242v1) | 0.40 | 0.80 | 0.80 | 0.60 | 0.80 | **0.56** |
| 56 | [How Much Can Small Language Models Learn on the Job? Measuring the Learning Potential of Notes, Retrieval and LoRA for Tool Use](https://arxiv.org/abs/2612.28037v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 57 | [VERGE-Mem: Counterfactual Policy Learning for Action-Conditioned Memory Intervention](https://arxiv.org/abs/2612.27839v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 58 | [From Relevance to Decision Value: Low-Overhead Trajectory-Grounded Memory Valuation and Selection for LLM Agents](https://arxiv.org/abs/2612.29081v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.56** |
| 59 | [Training Thermodynamic Language Models for Code by Semantic Mutational Learning](https://arxiv.org/abs/2612.29391v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.60 | **0.56** |
| 60 | [Ageval: Composable and Durable Framework for Evaluating Long-Running Agents](https://arxiv.org/abs/2612.28044v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.55** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

自检：`python -m paper_radar digest --day 2026-12-17` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
