# 2026-12-22 · 论文雷达

> 候选 231 篇 · 评分 231 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.OS · 模型：deepseek-chat · 生成于 2026-12-23 08:00

## 今日重点

### 1. [Sluice: Scheduling Host Memory for KV-Cache Reloads on Multi-GPU Nodes](https://arxiv.org/abs/2612.36934v1)
`2612.36934` · cs.DC

**综合 0.80**（规则 0.52 / LLM 0.96） · 相关性 1.00 · 新颖性 0.80 · 严谨性 1.00 · 影响力 1.00 · 清晰度 1.00

> 把主机内存作为调度资源，多GPU KV重载达97%链路带宽，TTFT大降

#### 一句话
把 host memory 的 NUMA 放置与传输优先级纳入调度，让 KV cache 重载跑满 8 条 PCIe 链路。

#### 要解决的问题
长上下文 serving 把非活跃会话的 KV cache 放在 host DRAM，会话回来时再读回 GPU，这一步现在直接卡在 TTFT 上：在 8-GPU Blackwell B300 节点上占 TTFT 的 64–95%，因为四代 GPU 单卡算力涨了 18x 而 host 链路只涨了 4x。已有的多路径中继（DeepPlan、MMA、TurboBus）能把传输摊到多张卡的链路上，但实测在 442 GB/s 可用带宽中只跑到 245 GB/s 就上不去。作者指出瓶颈不在互联，而在 host 内存系统：pinned pool 放在单个 socket 上时，是该 socket 的 DRAM 而非链路决定了速率；且读写共用同一份内存，后台 offload 会拖慢延迟敏感的 reload。

#### 方法核心
把 host memory 本身当作要调度的资源，而不是只做一个多路径传输引擎：
- **NUMA 感知的 pinned pool 切分**：把 KV pool 按 socket 拆开，每一片只通过与其内存同 socket 的 GPU 链路读取，从而同时用上两个 socket 的 DRAM 且不跨 inter-socket fabric。
- **socket-local 路径分配**：reload 被拆到空闲 GPU 的链路上，但每片的来源必须与承载它的链路同 socket；这是纯 copy 接口做不到的决策。
- **方向感知的仲裁**：reload 优先于 offload，因为只有 KV 管理层既分配内存、又知道用户在等哪一笔传输。
- **实现位置**：C++/CUDA 传输库直接编进 LMCache 的 PyTorch 扩展（pybind11），不依赖 MPI/NCCL 或特权 daemon，改动落在 pinned-pool allocator、GPU connector 和 store/load 调度三处。

#### 关键结果
- 单次 reload 达到 428 GB/s，为 8 条链路理论带宽的 97%。
- 8 个 engine 按生产 trace 到达时间回放多轮会话时，reload 请求的中位 TTFT 相比 direct 传输降低 4.3–4.4x，相比忽略放置的多路径中继降低 1.48–1.86x；负载越高差距越大（中位数到 90 分位）。
- 同一套机制把按需加载模型权重的 cold-start TTFT 降低 6.2–6.7x。
- 实验平台：8-GPU B300、vLLM + LMCache、Gemma-3-27B FP8、FlashInfer，会话长度取自 LongMemEval，到达时间取自生产 trace，单次运行 15 分钟。

#### 为什么值得你关注
这是把「KV cache 分层存储」从容量问题重新定义为内存拓扑与调度问题的做法：在 PCIe 链路带宽长期跟不上算力的前提下，多路径中继的天花板其实由 NUMA 放置决定，而这一点在现有 relay 系统里被忽略了。对做推理系统的团队，它给出一个低成本可迁移的结论——不需要新硬件或特权组件，只要在 KV 管理层同时掌握分配位置和传输优先级，就能把已有链路吃满；同一机制顺带覆盖模型冷启动加载，说明 host→GPU 这条路径上的调度是共用的优化面。

#### 局限与疑点
- 评测集中在单一平台（8-GPU B300 节点）和单一模型（Gemma-3-27B），NUMA 切分收益高度依赖双 socket、每 socket 多链路的机器拓扑，在单 socket 或链路数少的节点上收益可能消失。
- 对比基线中的 Multipath 是作者自己实现的 TurboBus 替身（NUMA-oblivious pool + 一次只放一个大传输），并非原系统实测；摘要也承认 TurboBus 自身只池化本地链路时在该节点只能到 4 条路径的水平，因此 1.48–1.86x 的增益有多少来自「NUMA 放置」、多少来自「仲裁优先级」，摘要未做拆分。
- 会话与到达时间来自 trace 回放而非真实线上流量，且通过调整到达速率把 engine 利用率维持在约某水平，高负载区间的结论对速率设定敏感；摘要未给出与 DeepPlan/MMA 等已有 relay 的直接对比数据。

**入选理由**：命中方向：LLM 推理与服务(64%)、Agent / 工具调用(44%)；摘要含 11 处量化结果

### 2. [Beyond Token Balance: Chasing the Drifting Optimum of Expert Placement in MoE Serving](https://arxiv.org/abs/2612.37069v1)
`2612.37069` · cs.DC、cs.AR

**综合 0.79**（规则 0.62 / LLM 0.88） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 1.00 · 清晰度 0.80

> 指出token均衡误判MoE专家放置，提出延迟评估与在线漂移跟踪，落地vLLM

#### 一句话
实测发现 token 均衡无法预测 MoE expert placement 的真实延迟，提出延迟评估器加多时间尺度漂移跟踪的在线 placement 系统。

#### 要解决的问题
生产系统调 expert placement 时，默认用最近窗口的 per-rank token 数均衡度来选方案，隐含假设「token 最均衡 = 执行最快」。作者在真实硬件上测出这个假设不成立：最快的 placement 往往远不如最均衡的候选均衡。原因是延迟由计算与通信在目标平台上的交互决定——fused kernel 的 tile/wave 粒度、A2A 的流量分布与链路争用，都不由 token 数决定；而且负载在 token、request、semantic 三个时间尺度上持续漂移，静态选好的 placement 会迅速过时。

#### 方法核心
把 expert placement 从「一次性均衡优化」重新定义为「在线跟踪问题」，分三层：
- **延迟评估器 + 优化器**：不靠 token 计数，而是估计候选 placement 在给定 MoE workload 上诱导的实际延迟，再由该评估器引导搜索低延迟 placement。评估器需建模 fused FFN 的 tile 取整与 wave 溢出（同一 token 总量在 rank 内均匀/偏斜/集中分布可产生 8–16 个 tile、48% 延迟差），以及 A2A 的流量矩阵与链路争用。
- **三时间尺度漂移处理**：token 级漂移靠运行时吸收，request 级漂移靠跟踪（相邻 step 的负载指纹相似、随 decoding 逐渐发散），semantic 级漂移靠提前预判，并据此主动调度 incoming request。
- **落地**：实现在 vLLM 中，平台 profile 用单卡 microbenchmark 一次性标定。

#### 关键结果
在 8xA100 SXM、8xRTX 3090 和一颗 waferscale chip 上，相对 vLLM EPLB 的 token-balanced placement，端到端延迟分别降低 18.0%、43.4%、22.2%。测试模型包括 Qwen3-30B、Qwen3-235B、Hunyuan-3、DeepSeek-V4-Flash、DeepSeek-V3/R1，workload 为从 WildChat prompt 采集的 routing trace。摘要未给出吞吐、显存或 reconfiguration 开销的量化结果。

#### 为什么值得你关注
这是对 MoE serving 里一个被广泛默认的启发式（token balance）的直接证伪，且证据来自真实硬件而非仿真——对做 EP 调度、expert migration/replication 的团队，意味着 placement 目标函数本身需要换成延迟感知的，而不是在 token 均衡上继续加约束。三时间尺度漂移的划分也给出了一个可复用的工程框架：哪些变化该在 kernel 内吸收、哪些该在 batch 调度层跟踪、哪些该提前预测。waferscale 上的 22.2% 说明方法不绑定 NVLink 拓扑，对 PCIe 这类弱互联场景收益更大（43.4%），可迁移性值得关注。

#### 局限与疑点
- **基线单一**：只对比了 vLLM EPLB 的 token-balanced placement，未与同样考虑拓扑/通信量/重配置成本的工作（摘要提到的 Go & Mahajan、Tang et al. 等）对比，无法判断增益中有多少来自「延迟评估」本身、多少来自「在线跟踪」。
- **评估器精度未量化**：摘要只说评估器「估计」延迟，没有给出估计值与实测值的误差，而整个优化器都依赖这个估计；若误差大，低延迟 placement 的搜索可能失效。
- **开销与稳定性缺失**：placement 在线重排本身有迁移/重配置成本，摘要未报告重排频率、重排开销占比，也未说明在负载剧烈抖动时是否会出现 placement 震荡；waferscale 平台的细节（规模、互联）在摘要中也未交代，该数字的可复现性存疑。

**入选理由**：命中方向：LLM 推理与服务(60%)、新模型结构 / 新算法(60%)；有开源实现：myonie-git/moeving；摘要含 3 处量化结果

### 3. [ORBIT: Exact Symmetry Reduction for Distributed Training Simulation](https://arxiv.org/abs/2612.36121v1)
`2612.36121` · cs.DC、cs.AR

**综合 0.77**（规则 0.35 / LLM 1.00） · 相关性 1.00 · 新颖性 1.00 · 严谨性 1.00 · 影响力 1.00 · 清晰度 1.00

> 分布式训练模拟器对称性约简，Lean形式化验证，92倍加速

#### 一句话
ORBIT 用可证明的 rank 对称性约简分布式训练模拟，在 ASTRA-sim 2.0 上精确复现全量运行结果。

#### 要解决的问题
message-level 模拟器（如 ASTRA-sim 2.0）为每个 rank 重放一条 trace，成本随集群规模线性增长；8,192 rank 的设计一次 trace 生成加模拟就要 6 分钟以上、1.3 GB 内存，而设计空间探索要对每个设计重复这一过程。多数 rank 执行相同程序，但模拟器不能像 Maya 那样简单删掉 rank：rank 何时推进取决于消息到达时间，而消息延迟取决于 rank 在网络中的放置位置，同一程序在不同拓扑上会漂移失步。作者给出的证据是：128 rank、两层 pipeline 的作业在 21 个 torus 上，naive 约简（每 stage 只留一个 rank）在 13 个拓扑上把 job completion time 高估 22.5%–82.0%。

#### 方法核心
- **对称性判据**：在模拟前搜索 rank 的置换，要求它把每个 rank 的程序映射到其像的程序、把每条消息映射到延迟相同的消息；被映射到同一集合的 rank 只保留一个。
- **receive 合成**：被保留的 rank 仍要等待被省略 rank 的消息，ORBIT 从保留 rank 的时序反推出这些 receive 的到达时间，而不是假设它们与保留 rank 同步。
- **两个精确性条件**：对称性必须保持程序、collective 阶段与消息延迟；且保留 rank 不得与被省略 rank 交换 pipeline 消息（A5）。摘要与正文都强调这两条缺一不可——正文给出反例：32 节点 switch 上保留 rank 0 却省略其 pipeline peer，rank 0 提前 50.2% 结束。
- **形式化保证**：定理在 Lean 4 中对模拟器的形式模型机械化验证，前提是消息延迟不依赖流量、模拟器对所有 rank 一视同仁。
- **工程改动**：扩展 ASTRA-sim 2.0 加入 receive 合成与 rank-local 的同时事件排序（原版按 rank 编号打破平局，会破坏对称性）；关闭约简时所有 finish time 与原版一致。

#### 关键结果
- 精确性：664 组对比全部与全量运行一致（覆盖 torus、switch 及 ASTRA-sim 2.0 论文中的多维网络，三种 collective 算法，32–32,768 rank，保留 1–4,096 rank）；其中 187 组 ORBIT 每 stage 保留多于一个 rank，naive 约简在这 187 组全部出错，2048² torus 上 job completion time 偏差最高达 6,722%。
- 成本：默认规则下 468 个 4,096 rank 设计，trace 生成加模拟总时间减少 92 倍，内存中位数减少 72.8 倍。
- 单点数据（Table II，AMD EPYC 9334）：8,192 rank 保留 2 个，379.55 s → 4.59 s（83×），1,286 MB → 137 MB；但 sum-of-hops 规则下 4,096 rank 保留 256 个只有 3.40×，1,024 rank 保留 1,024 个时为 0.89×（反而变慢）。

#### 为什么值得你关注
对做集群设计空间探索的人，这是把「模拟成本随 rank 数增长」这一瓶颈直接砍掉一个量级的办法，且带 Lean 4 机械化证明，比启发式约简更可依赖。更值得注意的是它暴露的陷阱：naive 的「每 stage 留一个 rank」在多数拓扑上就是错的，说明此前基于此类约简的模拟结论需要重新审视。方法本身依赖「延迟与流量无关」的解析后端，因此目前只适用于 congestion-unaware 场景。

#### 局限与疑点
- **只覆盖无拥塞解析后端**：所有实验都在 ASTRA-sim 2.0 的 congestion-unaware analytical backend 上，作者明确把 link queue 与拥塞留作后续工作；真实网络中的排队延迟会破坏「延迟不依赖流量」这一前提，结论不能直接迁移到带拥塞的模拟。
- **加速比高度依赖对称性是否成立**：Table II 显示保留 rank 数从 2 到 1,024 时加速比从 83× 掉到 0.89×，即拓扑/并行配置一旦破坏对称性，ORBIT 反而有开销；摘要中的 92× 是默认规则下 468 个设计的总体数字，不能当作通用预期。
- **对称性搜索范围有限**：正文说「在少数候选中寻找对称性」，候选如何生成、搜索失败时的回退行为、以及 664 组对比的拓扑/配置分布是否代表真实设计空间，摘要与节选均未说明；此外精确性验证只针对 STAGE 生成的 trace，其他 trace 来源未验证。

**入选理由**：命中方向：LLM 训练系统(60%)、Agent / 工具调用(16%)

### 4. [AttuneKV: Receiver-Aware KV-Cache Handoff for Efficient Multi-Agent Inference](https://arxiv.org/abs/2612.37607v1)
`2612.37607` · cs.AI、cs.CL

**综合 0.75**（规则 0.59 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 多智能体KV交接中按接收方重算与保留决策，TTFT与显存双降

#### 一句话
用接收方一个已有后缀 token 的注意力信号，同时决定哪些消息位置重算、哪些 KV 保留。

#### 要解决的问题
多 agent 共享同一模型时，发送方的 KV cache 可以传给接收方以避免重复 prefill，但 KV 是上下文相关的，直接导入会改变接收方预测。现有方法（CacheBlend、RelayCaching）在「找出该重算哪些 token」这一步本身就要处理大量消息位置，长消息下识别开销抵消了稀疏重算的收益；KVCOMM 则靠持久 KV reference pool 做修正，内存随 agent 对数增长。

#### 方法核心
- 只前向接收方 prompt 中紧跟消息之后的第一个已有 suffix token（如 `<|eot_id|>`），不做任何重算，用它产生的注意力读出作为唯一信号源。
- 该 token 的 layerwise attention 权重分布用于给消息位置排序，决定重算优先级；移除某个 entry 引起的 attention-output 变化用于排序，决定哪些传输 KV 值得留在显存。
- 两个决策共享同一次观测，因此不需要把消息位置前向一遍来做选择，也不需要维护持久 KV 参考池。
- 重算率与保留比例是两个可调 operating point，摘要中未给出具体取值。

#### 关键结果
12,288 incoming tokens 下：TTFT 相对 dense prefill 加速 2.92x，相对 RelayCaching 1.45x，相对 CacheBlend 1.12x；KV-handoff 内存相对 dense prefill / CacheBlend / RelayCaching 降低 2.0x（0.75 vs 1.50 GiB message KV），并避免 KVCOMM 约 24 GiB 的持久 anchor pool。约 10K token 长消息负载上准确率 76.95% vs dense prefill 77.10%；跨数学、广域知识、代码生成，相对 dense prefill 最大下降 3.56 pp。消融：去掉策略选择的重算后 GSM8K 从 82.9% 掉到 24.9%、MMLU 从 73.9% 掉到 36.6%，HumanEval 仅 84.1%→83.5%；保留全部消息行则 GSM8K 83.7%、MMLU 74.5%、HumanEval 83.5%。

#### 为什么值得你关注
这是把「KV 复用」从纯内存/带宽问题推进到「接收方侧资源分配」问题的工作：重算预算和显存预算由同一个廉价信号联合决定，且信号来自本来就要算的 suffix token，边际成本接近零。对多 agent 推理服务来说，省掉的是识别开销和持久池显存，直接对应可并发的 agent 数与可承载的上下文长度；方法本身不依赖特定模型结构，迁移到其他共享权重的 agent 编排框架成本较低。

#### 局限与疑点
- 消融显示 HumanEval 对重算策略几乎不敏感（84.1 vs 83.5），而 GSM8K/MMLU 掉幅巨大，说明该信号的有效性高度依赖任务类型，代码类负载上收益来源可能主要是 retention 而非 recomputation，摘要未解释这一差异。
- 评测集中在 Llama-3.1-Instruct / Qwen2.5-Instruct 的 chat template 上，方法依赖「消息后存在一个已有 suffix token」这一格式假设，对无固定模板或消息位于 prompt 末尾的场景适用性未验证。
- 对比基线中 CacheBlend、RelayCaching 的加速比（1.12x / 1.45x）在 12,288 token 这一单点给出，缺少随消息长度变化的曲线，无法判断优势区间；且未报告与 Direct Reuse 的精度差距，难以量化「不做重算」到底损失多少。

**入选理由**：命中方向：Agent / 工具调用(100%)、LLM 推理与服务(60%)；有开源实现：hungchun0201/attunekv-release；已被 ICLR 接收；摘要含 7 处量化结果

### 5. [MAGOS: An Autonomous Megakernel Agent for Jointly Optimizing Task Graphs, Operators, and Schedules](https://arxiv.org/abs/2612.36795v1)
`2612.36795` · cs.DC、cs.AI

**综合 0.74**（规则 0.56 / LLM 0.84） · 相关性 1.00 · 新颖性 0.80 · 严谨性 0.80 · 影响力 0.80 · 清晰度 0.80

> 用LLM智能体联合优化megakernel任务图、算子与调度，解码提速

#### 一句话
MAGOS 用自主 agent 联合优化 megakernel 的任务图、算子实现与 worker 调度，在三种 GPU 上加速 decode。

#### 要解决的问题
megakernel 把整个计算放进一个 persistent kernel 以消除 launch 间隙，但任务边界或算子发布输出的时机一变，原有调度就会让 worker 空等、带宽利用率下降。现有做法（如 MPK）能自动生成任务图，却缺少「worker 为什么在等、该改哪里」的诊断与迭代手段。

#### 方法核心
- 起点是常规实现，agent 在可编辑的 megakernel 模板上做修改，而非从零生成。
- 诊断工具链：用 SM idle-time 估计器定位空闲，用 warp-level trace 把等待追溯到具体任务内的 stall 位置，并通过共享 task ID 把诊断与代码对应起来。
- 三类编辑联合进行：任务图（切分/依赖粒度）、算子实现（如发布 counter 的时机）、worker 调度（队列顺序）；调度搜索复用同一份已编译算子，只变任务代价与队列。
- 闭环：agent 依据诊断提出修改 → 与 reference 比对输出正确性 → 在 GPU 上实测计时，再决定下一步。

#### 关键结果
在三种 GPU 架构、60 组配置下，相对调优后的 vLLM 与 SGLang 中较快者取得 1.02×–1.45× 的 decode-step 加速，内存带宽利用率绝对提升 1.9%–23.6%。结论部分提到相对 MPK 也有加速，但正文节选中该数值缺失。

#### 为什么值得你关注
decode 阶段小 batch 下瓶颈常在权重与 KV cache 的读取，megakernel 是压榨带宽利用率的一条现实路径；MAGOS 把「性能诊断 → 代码编辑 → 正确性校验 → 实测」做成 agent 闭环，意味着这类手工调优的 persistent kernel 有望自动化，且调度搜索复用同一 binary，迭代成本低。对推理引擎而言，这是把 kernel 级优化纳入可迁移工作流的尝试。

#### 局限与疑点
- 摘要只报告 decode-step 加速与带宽利用率，未给出 prefill、端到端吞吐或延迟分布；60 组配置的具体模型/上下文/batch 组合在节选中不完整。
- 对比基线是「各自最快测试配置」的 vLLM/SGLang，但 MAGOS 的搜索本身消耗多少 agent 时间与 GPU 时间未在摘要中量化，实际部署的调优成本不明。
- 与 MPK、AutoMegaKernel、ForgeMegakernel、Argus 等已有 agent/自动 megakernel 工作的差异，摘要只强调「联合优化三类对象 + warp 级 stall 定位」，缺少消融证据说明各组件贡献。

**入选理由**：命中方向：内核 / 编译 / 硬件(64%)、Agent / 工具调用(60%)；有开源实现：AgibotTech/MAGOS

## 也值得关注

- **[0.73] [Supernova: Scaling Vector Search Evaluation to 10 Billion Vectors](https://arxiv.org/abs/2612.37646v1)** — 10B向量检索基准与分布式工具，工程价值高、可复现性强
- **[0.72] [FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning](https://arxiv.org/abs/2612.36461v1)** — 后训练+草稿模型+双卡megakernel，VLM策略延迟降14倍
- **[0.72] [DiffuMamba-H-8B: Efficient Diffusion Language Modeling with a Hybrid State-Space Backbone](https://arxiv.org/abs/2612.36106v1)** — 混合SSM-注意力块扩散模型，实现精确缓存与高吞吐，工程价值高
- **[0.71] [When Does Waiting Save Energy in Interactive LLM Serving?](https://arxiv.org/abs/2612.36686v1)** — LLM服务中等待换能耗的调度分析，实验扎实、结论有反直觉价值
- **[0.71] [CoverPipe: A New Communication Protocol for Low-Bandwidth Pipeline Parallelism](https://arxiv.org/abs/2612.36109v1)** — 低带宽流水线并行的自适应稀疏通信协议，理论加实验完整
- **[0.70] [SAGER: Fine-Grained and Dynamic GPU Scheduling for SLM-Agent Serving](https://arxiv.org/abs/2612.36498v1)** — SLM智能体服务细粒度GPU分区与调度，延迟最高降44.9倍
- **[0.70] [Firefly: Multiplier-Free Spiking State-Space Models for Bit-Exact Parallel On-Device Deployment](https://arxiv.org/abs/2612.36394v1)** — 无乘法脉冲SSM在神经形态芯片上比特精确部署，硬件落地扎实
- **[0.69] [AquaPIC: Boosting On-device LLM Quantization via Prefetching Input-wise Compensation](https://arxiv.org/abs/2612.36316v1)** — 输入分区低秩补偿+预取，2bit量化精度提升6.8点仅2.3%延迟
- **[0.69] [FP32 In, 1e-10 Out: Conjugate Gradients on a Wafer](https://arxiv.org/abs/2612.37149v1)** — 晶圆级CG求解器实测对比GPU，setup成本与收益边界分析扎实
- **[0.68] [CIPS: Correct-Incorrect Prefix Score as a Baseline for RL with Verifiable Rewards](https://arxiv.org/abs/2612.36549v1)** — 用错误答案似然做前缀基线，免额外rollout且省25%训练时间
- **[0.68] [Lightspeed: Trustworthy Feedback for Agentic Improvement Loops, Tested on CUDA Kernel Optimization](https://arxiv.org/abs/2612.37458v1)** — 智能体CUDA内核优化，把评估器纳入设计，防反馈失真，2.14x加速
- **[0.66] [Duet-SpMM: Co-Designing Sparse Formats and Hierarchical Workload Partitioning for NPUs](https://arxiv.org/abs/2612.37080v1)** — NPU双引擎SpMM格式与分层划分协同设计，636矩阵实测

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [Sluice: Scheduling Host Memory for KV-Cache Reloads on Multi-GPU Nodes](https://arxiv.org/abs/2612.36934v1) | 1.00 | 0.80 | 1.00 | 1.00 | 1.00 | **0.80** |
| 2 | [Beyond Token Balance: Chasing the Drifting Optimum of Expert Placement in MoE Serving](https://arxiv.org/abs/2612.37069v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.79** |
| 3 | [ORBIT: Exact Symmetry Reduction for Distributed Training Simulation](https://arxiv.org/abs/2612.36121v1) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | **0.77** |
| 4 | [AttuneKV: Receiver-Aware KV-Cache Handoff for Efficient Multi-Agent Inference](https://arxiv.org/abs/2612.37607v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.75** |
| 5 | [MAGOS: An Autonomous Megakernel Agent for Jointly Optimizing Task Graphs, Operators, and Schedules](https://arxiv.org/abs/2612.36795v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.74** |
| 6 | [Supernova: Scaling Vector Search Evaluation to 10 Billion Vectors](https://arxiv.org/abs/2612.37646v1) | 0.80 | 0.80 | 1.00 | 0.80 | 1.00 | **0.73** |
| 7 | [FlashRobo: Your VLM is a Robot Policy via Real-Time Reasoning](https://arxiv.org/abs/2612.36461v1) | 1.00 | 0.80 | 0.80 | 1.00 | 0.80 | **0.72** |
| 8 | [DiffuMamba-H-8B: Efficient Diffusion Language Modeling with a Hybrid State-Space Backbone](https://arxiv.org/abs/2612.36106v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.72** |
| 9 | [When Does Waiting Save Energy in Interactive LLM Serving?](https://arxiv.org/abs/2612.36686v1) | 1.00 | 0.80 | 1.00 | 0.80 | 0.80 | **0.71** |
| 10 | [CoverPipe: A New Communication Protocol for Low-Bandwidth Pipeline Parallelism](https://arxiv.org/abs/2612.36109v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.71** |
| 11 | [SAGER: Fine-Grained and Dynamic GPU Scheduling for SLM-Agent Serving](https://arxiv.org/abs/2612.36498v1) | 1.00 | 0.60 | 0.80 | 0.80 | 0.80 | **0.70** |
| 12 | [Firefly: Multiplier-Free Spiking State-Space Models for Bit-Exact Parallel On-Device Deployment](https://arxiv.org/abs/2612.36394v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.70** |
| 13 | [AquaPIC: Boosting On-device LLM Quantization via Prefetching Input-wise Compensation](https://arxiv.org/abs/2612.36316v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.69** |
| 14 | [FP32 In, 1e-10 Out: Conjugate Gradients on a Wafer](https://arxiv.org/abs/2612.37149v1) | 0.80 | 0.80 | 1.00 | 0.80 | 1.00 | **0.69** |
| 15 | [CIPS: Correct-Incorrect Prefix Score as a Baseline for RL with Verifiable Rewards](https://arxiv.org/abs/2612.36549v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 16 | [Lightspeed: Trustworthy Feedback for Agentic Improvement Loops, Tested on CUDA Kernel Optimization](https://arxiv.org/abs/2612.37458v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.68** |
| 17 | [Duet-SpMM: Co-Designing Sparse Formats and Hierarchical Workload Partitioning for NPUs](https://arxiv.org/abs/2612.37080v1) | 1.00 | 0.80 | 0.80 | 0.80 | 0.80 | **0.66** |
| 18 | [End-to-End Scaling Ladders via Item-Response Scaling Laws](https://arxiv.org/abs/2612.36051v1) | 0.60 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 19 | [Agentic Optimization for Hardware-Aware Large Language Model Compression](https://arxiv.org/abs/2612.36110v1) | 0.80 | 0.60 | 0.80 | 0.60 | 0.80 | **0.65** |
| 20 | [KV Revisit --- Write Less, Reuse More on Multi-User Ascend Appliances](https://arxiv.org/abs/2612.36911v1) | 1.00 | 0.60 | 0.80 | 0.80 | 0.80 | **0.65** |
| 21 | [CausalCache: Aligning Computation with Action in Diffusion Policies](https://arxiv.org/abs/2612.36088v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 22 | [ReSyst: Model-Agnostic Systematic Coded Inference with Generalized Reed-Solomon Decoding](https://arxiv.org/abs/2612.37644v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.65** |
| 23 | [ADIS-Law: Unified Scaling Laws for Annealing-Phase Domain Injection in Large Language Models](https://arxiv.org/abs/2612.36285v1) | 0.80 | 0.80 | 0.80 | 0.80 | 0.80 | **0.64** |
| 24 | [SwarmZoo: A Diagnostic Benchmark for Multi-Agent HPC Job Scheduling](https://arxiv.org/abs/2612.36191v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.62** |
| 25 | [DepthQuant: Depth Error Propagation for Mixed-Precision Bit Allocation](https://arxiv.org/abs/2612.36908v1) | 0.80 | 0.60 | 0.80 | 0.80 | 0.80 | **0.62** |
| 26 | [Focal Credit Assignment for Ultra Long-Horizon Agentic Reinforcement Learning](https://arxiv.org/abs/2612.37570v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.62** |
| 27 | [OmniZPD: Token Compression via Policy Optimization and Self-Distillation for Omni-Modal Reasoning](https://arxiv.org/abs/2612.36580v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.61** |
| 28 | [BeliefGraph: Query-Independent Conflict Detection and Resolution for Long-Term Agent Memory](https://arxiv.org/abs/2612.36217v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.60** |
| 29 | [InsightLeak: Shared Reasoning Traces Reveal Private Tasks in Multi-Agent Federation](https://arxiv.org/abs/2612.36803v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.60** |
| 30 | [HI-OPD: Hindsight-Informed On-Policy Distillation for Long-Horizon LLM Agent](https://arxiv.org/abs/2612.37194v1) | 0.80 | 0.60 | 0.60 | 0.60 | 0.80 | **0.60** |
| 31 | [SplatAdam: Zero-Drift Sparse Optimization for Large-Scale Gaussian Splatting](https://arxiv.org/abs/2612.37051v1) | 0.60 | 0.80 | 0.80 | 0.60 | 0.80 | **0.59** |
| 32 | [LatentTrack: Structured Latent Reasoning for Embodied Visual Tracking](https://arxiv.org/abs/2612.37273v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.59** |
| 33 | [MAG: Unifying Retrieval, Reranking, and Search Planning through Shared Parameters](https://arxiv.org/abs/2612.37124v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.57** |
| 34 | [Perturbed Visual Keys and Values as a Contrastive Reference for Multi-Image Reasoning](https://arxiv.org/abs/2612.36105v1) | 0.60 | 0.60 | 0.80 | 0.60 | 0.80 | **0.57** |
| 35 | [Towards Lightweight Federated Distillation via Post-Hoc Out-of-Distribution Detection](https://arxiv.org/abs/2612.37660v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.54** |
| 36 | [RayCode: Thinking with Rays for Zero-Shot Spatial Reasoning](https://arxiv.org/abs/2612.37097v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.80 | **0.53** |
| 37 | [ProcEvo: Self-Evolving Multi-Agent Orchestration via Process-Guided Attribution](https://arxiv.org/abs/2612.36225v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.53** |
| 38 | [Minecraft-CoT: Rethinking Reasoning Supervision for Embodied Agents](https://arxiv.org/abs/2612.36183v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.53** |
| 39 | [Learning What to Remember: Dedicated Memory Writers for Long-Term AI Agents](https://arxiv.org/abs/2612.37536v1) | 0.60 | 0.60 | 0.60 | 0.60 | 0.60 | **0.52** |
| 40 | [Intent2Query: From Natural Language Intent to Executable Spatiotemporal Queries for Multi-Agent Trajectory Retrieval](https://arxiv.org/abs/2612.36222v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.52** |
| 41 | [Ambiguity Is Not Difficulty: Benchmarking Ambiguous Natural-Language-to-LTL Translation](https://arxiv.org/abs/2612.36541v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.52** |
| 42 | [Bias-Optimal Neural Universal Search With Large Language Models](https://arxiv.org/abs/2612.37003v1) | 0.60 | 0.80 | 0.40 | 0.60 | 0.60 | **0.52** |
| 43 | [BandRank: Interval-Anchored ListMLE for Threshold-Transferable Pointwise Reranking](https://arxiv.org/abs/2612.36574v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 44 | [BioSerenity-H1: Pretraining EEG Foundation Models with Entropy-Based Deep Clustering](https://arxiv.org/abs/2612.37439v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.80 | **0.51** |
| 45 | [Social Deduction Games for LLM Social Skills Improvement](https://arxiv.org/abs/2612.36107v1) | 0.60 | 0.60 | 0.60 | 0.40 | 0.80 | **0.51** |
| 46 | [Removing Shortcuts Is Not Enough: Auditing Graph Reasoning](https://arxiv.org/abs/2612.36721v1) | 0.40 | 0.60 | 0.80 | 0.40 | 0.60 | **0.50** |
| 47 | [FARM: Cost-Effective Compiler Bug Detection via Agentic Reasoning and CPU Co-Allocation](https://arxiv.org/abs/2612.37731v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.60 | **0.50** |
| 48 | [Are You an Agent? MAC-Layer Detection of LLM-Agent Traffic with O-RAN dApps](https://arxiv.org/abs/2612.36490v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.50** |
| 49 | [Experts, Generalists, or Distillation? Reinforcement Learning Post-Training Recipes for Planning](https://arxiv.org/abs/2612.36734v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.49** |
| 50 | [Keep the Whole in Mind: Metacognition-guided Visual Evidence Selection for Edge--Cloud Inference](https://arxiv.org/abs/2612.37344v1) | 0.60 | 0.60 | 0.40 | 0.40 | 0.60 | **0.49** |
| 51 | [UniColorEdit: Unified Image Color Editing with Task-Routed Experts and Color-Aware Policy Optimization](https://arxiv.org/abs/2612.36704v1) | 0.40 | 0.60 | 0.60 | 0.40 | 0.80 | **0.48** |
| 52 | [WorkX: A Privacy-first and Cost-efficient AI Assistant](https://arxiv.org/abs/2612.36899v1) | 0.60 | 0.40 | 0.40 | 0.40 | 0.60 | **0.48** |
| 53 | [Behavior-Aligned Causal Transformer for Real-Time Neural Population Decoding](https://arxiv.org/abs/2612.36515v1) | 0.40 | 0.40 | 0.80 | 0.40 | 0.60 | **0.45** |
| 54 | [STA: Stage-Turn-Anchor Scheduling for Knowledge Distillation in Multi-Turn Domain-Specific Dialogue](https://arxiv.org/abs/2612.36228v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.45** |
| 55 | [GubRAG: Graph-Unified Bridge for Retrieval-Augmented Generation in Process Industry Settings](https://arxiv.org/abs/2612.36676v1) | 0.40 | 0.40 | 0.60 | 0.40 | 0.60 | **0.44** |
| 56 | [Multigenerational dynamics of safety mechanism contamination in cross-border AI distillation](https://arxiv.org/abs/2612.37084v1) | 0.40 | 0.60 | 0.40 | 0.40 | 0.60 | **0.43** |
| 57 | [KokoroChat-M$^3$: A Multimodal, Multi-Session Japanese Role-Playing Counseling Dataset with Moment-Level Client Feedback](https://arxiv.org/abs/2612.37320v1) | 0.20 | 0.40 | 0.60 | 0.20 | 0.80 | **0.40** |
| 58 | [EvolveSPI: A Self-Recursive Multi-Agent Framework for Social Proactive Intelligence in Embodied Agents](https://arxiv.org/abs/2612.36417v1) | 0.40 | 0.40 | 0.40 | 0.40 | 0.60 | **0.40** |
| 59 | [Simulating Democratic Deliberation: Representing Pluralistic Preferences through Electoral Systems in Multi-Agent LLMs](https://arxiv.org/abs/2612.37618v1) | 0.20 | 0.40 | 0.60 | 0.20 | 0.60 | **0.38** |
| 60 | [Mi:dm K 3.0 Pro: From Intelligence to Action - Efficient AI for Korean Enterprises](https://arxiv.org/abs/2612.37199v1) | 0.40 | 0.20 | 0.20 | 0.40 | 0.40 | **0.34** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

本次生成 LLM 用量：13 次调用 · 输入 35255 tokens · 输出 7637 tokens · 缓存命中 0 次。

自检：`python -m paper_radar digest --day 2026-12-22` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
