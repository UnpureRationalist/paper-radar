# 2026-12-10 · 论文雷达

> 候选 248 篇 · 评分 248 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.DB, cs.OS · 模型：heuristic · 生成于 2026-12-19 15:43

## 今日重点

### 1. [FleetRSI: Scaling Recursive Self-Improvement for LLM Serving via Agent-GPU Disaggregation](https://arxiv.org/abs/2612.16214v1)
`2612.16214` · cs.DC

**综合 0.69**（规则 0.69） · 相关性 1.00 · 新颖性 0.32 · 严谨性 0.52 · 影响力 0.30 · 清晰度 0.73

> Recursive self-improvement (RSI) enables LLM agents to automatically o…

#### 要解决的问题
However, existing RSI frameworks fail to scale this optimization: serial loops advance one round at a time, statically bound parallel agents leave GPUs idle during LLM decision bubbles, and stateless accelerator pools trigger frequent engine restarts across heterogeneous serving configurations.…

#### 方法核心
- We present FleetRSI, the first disaggregated RSI system that separates agent exploration from GPU execution to achieve two-sided scaling across both agent concurrency and GPU capacity.

#### 关键结果
- Evaluated on production LLM serving workloads scaling up to 128 agents and 64 GPUs, FleetRSI sustains up to 86% GPU pool occupancy, scales verified evaluation throughput by up to 55x, and reaches target serving throughput 1.58x faster than statically bound mul…

#### 为什么值得你关注
命中方向：LLM 推理与服务(100%)、Agent / 工具调用(60%)；摘要含 5 处量化结果

#### 局限与疑点
- 以上为规则抽取（未配置 LLM），未做语义核对；关键结论请以原文为准。

**入选理由**：命中方向：LLM 推理与服务(100%)、Agent / 工具调用(60%)；摘要含 5 处量化结果

### 2. [From Vibe-Coding to Verified-Coding: A Case Study in Human-Architected, AI-Assisted, Human-Audited Verification of MoE-Inference Support in nano-vLLM](https://arxiv.org/abs/2612.16993v1)
`2612.16993` · cs.AI、cs.PF

**综合 0.67**（规则 0.67） · 相关性 1.00 · 新颖性 0.30 · 严谨性 0.56 · 影响力 0.43 · 清晰度 0.59

> AI4Code models have made "vibe-coding" routine, yet the correctness of…

#### 要解决的问题
As agents grow able to draft proofs cheaply, a division of labor emerges: a domain expert architects the system and states each subcomponent's properties, an AI agent drafts the proofs, a human expert audits them against a composition theorem, and an agent assembles the verified components end-to-end.…

#### 方法核心
- This work demonstrates an approach for using AI models to build verifiable critical-system software, such as model inference infrastructure.

#### 关键结果
- We instantiate this workflow in a brown-field case study of adding Qwen3-30B-A3B Mixture-of-Experts (MoE) inference to nano-vLLM, a pedagogical vLLM fork, which requires composing grouped-query attention (GQA), tensor (TP), expert (EP), and data (DP) paralleli…
- (3) An agent-composed integration: given the components and their contracts, a coding agent builds the end-to-end nano-vLLM model, matching vLLM's GSM8K accuracy.
- The certified-equivalent variants yield up to 1.43x end-to-end speedup (1.24x from the fused kernel, 1.15x from the single all-reduce), while production vLLM's hand-tuned kernels remain 1.5-2.6x faster at matched accuracy.

#### 为什么值得你关注
命中方向：LLM 推理与服务(88%)、新模型结构 / 新算法(60%)；已被 NeurIPS 接收

#### 局限与疑点
- 以上为规则抽取（未配置 LLM），未做语义核对；关键结论请以原文为准。

**入选理由**：命中方向：LLM 推理与服务(88%)、新模型结构 / 新算法(60%)；已被 NeurIPS 接收；摘要含 7 处量化结果

### 3. [Alcor: CPU-Assisted Hot-Expert Load Balancing for Distributed MoE Inference](https://arxiv.org/abs/2612.16088v1)
`2612.16088` · cs.DC

**综合 0.65**（规则 0.65） · 相关性 1.00 · 新颖性 0.30 · 严谨性 0.49 · 影响力 0.15 · 清晰度 0.73

> Mixture-of-Experts (MoE) inference under expert parallelism (EP) suffe…

#### 要解决的问题
Existing expert-parallel load balancing (EPLB) mitigates this imbalance by replicating hot experts, but replication can increase active expert groups and associated weight reads while consuming scarce HBM. We present Alcor, a CPU-assisted hot-expert offloading system for EP MoE decoding.

#### 方法核心
- We present Alcor, a CPU-assisted hot-expert offloading system for EP MoE decoding.

#### 关键结果
- We evaluate Alcor on up to 32 GPUs.
- With 1K-token inputs and outputs, it improves per-GPU throughput by 4.2-13.7% across 8-32 GPUs.
- CPU offloading handles 5.77-8.89% of routed branches while reducing the busiest rank's routed-branch load by 12.4-20.3%.

#### 为什么值得你关注
命中方向：LLM 推理与服务(60%)、新模型结构 / 新算法(60%)；摘要含 6 处量化结果

#### 局限与疑点
- 以上为规则抽取（未配置 LLM），未做语义核对；关键结论请以原文为准。

**入选理由**：命中方向：LLM 推理与服务(60%)、新模型结构 / 新算法(60%)；摘要含 6 处量化结果

### 4. [Dual-Column Tensor Parallelism for MoE Inference](https://arxiv.org/abs/2612.16928v1)
`2612.16928` · cs.DC

**综合 0.64**（规则 0.64） · 相关性 1.00 · 新颖性 0.34 · 严谨性 0.34 · 影响力 0.20 · 清晰度 0.73

> Mixture-of-experts (MoE) layers account for a substantial fraction of…

#### 要解决的问题
Existing deployments typically partition MoE weights using either tensor parallelism (TP) for small batches or expert parallelism (EP) for larger batches, each trading off GEMM efficiency, load balance, or communication overlap. We present DualCol TP, a tensor-parallel layout that partitions both the up- and down-projections along their output (column) dimensions.

#### 方法核心
- We present DualCol TP, a tensor-parallel layout that partitions both the up- and down-projections along their output (column) dimensions.

#### 关键结果
- Under the HY4 inference configuration with FP4 weights and activations, DualCol TP performs strongly across batch sizes in decode, running the MoE layer up to 1.4x faster than a reference EP implementation and up to 2.0x faster than classic TP, yielding up to…

#### 为什么值得你关注
命中方向：LLM 训练系统(76%)、LLM 推理与服务(76%)；摘要含 3 处量化结果

#### 局限与疑点
- 以上为规则抽取（未配置 LLM），未做语义核对；关键结论请以原文为准。

**入选理由**：命中方向：LLM 训练系统(76%)、LLM 推理与服务(76%)；摘要含 3 处量化结果

### 5. [FuseFlow: Mega Kernel system for General and Efficient Computation and Communication Overlapping](https://arxiv.org/abs/2612.16414v1)
`2612.16414` · cs.DC

**综合 0.62**（规则 0.62） · 相关性 0.97 · 新颖性 0.33 · 严谨性 0.24 · 影响力 0.25 · 清晰度 0.73

> Tensor parallelism (TP) is widely adopted in large language model (LLM…

#### 要解决的问题
However, TP introduces communication overhead up to 20%, even with NVLink, a high-speed GPU interconnect. Existing decomposition- and fusion-based approaches typically overlap individual communication operations with adjacent general matrix multiplication (GEMM).

#### 方法核心
- To address this issue, we propose FuseFlow, a general and efficient mega kernel for both dense and MoE models that jointly fuses GEMM, communication, and normalization.

#### 关键结果
- However, TP introduces communication overhead up to 20%, even with NVLink, a high-speed GPU interconnect.

#### 为什么值得你关注
命中方向：LLM 训练系统(60%)、LLM 推理与服务(32%)

#### 局限与疑点
- 以上为规则抽取（未配置 LLM），未做语义核对；关键结论请以原文为准。

**入选理由**：命中方向：LLM 训练系统(60%)、LLM 推理与服务(32%)

## 也值得关注

- **[0.61] [CoRoll: Fast and Memory-Efficient Mixed-Version Rollout for Asynchronous RL Post-Training](https://arxiv.org/abs/2612.16393v1)** — Reinforcement learning (RL) post-training alternates between generatin…
- **[0.60] [Edro: Microsecond-Scale Memory Bandwidth Control on Shared GPUs](https://arxiv.org/abs/2612.16178v1)** — Co-locating LLM workloads can improve GPU utilization by allowing a be…
- **[0.58] [Towards Membership Inference on the Pretraining Data of Diffusion Language Models](https://arxiv.org/abs/2612.16080v1)** — Diffusion language models (DLMs) generate text through iterative maske…
- **[0.57] [GC-ECO: Breaking the Latency Wall in Large-Scale MoE Decoding](https://arxiv.org/abs/2612.16465v1)** — Expert-parallel Mixture-of-Experts (MoE) decoding is limited by high-b…
- **[0.55] [Accurate Rounding Needn't Be Slow: FastRound for Post-Training Quantization of Vision Transformers](https://arxiv.org/abs/2612.16476v1)** — Rounding-based reconstruction methods achieve state-of-the-art accurac…
- **[0.54] [Unison: SLO-Driven Bandwidth Scheduling for Elastic LLM Serving](https://arxiv.org/abs/2612.16457v1)** — Model-as-a-Service (MaaS) platforms serve large language models (LLMs)…
- **[0.54] [Refit: Model- and Workload-Driven Reconfiguration of Cross-Vendor Clusters for Cost-Efficient LLM Serving](https://arxiv.org/abs/2612.15982v1)** — Large language model (LLM) serving increasingly runs on cross-vendor c…
- **[0.53] [Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving](https://arxiv.org/abs/2612.16206v1)** — Agentic LLM workloads send long multi-turn prompts with short outputs,…
- **[0.52] [Zero-Shot Multi-Agent Graph Reinforcement Learning for Distributed Active Voltage Control](https://arxiv.org/abs/2612.16236v1)** — Multi-agent reinforcement learning (MARL) has emerged as a promising a…
- **[0.52] [BraidKV: Bandwidth-Demand-Aware KV Cache Placement for Agentic LLM Serving](https://arxiv.org/abs/2612.16196v1)** — Agentic LLM workloads reuse long, growing contexts across many turns
- **[0.50] [When the Gain Is in the Ruler: Criteria, Sampling, and Models: Quantifying Measurement Sensitivity in Post-Training and Agent Evaluation](https://arxiv.org/abs/2612.16742v1)** — In industrial post-training, evaluation scores directly govern operati…
- **[0.49] [SwiftReboot: Fast LLM Inference Engine Restart through Fine-Grained Resource Reuse](https://arxiv.org/abs/2612.16000v1)** — Emerging workflows such as recursive self-improvement are driving incr…

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [FleetRSI: Scaling Recursive Self-Improvement for LLM Serving via Agent-GPU Disaggregation](https://arxiv.org/abs/2612.16214v1) | 1.00 | 0.32 | 0.52 | 0.30 | 0.73 | **0.69** |
| 2 | [From Vibe-Coding to Verified-Coding: A Case Study in Human-Architected, AI-Assisted, Human-Audited Verification of MoE-Inference Support in nano-vLLM](https://arxiv.org/abs/2612.16993v1) | 1.00 | 0.30 | 0.56 | 0.43 | 0.59 | **0.67** |
| 3 | [Alcor: CPU-Assisted Hot-Expert Load Balancing for Distributed MoE Inference](https://arxiv.org/abs/2612.16088v1) | 1.00 | 0.30 | 0.49 | 0.15 | 0.73 | **0.65** |
| 4 | [Dual-Column Tensor Parallelism for MoE Inference](https://arxiv.org/abs/2612.16928v1) | 1.00 | 0.34 | 0.34 | 0.20 | 0.73 | **0.64** |
| 5 | [FuseFlow: Mega Kernel system for General and Efficient Computation and Communication Overlapping](https://arxiv.org/abs/2612.16414v1) | 0.97 | 0.33 | 0.24 | 0.25 | 0.73 | **0.62** |
| 6 | [CoRoll: Fast and Memory-Efficient Mixed-Version Rollout for Asynchronous RL Post-Training](https://arxiv.org/abs/2612.16393v1) | 1.00 | 0.24 | 0.42 | 0.20 | 0.73 | **0.61** |
| 7 | [Edro: Microsecond-Scale Memory Bandwidth Control on Shared GPUs](https://arxiv.org/abs/2612.16178v1) | 1.00 | 0.22 | 0.12 | 0.25 | 0.78 | **0.60** |
| 8 | [Towards Membership Inference on the Pretraining Data of Diffusion Language Models](https://arxiv.org/abs/2612.16080v1) | 0.76 | 0.32 | 0.27 | 0.60 | 0.73 | **0.58** |
| 9 | [GC-ECO: Breaking the Latency Wall in Large-Scale MoE Decoding](https://arxiv.org/abs/2612.16465v1) | 0.84 | 0.34 | 0.17 | 0.30 | 0.73 | **0.57** |
| 10 | [Accurate Rounding Needn't Be Slow: FastRound for Post-Training Quantization of Vision Transformers](https://arxiv.org/abs/2612.16476v1) | 0.84 | 0.26 | 0.37 | 0.25 | 0.73 | **0.55** |
| 11 | [Unison: SLO-Driven Bandwidth Scheduling for Elastic LLM Serving](https://arxiv.org/abs/2612.16457v1) | 0.75 | 0.34 | 0.20 | 0.30 | 0.73 | **0.54** |
| 12 | [Refit: Model- and Workload-Driven Reconfiguration of Cross-Vendor Clusters for Cost-Efficient LLM Serving](https://arxiv.org/abs/2612.15982v1) | 0.76 | 0.18 | 0.42 | 0.25 | 0.68 | **0.54** |
| 13 | [Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving](https://arxiv.org/abs/2612.16206v1) | 0.80 | 0.22 | 0.27 | 0.20 | 0.68 | **0.53** |
| 14 | [Zero-Shot Multi-Agent Graph Reinforcement Learning for Distributed Active Voltage Control](https://arxiv.org/abs/2612.16236v1) | 0.72 | 0.32 | 0.49 | 0.15 | 0.73 | **0.52** |
| 15 | [BraidKV: Bandwidth-Demand-Aware KV Cache Placement for Agentic LLM Serving](https://arxiv.org/abs/2612.16196v1) | 0.75 | 0.26 | 0.17 | 0.25 | 0.73 | **0.52** |
| 16 | [When the Gain Is in the Ruler: Criteria, Sampling, and Models: Quantifying Measurement Sensitivity in Post-Training and Agent Evaluation](https://arxiv.org/abs/2612.16742v1) | 0.65 | 0.30 | 0.56 | 0.20 | 0.64 | **0.50** |
| 17 | [SwiftReboot: Fast LLM Inference Engine Restart through Fine-Grained Resource Reuse](https://arxiv.org/abs/2612.16000v1) | 0.66 | 0.28 | 0.20 | 0.25 | 0.73 | **0.49** |
| 18 | [From Coverage to Checking: A Post-Training Recipe for SystemVerilog Testbench Stimulus and Checking](https://arxiv.org/abs/2612.17179v1) | 0.60 | 0.30 | 0.64 | 0.15 | 0.68 | **0.49** |
| 19 | [StackEvolve: Autonomous Optimization of AI Systems with Coding Agents](https://arxiv.org/abs/2612.16914v1) | 0.59 | 0.28 | 0.56 | 0.20 | 0.73 | **0.48** |
| 20 | [A Four-Layer Neurosymbolic Hyperontology Architecture for Local Retrieval-Augmented Generation: Integrating Syntactic n-Grams, Soft Cosine Similarity, Meaning-Text Lexical Functions, and Arithmetic Congruence Indexing](https://arxiv.org/abs/2612.16054v1) | 0.52 | 0.28 | 0.67 | 0.32 | 0.64 | **0.48** |
| 21 | [HESTIA: Storage-Centric Algorithm-Hardware Co-Design for Efficient Query Processing on Homomorphically Encrypted Databases](https://arxiv.org/abs/2612.16627v1) | 0.56 | 0.34 | 0.49 | 0.25 | 0.64 | **0.47** |
| 22 | [Consensus-Gated Lateral Prompting for Mathematical Discovery](https://arxiv.org/abs/2612.17067v1) | 0.45 | 0.28 | 0.59 | 0.37 | 0.73 | **0.47** |
| 23 | [KVCC: Compiling KV Cache Optimizations into Production Inference Engines](https://arxiv.org/abs/2612.16243v1) | 0.68 | 0.22 | 0.22 | 0.30 | 0.68 | **0.46** |
| 24 | [On-Policy Self Distillation As Automatisation: When and Why Thinking Collapses in Reasoning Models](https://arxiv.org/abs/2612.17319v1) | 0.71 | 0.29 | 0.20 | 0.15 | 0.73 | **0.46** |
| 25 | [How much EEG is in an EEG foundation model? A first-principles measure of what pretraining learns](https://arxiv.org/abs/2612.16910v1) | 0.63 | 0.34 | 0.19 | 0.32 | 0.68 | **0.46** |
| 26 | [FedVLA: Resource-Aware Sparse Attention for VLA Inference over Distributed Networks](https://arxiv.org/abs/2612.16070v1) | 0.55 | 0.32 | 0.27 | 0.25 | 0.68 | **0.46** |
| 27 | [Tree-MSA: Eliminating Prefix Recomputation in Production-Scale Agent RL with MiniMax Sparse Attention](https://arxiv.org/abs/2612.16864v1) | 0.64 | 0.30 | 0.29 | 0.20 | 0.68 | **0.46** |
| 28 | [When Does Periodic Synchronization Improve Time to Accuracy? A Characterization of Data-Parallel Deep Learning over Physical and Emulated Wide-Area Networks](https://arxiv.org/abs/2612.17020v1) | 0.37 | 0.18 | 0.71 | 0.30 | 0.68 | **0.45** |
| 29 | [LoopBit: Low-Bit Looped LLMs Whose Loops Learn to Refine](https://arxiv.org/abs/2612.15928v1) | 0.62 | 0.30 | 0.36 | 0.10 | 0.73 | **0.45** |
| 30 | [Recurrent Vision in Parallel: Spectral Convolutional State Space Models](https://arxiv.org/abs/2612.15938v1) | 0.63 | 0.36 | 0.24 | 0.15 | 0.68 | **0.45** |
| 31 | [FM-Pochi-32B: Beyond Open Weights With A Fully Open IMO-Medalist LLM to Study Emergent Math Reasoning](https://arxiv.org/abs/2612.17241v1) | 0.56 | 0.38 | 0.34 | 0.15 | 0.73 | **0.45** |
| 32 | [PicoVMs: Agent Environments as Deterministic State Machines](https://arxiv.org/abs/2612.16603v1) | 0.41 | 0.22 | 0.44 | 0.37 | 0.68 | **0.44** |
| 33 | [Membrane Intelligence \| Heart QC and DIWER: Architecture Level Hallucination Control Through Deterministic Governance, Evidence Reasoning, and Auditable Large Language Models](https://arxiv.org/abs/2612.17197v1) | 0.50 | 0.38 | 0.41 | 0.15 | 0.73 | **0.43** |
| 34 | [HarnessWeaver: Continual Self-Improvement through Task-Conditioned Harness Composition and Model Routing](https://arxiv.org/abs/2612.16328v1) | 0.51 | 0.36 | 0.49 | 0.10 | 0.68 | **0.43** |
| 35 | [CanonSparse: Replaying Sparse Computation Patterns for Efficient Long-Context Reinforcement Learning](https://arxiv.org/abs/2612.16055v1) | 0.50 | 0.34 | 0.27 | 0.15 | 0.68 | **0.42** |
| 36 | [CF-MoE: Decision-Aligned Credit Factorization for Mixture-of-Experts Agents](https://arxiv.org/abs/2612.16587v1) | 0.49 | 0.34 | 0.27 | 0.28 | 0.73 | **0.42** |
| 37 | [Unlocking Compositional Visual Generation via Reinforcement Learning](https://arxiv.org/abs/2612.16496v1) | 0.40 | 0.40 | 0.49 | 0.25 | 0.68 | **0.42** |
| 38 | [MEMO: Memory-Guided Error Momentum for Prompt Optimization in Long-Context Reasoning](https://arxiv.org/abs/2612.15968v1) | 0.34 | 0.32 | 0.61 | 0.28 | 0.73 | **0.42** |
| 39 | [Accessible History, Execution Strategy, and Training Energy of Recurrent Attention](https://arxiv.org/abs/2612.16925v1) | 0.38 | 0.24 | 0.49 | 0.15 | 0.68 | **0.40** |
| 40 | [Scaling Exact Lifted Inference with Boundary Profile Decompositions](https://arxiv.org/abs/2612.16720v1) | 0.33 | 0.28 | 0.49 | 0.38 | 0.68 | **0.40** |
| 41 | [LTD3: Long-Tailed Dataset Distillation with Diverse Experts](https://arxiv.org/abs/2612.16219v1) | 0.45 | 0.22 | 0.34 | 0.28 | 0.73 | **0.40** |
| 42 | [Beyond the Headers: Execution-Tested Hardware Documentation for Coding Agents](https://arxiv.org/abs/2612.16421v1) | 0.41 | 0.24 | 0.56 | 0.15 | 0.73 | **0.40** |
| 43 | [NOAH: Rethinking Thrashing in CXL Tiered Memory](https://arxiv.org/abs/2612.16915v1) | 0.32 | 0.33 | 0.45 | 0.20 | 0.68 | **0.39** |
| 44 | [Encoding Best-First Search for Temporal Planning into Reinforcement Learning (Extended Version)](https://arxiv.org/abs/2612.17213v1) | 0.41 | 0.45 | 0.19 | 0.28 | 0.68 | **0.39** |
| 45 | [OT-Steering: Inference-time Scaling and Steering of Diffusion Models Via Optimal Transport](https://arxiv.org/abs/2612.16641v1) | 0.47 | 0.28 | 0.34 | 0.15 | 0.73 | **0.39** |
| 46 | [DataGEMS - Next Generation Intelligent Dataset Search](https://arxiv.org/abs/2612.16945v1) | 0.41 | 0.32 | 0.20 | 0.20 | 0.68 | **0.39** |
| 47 | [Let the Weak Judge: Annotation-Free Process Rewards for Multimodal E-commerce Relevance](https://arxiv.org/abs/2612.16666v1) | 0.47 | 0.40 | 0.19 | 0.15 | 0.73 | **0.39** |
| 48 | [MAGNET: Accurate and Efficient Multi-Hop Question Answering via Evidence-Conditioned State Tracking](https://arxiv.org/abs/2612.16618v1) | 0.35 | 0.30 | 0.47 | 0.20 | 0.73 | **0.38** |
| 49 | [Boosting Driving World Models with LiDAR Supervision](https://arxiv.org/abs/2612.17126v1) | 0.28 | 0.32 | 0.39 | 0.42 | 0.68 | **0.38** |
| 50 | [AgentOpt v0.2 Technical Report: Cost-Efficient Multi-Objective Client-Side Optimization for LLM Agent Systems](https://arxiv.org/abs/2612.17228v1) | 0.35 | 0.20 | 0.52 | 0.25 | 0.68 | **0.37** |
| 51 | [From Contrastive Embeddings to Generative Manifolds: Vocabulary-Free Output Heads for Small Language Models](https://arxiv.org/abs/2612.17062v1) | 0.27 | 0.30 | 0.49 | 0.32 | 0.68 | **0.37** |
| 52 | [FuxiElastic: Elastic Resource Management for Large-Scale Multi-Tenant Serverless Computing in Alibaba Cloud](https://arxiv.org/abs/2612.16813v1) | 0.34 | 0.22 | 0.34 | 0.20 | 0.68 | **0.37** |
| 53 | [Typed Plans, Lightweight Judges: Rethinking Representation and Verification in Tool-Calling Agents](https://arxiv.org/abs/2612.17231v1) | 0.29 | 0.40 | 0.49 | 0.15 | 0.73 | **0.37** |
| 54 | [Glial-MoE: Learnable expert maintenance for continual mixture-of-experts](https://arxiv.org/abs/2612.16137v1) | 0.50 | 0.30 | 0.12 | 0.15 | 0.68 | **0.37** |
| 55 | [Activity Recognition Using Multimodal Data and Artificial Intelligence: Application to the Detection of the Impact Moment in Human Falls](https://arxiv.org/abs/2612.16417v1) | 0.34 | 0.27 | 0.52 | 0.15 | 0.68 | **0.36** |
| 56 | [The Knowledge-Context Protocol for Chemistry](https://arxiv.org/abs/2612.16751v1) | 0.34 | 0.27 | 0.34 | 0.28 | 0.73 | **0.36** |
| 57 | [Robust 3D Spatial Reasoning under Point-Cloud Degradation: From Diagnosis to Geometry-Anchored Visual Token Restoration](https://arxiv.org/abs/2612.16572v1) | 0.21 | 0.28 | 0.54 | 0.38 | 0.68 | **0.36** |
| 58 | [RealHDR: AIGC-Synthesized Realistic Degradations and Radical-Aware DiTs for Color Historical Document Restoration](https://arxiv.org/abs/2612.17201v1) | 0.07 | 0.22 | 0.52 | 0.70 | 0.73 | **0.36** |
| 59 | [Predictive Dual Ascent for Safe Reinforcement Learning](https://arxiv.org/abs/2612.17100v1) | 0.21 | 0.32 | 0.44 | 0.38 | 0.73 | **0.36** |
| 60 | [DocTwin: A Paired, Factorized Dataset for Generative Document Forgery Detection](https://arxiv.org/abs/2612.17277v1) | 0.29 | 0.26 | 0.56 | 0.15 | 0.73 | **0.36** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

自检：`python -m paper_radar digest --day 2026-12-10` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
