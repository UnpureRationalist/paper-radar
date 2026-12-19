# 2026-12-17 · 论文雷达

> 候选 269 篇 · 评分 269 篇 · 重点 5 篇 · 值得关注 12 篇
> 分类：cs.AI, cs.DC, cs.DB, cs.OS · 模型：heuristic · 生成于 2026-12-19 07:44

## 今日重点

### 1. [Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference](https://arxiv.org/abs/2612.28329v1)
`2612.28329` · cs.DC、cs.LG

**综合 0.70**（规则 0.70） · 相关性 1.00 · 新颖性 0.30 · 严谨性 0.49 · 影响力 0.47 · 清晰度 0.68

> Hybrid CPU--GPU inference serves a Mixture-of-Experts (MoE) model too…

#### 要解决的问题
With tensor parallelism, one GPU adds the CPU experts' output to its partial before the all-reduce of the partials, so the all-reduce waits for the CPU, the slowest party in small-batch decode; no hybrid system we know of takes it off that path without changing the layer's function.…

#### 方法核心
（未配置 LLM，摘要中也没有明确的方法句；建议直接读原文。）

#### 关键结果
- In SGLang on four Intel Arc Pro B60 GPUs, decoding with Qwen3-235B-A22B in FP8 with 40 of each layer's 128 experts on the GPUs and recorded expert choices replayed so that every arm does the same expert work at every batch size, early reduction shortens the ti…
- For Qwen3-30B-A3B with 24 of 128 experts on four GPUs (an emulated split) on two Xeon hosts, it saves 4.3% and 5.9% of the token outside the CPU expert step.
- Serving at 0.5 requests per second, early reduction shortens the median inter-token latency by 5.3% (4.5--6.4% over three rounds), while its 99th percentile was longer in each (by a median of 3.8%) for a reason we have not found;…

#### 为什么值得你关注
命中方向：LLM 推理与服务(100%)、LLM 训练系统(60%)；有开源实现：siju/xpu-kt-early-reduction

#### 局限与疑点
- 以上为规则抽取（未配置 LLM），未做语义核对；关键结论请以原文为准。

**入选理由**：命中方向：LLM 推理与服务(100%)、LLM 训练系统(60%)；有开源实现：siju/xpu-kt-early-reduction；摘要含 16 处量化结果

### 2. [TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models](https://arxiv.org/abs/2612.28716v1)
`2612.28716` · cs.DC、cs.AR

**综合 0.66**（规则 0.66） · 相关性 1.00 · 新颖性 0.38 · 严谨性 0.42 · 影响力 0.20 · 清晰度 0.73

> Offloading cold experts of Mixture-of-Experts (MoE) models to the CPU…

#### 要解决的问题
We ask whether a CPU can run cold experts at serving speed while matching a deployed GPU's pre-sampling logits bit-for-bit. We present TwinCore, which maps output channels onto AVX2 lanes to mirror native Tensor Core and fused-activation arithmetic, shares one host weight layout with the GPU to avoid duplication and repacking, and pairs an eligibility gate with in-place GPU recovery under the VRAM cap.

#### 方法核心
- We present TwinCore, which maps output channels onto AVX2 lanes to mirror native Tensor Core and fused-activation arithmetic, shares one host weight layout with the GPU to avoid duplication and repacking, and pairs an eligibility gate with in-place GPU recover…

#### 关键结果
- On Qwen4-35B-A3B-FP8 and the BF16 text thinker of Qwen3-Omni-30B-A3B-Instruct, TwinCore matches native logits bit-for-bit on every eligible step.
- At batch 16 (15 GiB, FP8), it reaches 156.1 tok/s (2.10x over GPU staging), retains 97.8% of conventional hybrid throughput (159.7 tok/s), and improves online serving throughput (+45.78% median); on BF16 (23 GiB), it reaches 2.34x over staging.
- On shared-pool vLLM multi-turn chat (BF16, batch 8), TwinCore raises prefix reuse from 114 to 272 tokens/request, cutting time to first visible token by 41.81% (1.72x first-token throughput).

#### 为什么值得你关注
命中方向：LLM 推理与服务(92%)、新模型结构 / 新算法(60%)；摘要含 10 处量化结果

#### 局限与疑点
- 以上为规则抽取（未配置 LLM），未做语义核对；关键结论请以原文为准。

**入选理由**：命中方向：LLM 推理与服务(92%)、新模型结构 / 新算法(60%)；摘要含 10 处量化结果

### 3. [Cov-EPLB: Covariance-Aware Expert Parallel Load Balancing](https://arxiv.org/abs/2612.28972v1)
`2612.28972` · cs.DC

**综合 0.62**（规则 0.62） · 相关性 1.00 · 新颖性 0.30 · 严谨性 0.24 · 影响力 0.20 · 清晰度 0.73

> Although expert parallelism (EP) scales sparse Mixture-of-Experts (MoE…

#### 要解决的问题
Existing methods balance only the long-term average per-rank load, mitigating first-order mean skew while overlooking second-order fluctuations. In this study, we first decompose cross-rank load variance on real Inkling-FP8 and DeepSeek-V4.1-Flash serving traces, observing that the majority of total imbalance stems from second-order step-to-step fluctuation, i.e., co-activated experts on the same GPU fire together to…

#### 方法核心
- To address this gap, we propose the Covariance-Aware Expert Parallel Load Bal- ancing (Cov-EPLB), which directly minimizes total cross-rank variance.

#### 关键结果
- On 8 NVIDIA B200 GPUs, Cov-EPLB achieves near-oracle performance without extra memory overhead.

#### 为什么值得你关注
命中方向：LLM 训练系统(92%)、LLM 推理与服务(48%)

#### 局限与疑点
- 以上为规则抽取（未配置 LLM），未做语义核对；关键结论请以原文为准。

**入选理由**：命中方向：LLM 训练系统(92%)、LLM 推理与服务(48%)

### 4. [RouteSizer: Sizing Wide Expert Parallelism from Routing Statistics in Mixture-of-Experts Inference](https://arxiv.org/abs/2612.28236v1)
`2612.28236` · cs.DC

**综合 0.58**（规则 0.58） · 相关性 0.86 · 新颖性 0.28 · 严谨性 0.42 · 影响力 0.15 · 清晰度 0.73

> Mixture-of-experts serving spreads experts over many GPUs and sets red…

#### 要解决的问题
We present RouteSizer, which predicts from routing statistics the load of the busiest rank, on which every layer waits, and the number of experts a rank touches, and bounds replication; we validate it on recorded routes of Qwen3-30B-A3B, OLMoE-1B-7B and gpt-oss-20b over three corpora and on an inference engine. The main result is the busiest rank.

#### 方法核心
- We present RouteSizer, which predicts from routing statistics the load of the busiest rank, on which every layer waits, and the number of experts a rank touches, and bounds replication;…

#### 关键结果
- We present RouteSizer, which predicts from routing statistics the load of the busiest rank, on which every layer waits, and the number of experts a rank touches, and bounds replication;…
- The distinct experts a rank touches are predicted within 2% in every cell of the five pairs, but not on one corpus of the third model.

#### 为什么值得你关注
命中方向：LLM 推理与服务(76%)、新模型结构 / 新算法(44%)；摘要含 6 处量化结果

#### 局限与疑点
- 以上为规则抽取（未配置 LLM），未做语义核对；关键结论请以原文为准。

**入选理由**：命中方向：LLM 推理与服务(76%)、新模型结构 / 新算法(44%)；摘要含 6 处量化结果

### 5. [Beyond Stage Isolation: Cross-Stage Encoder Reuse and I/O--Compute Orchestration for Open-Loop VLA RL Post-Training](https://arxiv.org/abs/2612.28239v1)
`2612.28239` · cs.DC

**综合 0.55**（规则 0.55） · 相关性 0.84 · 新颖性 0.34 · 严谨性 0.22 · 影响力 0.15 · 清晰度 0.73

> Reinforcement learning (RL)-based post-training has become an importan…

#### 要解决的问题
Existing systems primarily organize model execution around algorithmic stages. This stage-bounded execution model limits both computation reuse and I/O-compute overlap.

#### 方法核心
- We present a system for efficient VLA RL post-training that organizes model computation and I/O across stage boundaries according to reuse relationships and task dependencies.
- Our design introduces two complementary mechanisms.

#### 关键结果
- Across dense and MoE models, visual input lengths, and cluster sizes, our system achieves end-to-end speedups of up to 2.80x over VERL with TransferQueue and 2.17x over RLinf.

#### 为什么值得你关注
命中方向：LLM 训练系统(60%)、数据 / 存储 / 系统(44%)

#### 局限与疑点
- 以上为规则抽取（未配置 LLM），未做语义核对；关键结论请以原文为准。

**入选理由**：命中方向：LLM 训练系统(60%)、数据 / 存储 / 系统(44%)

## 也值得关注

- **[0.55] [NuXS: Efficient Execution of Adaptive-Compute MoEs](https://arxiv.org/abs/2612.27681v1)** — Mixture-of-experts (MoE) transformers scale model capacity without a p…
- **[0.55] [Building Agentic Inference Platforms: The Case for Storage](https://arxiv.org/abs/2612.29155v1)** — Agentic workloads have changed the memory profile of LLM inference: se…
- **[0.53] [Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving](https://arxiv.org/abs/2612.29390v1)** — Multi-turn LLM agents resend growing contexts each turn, relying on GP…
- **[0.52] [SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads](https://arxiv.org/abs/2612.28884v1)** — Tokenization maps UTF-8 text to the token IDs consumed by LLM systems,…
- **[0.52] [Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression](https://arxiv.org/abs/2612.27765v1)** — Key-value (KV) cache compression is essential for long-context languag…
- **[0.51] [FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search](https://arxiv.org/abs/2612.28755v1)** — GPU graph-based ANNS exposes abundant parallelism in neighbor expansio…
- **[0.49] [StallRelay: Separating Stall Detection from Recovery in Distributed Training](https://arxiv.org/abs/2612.27823v1)** — Distributed training can hang with processes alive but iterations stal…
- **[0.49] [Harvest Early, Cool Late: Thermal-Aware LLM Co-Serving for Tool-Calling Agents on Fanless Devices](https://arxiv.org/abs/2612.28004v1)** — Personal AI environments increasingly co-serve interactive tool-callin…
- **[0.48] [LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding](https://arxiv.org/abs/2612.28261v1)** — Self-speculative decoding accelerates LLM inference by using a lightwe…
- **[0.48] [Contention-Aware On-Device LLM Inference with Quality-Predicted KV Cache Compression](https://arxiv.org/abs/2612.27983v1)** — Smartphones, laptops, and embedded GPUs run LLM inference alongside ot…
- **[0.47] [DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces](https://arxiv.org/abs/2612.28874v1)** — In Mixture-of-Experts (MoE) inference, GPU kernels determine the desti…
- **[0.46] [IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation](https://arxiv.org/abs/2612.28156v1)** — Knowledge distillation is an effective approach for compressing large…

## 评分明细（透明度）

| # | 论文 | 相关性 | 新颖性 | 严谨性 | 影响力 | 清晰度 | 综合 |
|---|---|---|---|---|---|---|---|
| 1 | [Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference](https://arxiv.org/abs/2612.28329v1) | 1.00 | 0.30 | 0.49 | 0.47 | 0.68 | **0.70** |
| 2 | [TwinCore: Native-Exact Heterogeneous CPU-GPU Serving for Memory-Constrained MoE Models](https://arxiv.org/abs/2612.28716v1) | 1.00 | 0.38 | 0.42 | 0.20 | 0.73 | **0.66** |
| 3 | [Cov-EPLB: Covariance-Aware Expert Parallel Load Balancing](https://arxiv.org/abs/2612.28972v1) | 1.00 | 0.30 | 0.24 | 0.20 | 0.73 | **0.62** |
| 4 | [RouteSizer: Sizing Wide Expert Parallelism from Routing Statistics in Mixture-of-Experts Inference](https://arxiv.org/abs/2612.28236v1) | 0.86 | 0.28 | 0.42 | 0.15 | 0.73 | **0.58** |
| 5 | [Beyond Stage Isolation: Cross-Stage Encoder Reuse and I/O--Compute Orchestration for Open-Loop VLA RL Post-Training](https://arxiv.org/abs/2612.28239v1) | 0.84 | 0.34 | 0.22 | 0.15 | 0.73 | **0.55** |
| 6 | [NuXS: Efficient Execution of Adaptive-Compute MoEs](https://arxiv.org/abs/2612.27681v1) | 0.83 | 0.27 | 0.42 | 0.25 | 0.68 | **0.55** |
| 7 | [Building Agentic Inference Platforms: The Case for Storage](https://arxiv.org/abs/2612.29155v1) | 0.87 | 0.26 | 0.20 | 0.20 | 0.68 | **0.55** |
| 8 | [Prefix-Cache Thrashing: Stability Limits and Admission Control in LLM Agent Serving](https://arxiv.org/abs/2612.29390v1) | 0.81 | 0.18 | 0.37 | 0.30 | 0.68 | **0.53** |
| 9 | [SieveTok: Stateless, Exact GPU Tokenization for Batch and Online Workloads](https://arxiv.org/abs/2612.28884v1) | 0.69 | 0.24 | 0.37 | 0.25 | 0.73 | **0.52** |
| 10 | [Beyond Static Fidelity: Append-Observational Distortion for KV Cache Compression](https://arxiv.org/abs/2612.27765v1) | 0.67 | 0.22 | 0.47 | 0.42 | 0.68 | **0.52** |
| 11 | [FlowShard: Breaking Serialization Bottlenecks in GPU Graph-Based Search](https://arxiv.org/abs/2612.28755v1) | 0.47 | 0.30 | 0.41 | 0.55 | 0.73 | **0.51** |
| 12 | [StallRelay: Separating Stall Detection from Recovery in Distributed Training](https://arxiv.org/abs/2612.27823v1) | 0.64 | 0.22 | 0.32 | 0.25 | 0.73 | **0.49** |
| 13 | [Harvest Early, Cool Late: Thermal-Aware LLM Co-Serving for Tool-Calling Agents on Fanless Devices](https://arxiv.org/abs/2612.28004v1) | 0.54 | 0.26 | 0.49 | 0.25 | 0.73 | **0.49** |
| 14 | [LEAP: Zone-Aware MCTS for LLM Self-Speculative Decoding](https://arxiv.org/abs/2612.28261v1) | 0.71 | 0.33 | 0.27 | 0.15 | 0.73 | **0.48** |
| 15 | [Contention-Aware On-Device LLM Inference with Quality-Predicted KV Cache Compression](https://arxiv.org/abs/2612.27983v1) | 0.64 | 0.22 | 0.49 | 0.20 | 0.73 | **0.48** |
| 16 | [DIC: Decoupling GPU-Initiated Communication from RNIC Control Interfaces](https://arxiv.org/abs/2612.28874v1) | 0.67 | 0.27 | 0.37 | 0.15 | 0.73 | **0.47** |
| 17 | [IMPACT: Importance-Aware Prefix Alignment for Cross-Tokenizer Knowledge Distillation](https://arxiv.org/abs/2612.28156v1) | 0.59 | 0.34 | 0.27 | 0.28 | 0.73 | **0.46** |
| 18 | [SAKI-RL: Kernel-Independent Sampling-Time Alignment for Aggressive Reinforcement Learning Rollouts](https://arxiv.org/abs/2612.28051v1) | 0.45 | 0.33 | 0.42 | 0.47 | 0.68 | **0.46** |
| 19 | [Count the constraints, not the tests: verifier diversity in reinforcement learning from execution feedback](https://arxiv.org/abs/2612.29096v1) | 0.60 | 0.30 | 0.49 | 0.10 | 0.68 | **0.46** |
| 20 | [RTLStrategist: Task-Adaptive and Revisable Workflow Strategies for Multi-Agent RTL Generation](https://arxiv.org/abs/2612.28436v1) | 0.44 | 0.24 | 0.41 | 0.55 | 0.64 | **0.45** |
| 21 | [Weir: Elastic Serving of Test-Time Search under Quality-Aware SLOs](https://arxiv.org/abs/2612.28028v1) | 0.56 | 0.28 | 0.17 | 0.25 | 0.73 | **0.45** |
| 22 | [Chemically Grounded Agentic Molecular Structure Elucidation from Experimental NMR Data](https://arxiv.org/abs/2612.28288v1) | 0.39 | 0.33 | 0.81 | 0.15 | 0.73 | **0.45** |
| 23 | [Inference Scaling](https://arxiv.org/abs/2612.27736v1) | 0.56 | 0.39 | 0.36 | 0.10 | 0.73 | **0.44** |
| 24 | [When One Sequence Stops: Stopping Semantics and Batched Expert Computation in Diffusion Language Model Serving](https://arxiv.org/abs/2612.29041v1) | 0.60 | 0.22 | 0.34 | 0.20 | 0.68 | **0.43** |
| 25 | [ToolKV: Turning Tool Waits into Scheduling Opportunities for Programmatic Tool-Calling Agents](https://arxiv.org/abs/2612.27994v1) | 0.56 | 0.22 | 0.17 | 0.20 | 0.73 | **0.43** |
| 26 | [What Do Additional Agents Buy? A Controlled Comparison of Single- & Multi-Agent Systems](https://arxiv.org/abs/2612.28759v1) | 0.45 | 0.34 | 0.44 | 0.30 | 0.68 | **0.43** |
| 27 | [Project Alicization Technical Report: Building ALICE, a Modular Full-Duplex AI Companion with Long-Term Memory and Expressive Speech](https://arxiv.org/abs/2612.28911v1) | 0.39 | 0.24 | 0.59 | 0.32 | 0.68 | **0.42** |
| 28 | [ESPA: An Efficient and Secure Personal Assistant Powered by Trillion-Parameter Models on Consumer Devices](https://arxiv.org/abs/2612.29160v1) | 0.54 | 0.26 | 0.37 | 0.20 | 0.68 | **0.42** |
| 29 | [Training at the Capability Frontier: Self-Improving Search Agents via Policy-Guided Task Synthesis](https://arxiv.org/abs/2612.28290v1) | 0.49 | 0.32 | 0.49 | 0.15 | 0.64 | **0.42** |
| 30 | [AI-Powered Text-to-SQL System for Large Databases](https://arxiv.org/abs/2612.28376v1) | 0.41 | 0.31 | 0.41 | 0.20 | 0.68 | **0.42** |
| 31 | [Policy-Guided Latent Subgoal Learning for Hierarchical Offline Multi-Agent Goal-Conditioned Reinforcement Learning](https://arxiv.org/abs/2612.28626v1) | 0.47 | 0.28 | 0.27 | 0.28 | 0.73 | **0.40** |
| 32 | [NebulaGuard: A Unified Content-Safety and Action-Risk Guardrail for Mobile GUI Agents](https://arxiv.org/abs/2612.27884v1) | 0.37 | 0.30 | 0.49 | 0.25 | 0.73 | **0.40** |
| 33 | [DeciTrain: Scheduling Decentralized LLM Training with Specialized Decision Models](https://arxiv.org/abs/2612.28692v1) | 0.39 | 0.27 | 0.22 | 0.30 | 0.68 | **0.39** |
| 34 | [Decision-Process Cards: Rethinking How RL Claims Are Reported](https://arxiv.org/abs/2612.27947v1) | 0.52 | 0.40 | 0.12 | 0.15 | 0.68 | **0.39** |
| 35 | [VDRA: Value Dispersion-Guided Rollout Allocation for Segment-level Policy Optimization](https://arxiv.org/abs/2612.28305v1) | 0.45 | 0.35 | 0.34 | 0.10 | 0.73 | **0.39** |
| 36 | [Gated Delta Hyper-Connections: Separating Residual Mixing from State Retention](https://arxiv.org/abs/2612.29156v1) | 0.34 | 0.26 | 0.54 | 0.28 | 0.68 | **0.39** |
| 37 | [COBIR: Adaptive Intervention-Mode Routing for Cost-Efficient Reasoning](https://arxiv.org/abs/2612.28357v1) | 0.30 | 0.36 | 0.36 | 0.38 | 0.73 | **0.39** |
| 38 | [Mark Now, Sweep Later: Scheduling Context Edits under Prefix Caching in LLM Agents](https://arxiv.org/abs/2612.28038v1) | 0.50 | 0.18 | 0.37 | 0.15 | 0.68 | **0.39** |
| 39 | [Closed-Loop Post-Training of Flow-Matching Policies for Autonomous Driving](https://arxiv.org/abs/2612.29249v1) | 0.52 | 0.28 | 0.17 | 0.15 | 0.73 | **0.39** |
| 40 | [Lossless but Meaningless: A Diagnostic for Latent Communication in Multi-Agent LLMs](https://arxiv.org/abs/2612.28783v1) | 0.39 | 0.20 | 0.37 | 0.33 | 0.68 | **0.38** |
| 41 | [TriLoupe: A Self-Evolving Multimodal Reasoning Agent for Hierarchical Taxonomic Identification and Discovery](https://arxiv.org/abs/2612.29210v1) | 0.41 | 0.34 | 0.39 | 0.10 | 0.73 | **0.38** |
| 42 | [Composable and Exact Context Parallelism for Million-Token LLM Training](https://arxiv.org/abs/2612.28227v1) | 0.48 | 0.23 | 0.27 | 0.15 | 0.73 | **0.38** |
| 43 | [TwinEnv-Bench: Beyond Greenhouse Sandboxes via Counterfactual Evaluation of Reactive and Proactive Environment Adaptation in Software Agents](https://arxiv.org/abs/2612.28863v1) | 0.33 | 0.26 | 0.64 | 0.15 | 0.68 | **0.38** |
| 44 | [From Linguistic Information Density to Pretraining Efficiency: Evidence from Chinese-English Parallel Texts](https://arxiv.org/abs/2612.28351v1) | 0.44 | 0.27 | 0.37 | 0.15 | 0.68 | **0.38** |
| 45 | [Forging Obstacles into Reasoning via Guided Exploration](https://arxiv.org/abs/2612.27975v1) | 0.36 | 0.37 | 0.39 | 0.15 | 0.73 | **0.37** |
| 46 | [Joint Discrete Diffusion](https://arxiv.org/abs/2612.29437v1) | 0.27 | 0.30 | 0.24 | 0.55 | 0.68 | **0.37** |
| 47 | [On the Bias of Sparse Attention Prefilling: Where the Question Sits Decides the Score](https://arxiv.org/abs/2612.28503v1) | 0.34 | 0.28 | 0.56 | 0.10 | 0.73 | **0.37** |
| 48 | [Merge Once, Then Distill: Rethinking When to Use Expert Weights in Multi-Teacher On-Policy Distillation](https://arxiv.org/abs/2612.28478v1) | 0.26 | 0.45 | 0.47 | 0.20 | 0.73 | **0.37** |
| 49 | [MemDirector: Instance-Conditioned Policy Routing for Adaptive Long-Term Memory Management](https://arxiv.org/abs/2612.29028v1) | 0.49 | 0.28 | 0.20 | 0.10 | 0.73 | **0.37** |
| 50 | [LexBench-Web-Fetch: A Live-Web Content Acquisition Benchmark for Agent-Oriented Browsers and Web Tools](https://arxiv.org/abs/2612.28703v1) | 0.25 | 0.32 | 0.34 | 0.42 | 0.73 | **0.36** |
| 51 | [Street to Earth: Image Geo-localization with Earth Embedding Fields](https://arxiv.org/abs/2612.28734v1) | 0.39 | 0.30 | 0.41 | 0.10 | 0.68 | **0.36** |
| 52 | [CRISP: Validity Criteria for Intervention-Based Chain-of-Thought Faithfulness](https://arxiv.org/abs/2612.29399v1) | 0.28 | 0.30 | 0.41 | 0.33 | 0.68 | **0.36** |
| 53 | [AdMuse Video: A Video Agent for End-to-End Advertising Video Production](https://arxiv.org/abs/2612.28881v1) | 0.13 | 0.45 | 0.39 | 0.47 | 0.78 | **0.36** |
| 54 | [Paired int8 Secure Aggregation for Blockchain-Auditable BLE Federated Learning](https://arxiv.org/abs/2612.28331v1) | 0.40 | 0.22 | 0.42 | 0.10 | 0.73 | **0.36** |
| 55 | [Substrate Before Synthesis: Facts, Abstractions, Perspectives, and Goals as a Provenance-Typed Memory for Agent Continuity](https://arxiv.org/abs/2612.28614v1) | 0.26 | 0.22 | 0.44 | 0.37 | 0.73 | **0.36** |
| 56 | [AutoGGO: LLM-Driven Auto Discovery of Guidance Graph for Lifelong Multi-Agent Path Finding](https://arxiv.org/abs/2612.27881v1) | 0.45 | 0.26 | 0.12 | 0.20 | 0.73 | **0.35** |
| 57 | [SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation](https://arxiv.org/abs/2612.29342v1) | 0.14 | 0.41 | 0.49 | 0.37 | 0.73 | **0.35** |
| 58 | [HCG-MoE: A Harsanyi Coalition Game Framework for Multimodal Sentiment Analysis](https://arxiv.org/abs/2612.29280v1) | 0.34 | 0.30 | 0.44 | 0.10 | 0.73 | **0.35** |
| 59 | [Pine Voice 1.0: Real-Time Reasoning for Complex Tasks](https://arxiv.org/abs/2612.28768v1) | 0.25 | 0.32 | 0.44 | 0.25 | 0.73 | **0.35** |
| 60 | [Losing Track of Sources: Measuring and Preventing Revocation Errors in Agent Memory Systems](https://arxiv.org/abs/2612.28144v1) | 0.42 | 0.18 | 0.27 | 0.15 | 0.73 | **0.35** |

---

权重：{'相关性': 0.38, '新颖性': 0.16, '严谨性': 0.16, '影响力': 0.18, '清晰度': 0.12}。规则分数由关键词方向、量化结果、开源代码、顶会接收、HF 社区票数等信号合成；LLM 分数为 5 维 1-5 打分。两者按配置权重混合。

自检：`python -m paper_radar digest --day 2026-12-17` 可复现本期；`python -m paper_radar ask "你的问题"` 可对已索引论文做溯源问答。
