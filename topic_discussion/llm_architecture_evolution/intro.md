# LLM Architecture Evolution

> Topic type: main learning path　Primary goal: judge how structural choices change model capability, state representation, resource cost, and applicable conditions

This topic starts from the decoder-only baseline and explains, in order, input representation, the Transformer block, attention and KV representation, normalization and the feed-forward network, position and access range, MoE sparse capacity, and linear attention, SSM, and hybrid memory.

## Learning Path

The path below can be used independently for a complete structural evolution and audit. When structural choices need to be connected to backward dependencies, effective updates, and state policies, you can also choose the combined reading order of [Model Architecture and Training](../model_architecture_and_training/intro.md).

For continuous study, enter the [architecture evolution question chain](./walkthrough.md); when you encounter configuration, capacity, or quality anomalies, use the [architecture troubleshooting handbook](./casebook.md); for terminology differences, consult the [topic glossary](./glossary.md).

| Task / Topic | Question to answer at this stage | Learning entry and verification exit | Learning order | Main text entry |
|:---|:---|:---|:---|:---|
| Task0 · Transformer block and architecture baseline | How do tokens become hidden states and propagate forward along the two residual updates of a Transformer block? | Core: [Part 02 · 00 PyTorch Warmup](../../02_PyTorch_Algorithms/00_PyTorch_Warmup.ipynb) → [Part 02 · 05 LLaMA3 Block](../../02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.ipynb); Project: [Part 02 · 60 Transformer Block Stability](../../02_PyTorch_Algorithms/60_Decoder_Block_Stability_Benchmark.ipynb) | Token representation → decoder backbone → two residual updates → stability evidence | [01 Decoder-only Backbone](./01_transformer_decoder.md) → [02 Tokenization and Input Representation](./02_tokenization_embedding.md) → [06 Transformer Block and Residual Backbone](./06_block_residual_path.md) |
| Task1 · Attention representation and KV compression | How do MHA, MQA, GQA, and MLA change the Q/K/V relationships, the historical state size, and the decode read path? | Core: [Part 02 · 04 MHA / GQA](../../02_PyTorch_Algorithms/04_Attention_MHA_GQA.ipynb) → [Part 02 · ARCH-MLA](../../02_PyTorch_Algorithms/ARCH-MLA_Multihead_Latent_Attention.ipynb); Project: [Part 02 · 71 MLA / KV Architecture Benchmark](../../02_PyTorch_Algorithms/71_MLA_KV_Cache_Architecture_Benchmark.ipynb) | Head relationships → KV representation → historical state size → decode reads | [04 Attention Representation Evolution](./04_attention_evolution.md) |
| Task2 · Transformer block stability and channel evolution | Why have Pre-Norm, RMSNorm, and gated FFN become a common combination in modern Transformer blocks? | Core: [Part 02 · 01 RMSNorm](../../02_PyTorch_Algorithms/01_RMSNorm_Tutorial.ipynb) → [Part 02 · 02 SwiGLU](../../02_PyTorch_Algorithms/02_SwiGLU_Activation.ipynb); Project: [Part 02 · 60 Transformer Block Stability](../../02_PyTorch_Algorithms/60_Decoder_Block_Stability_Benchmark.ipynb) | Normalization placement → scale control → gated channels → residual stability | [03 Normalization Evolution](./03_norm_evolution.md) → [07 MLP / FFN Evolution](./07_mlp_ffn_evolution.md) |
| Task3 · Position, access range, and long context | How does position enter Q/K; which historical information do global, windowed, local, and sparse access each retain? | Core: [Part 02 · 03 RoPE](../../02_PyTorch_Algorithms/03_RoPE_Tutorial.ipynb) → [Part 02 · 44 Local and Sparse Attention](../../02_PyTorch_Algorithms/44_Local_Sliding_and_Sparse_Attention.ipynb); Project: [Part 02 · 78 Attention Access Patterns](../../02_PyTorch_Algorithms/78_Attention_Access_Pattern_Benchmark.ipynb) | Position injection → access range → long-range coverage → quality and execution cost | [05 RoPE and Long-Context Position Mechanisms](./05_rope_position_encoding.md) |
| Task4 · MoE capacity scaling and sparsification | How can total parameter capacity be expanded while controlling the activation computation per token, capacity overflow, and cross-card cost? | Core: [Part 02 · 06 MoE Routing](../../02_PyTorch_Algorithms/06_MoE_Router.ipynb) → [Part 02 · 07 Load Balancing](../../02_PyTorch_Algorithms/07_MoE_Load_Balancing_Loss.ipynb); Project: [Part 02 · 80 MoE Expert Parallel](../../02_PyTorch_Algorithms/80_MoE_Expert_Parallel_Benchmark.ipynb) | Expert capacity → token routing → load balancing → cross-card exchange | [09 MoE and Sparse Capacity](./09_moe_sparsity_evolution.md) |
| Task5 · Recurrent state, SSM, and hybrid memory | When the complete token-level history is not stored, how does the recurrent state update; which layers still require attention's explicit retrieval? | Core: [Part 02 · 45 Linear Attention](../../02_PyTorch_Algorithms/45_Linear_Attention_and_Recurrent_State.ipynb) → [Part 02 · ARCH-HYBRID-MEMORY](../../02_PyTorch_Algorithms/ARCH-HYBRID-MEMORY_Attention_SSM_Hybrid.ipynb); Project: [Part 02 · 77 Long-Sequence Memory Architecture](../../02_PyTorch_Algorithms/77_Long_Sequence_Memory_Architecture_Benchmark.ipynb) | History compression → recurrent state → explicit retrieval layers → hybrid memory | [10 Linear Attention, SSM, and Hybrid Memory](./10_linear_attention_ssm_and_hybrid.md) |
| Task6 · Architecture audit and selection decisions | How do you identify the real architecture from the configuration and module tree, and judge the innovation, cost, and applicable conditions? | Core: [Part 02 · 08 Configuration and Structure Audit](../../02_PyTorch_Algorithms/08_Architecture_Tricks.ipynb); Project: [Part 02 · 61 Model Architecture Exploration](../../02_PyTorch_Algorithms/61_Model_Architecture_Exploration.ipynb) | Configuration declaration → module tree verification → structural differences → dedicated evidence → selection | [08 Representative Models and Architecture Audit](./08_representative_models.md) |

![LLM architecture evolution learning path: from Transformer blocks to architecture audit](../../docs/public/topic_discussion/llm_architecture_evolution/llm_architecture_evolution_roadmap.svg)

![LLM architecture evolution knowledge map: structural dimensions converge into the audit and connect to downstream verification](../../docs/public/topic_discussion/llm_architecture_evolution/llm_architecture_evolution_knowledge_map.svg)

## Extension and Cross-Topic Entries

### On-Demand Backfill

| Supplementary topic | Notebook entry | Suggested timing |
|:---|:---|:---|
| Attention and masking basics | [Part 00 · 16 Attention Intro](../../00_Prerequisites/16_Attention_Mechanism_Intro.ipynb) | Task0–1; when Q/K/V, causal masking, or head relationships are still unclear |
| Parameter count, FLOPs, and KV growth | [Part 01 · 02 Parameters and FLOPs](../../01_Hardware_Math_and_Systems/02_LLM_Params_and_FLOPs.ipynb) → [Part 01 · 11 KV Cache Growth](../../01_Hardware_Math_and_Systems/11_KV_Cache_and_Memory_Growth.ipynb) | Task1, Task6; when a structural capacity ledger needs to be established |
| Attention memory access and sparse computation | [Part 01 · 04 Attention Memory Optimization](../../01_Hardware_Math_and_Systems/04_Attention_Memory_Optimization.ipynb) → [Part 01 · 25 Sparse Computation](../../01_Hardware_Math_and_Systems/25_Sparse_Computation_and_Sparse_Attention.ipynb) | Task3; when the hardware and complexity conditions of access patterns need to be explained |
| MoE parameters and computation | [Part 01 · 22 MoE Parameters and Computation](../../01_Hardware_Math_and_Systems/22_MoE_Parameter_and_Compute.ipynb) | Task4; when total parameters, activated parameters, and communication load need to be distinguished |

### Cross-Topic Entries

This topic explains structural mechanisms; caching and scheduling enter [Inference Optimization](../inference_optimization/intro.md); training updates and model adaptation enter [Backpropagation and Training Mechanics](../backpropagation_training_mechanism/intro.md) and [Post-Training Optimization](../post_training_optimization/intro.md) respectively; low-precision execution and cross-card scaling enter [Quantization and Compression](../quantization_compression/intro.md) and [Communication and Parallelism](../communication_parallelism/intro.md) respectively; time, capacity, and cost continue to be verified by [Performance Analysis](../performance_analysis/intro.md) and [Performance Optimization](../performance_optimization/intro.md).

## Experiments and Project Exit Points

For the first run, first create the environment according to the [experiment Quickstart](./quickstart.md), then select the mechanism pages, models, workloads, result paths, and evidence states from the [experiment asset table](./experiment_assets.md); for cross-topic Profiles and isolation relationships, consult the [environment asset index](../../docs/gpu_environment_assets.md); the actual software versions and hardware snapshots are written to the result JSON.

| Evidence stage | Question to answer | Output and entry |
|:---|:---|:---|
| Mechanism evidence | Do components, state representations, access ranges, or routing behavior change as expected? | CPU / GPU results of the Part 02 architecture mechanism pages |
| Dedicated benchmark | Does a single-variable architecture candidate change stability, capacity, quality, or cost under fixed conditions? | The projects corresponding to Task0–5; for specific IDs and result states, see the [experiment asset table](./experiment_assets.md) |
| Cross-evidence | Do MoE, inference caching, or execution paths need real system evidence? | The inference, communication, quantization, and performance topic exit points |
| Architecture decision | Can the declared architecture, actual modules, and dedicated evidence support adoption, continued verification, or rejection? | Task6 model architecture audit and the [architecture troubleshooting handbook](./casebook.md) |
