# Terminology and Chinese–English Writing Conventions

> For the unified review entry point, see the [Tutorial Asset Registry and Review Ledger](./asset_registry.md).

This page standardizes the tutorial's Chinese terms, English forms, and common abbreviations. The first occurrence in the main text uses “中文（English）”; code, field names, official APIs, model names, library names, and protocol names stay in English. Afterward, use the canonical Chinese term in the table or a common abbreviation, so the same concept does not drift across Parts.

## Usage Rules

- When an English abbreviation has become standard industry usage, it may be used directly after its first definition, for example KV Cache, TTFT, DPO, MoE.
- Project fields such as `workload`, `artifact`, `manifest`, `trace`, and `profile` keep their English key names; the main text uses the corresponding Chinese explanation.
- `checkpoint` is a noun; when expressing “adopting the activation-checkpointing mechanism”, always write “激活检查点（activation checkpointing）”.
- `offload` is always translated as “卸载” in the main text; to emphasize the direction, write “卸载到 CPU / NVMe”.
- Do not translate library, backend, or model names, for example PyTorch, vLLM, SGLang, Triton, CUDA, Qwen.
- The learner-facing main text uses Chinese concepts, while code identifiers keep their original form. For example, write “调用 `backward()` 执行反向传播”, not “backward 计算 gradient”.
- A technical concept that first appears on a page uses “中文（English / 缩写）”; afterward use the canonical Chinese term or a common abbreviation. An H1 may keep a bilingual title; internal headings do not stack Chinese and English repeatedly.
- Tables and figures follow the same conventions as the main text; to show a field or an API, use backticks or code style to distinguish it from the concept name.

## Basic Tensors, Training, and Numerics

| Chinese canonical term | English / abbreviation | Recommended usage | Avoid mixing |
| --- | --- | --- | --- |
| 张量 | tensor | tensor shape, tensor layout | treating arrays and tensors as interchangeable |
| 自动求导 | automatic differentiation / Autograd | PyTorch automatic differentiation (Autograd) records computation dependencies | treating Autograd, backward, and the backward pass as one concept |
| 计算图 | computation graph | the computation graph records the dependencies between tensors and operators | mixing execution order, code order, and the computation graph |
| 叶子张量 | leaf tensor | a leaf tensor receives `.grad` by default | using leaf or leaf node directly in the main text |
| 中间张量 | intermediate tensor | an intermediate tensor's gradient becomes observable after calling `retain_grad()` | treating intermediate results, intermediate nodes, and activations as interchangeable |
| 上游梯度 | upstream gradient | `backward(gradient)` receives the upstream gradient | using upstream or grad output directly in the main text |
| 向量—雅可比积 | vector-Jacobian product / VJP | a non-scalar output passes gradients back through the VJP | writing only vector-Jacobian product without explaining it |
| 反向保存张量 | saved tensors | the forward pass saves the tensors the backward pass needs; the API writes `saved_tensors` | mixing saved tensor, saved activations, and intermediate gradients |
| 梯度汇合 | gradient accumulation at branches | gradients from multiple backward paths are added at the branch merge point | confusing it with gradient accumulation across micro-batches |
| 损失 | loss | the loss connects the model output with the supervision target; the variable is written `loss` | using loss directly in the main text |
| 激活 | activation | activations are produced by the forward pass and consumed by the backward pass | equating it with every intermediate tensor |
| 数据类型 | data type / dtype | dtype, low-precision dtype | mixing precision type and data precision |
| 前向传播 | forward pass | the forward pass produces intermediate state | using forward and inference forward without explanation |
| 反向传播 | backward pass | the backward pass computes gradients | switching freely between the short form and backward computation |
| 优化器 | optimizer | the optimizer reads parameter gradients and updates the parameters; the API writes `optimizer.step()` | using optimizer directly in the main text |
| 学习率调度器 | learning-rate scheduler | the learning-rate scheduler advances on the agreed optimizer update step | writing only scheduler in the main text without stating the object |
| 优化器更新步 | optimizer step | the scheduler updates by optimizer step | confusing it with micro-batch as the same “step” |
| 微批次 | micro-batch | the forward and backward pass of one micro-batch | mixing training batch and global batch |
| 梯度累积 | gradient accumulation | one update after several micro-batches | accumulated batch, gradient piling |
| 混合精度 | mixed precision | BF16 / FP16 mixed-precision training | equating BF16 support directly with native acceleration |
| 参数量 | parameter count | parameter count, trainable parameter count | equating parameter scale with memory usage |
| 浮点运算量 | FLOPs | theoretical FLOPs, actual throughput | mixing FLOPs and FLOP/s |

## Model Architecture and Attention

| Chinese canonical term | English / abbreviation | Recommended usage | Avoid mixing |
| --- | --- | --- | --- |
| Transformer 块 | Transformer block | the Attention, MLP, and residual path of one block | using layer or block without stating the granularity |
| 残差路径 | residual path | the residual path connects a sublayer's input and output | switching freely between residual connection and skip connection |
| 多头注意力 | multi-head attention / MHA | MHA keeps K/V for each head | not distinguishing the multi-head mechanism from attention heads |
| 分组查询注意力 | grouped-query attention / GQA | GQA lets several Q heads share a KV head | grouped attention |
| 多头潜在注意力 | multi-head latent attention / MLA | MLA compresses the latent representation of K/V | latent attention, or MLA without explanation |
| 旋转位置编码 | rotary position embedding / RoPE | RoPE injects relative position information into Q/K | treating position encoding and position embedding as interchangeable |
| 均方根归一化 | RMS normalization / RMSNorm | RMSNorm does not perform mean subtraction | writing RMSNorm and LayerNorm interchangeably |
| 前馈网络 | feed-forward network / FFN | FFN / MLP sublayer | using FFN or MLP without stating they are equivalent here |
| 混合专家 | mixture of experts / MoE | each token activates only some experts | treating sparse model and MoE as interchangeable |
| 状态空间模型 | state space model / SSM | SSM / Mamba is a recurrent-state route | calling SSM directly an Attention variant |

## Post-Training, Preference, and Alignment

| Chinese canonical term | English / abbreviation | Recommended usage | Avoid mixing |
| --- | --- | --- | --- |
| 监督微调 | supervised fine-tuning / SFT | SFT learns instruction format and task behavior | assuming fine-tuning means SFT by default |
| 偏好优化 | preference optimization | preference optimization over offline chosen / rejected pairs | alignment or preference learning without explanation |
| 直接偏好优化 | direct preference optimization / DPO | DPO relies on a reference model and preference pairs | mixing preference loss and DPO |
| 近端策略优化 | proximal policy optimization / PPO | PPO uses signals such as policy, reward, and value | equating RLHF with PPO |
| 组相对策略优化 | group relative policy optimization / GRPO | GRPO normalizes by intra-group returns for the same prompt | group policy optimization |
| 基于人类反馈的强化学习 | reinforcement learning from human feedback / RLHF | RLHF is a class of alignment procedure | equating human preference, reward model, and PPO |
| 可验证奖励强化学习 | reinforcement learning with verifiable rewards / RLVR | RLVR provides rewards through rules or a verifier | equating reward directly with task quality |
| 参考模型 | reference model | the reference model used to constrain policy drift | baseline model without stating the role |
| rollout | rollout | a complete response or trajectory sampled from the current policy | mixing sampling, generation, and rollout |
| 奖励投机 | reward hacking | reward rises while the target capability does not improve | calling every failure reward hacking |

## Inference, KV Cache, and Serving

| Chinese canonical term | English / abbreviation | Recommended usage | Avoid mixing |
| --- | --- | --- | --- |
| 提示词 | prompt | prompt token, request input | not distinguishing prompt from the full request |
| 预填充 | prefill | prefill processes input tokens and builds state | mixing first forward pass and prompt phase |
| 解码 | decode | decode generates tokens autoregressively | mixing generation and inference phase |
| 键值缓存 | key-value cache / KV Cache | KV Cache caches historical K/V | KV cache or kv cache case drift |
| 分页注意力 | PagedAttention | manage KV Cache with a block table | mixing paged cache and PagedAttention |
| 前缀缓存 | prefix cache | reuse already-computed state of a shared prefix | mixing shared prefix and common-prefix cache |
| 连续批处理 | continuous batching | dynamically adding / removing requests at iteration level | dynamic batching without explanation |
| 分块预填充 | chunked prefill | splitting a long prefill into chunks interleaved with decode | mixing chunk prefill and segmented inference |
| 投机解码 | speculative decoding | draft proposes, target verifies and corrects | mixing speculative sampling and speculative inference |
| 草稿模型 / 目标模型 | draft model / target model | draft generates candidates, target verifies | using baseline / candidate in place of model roles |

## Performance, Memory, I/O, and Profiling

| Chinese canonical term | English / abbreviation | Recommended usage | Avoid mixing |
| --- | --- | --- | --- |
| 工作负载 | workload | fixed input, configuration, and run conditions make up a workload | mixing test data, task, and experiment setup |
| 基线 / 候选 | baseline / candidate | compare baseline and candidate under the same workload | unclear control group, option, or model role |
| 探针 | probe | a GPU probe that verifies a local interface or phenomenon | treating a probe as an end-to-end benchmark |
| 冒烟测试 | smoke test | verifies that the environment, interface, or minimal path runs | writing smoke results as performance conclusions |
| 基准测试 | benchmark | a comparable measurement under a fixed workload | mixing test and benchmark |
| 性能分析 | profiling | aggregates hotspots, resource usage, and bottlenecks | equating profile with trace |
| 时间线追踪 | trace | timestamped events and their dependencies | mixing trace, log, and profile |
| 性能回归 | performance regression | performance or quality degrades under the same measurement basis | calling a single fluctuation a regression |
| 激活检查点 | activation checkpointing | recomputation lowers peak activation memory | mixing checkpoint / checkpointing |
| 卸载 | offload | offload state to CPU / NVMe | migration, moving, or offloading without direction |
| 输入输出 | input/output / I/O | input transfer, artifact loading, state transfer, output write-back | calling only disk reads and writes I/O |
| 首 token 延迟 | time to first token / TTFT | TTFT measures the wait for the first output | equating it with end-to-end latency |
| 单 token 时间 | time per output token / TPOT | TPOT measures the pace of subsequent generation | mixing it with first-token latency |

## Communication, Parallelism, and Distribution

| Chinese canonical term | English / abbreviation | Recommended usage | Avoid mixing |
| --- | --- | --- | --- |
| 数据并行 | data parallelism / DP | different ranks process different data shards | mixing it with batch parallelism |
| 张量并行 | tensor parallelism / TP | split tensor computation within a layer | mixing it with the generic term model parallelism |
| 流水线并行 | pipeline parallelism / PP | split the model by block / stage | mixing it with training pipeline or I/O pipeline |
| 专家并行 | expert parallelism / EP | distribute MoE experts across different devices | equating MoE with EP |
| 集体通信 | collective communication | all-reduce, all-gather, reduce-scatter, and so on | mixing communication primitives and network topology |
| 全归约 | all-reduce | aggregate and distribute the same result | mixing reduce and all-reduce |
| rank | rank | the logical index of a distributed process / device | mixing GPU id and node id |
| 全局进程数 | world size | the total number of ranks in one distributed job | mixing machine count and GPU count |
| 通信—计算重叠 | communication-computation overlap | time overlap between communication and parallelizable computation | calling concurrent execution overlap |
| 气泡 | pipeline bubble | an idle interval where the pipeline is underutilized | calling any idle a bubble |

## Operators, Compilation, Triton, and CUDA

| Chinese canonical term | English / abbreviation | Recommended usage | Avoid mixing |
| --- | --- | --- | --- |
| 算子 | operator | a tensor operation or a computation-graph node | equating kernel with operator |
| 内核 | kernel | the kernel implementation executed on the GPU | mixing operator, function, and kernel |
| 算子融合 | operator fusion | eliminate intermediate tensor write-out or reduce launches | equating graph optimization with fusion |
| 图级优化 | graph optimization | rewriting, eliminating, or choosing fusions on the computation graph | the generic term compilation optimization |
| 参考实现 | reference implementation | the PyTorch implementation used as a correctness reference | assuming baseline is reference by default |
| 自动调优 | autotuning | search configurations such as block, warp, and stage | equating manual parameter trials with autotune |
| 占用率 | occupancy | utilization of hardware resources by active warp / block | mixing utilization, throughput, and SM busy |
| 合并访存 | coalesced memory access | adjacent threads access adjacent addresses | mixing contiguous memory and coalesced memory access |
| 共享内存 | shared memory | on-chip storage that threads within a block can share | mixing L2, registers, and shared memory |
| warp | warp | the thread execution group of an NVIDIA GPU | mixing block, thread, and warp |

## Quantization, Deployment, Data Engineering, Agents, and Multimodal

| Chinese canonical term | English / abbreviation | Recommended usage | Avoid mixing |
| --- | --- | --- | --- |
| 量化 | quantization | mapping weights, activations, or KV representations to low bit-width | assuming compression means quantization by default |
| 校准 | calibration | use calibration data to determine the quantization scale or grouping parameters | mixing evaluation, training, and calibration |
| 权重量化 | weight quantization | a scheme that quantizes only weights | mixing W8A16 and all-low-bit |
| 量化产物 | quantized artifact | loadable deployment artifacts such as AWQ / GPTQ / GGUF | calling a QLoRA adapter a quantized artifact directly |
| 产物清单 | artifact manifest | records artifact id, format, source, quality, and compatibility | mixing result JSON and manifest |
| 后端 | backend | execution backends such as vLLM, SGLang | mixing model, framework, and runtime |
| 数据血缘 | data lineage | data source, transformations, and version relationships | equating data paths or file names with lineage |
| 去污染 | decontamination | removing overlap between training and evaluation sets | equating ordinary deduplication with decontamination |
| 检索增强生成 | retrieval-augmented generation / RAG | a combination of retrieval, context construction, and generation | equating RAG with a vector database |
| Agent 轨迹 | agent trajectory | a sequence of multi-step reasoning, tool calls, and environment feedback | equating a single-turn prompt-response with a trajectory |
| 沙盒 | sandbox | an isolated, quota-limited, reproducible Agent execution environment | equating an ordinary development environment with a sandbox |
| 视觉语言模型 | vision-language model / VLM | a model that takes visual and textual input | multimodal model or VLM without a stated scope |
| 视觉 token | visual token | a token output by the vision encoder and fed into the language model | equating image patch with visual token |

## Maintenance Process

1. For a new concept, first search this table and the existing pages, and prefer the established canonical term.
2. When a term genuinely gains a new meaning, add the Chinese name, English name, abbreviation, recommended usage, and easily confused terms.
3. Update the topic `intro`, the group page, and the first mechanism page at the same time; do not perform a mechanical replacement across the whole repository.
4. Code variables, JSON fields, and official APIs prioritize compatibility and are not forcibly translated.
