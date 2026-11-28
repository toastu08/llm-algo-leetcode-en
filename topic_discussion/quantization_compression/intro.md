# Quantization and Compression

> Topic type: cross-cutting support　Capability outcome: trade-offs across numerical representation, quality, resources, and execution path

Research on quantization and compression examines how to reduce capacity, bandwidth, and compute cost with a more compact representation or structure while keeping numerical error, quality risk, and execution conditions within an acceptable range. Weights, activations, training state, and the KV Cache live in different lifecycles, so their granularity, calibration method, and verification metrics must be chosen separately.

This path first establishes the shared mechanisms of representation, calibration, and error, then branches into low-bit training and inference quantization, and finally checks training assets, quantized artifacts, compute kernels, and the target workload. Pruning, distillation, and structured sparsity serve as compression extensions and follow the same “object—mechanism—execution—evidence” judgment framework.

## Learning Path

Use the table below when studying in Task order; to follow the causal relationships in sequence, go to the [quantization question chain](./walkthrough.md); when quality, capacity, loading, or throughput behaves abnormally, use the [quantization troubleshooting manual](./casebook.md); for terminology differences, consult the [topic glossary](./glossary.md).

Task0–2 establish the shared mechanisms, Task3 and Task4 carry the training and inference branches respectively, Task5 checks assets and execution paths, and Task6 makes decisions within a fixed workload. The current training branch covers low-bit bases, adapters, and QAT; optimizer-state and gradient quantization remain to be built.

| Task / Topic | Question to answer at this stage | Learning entry and verification exit | Learning order | Main text entry |
|:---|:---|:---|:---|:---|
| Task0 · Quantization object, lifecycle, and evidence | When do weights, activations, training state, and the KV Cache exist, and how are local numerical evidence and workload evidence distinguished? | Foundation: [Part 00 · 05 Tensor](../../00_Prerequisites/05_PyTorch_Tensor_Fundamentals.ipynb) → [Part 01 · 01 Data Types and Precision](../../01_Hardware_Math_and_Systems/01_Data_Types_and_Precision.ipynb) | Object → lifecycle → risk → evidence level | [01 Quantization Objects, Representation, and Error](./01_quantization_object_and_error.md) |
| Task1 · Numerical representation, quantization parameters, and granularity | Given a floating-point range, how is it mapped to a low-precision grid; how much representation error and quantization-parameter metadata do per-tensor, per-channel, and per-group schemes each introduce? | Core: [Part 01 · 21 Quantization Theory](../../01_Hardware_Math_and_Systems/21_Quantization_Theory_and_INT4_INT8.ipynb) → [Part 02 · 25 W8A16](../../02_PyTorch_Algorithms/25_Quantization_W8A16.ipynb) | Code values and data types → scale factor / zero point → granularity state → error–metadata comparison → dequantization | [01 Quantization Objects, Representation, and Error](./01_quantization_object_and_error.md) |
| Task2 · Calibration range, clipping, and error verification | Once the bit width, representation, and granularity are fixed, which calibration samples and statistics should determine the range, and how does clipping balance rounding error and saturation error? | Core: [Part 02 · 52 Calibration Range and Clipping](../../02_PyTorch_Algorithms/52_Quantization_Calibration_and_Error.ipynb); 25 from Task1 provides the representation prerequisite | Calibration distribution → range candidates → rounding / clipping error → independent verification → freeze quantization parameters | [02 Calibration Protocol and PTQ/QAT Branching](./02_ptq_and_qat_timing.md) |
| Task3 · Low-bit adaptation and training-assisted quantization | How do you train adapters when memory is constrained; when PTQ quality is insufficient, how does QAT adapt to quantization noise? | Core: [Part 02 · 26 QLoRA](../../02_PyTorch_Algorithms/26_QLoRA_and_4bit_Quantization.ipynb) and [QUANT-QAT](../../02_PyTorch_Algorithms/QUANT-QAT_Quantization_Aware_Training.ipynb); Exit: [65 QLoRA Selection](../../02_PyTorch_Algorithms/65_QLoRA_Selection_Project.ipynb) | QLoRA: low-bit base → adapter; QAT: fake quantization → error adaptation → conversion; optimizer-state / gradient quantization to be built | [03 Low-Bit Training Adaptation](./03_low_bit_training_adaptation.md) |
| Task4 · Inference quantization and bit-width allocation | Which quantization method should be used for weights, activations, compute formats, and KV state respectively? | Weights: [40 GPTQ / AWQ](../../02_PyTorch_Algorithms/40_GPTQ_and_AWQ_Weight_Quantization.ipynb); Activations: [53 SmoothQuant](../../02_PyTorch_Algorithms/53_Activation_Quantization_and_SmoothQuant.ipynb); Compute: [41 FP8](../../02_PyTorch_Algorithms/41_FP8_Runtime_Low_Precision_Paths.ipynb); State: [54 KV Cache](../../02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies.ipynb); Allocation: [Mixed-bit](../../02_PyTorch_Algorithms/QUANT-MIXED-BIT_Mixed_Bit_Allocation.ipynb) | Simple baseline → statistics-driven algorithm → selection by object → mixed bit width | [04 Weight Quantization](./04_weight_only_compression.md) → [05 Runtime Quantization Paths](./05_fp8_and_kv_cache_quantization.md) |
| Task5 · Quantized artifact and execution path verification | Can the target system consume the candidate correctly, can the training artifact be recovered, and does the inference artifact hit the declared low-precision compute kernel without silent dequantization or fallback? | Input: adapters / merged models from Task3 and quantized artifacts / runtime configurations from Task4; verification exit: [82 Quantization Artifact Evaluation](../../02_PyTorch_Algorithms/82_Quantization_Artifact_Evaluation_Project.ipynb) | Artifact manifest / hash → save–load round-trip verification → training recovery or loader / execution backend → compute kernel / fallback path | [06 Execution and Benchmark Decision](./06_deployment_and_benchmark_decision.md) |
| Task6 · Quality and performance decisions by workload | Do candidates that passed Task5 reach the quality, capacity, latency, and throughput targets in a fixed training or inference workload? | Training exit: [65 QLoRA Selection](../../02_PyTorch_Algorithms/65_QLoRA_Selection_Project.ipynb); inference project chain: [82 Artifact Admission](../../02_PyTorch_Algorithms/82_Quantization_Artifact_Evaluation_Project.ipynb) → [67 Matched Deployment](../../02_PyTorch_Algorithms/67_Quantized_Inference_and_Deployment.ipynb) → [83 Serving Profile](../../02_PyTorch_Algorithms/83_Quantized_Serving_Profile_Benchmark.ipynb), with [66 Floating-Point Baseline](../../02_PyTorch_Algorithms/66_Inference_Performance_Comparison.ipynb) as an optional historical control | Fix the conditions → branch baseline / candidate → quality and resources → attribution → `accept / tune / reject` | [06 Execution and Benchmark Decision](./06_deployment_and_benchmark_decision.md) |

![Quantization and compression mechanism path: shared mechanisms connect training, inference, and performance](../../docs/public/topic_discussion/quantization_compression/quantization_strategy_map.svg)

![Quantization knowledge map: object, error, execution path, and evidence](../../docs/public/topic_discussion/quantization_compression/quantization_knowledge_map.svg)

## Extension and Cross-Topic Entries

When you need to compare compression methods beyond quantization, go to [07 Pruning, Distillation, and Structured Sparsity](./07_pruning_distillation_and_structured_sparsity.md). That page distinguishes numerical representation, connection or structural changes, and teacher–student objectives, and marks the training, compute-kernel, and project evidence that still needs to be built.

### Backfill on Demand

When you need to explain structural compression, low-level execution, or device compatibility further, backfill the following content according to the actual problem.

| Supplement topic | Notebook entry | Suggested timing |
|:---|:---|:---|
| Tensor Core deep dive | [Part 01 · 23 Tensor Core Deep Dive](../../01_Hardware_Math_and_Systems/23_TensorCore_Deep_Dive.ipynb) | Task4–5; when accumulation precision and compute-kernel conditions need to be explained |
| Attention structure and KV representation | [Part 01 · 04 Attention Memory Optimization](../../01_Hardware_Math_and_Systems/04_Attention_Memory_Optimization.ipynb) | Task4; when structural compression, representation quantization, and cache management need to be distinguished |
| Heterogeneous devices and runtime compatibility | [Part 01 · 34 Heterogeneous Accelerators and Runtime Constraints](../../01_Hardware_Math_and_Systems/34_Heterogeneous_Accelerators_and_Runtime_Constraints.ipynb) | Task5; when data types, quantized artifacts, operators, and runtime support need to be checked |

### Cross-Topic Entries

When you need to continue with training quality and adapters, go to [Post-Training Optimization](../post_training_optimization/intro.md); when TTFT, TPOT, and Serving behavior need to be explained, go to [Inference Optimization](../inference_optimization/intro.md); when capacity, bandwidth, and critical-path gains need to be attributed, go to [Performance Optimization](../performance_optimization/intro.md) and [Performance Analysis](../performance_analysis/intro.md); when devices, runtimes, and fallback paths need to be judged, go to [Deployment and Heterogeneous Systems](../deployment_heterogeneous/intro.md).

## Experiments and Project Exit Points

For a first run, create or resume the environment according to the [experiment Quickstart](./quickstart.md), then use the [experiment assets table](./experiment_assets.md) to choose the experiment ID, model, data, candidates, and result paths; for cross-topic software versions and hardware snapshots, consult the [GPU environment asset table](../../docs/gpu_environment_assets.md). Mechanism pages confirm numerical, quality, or state changes, and project pages then check artifact admission, the real execution backend, and the target workload.

| Evidence stage | Question to answer | Output and entry |
|:---|:---|:---|
| Mechanism evidence | Do the quantization object, error, capacity, or training behavior change as expected? | The CPU calibration search in 52, and the mechanism JSON of 25, 26, 40, 41, 53, 54, Mixed-bit, and QAT |
| Artifact admission | Are artifact lineage, quality, artifact manifest, and target loader acceptable? | `QUANT-ARTIFACT-GATE` / 82 |
| Deployment verification | Is a qualified artifact correctly loaded and executed by the target backend? | `QUANT-INFERENCE-DEPLOY` / 67 |
| Serving decision | Under fixed requests, do quality, capacity, TTFT, TPOT, and throughput reach the targets? | `QUANT-SERVING-PROFILE` / 83 |
