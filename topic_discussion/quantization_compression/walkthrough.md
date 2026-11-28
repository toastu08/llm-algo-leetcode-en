# Quantization Question Chain: From Numerical Representation to Cross-Workload Decisions

Quantization selection starts from the object and the workload constraints, not from the algorithm name. Training may be limited by model-state capacity, numerical stability, and throughput; inference may be limited by weight residency, activation bandwidth, KV Cache capacity, or the low-precision execution path. Different problems correspond to different quantization objects, intervention timing, and verification methods.

The whole reading path uses a single causal chain:

`Object and representation → calibration statistics → scale factor / quantization granularity → quantization error → quantized artifact → loader / compute kernel / execution backend → workload evidence → conditional decision`

The main text pages explain each node, and the paragraphs below explain how these nodes connect.

## How to Use This Set of Figures

The roadmap at the topic entry gives the Task0–6 order, and the knowledge map supports looking up mechanisms, execution assets, and evidence by quantization object. This page does not repeat the two overview figures; instead, it uses local figures to continue answering “how error propagates, how training and inference branch, how execution evidence escalates, and how candidates enter the final decision”.

## Segment 1: First locate the constraint and the compression object

First determine whether the problem comes from weights, activations, training state, or the KV Cache. Weight quantization mainly changes the model's resident capacity and weight-read bandwidth; activation quantization affects intermediate state, operator execution, and numerical stability; training-state quantization affects the capacity and stability of parameter updates; KV Cache quantization affects the cache capacity, read/write bandwidth, and concurrency ceiling of long-context requests.

If the object is not determined, directly comparing INT4, INT8, or FP8 is meaningless. It is also necessary to clarify whether the goal is to reduce memory, reduce bandwidth, increase concurrency, or match a particular hardware compute kernel.

See [01 Quantization Objects, Representation, and Error](./01_quantization_object_and_error.md). That page establishes the shared baseline for scale factors, zero points, quantization granularity, and error sources.

![Quantization objects: weights, activations, training state, and KV Cache](../../docs/public/topic_discussion/quantization_compression/quantization_objects.svg)

## Segment 2: Understand how error enters the system

Quantization maps continuous floating-point values to a finite set of discrete levels. Scale factors, zero points, grouping granularity, outlier handling, and calibration data jointly determine the mapping error. The error may stay at the weight layer, or it may accumulate into output quality through matrix multiplication, activations, or KV Cache reads and writes.

Therefore, bit width only indicates the representation range and a storage lower bound; it cannot by itself indicate task quality or runtime speed. Quantization error must be aligned with the target evaluation set, input distribution, and serving workload.

This part connects [01 Quantization Objects, Representation, and Error](./01_quantization_object_and_error.md) with [02 Timing of PTQ and QAT](./02_ptq_and_qat_timing.md).

![How quantization error propagates from local mapping to model output](../../docs/public/topic_discussion/quantization_compression/quantization_error_propagation.svg)

## Segment 3: Decide when quantization intervenes

PTQ suits fast calibration and deployment trials for an existing model; only when PTQ's quality loss exceeds the boundary and a training budget remains should QAT or quantization-aware fine-tuning be considered. QLoRA is a low-bit adaptation path under constrained training memory, focused on reducing trainable state and maintaining task quality; it does not amount to completing inference-side weight quantization.

The choice must account for calibration cost, training cost, verification cost, and deployment benefit together. Do not skip the PTQ baseline because QAT can theoretically recover quality, and do not treat QLoRA results as GPTQ, AWQ, or GGUF inference results just because QLoRA uses a low-bit base.

See [02 Timing of PTQ and QAT](./02_ptq_and_qat_timing.md), [QUANT-QAT Quantization-Aware Training](../../02_PyTorch_Algorithms/QUANT-QAT_Quantization_Aware_Training.ipynb), and [03 Low-Bit Training Adaptation](./03_low_bit_training_adaptation.md).

![Timing of PTQ and QAT](../../docs/public/topic_discussion/quantization_compression/ptq_qat_timing.svg)

## Segment 4: Distinguish methods, formats, and execution paths

When entering weight quantization, three layers must be kept separate: GPTQ / AWQ are error-control methods, INT4 / INT8 / NF4 / FP8 are numerical representations, and GGUF is a file format and deployment packaging; Transformers, bitsandbytes, vLLM, llama.cpp, and TensorRT-LLM determine how the artifact is loaded and executed.

The same representation may take different dequantization and matrix-multiplication paths on different execution backends. A smaller model file only shows that the storage representation changed; whether runtime memory decreases, whether a low-bit compute kernel is used, and whether throughput improves must be verified by the target execution backend.

See [04 Weight Quantization and Post-Training Compression](./04_weight_only_compression.md), [53 Activation Quantization and SmoothQuant](../../02_PyTorch_Algorithms/53_Activation_Quantization_and_SmoothQuant.ipynb), [QUANT-MIXED-BIT Mixed-Bit Allocation](../../02_PyTorch_Algorithms/QUANT-MIXED-BIT_Mixed_Bit_Allocation.ipynb), [05 Runtime Quantization Paths](./05_fp8_and_kv_cache_quantization.md), and [54 K/V Quantization Strategies](../../02_PyTorch_Algorithms/54_KV_Cache_Quantization_Strategies.ipynb).

![Weight quantization and runtime low-precision paths](../../docs/public/topic_discussion/quantization_compression/weight_only_compression.svg)

![Path split across activation quantization, FP8 execution, and KV Cache quantization](../../docs/public/topic_discussion/quantization_compression/fp8_kv_cache.svg)

## Segment 5: Put candidates back into the target workload

Training and inference cannot share one conclusion. Training compares fixed data and update conditions, observing stability, quality, and training resources; inference compares a fixed model, input, and execution backend while replacing only the quantization candidate. CPU mechanisms, local GPU execution, quantized artifact generation, and execution-backend benchmarks use different evidence levels and cannot substitute for one another.

See [06 Artifact, Execution, and Workload Decision](./06_deployment_and_benchmark_decision.md).

![Fixed comparison contract for training and inference quantization](../../docs/public/topic_discussion/quantization_compression/workload_evidence_matrix.svg)

## Segment 6: Form a conditional decision

The final judgment is not “which quantization is most advanced”, but whether a candidate can simultaneously meet the quality and resource thresholds under the specified model, hardware, execution backend, and workload. The training branch delivers training-quality and resource evidence, and the inference branch delivers quantized-artifact, execution-path, and serving evidence; [06 Artifact, Execution, and Workload Decision](./06_deployment_and_benchmark_decision.md) gives `accept / tune / reject` and the applicable scope in one place.

![From quantized artifact to target-workload decision](../../docs/public/topic_discussion/quantization_compression/artifact_execution_decision.svg)

## Compression Extension: Pruning, Distillation, and Structured Sparsity

The current mature route is still mainly quantization. Pruning requires additional maintenance of masks, sparsity schedules, and recovery training state; distillation requires teacher / student versions, a distillation loss, and independent evaluation; structured sparsity also requires the target hardware and compute kernel to support the same pattern. These states cannot be compressed into an auxiliary field of a quantized artifact.

To compare these paths, go to [07 Pruning, Distillation, and Structured Sparsity](./07_pruning_distillation_and_structured_sparsity.md). That page establishes the division of labor between compression objects and evidence; concrete training implementations, sparse compute kernels, and real projects remain future work.
