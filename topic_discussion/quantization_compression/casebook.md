# Quantization Troubleshooting Manual

This manual is organized by experiment symptom. When studying quantization systematically for the first time, start from the [quantization problem chain](./walkthrough.md); if you have already hit a quality, capacity, loading, or performance problem, locate it in the table below first, then go to the corresponding mechanism page to add evidence.

## How to Use

1. First confirm the object where the problem occurs: weights, activations, training state, or KV Cache.
2. Then distinguish whether the problem belongs to numerical error, the quantized artifact, the execution path, or the target workload.
3. Re-measure according to the "missing evidence"; once the evidence is complete, go to [06 Artifact, Execution, and Workload Decision](./06_deployment_and_benchmark_decision.md) to form `accept / tune / reject`.

![Locating quantization evidence gaps from experiment symptoms](../../docs/public/topic_discussion/quantization_compression/quantization_symptom_diagnosis.svg)

## Symptom Index

| Symptom | Check first | Evidence to add | Which page to go to |
|:---|:---|:---|:---|
| The weight file gets smaller, but the model still does not fit in VRAM | Load peak, scale factor metadata, temporary workspace, memory allocator reservation | Peak before and after loading, resident VRAM, artifact manifest | [01 Object and Error](./01_quantization_object_and_error.md), [04 Weight Quantization](./04_weight_only_compression.md) |
| Task quality drops after quantization | Calibration distribution, sensitive layers, granularity, outliers, and the independent evaluation set | Weight/logit error, task quality, failure samples | [02 PTQ and QAT](./02_ptq_and_qat_timing.md), [04 Weight Quantization](./04_weight_only_compression.md) |
| VRAM drops but latency or throughput does not improve | Dequantization position, target compute kernel, fallback path, whether the workload is bandwidth-bound | Compute kernel/profiler, TTFT, TPOT, throughput, and temporary workspace | [05 Runtime Quantization Path](./05_fp8_and_kv_cache_quantization.md), [06 Execution and Decision](./06_deployment_and_benchmark_decision.md) |
| The quantized artifact loads, but the runtime falls back to floating point | Quantization configuration, loader, execution backend version and support matrix | Loader log, actual data type, compute kernel / fallback path record | [06 Execution and Decision](./06_deployment_and_benchmark_decision.md) |
| Long context or high concurrency is still limited | KV Cache data type, granularity, context length, concurrency, and cache policy | Cache ledger, quality, TPOT, concurrency capacity | [05 Runtime Quantization Path](./05_fp8_and_kv_cache_quantization.md) |
| QLoRA is unstable or shows no clear resource savings | Compute data type, trainable parameters, activations, optimizer state, and model checkpoints | Loss / quality, peak VRAM, per-step time, adapter manifest | [03 Low-Bit Training Adaptation](./03_low_bit_training_adaptation.md) |
| Results from different execution backends cannot be compared | Model / tokenizer revision identifier, input tokens, quantization format, and sampling configuration | Fixed workload, environment version, raw result JSON | [06 Execution and Decision](./06_deployment_and_benchmark_decision.md) |

## Troubleshooting Path

### Capacity Does Not Drop by the Theoretical Ratio

First separate file size, load peak, runtime resident VRAM, and peak VRAM. Smaller weights only mean the storage representation changed; scale factors, zero points, temporary dequantization tensors, and temporary workspaces still occupy VRAM. If weights are no longer the main object, keep checking activations, training state, or KV Cache instead of continuing to lower the weight bit width.

### Quality Drops Beyond the Threshold

First confirm that the calibration set and the final evaluation set are isolated, then compare granularity, group size, outliers, and sensitive layers. When the PTQ error is small, continue optimizing calibration or the weight method; if the error still exceeds the threshold and a training budget is available, then move to QAT or low-bit training adaptation. Do not use the error on the calibration set as a direct substitute for task quality.

### Low Bits Bring No Speed Benefit

Confirm whether the target execution backend hits the low-bit compute kernel, and whether dequantization, scale factor reads, and temporary workspaces cancel the bandwidth gain. Long prefill, short decode, a single request, and high concurrency may lead to different conclusions, so a floating-point baseline under the same workload must be kept.

### Quantized Artifact, Loader, and Execution Backend Mismatch

Record the quantization method, numeric format, quantized artifact format, loader, execution backend, and compute kernel separately. GPTQ and AWQ describe error-control methods, INT4 and FP8 describe the representation, and GGUF describes a file format; these fields cannot be merged into one "quantization type". A fallback path that is not stated should be judged `tune`, and cannot be written as successful low-precision execution.

### KV Cache Still Limits Context and Concurrency

Weight quantization does not automatically reduce the KV Cache. Check the quantization granularity of K/V, the dynamic scale factors, the high-precision residual window, the append state, and the dequantization position, and measure quality and TPOT at the same time. When capacity increases but decode slows down, the gain must be re-judged under the target concurrency.

### Low-Bit Training Resource or Stability Anomaly

A low-bit base for QLoRA does not mean that activations, gradients, and optimizer state all use low bits. First confirm the trainable parameters, compute data type, and training state ledger, then check the sequence length, micro-batch, gradient accumulation, and model checkpoints. The training artifact is an adapter or a merged model, which is not the same as an inference quantized artifact.

## When to Move to the Final Decision

Enter main text 06 only when all of the following information is present at the same time:

- A traceable model, tokenizer, quantization configuration, and quantized artifact;
- Independent quality results and failure samples;
- Resource, latency, or throughput results that use the same input and execution conditions as the baseline;
- Loader, execution backend, compute kernel, or fallback path evidence;
- Raw logs, result JSON, and an explicit scope of application.

When the quantized artifact or execution evidence is missing, keep re-measuring; when quality misses the target, go back to 02–05 to adjust the mechanism; once the evidence is complete, proceed to [06 Artifact, Execution, and Workload Decision](./06_deployment_and_benchmark_decision.md).
