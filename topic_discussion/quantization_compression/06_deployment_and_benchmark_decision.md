# 06. Artifact, Execution, and Workload Decision

## Learning Questions

A weight, activation, training-adaptation, or KV Cache candidate enters engineering decisions only after the target system accepts it, the expected execution path is hit, and its quality and resource gains are repeated under a fixed workload. The output is an `accept / tune / reject` conclusion with its applicable conditions, together with the manifest, raw results, and failure records that let that conclusion be traced.

## Task5: Verify the Artifact and the Real Execution Path

A quantization candidate must pass through five stages in order. Quantization method, numeric format, artifact format, execution backend, and compute kernel are five different fields; only execution evidence shows which compute path was actually used.

`Quantized artifact locatable → Loader recognizes it → Execution backend can run it → Compute kernel / fallback path confirmed → Workload comparable`

![Quantized artifact entering the project decision after execution verification](../../docs/public/topic_discussion/quantization_compression/artifact_execution_decision.svg)

### From Quantized Artifact to Execution Path

| Stage | Question to answer | Minimum evidence | Handling when it fails |
|:---|:---|:---|:---|
| Quantized artifact | Can the files, configuration, and source be traced? | Model revision identifier, quantization configuration, artifact manifest, hash | Go back to candidate generation or artifact organization |
| Loader | Does the target loader recognize the format and metadata? | Loader/execution backend version, load log | Record the compatibility failure; do not enter performance comparison |
| Execution backend | Is the request completed by the target execution stack? | Execution backend configuration, hardware, run log | Check format support or change the execution path |
| Compute kernel | Is the expected low-precision compute kernel hit? | Data type, compute kernel or profiler evidence, fallback path | Do not write a smaller file as a speed gain |
| Workload | Do quality, capacity, and performance reach the target? | Fixed input, baseline/candidate, repeated runs | Continue tuning or reject the candidate according to the failed items |

### Training and Inference Use Different Evidence

Training-adaptation artifacts are usually adapters or merged models; inference quantized artifacts contain quantized weights and metadata for the loader and the execution backend. The two can connect, but they must go through an explicit conversion and independent re-measurement.

| Workload | Main evidence | Evidence it cannot replace |
|:---|:---|:---|
| Low-bit training | Convergence, validation quality, peak VRAM, per-step time, training throughput | Inference execution backend, TTFT, TPOT, and serving throughput |
| Offline or online inference | Independent quality, load and run VRAM, latency, throughput, compute kernel/fallback path | Adapter update correctness and training stability |
| Performance attribution | Byte count, bandwidth, compute path, and end-to-end change | Local timing or file size without a fixed workload |

## Task6: Decide Under a Fixed Workload

### Fixed Comparison Contract

Baseline and candidate use the same model source, tokenizer, input, and run conditions, and only the explicitly registered candidate variable is changed.

| Field group | What must be fixed or recorded |
|:---|:---|
| Quantized artifact | Model revision identifier, path, quantization method, format, configuration, calibration summary, artifact manifest |
| Execution environment | Hardware, driver, PyTorch, loader, execution backend, compute kernel / fallback path |
| Workload | Input prompt or dataset, input/output length, batch, concurrency, warmup, repetition count, sampling parameters |
| Results | Quality, VRAM, TTFT, TPOT, end-to-end latency, throughput, P95/P99, raw logs |
| Decision | Baseline/candidate, quality threshold, resource budget, evidence level, failure reason |

### How Evidence Connects

Different stages can reuse results that have already been produced, but they must keep the source, version, and workload, so that training quality, offline quantization error, and serving performance are not treated as the same kind of evidence.

| Semantic asset | Evidence delivered to the next stage | Conditions for use |
|:---|:---|:---|
| Training-adaptation artifact | Adapter / merged model, training quality, conversion record | Used when PTQ quality is insufficient and training adaptation is needed |
| Quantized artifact manifest | Manifest, calibration/evaluation isolation, quality threshold, loader compatibility | Only after passing can it enter a same-basis performance comparison |
| Floating-point baseline | Fixed workload, execution backend, run environment, and raw results | Provides a reference under the same conditions for the quantization candidate |
| Deployment run record | Format metadata, compute kernel/fallback path, resource and quality results | Forms a deployable candidate and a preliminary decision |
| Serving performance record | Latency, throughput and capacity configuration, tail latency, failure record | Selects the final configuration according to the target SLO |

### Decision Rules

The final report should state the compression object, execution path, quality change, resource and performance change, failure records, and scope of application. When a specific failure occurs, use the [quantization troubleshooting manual](./casebook.md) to look back at 01–05; before moving to heterogeneous devices, also run the [runtime compatibility check](../deployment_heterogeneous/07_accelerator_runtime_compatibility.md).

| Decision | Condition | Next step |
|:---|:---|:---|
| `accept` | Quality and resources both meet the target, the execution path is clear, and repeated runs point the same way | Fix the quantized artifact, configuration, and scope of application |
| `tune` | The candidate runs, but calibration, granularity, execution backend, workload, or repeated evidence is insufficient | Adjust only one variable and re-measure |
| `reject` | It cannot be loaded, quality is below the threshold, or the resource cost exceeds the budget | Go back to candidate generation or switch routes |
