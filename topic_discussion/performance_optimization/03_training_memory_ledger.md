# 03 Training Inputs, State, and Resource Ledger

## Section Guide

A training step may be waiting for the next batch of data, or may reach the memory peak because parameters, activations, gradients, optimizer state, and temporary workspace reside at the same time. Looking only at GPU utilization or the model parameter count cannot distinguish input starvation, computation overhead, and state capacity.

First check the supply path of the batch from storage to device, then reconstruct the lifecycle and peak of the training state; afterwards compare input, recomputation, offload, sharding, or low-precision strategies, and judge whether the capacity gain turns into training throughput, or moves the cost to another stage.

## How Input Supply Affects the Training Step

| Stage | Object to observe | Common problem | Candidate action |
|:---|:---|:---|:---|
| Read and parse | Files, samples, random access, and CPU time | Storage wait, repeated parsing, small-file overhead | Sequential layout, caching, parallel reads |
| Batching and padding | Effective token count, length distribution, effective token ratio | Invalid padding adds computation, and batching is too slow | Length bucketing, sample packing, prefetching |
| Pinned memory and H2D | Batch bytes, copy time, copy stream | Synchronous copies block device computation | Pinned memory, asynchronous transfer, double buffering |
| Device consumption | Batch fetch wait, computation interval, queue depth | The GPU waits for the next batch, or prefetching uses too much host memory | Adjust the number of data loading processes, the prefetch depth, and the batch size |

## Which Training States Together Form the Peak

The memory peak depends on the objects still resident at the same moment. Record object sizes, creation and release moments, and whether the underlying storage is shared, then check them against runtime statistics; adding up the independent maxima of each stage overestimates the peak. Record the theoretical object bytes, allocated memory, and allocator-reserved memory separately.

| Object | Common residency stage | Main influencing factor | Typical candidate strategy |
|:---|:---|:---|:---|
| Parameters and high-precision master weights | The whole training process | Model scale, data type, whether a copy is made | Mixed precision, quantization, and sharding |
| Gradients and optimizer state | Retained by the training loop after the first allocation; the update and zeroing method affects the release moment | Trainable parameter scale, optimizer, number of devices | State sharding, offload, low-precision optimizer state |
| Activations | From the forward pass to the corresponding backward pass | Batch, sequence length, number of layers, attention | Recomputation, offload, reordering the computation |
| Workspace and temporary tensors | A specific operator or communication stage | Compute kernel, shapes, collective communication, concurrency | Operator path, layout, and scheduling |
| Communication buffers | Collective communication and synchronization windows | Parallel strategy, topology, bucketing | Bucketing, sharding, communication-computation overlap |

![Training state lifecycle and memory peak overlap](../../docs/public/topic_discussion/performance_optimization/training_state_peak_overlap.svg)

## How Different Training Forms Change the Resource Ledger

The training objective determines the number of models, the update state, and the generation stage. SFT can perform a full-parameter update or use LoRA; the reference model of GRPO depends on whether the corresponding KL constraint is enabled. Record the actual configuration; do not add up a fixed set of memory from the algorithm name alone.

| Training form | Resource objects added or changed | Main performance problem | Minimum evidence |
|:---|:---|:---|:---|
| Full-parameter SFT | Full parameters, gradients, optimizer state, activations | Whether the update state and activations exceed the budget | Step time, effective token throughput, peak memory, validation quality |
| LoRA / QLoRA | Adapters, a frozen or quantized base, smaller optimizer state | Whether the capacity drop buys dequantization or data path overhead | Trainable parameters, peak, throughput, adapter artifact, quality |
| DPO | Policy model, reference model, chosen/rejected response paths | Whether multiple forward passes and the response length distribution dominate the step time | Model residency, paired response token counts, step time, preference quality |
| PPO | Policy, reference, reward, and value models, trajectory buffer | Whether multi-model residency and the trajectory generation/update ratio are unbalanced | Trajectory generation time, update time, peak, reward, and task quality |
| Verifiable-reward training such as GRPO | Policy model, multiple responses, verification results; the reference model depending on the KL configuration | Whether group sampling and the verifier limit effective update throughput | Responses per prompt, trajectory throughput, verification time, effective sample rate |

![Resource paths of post-training workloads](../../docs/public/topic_discussion/performance_optimization/post_training_resource_paths.svg)

## How to Verify the Time–Capacity Trade-off

First fix the task and the effective batch, then compare one single change. Gradient accumulation allows reducing the micro-batch to reduce the activations saved by a single forward pass, but usually does not reduce parameters, gradients, or optimizer state; shortening the sequence changes the training context, so a separate data and quality control should be set up. Input waiting can be checked with the [PERF-INPUT input pipeline experiment](../../02_PyTorch_Algorithms/PERF-INPUT_Training_Input_Pipeline_Performance.ipynb), and peak objects can be checked against the [PERF-MEMORY-TIMELINE residency timeline experiment](../../02_PyTorch_Algorithms/PERF-MEMORY-TIMELINE_Memory_Residency_and_Peak_Overlap.ipynb).

| Phenomenon | Evidence to confirm first | Comparable candidate | Re-measurement that cannot be omitted |
|:---|:---|:---|:---|
| Activations dominate the peak | Saved tensors, sequence length, forward/backward overlap | Recomputation, offload; reduce the micro-batch and accumulate gradients under a fixed effective batch | Step time, effective throughput, quality, and failure state |
| Optimizer state dominates the peak | Parameter scale, optimizer and parameter copies | Low-precision state, ZeRO, an alternative optimizer | Communication, convergence, and the recovery path |
| Communication buffers or workspace raise the peak | Collective communication timeline, bucketing, workspace lifecycle | Bucketing, parallel configuration, operator path | Exposed communication, scaling efficiency, and correctness |
| The input stage is exposed on the critical path | Batch fetch wait, H2D, and device idle intervals | Prefetching, sample packing, asynchronous transfer | Effective token throughput, host memory, and data consistency |
| Trajectory generation or the verifier dominates the total duration | Sampling/update ratio, number of multiple responses, verification wait | Parallel sampling, batching, asynchronous verification | Policy freshness, effective sample rate, quality, and failure retries |
| Multi-model residency exceeds the budget | The device location, precision, and overlap interval of each model | Separate pools, offload, a shared base, staged execution | State handover, communication, throughput, and numerical consistency |
