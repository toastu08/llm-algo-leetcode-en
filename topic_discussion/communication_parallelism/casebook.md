# Communication and Parallelism Troubleshooting Handbook

This handbook is organized by multi-GPU experiment symptoms. When studying the topic systematically for the first time, enter through the [communication and parallelism problem chain](./walkthrough.md); when you already face a capacity, synchronization, load, or scaling-efficiency problem, locate it in the table below, then go to the corresponding main page to fill in the evidence.

## Usage

1. First confirm what is being sharded: training state, layers, tensors, context, experts, or requests.
2. Then check whether the collective communication, payload, call frequency, topology, and load match that sharding.
3. Finally check the recovery conditions, and re-measure with a fixed workload to form an adopt, tune, or reject conclusion.

![Locating parallel evidence gaps from multi-GPU experiment symptoms](../../docs/public/topic_discussion/communication_parallelism/parallel_symptom_diagnosis.svg)

## Symptom Index

| Symptom | Check first | Evidence to add | Which page to go to |
|:---|:---|:---|:---|
| More GPUs but no clear throughput gain | Collective communication, payload, topology, and the max-rank time | Call count, effective bandwidth, max-rank time, scaling efficiency | [02 Data Parallelism and Synchronization](./02_data_parallel_and_synchronization.md), [06 Communication Profiling and Overlap](./06_communication_profiling_and_overlap.md) |
| Memory drops but step time gets worse | Temporary parameter aggregation, communication buffers, offload, and checkpointing | Lifecycle peak, All-Gather/Reduce-Scatter, step time | [03 State Sharding and ZeRO](./03_state_sharding_and_zero.md) |
| The pipeline runs but the bubble is large | Stage partitioning, micro-batch, and dependency timing | Per-stage time, active slots, bubble ratio | [04 Model and Context Sharding](./04_pipeline_and_tensor_parallel.md) |
| TP or CP communication rises quickly with scale | Head / tensor layout, sequence sharding, and synchronization frequency | Collective bytes, call count, context-length sweep | [04 Model and Context Sharding](./04_pipeline_and_tensor_parallel.md), [06 Communication Profiling and Overlap](./06_communication_profiling_and_overlap.md) |
| EP shows overflow or throughput jitter | Capacity, routing skew, dispatch/combine | expert counts, dropped tokens, All-to-All bytes, max/mean load | [05 Dynamic Routing and Load](./05_expert_parallel_and_communication_hotspots.md) |
| Serving replicas have normal average load but P99 degrades | Queues, routing, cache locality, and instance hotspots | Per-replica queue, cache hits, TTFT / TPOT, P95/P99 | [05 Dynamic Routing and Load](./05_expert_parallel_and_communication_hotspots.md), [07 Multi-GPU Benchmark and Decision](./07_benchmark_and_parallel_decision.md) |
| A collective hangs or times out after launch | World size, rank, process groups, and collective call order | Per-rank logs, the last collective entered, NCCL errors | First check the [experiment Quickstart](./quickstart.md), then return to [02 Data Parallelism and Synchronization](./02_data_parallel_and_synchronization.md) |
| Output after sharding does not match the single-GPU baseline | Shard boundaries, aggregation order, positional encoding, and numerical precision | Single-rank local results, tensors before and after aggregation, error threshold | [04 Model and Context Sharding](./04_pipeline_and_tensor_parallel.md) |
| Resident memory drops but transient OOM occurs during execution | Temporary All-Gather, communication buffers, or resharding overlap | Per-stage peak, temporary tensor bytes, collective timeline | [03 State Sharding and ZeRO](./03_state_sharding_and_zero.md), [06 Communication Profiling and Overlap](./06_communication_profiling_and_overlap.md) |
| Total communication time is high but end-to-end time barely changes | Whether communication is already covered by computation | Trace timeline, exposed communication, critical path | [06 Communication Profiling and Overlap](./06_communication_profiling_and_overlap.md) |
| Checkpoint files exist but training cannot resume | State roles, checkpoint ID, rank sharding, and manifest commit status | Missing roles, shard coverage, recovery world size, and load errors | [Part 01 · 28 Fault Tolerance and Checkpointing](../../01_Hardware_Math_and_Systems/28_Fault_Tolerance_and_Checkpointing.ipynb), [07 Multi-GPU Benchmark and Decision](./07_benchmark_and_parallel_decision.md) |
| A single multi-GPU benchmark looks good but the result is not reproducible | Model, inputs, topology, parallelism degree, and measurement protocol | Fixed contract, repeated runs, raw results, and failure records | [07 Multi-GPU Benchmark and Decision](./07_benchmark_and_parallel_decision.md) |

## Troubleshooting Path

### First Verify That Sharding Solved the Original Constraint

State sharding should reduce the resident volume of training state, model-internal parallelism should let the target layer, tensor, or context execute, and replica scaling should increase request-handling capacity. If the original constraint has not improved, continuing to tune communication parameters is pointless.

### Then Explain Why Communication Entered the Critical Path

Write down the exchanged object, the bytes per exchange, the call frequency, and the dependency position, then judge the bottleneck together with the topology and max-rank time. A large total communication volume does not necessarily slow the step; only the part not covered by effective computation directly lengthens the critical path.

### Finally Check Load, Recovery, and the Measurement Protocol

PP stages, EP experts, and serving replicas can all become imbalanced. Averages hide hotspots, so keep the per-rank or per-instance data and compare the baseline with the candidate under the same model, inputs, and hardware.

## When to Enter the Final Decision

Enter main page 07 only after you have at least the following information:

- An explainable single-GPU constraint and the object being sharded;
- World size, process groups, topology, and parallelism degree;
- Collective communication, payload, call frequency, and exposed communication;
- Checkpoint roles, shard coverage, commit status, and recovery conditions;
- Correctness or quality results, and capacity, throughput, or latency metrics;
- Per-rank/instance load, failure records, and repeated-run results.

When the evidence is insufficient, go back to 01–06 and fill in the measurements; when it is complete, enter [07 Multi-GPU Benchmark and Parallel Decision](./07_benchmark_and_parallel_decision.md) to form an adopt, tune, or reject conclusion.
