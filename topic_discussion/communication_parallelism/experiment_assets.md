# Communication and Parallelism Experiment Asset Registry

This table registers the Profiles, comparison targets, result paths, and evidence status used by the communication experiments. For environment creation commands, see the [experiment Quickstart](./quickstart.md); for Profiles and isolation relationships, see the [environment asset index](../../docs/gpu_environment_assets.md); the actual dependencies and hardware are written into the result JSON.

## Environment Roles

| Environment ID | Direct entry point | Evidence it can produce |
|:---|:---|:---|
| `PAR-CPU` | Step 4 and the framework conformance check of Part 02 | Two-process Gloo collectives, DTensor layout, context sharding, and the available Pipeline API semantics |
| `PAR-CUDA-MECHANISM` | 27–29, 46–48, PAR-CONTEXT, PAR-REPLICA | Single-node multi-GPU collectives, rank layout, payload, local computation, and exposed communication |
| `PAR-TRAIN-CLUSTER-RAY` (planned) | The cross-node projects of 79, PAR-MODEL-INTERNAL, and 80 | Ray Train manages workers, resource reservation, failure recovery, and task orchestration; the underlying tensor communication is still completed by PyTorch Distributed / NCCL |
| `PAR-SERVING-RAY` (planned) | The cluster Serving path of 81 | Ray Serve manages replicas, placement groups, cross-node workers, and elastic scaling; model execution and cache metrics are still produced by vLLM / SGLang |
| Standalone Serving backend | The single-node path of 81 or the path that does not use Ray | vLLM / SGLang request, model parallelism, replica, and service metrics |

`PAR-CUDA-MECHANISM` does not install Ray. Ray enters a separate environment only when a project needs cross-node resource orchestration, gang scheduling, failure recovery, serving replicas, or elastic scaling; a successfully created placement group cannot replace NCCL correctness, bandwidth, or scaling-efficiency evidence.

## Multi-GPU Validation Matrix

Two RTX 3080s with 20 GB each can complete this topic's two-GPU mechanism validation and the two-GPU baselines of the three projects. Four GPUs are not a prerequisite for every experiment and are used only to validate a two-dimensional device mesh or composite parallelism; six GPUs can be used for scaling curves but are not a first-round acceptance requirement.

| Device condition | Validate first | Conclusion it can form | Not yet extrapolatable |
|:---|:---|:---|:---|
| 2 × RTX 3080 20 GB | 47 → 48 → 27 / 29 / 28 → PAR-CONTEXT / PAR-REPLICA → 46 | Single-node two-GPU collectives, state/tensor/stage/sequence sharding, expert and replica load evidence | Cross-node efficiency, two-dimensional composite parallelism, and large-scale long tails |
| 2 × RTX 3080 20 GB | The two-GPU baselines of 79, 80, and 81; the PP2, TP2, or CP2 single-axis candidates of 87 | Capacity, correctness, and critical path of single-axis candidates under a real model | Gains of two-dimensional meshes such as `TP×PP` and `TP×CP` |
| 4 × GPU | The two-dimensional Device Mesh of 87; more experts/ranks for 80; the replica × model-parallelism combination of 81 | Combined layout, process-group isolation, load, and recovery scope | Cross-machine networking and production-cluster elasticity |

## Mechanism Experiment Registry

| Experiment ID / page | Fixed control | Main metrics | Current status |
|:---|:---|:---|:---|
| `PAR-CANDIDATE-GATE` / Part 01 · 26 | Candidate requirements → environment constraints | Per-rank capacity, link domain, parallelism product, rejection reason | CPU mechanism calculator verified |
| `PAR-CHECKPOINT-RECOVERY` / Part 01 · 28 | Complete state → missing state / shard | Manifest integrity, save overhead, rollback cost, recovery conditions | CPU mechanism calculator verified |
| `PAR-ZERO-STATE` / 27 | DDP → ZeRO-1/2/3 | State bytes, peak memory, communication volume, step time | 5.1–5.4 unified; real multi-GPU pending validation |
| `PAR-PIPELINE-SCHEDULE` / 28 | Single stage → two stages; fill-drain → 1F1B | Bubble, activation peak, stage time, throughput | 5.1–5.4 unified; real multi-GPU pending validation |
| `PAR-TENSOR-LAYOUT` / 29 | Single-GPU MLP → Column/Row TP | Numerical equivalence, collective bytes, latency, memory | 5.1–5.4 unified; real multi-GPU pending validation |
| `PAR-EXPERT-DISPATCH` / 46 | balanced → skewed routing | Capacity, overflow, All-to-All bytes, max/mean load | Page and GPU contract unified; real multi-GPU pending validation |
| `PAR-NCCL-COLLECTIVE` / 47 | AllReduce / AllGather / ReduceScatter × payload | median/P95, effective bandwidth, per-rank time | Shared multi-GPU baseline unified; real multi-GPU pending validation |
| `PAR-OVERLAP-HOTSPOT` / 48 | serial → overlap | Total communication time, exposed communication, overlap ratio, rank imbalance | Shared identity and result fields reused; real multi-GPU pending validation |
| `PAR-CONTEXT-RING` / PAR-CONTEXT | Replicate full K/V → sequence sharding and exchange | Correctness, state bytes, exchanged bytes, latency | Mechanism experiment unified; Ring kernel evidence pending project validation |
| `PAR-REPLICA-ROUTING` / PAR-REPLICA | local / balanced / locality-aware | makespan, per-replica load, queue wait | Forms replica mechanism evidence only |

49 is a CPU strategy-decision page that consumes the assets above; it does not produce GPU results on its own.

## Project Interfaces

Project pages reuse the mechanism fields but must re-fix the real model, inputs, topology, and execution stack; a mechanism JSON cannot directly serve as a project conclusion.

| Stable project ID | Mechanism assets consumed | Evidence the project adds | Current interface status |
|:---|:---|:---|:---|
| `PAR-TRAINING-STATE` / 79 | 27, 47, 48, `PAR-CHECKPOINT-RECOVERY` | Real training memory, throughput, communication, and recovery conditions for DDP / FSDP / ZeRO | Wired to `distributed-benchmark/v1` aggregation; real multi-GPU pending validation |
| `PAR-MODEL-INTERNAL` / 87 | 28, 29, PAR-CONTEXT, 47, 48 | Real-model results for PP / TP / CP and mixed layouts | CPU project built; real execution adapter pending integration |
| `PAR-MOE-EXPERT` / 80 | 47, 46, 48 | Effective tokens, overflow, All-to-All, and the long tail for a real MoE workload | Aggregator wired; real MoE backend pending integration |
| `PAR-DISTRIBUTED-INFERENCE` / 81 | PAR-REPLICA, 29, PAR-CONTEXT, 48 | Serving metrics for replicas, model parallelism, and PD disaggregation | 5.1–5.6 layered; vLLM / SGLang adapter pending integration |

The four projects share a result envelope but do not read each other's notebook internal variables. 79 delivers the training-state parallel benchmark, 87 delivers the model-internal layout benchmark, 80 delivers the expert-routing and All-to-All benchmark, and 81 delivers the distributed Serving benchmark; 49 only reads the normalized results of these projects and forms combination recommendations.

| Project | Fixed baseline | Candidate scope | Dedicated evidence that must be output | Responsibilities it does not take on |
|:---|:---|:---|:---|:---|
| 79 `PAR-TRAINING-STATE` | DDP with the same model, global batch, and dtype | FSDP / ZeRO state sharding | Training peak, step time, throughput, collectives, checkpoint recovery | PP / TP / CP layout and Serving metrics |
| 87 `PAR-MODEL-INTERNAL` | A runnable single-axis layout or a single-GPU semantic baseline | PP, TP, CP, and two-dimensional Device Mesh | Numerical correctness, local state, bubble, collectives, scaling efficiency | Optimizer state sharding, expert routing, and request scheduling |
| 80 `PAR-MOE-EXPERT` | A local or balanced candidate with the same tokens, experts, and routing inputs | EP placement, capacity, and routing candidates | Effective tokens, overflow, All-to-All, max-rank time, output correctness | General TP / PP combinations and serving replica routing |
| 81 `PAR-DISTRIBUTED-INFERENCE` | The single-instance path with the same model, request set, and serving target | Replica, TP, and PD disaggregation | TTFT, TPOT, throughput, tail latency, queues, KV handoff | Training gradient synchronization and post-training quality improvement |

## Common Result Fields

| Field group | Must record |
|:---|:---|
| Identity | `semantic_id`, `workload_id`, `run_label`, page, and strategy |
| Hardware and topology | GPU, world size, rank-device mapping, single-node/cross-node, link information |
| Communication | backend, collective, payload bytes, call count, synchronization frequency |
| Time | compute, communication, exposed communication, median/P95 |
| Load | Per-rank time or work, max/mean, overflow or idle ratio |
| Recovery | checkpoint ID, manifest, rank shard coverage, commit status, and recovery result |
| Conclusion | correctness, failure, fallback, `evidence_level`, decision |

Mechanism experiments must not write an environment precheck as communication evidence, nor extrapolate single-node two-GPU results into cross-machine scaling efficiency. Project pages must re-measure after fixing the real model, inputs, and execution backend.
