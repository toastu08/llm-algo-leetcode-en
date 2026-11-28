# 07. Benchmark and Parallel Decision

## Learning Questions

A multi-GPU project needs to judge, under a fixed workload and hardware, whether the additional complexity has bought reviewable capacity, speed, or serving gains. Before adopting a candidate, also check the device count, topology, state recovery, and failure scope.

![From a fixed workload to a parallel-strategy decision](../../docs/public/topic_discussion/communication_parallelism/parallel_benchmark_decision.svg)

## Core Mechanism

### Pass the Combination and Recovery Gates First

A single parallel mechanism running does not mean it is still feasible after combination. Before entering a multi-GPU benchmark, first check the parallelism product, per-rank capacity, process-group topology, and checkpoint recovery conditions.

| Gate | Facts that must be fixed | Failure symptom |
|:---|:---|:---|
| Devices and parallelism degree | The degrees of DP, TP, PP, CP, EP, or Replica and the available ranks | The ranks the combination needs exceed the resources, or the process-group layout is wrong |
| Capacity | Per-rank resident state, temporary aggregation, and peak memory | A single shard fits, but the aggregation stage overflows |
| Topology | The nodes, links, and bandwidth where high-frequency communication groups live | TP / EP is placed in a link domain that does not meet the requirements |
| Recovery | Checkpoint ID, manifest, shard coverage, and commit status | The files exist, but the training state cannot be recovered consistently |

Candidate screening uses [Part 01 · 26 Parallel Strategy Decision](../../01_Hardware_Math_and_Systems/26_Parallel_Strategy_Decision_Framework.ipynb), and recovery conditions use [Part 01 · 28 Fault Tolerance and Checkpointing](../../01_Hardware_Math_and_Systems/28_Fault_Tolerance_and_Checkpointing.ipynb).

### Fix the Comparison Contract First

| Contract | What must be recorded |
|:---|:---|
| Workload | Model and revision, tokenizer, input manifest, lengths, batch / concurrency |
| Hardware | GPU, world size, topology, driver, CUDA, NCCL |
| Strategy | DDP / FSDP / ZeRO / PP / TP / CP / EP / Replica and their parallelism degrees |
| Execution | Communication backend, data type, warmup, repetition count, random seed |
| Results | Metrics, artifacts, failure records, `evidence_level`, decision |

### Four Project Types Form Conclusions Separately

Training state, model-internal sharding, MoE, and distributed inference each form an independent conclusion; when comparing, reuse the common identity, hardware, and evidence fields, and do not pile the dedicated metrics of the four types into a single report.

| Project role | Current entry point | Core metrics | Main decision |
|:---|:---|:---|:---|
| Training-state parallelism | [Part 02 · 79](../../02_PyTorch_Algorithms/79_Distributed_Parallel_Benchmark.ipynb) | Peak memory, step time, throughput, communication, scaling efficiency | Whether DDP or FSDP / ZeRO is worth adopting |
| Model-internal parallelism | [87 `PAR-MODEL-INTERNAL`](../../02_PyTorch_Algorithms/87_Model_Internal_Parallel_Benchmark.ipynb) | Stage/head/sequence layout, bubble, collective, scaling efficiency | How PP, TP, CP, and Device Mesh combine |
| MoE parallelism | [Part 02 · 80](../../02_PyTorch_Algorithms/80_MoE_Expert_Parallel_Benchmark.ipynb) | Expert load, overflow, All-to-All, max-rank time, quality | Whether EP routing and capacity are stable |
| Distributed inference | [Part 02 · 81](../../02_PyTorch_Algorithms/81_Distributed_Inference_Project.ipynb) | TTFT, TPOT, throughput, P95/P99, queues, KV handoff | Whether TP, Replica, or PD meets the serving target |

## Selection Conditions and Verification Evidence

### Decision Rules

`accept` requires the gain to have been measured repeatedly and to pass the correctness or quality gate; `tune` means the mechanism direction holds but locatable communication, load, or configuration problems remain; `reject` means a failure, a non-comparable result, or an added cost that swallows the gain.

| Conclusion | Evidence condition | Next step |
|:---|:---|:---|
| `accept` | The workload is comparable, the results are stable, the capacity or performance gain meets the target, and quality is correct | Freeze the configuration and artifact, and enter regression testing |
| `tune` | A gain has appeared, but overlap, load, parallelism degree, or the long tail is still unstable | Adjust only one candidate factor at a time and re-measure |
| `reject` | The run fails, the results are not comparable, correctness fails, or communication swallows the gain | Keep the failure, roll back to the baseline, or change the sharding approach |

## Related Reading

- [PyTorch Distributed Overview](https://pytorch.org/tutorials/beginner/dist_overview.html)
- [Hugging Face Accelerate](https://huggingface.co/docs/accelerate/index)
