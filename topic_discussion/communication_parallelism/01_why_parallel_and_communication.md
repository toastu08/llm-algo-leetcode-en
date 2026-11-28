# 01. Why Parallel and Communication

## Learning Questions

Moving from a single GPU to multiple GPUs is usually triggered by a capacity, throughput, or model-structure constraint. Partitioning relieves a local constraint, but it also turns data dependencies that were originally inside a device into cross-rank communication, waiting, and scheduling problems. The starting point for learning about parallelism is not memorizing framework parameters, but first deciding “what must be split.”

![How the parallelism problem moves from a single-GPU constraint to multi-GPU evidence](../../docs/public/topic_discussion/communication_parallelism/parallel_overview.svg)

## Core Mechanics

### Identifying the partition target from the constraint

The same performance symptom may correspond to different partitioning schemes. Only by first confirming the constrained object and then estimating what will be exchanged after partitioning can you avoid using more GPUs to mask the real bottleneck.

| Primary constraint | Partition target to inspect first | Where communication then appears | Typical mechanism |
|:---|:---|:---|:---|
| Training state does not fit | parameters, gradients, optimizer state | parameter gathering, gradient reduction, state synchronization | FSDP, ZeRO |
| The model's layer sequence does not fit | consecutive Blocks / stages | activations and gradients between stages | pipeline parallelism (PP) |
| A single-layer matrix or Head is too large | feature dimension, Head, weight matrix | intra-layer All-Reduce / Gather / Scatter | tensor parallelism (TP) |
| Long-sequence state is too large | sequence / context | ring exchange of K/V or intermediate state | context parallelism (CP) |
| Sparse expert scale grows | expert and token | All-to-All for dispatch / combine | expert parallelism (EP) |
| Serving request scale grows | requests and model replicas | routing, queues, and cache locality | serving replica (Replica) |

### Parallel gains must be net of coordination costs

The benefit of a parallel scheme cannot be judged only by the drop in per-GPU memory. At a minimum, you must check capacity, the critical path, and system output at the same time; if any one of them fails, “it can run” may never become “it is worth adopting.”

| Evidence layer | Question to answer | Representative metrics |
|:---|:---|:---|
| Capacity | What does each rank genuinely store less of after partitioning | peak memory, supportable model / batch / context |
| Communication | How much data is exchanged, how many times, and whether it falls on the critical path | payload, call frequency, collective communication time, exposed communication time |
| System | Whether adding GPUs yields a stable scale or speed benefit | throughput, per-step time, P95/P99, scaling efficiency |

### The partition target must map onto the topology

The partitioning scheme determines the exchanged objects, and the topology determines which links the exchange traverses. High-frequency, strongly synchronous communication should preferentially stay inside a low-latency, high-bandwidth topology domain; cross-node links are better suited to exchanges that are less frequent, can be batched, or can be covered by computation.

| Communication characteristic | Preferred placement | Fact to verify |
|:---|:---|:---|
| High-frequency intra-layer synchronization, such as TP | Prefer the intra-node high-speed interconnect domain | rank-to-GPU mapping, link bandwidth, collective communication latency |
| Dynamic large-payload exchange, such as EP | Place frequently exchanged experts on closer links | send/receive counts, hotspot links, slowest rank |
| Point-to-point transfer between stages, such as PP | Make the transfer path between adjacent stages explainable | activation bytes, P2P latency, stage waiting |
| Data-parallel or state-sharding synchronization | Decide whether to cross nodes based on payload and frequency | bucket, synchronization frequency, effective cross-machine bandwidth |

## Selection Conditions and Verification Evidence

| Purpose | Entry point |
|:---|:---|
| Build hardware and topology intuition | [Part 01 · 03 GPU Architecture and Memory](../../01_Hardware_Math_and_Systems/03_GPU_Architecture_and_Memory.ipynb), [05 Communication Topologies](../../01_Hardware_Math_and_Systems/05_Communication_Topologies.ipynb) |
| Continue learning synchronization semantics | [02 Data Parallel and Synchronization](./02_data_parallel_and_synchronization.md) |
| Screen candidates after mechanism study | [Part 01 · 26 Parallel Strategy Decision](../../01_Hardware_Math_and_Systems/26_Parallel_Strategy_Decision_Framework.ipynb) |
| Reach a multi-GPU conclusion | [07 Multi-GPU Benchmarking and Parallel Decision](./07_benchmark_and_parallel_decision.md) |

## Related Reading

- [PyTorch Distributed Overview](https://pytorch.org/tutorials/beginner/dist_overview.html)
- [NCCL official documentation](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/)
