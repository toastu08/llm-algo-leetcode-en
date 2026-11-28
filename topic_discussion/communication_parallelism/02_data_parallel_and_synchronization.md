# 02. Data Parallel and Synchronization

## Learning Questions

Data parallelism lets each rank process different samples, yet requires parameter updates to stay consistent. Computation can be replicated, but the update semantics must not diverge; gradient synchronization therefore forms the most basic communication baseline for multi-GPU training and also provides the entry point for understanding All-Reduce, payload, and synchronization waiting.

![Local computation and gradient synchronization in data parallelism](../../docs/public/topic_discussion/communication_parallelism/data_parallel_sync.svg)

## Core Mechanics

### From local gradients to a consistent update

Each rank holds the full model and independently completes the forward and backward passes; before the optimizer step, the local gradients must be reduced. The synchronization frequency is determined by the optimizer step, not simply equal to the number of micro-batches.

| Stage | State on each rank | Requires communication | Key constraint |
|:---|:---|:---|:---|
| Sampling and forward pass | different mini-batches, the same parameter version | usually no | data shards must not overlap or be missed |
| Backward pass | produces local gradients | can overlap with the backward bucket | bucket size affects the number of launches and the overlap opportunities |
| Gradient accumulation | multiple micro-batches accumulate local gradients | rounds without synchronization can defer the reduction | the effective batch and loss scaling must stay consistent |
| optimizer step | all ranks update with consistent gradients | synchronization must complete | any slow rank delays the global update |

### Collective communication, payload, and synchronization frequency

All-Reduce is the common synchronization primitive for data parallelism, but real performance is jointly determined by message size, call frequency, world size, and topology. Small payloads are more susceptible to launch latency, while large payloads depend more on link bandwidth.

Different parallel mechanisms require different data-exchange semantics. First answer “which ranks must the result return to”, then choose the collective primitive; do not rely only on memorizing API names.

| Collective primitive | Data semantics | Common use | Primary cost |
|:---|:---|:---|:---|
| All-Reduce | aggregates and returns the full result to all ranks | DDP gradient synchronization, partial TP output reduction | every rank participates and receives the full result |
| Reduce-Scatter | aggregates and leaves the result sharded across different ranks | ZeRO/FSDP gradient sharding | the result layout must match the subsequent state sharding |
| All-Gather | collects the shards of each rank and restores the full input | ZeRO-3/FSDP parameter restoration, partial TP/CP paths | a temporary full state may raise the peak |
| All-to-All | redistributes different data by destination rank | EP token dispatch/combine | uneven messages and the slowest rank determine the completion time |
| P2P Send/Recv | transfers data between specified ranks | Pipeline stage, KV handoff | dependencies and pipeline idling |

| Observation | Description | Corresponding experiment |
|:---|:---|:---|
| `payload_bytes` | the size of data transferred per synchronization | the payload matrix in Part 02 · 47 |
| `collective_frequency` | how many synchronizations each step triggers | backward bucket and gradient accumulation configuration |
| `max_rank_time` | the slowest rank determines when synchronization completes | per-rank time and load differences |
| `overlap_ratio` | how much communication is covered by the backward computation | the communication and computation timelines in the trace |
| `scaling_efficiency` | the ratio of actual throughput to the ideal value after adding ranks | a multi-GPU comparison at a fixed global workload |

## Selection Conditions and Verification Evidence

| Purpose | Entry point |
|:---|:---|
| Understand communication primitives | [Part 01 · 20 NCCL and AllReduce](../../01_Hardware_Math_and_Systems/20_NCCL_and_AllReduce_Basics.ipynb) |
| Measure collective communication | [Part 02 · 47 NCCL Communication Profiling](../../02_PyTorch_Algorithms/47_Communication_Profiling_with_NCCL.ipynb) |
| Move from replication to state sharding | [03 State Sharding and ZeRO](./03_state_sharding_and_zero.md) |
| Enter a real training project | [Part 02 · 79 Distributed Parallel Benchmark](../../02_PyTorch_Algorithms/79_Distributed_Parallel_Benchmark.ipynb) |

## Related Reading

- [PyTorch DistributedDataParallel](https://pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)
- [PyTorch Distributed collectives](https://pytorch.org/docs/stable/distributed.html)
