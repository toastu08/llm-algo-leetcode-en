# 04. Model and Context Partitioning

## Learning Questions

State sharding mainly changes how training state resides; PP, TP, and CP instead split the model's internal work along layers, tensors, and sequences, respectively. The three can be combined, but the partitioned object, the communication location, and the decision metrics cannot be conflated. Dynamic request-to-replica dispatch is covered in the next section and is judged separately from the static Device Mesh.

![Three model-internal partitioning axes: layers, tensors, and sequences](../../docs/public/topic_discussion/communication_parallelism/partition_axes.svg)

## Core Mechanics

### The Three Model-Internal Partitioning Axes

When choosing a partitioning scheme, first write down what each scheme splits apart, where it exchanges data, and which set of evidence should be read, then decide whether multiple partitionings can fit into the same Device Mesh.

| Mechanism | Partitioned object | Main communication | Cost to observe first | Applicable signal |
|:---|:---|:---|:---|:---|
| Pipeline Parallel (PP) | consecutive layers / stages | activation and backward gradient between stages | bubble, stage imbalance | the model is very deep, and a single GPU cannot hold the layer sequence |
| Tensor Parallel (TP) | single-layer matrices, feature dimension, attention heads | All-Reduce, All-Gather, Reduce-Scatter | high-frequency intra-layer synchronization | a single layer's matrix or the attention itself is too large |
| Context Parallel (CP) | sequence / context | ring exchange of K/V or intermediate state | communication grows with context | long-sequence state cannot be carried by a single GPU |

### How CP Computes Attention Without Replicating the Full Context

CP first has each rank keep a segment of Query and the corresponding local K/V, then gradually obtains remote K/V through ring-style point-to-point exchange or All-Gather. Each round of computation processes only the currently visible K/V shard, and merges the local attention statistics into a result consistent with the unsplit computation. It reduces the sequence state resident on a single GPU, but does not eliminate the work of reading historical K/V.

| Stage | Local state | Cross-rank action | Must verify |
|:---|:---|:---|:---|
| Initial layout | local Query and one segment of K/V | establish shard ownership by sequence position | shards are contiguous and complete, and position encoding is consistent |
| Round-by-round computation | local Query and the current K/V shard | ring send and receive of the next K/V segment | per-round payload, call count, and dependency order |
| Statistics merge | local maximum, exponential sum, and weighted output | merge blockwise Softmax statistics | output matches the unsplit attention numerically |
| Finish and reuse | local output and the state needed by the next layer | retain or re-shard according to the subsequent layout | peak state, exchanged bytes, and end-to-end latency |

### Combined Parallelism Starts by Writing the Device Mesh

A combined strategy should first write down how the world size decomposes, then assign a partitioned object and a process group to each mesh dimension. `DP × TP × PP × CP / EP` is not a case of the more the better; each added dimension adds a communication pattern and a configuration constraint.

| Combination | Main benefit | New combination constraint |
|:---|:---|:---|
| PP + TP | splits both depth and single-layer width | intra-stage collectives and inter-stage P2P may be exposed at the same time |
| TP + CP | scales both model width and context | head mapping, sequence layout, and communication group must be compatible |
| DP/FSDP + TP | scales throughput and shards single-layer state | the data-parallel group and the TP group must not be conflated |

## Selection Conditions and Verification Evidence

| Partitioning question | Mechanism page | Real evidence exit |
|:---|:---|:---|
| stage and micro-batch | [Part 02 · 28 Pipeline](../../02_PyTorch_Algorithms/28_Pipeline_Parallelism_MicroBatch.ipynb) | the PP branch of [87 `PAR-MODEL-INTERNAL`](../../02_PyTorch_Algorithms/87_Model_Internal_Parallel_Benchmark.ipynb) |
| Column / Row and head layout | [Part 02 · 29 Tensor Parallel](../../02_PyTorch_Algorithms/29_Tensor_Parallelism_Sim.ipynb) | the TP branch of [87 `PAR-MODEL-INTERNAL`](../../02_PyTorch_Algorithms/87_Model_Internal_Parallel_Benchmark.ipynb) |
| Long-context sequence partitioning | [PAR-CONTEXT](../../02_PyTorch_Algorithms/PAR-CONTEXT_Context_and_Sequence_Parallelism.ipynb) | the CP branch of [87 `PAR-MODEL-INTERNAL`](../../02_PyTorch_Algorithms/87_Model_Internal_Parallel_Benchmark.ipynb) |

## Related Reading

- [PyTorch Tensor Parallel](https://pytorch.org/docs/stable/distributed.tensor.parallel.html)
- [PyTorch Context Parallel tutorial](https://pytorch.org/tutorials/unstable/context_parallel.html)
