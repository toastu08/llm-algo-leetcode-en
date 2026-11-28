# Communication and Parallelism Question Chain: From Partitioning Object to Multi-GPU Decision

Multi-GPU parallelism is not simply adding devices; it splits apart the state and computation that originally lived inside a single GPU, and then restores correct results through communication. When studying, advance along the same causal chain:

`Single-card constraint → partitioning object and topology → collective communication and payload → synchronization and load → exposed communication → reliability and decision`

Below, follow training state, model-internal partitioning, expert routing, and distributed inference to trace how a partitioning object generates communication, and then move on to hotspots and system decisions. For the overview path and knowledge index, see the [topic entry](./intro.md).

## Stage 1: Choosing the Partitioning Object from Single-Card Constraints

First determine whether the limitation comes from training state, model depth, single-layer width, long context, expert scale, or request scale. Different objects correspond to ZeRO / FSDP, PP, TP, CP, EP, and serving replicas respectively; when the partitioning object has not been determined, a parallelism plan cannot be chosen based on framework parameters alone.

See [01 Why Parallel and Communication](./01_why_parallel_and_communication.md).

![How the parallelism problem moves from single-card constraints to multi-GPU evidence](../../docs/public/topic_discussion/communication_parallelism/parallel_overview.svg)

## Stage 2: Explaining Synchronization with Collective Communication, Payload, and Topology

After partitioning, confirm the exchange semantics: All-Reduce returns the complete aggregated result, Reduce-Scatter leaves shards, All-Gather restores the complete input, All-to-All rearranges data by destination rank, and P2P connects specified stages. The actual cost depends simultaneously on the payload, call frequency, world size, and topology.

See [02 Data Parallel and Synchronization](./02_data_parallel_and_synchronization.md). Data parallelism provides the most basic synchronization baseline and also establishes the communication language for subsequent state sharding and model partitioning.

![Local computation and gradient synchronization in data parallelism](../../docs/public/topic_discussion/communication_parallelism/data_parallel_sync.svg)

## Stage 3: Distinguishing Training-State Sharding from Model-Internal Partitioning

DDP, FSDP, and ZeRO change how parameters, gradients, and optimizer state are replicated; PP, TP, and CP partition layers, tensors, and context respectively. The former focuses on checking resident state, temporary aggregation, and checkpoint lifecycle; the latter focuses on checking pipeline bubbles, intra-layer synchronization, Head layout, and sequence communication.

See [03 State Sharding and ZeRO](./03_state_sharding_and_zero.md) and [04 Model and Context Partitioning](./04_pipeline_and_tensor_parallel.md).

![Four partitioning dimensions: layers, tensors, sequences, and requests](../../docs/public/topic_discussion/communication_parallelism/partition_axes.svg)

## Stage 4: Comparing the Two Types of Dynamic Routing

The payload of EP is determined by the token routing of the current batch; route, capacity, dispatch, expert compute, and combine jointly form All-to-All, overflow, and hotspot ranks. Serving replicas, in turn, distribute requests to model instances, and the queue, Prefix Cache, and Session locality jointly determine tail latency. Both must observe the slowest execution unit, but expert capacity and request queue metrics cannot be mixed.

See [05 Dynamic Routing and Load](./05_expert_parallel_and_communication_hotspots.md).

![How expert routing forms All-to-All and load hotspots](../../docs/public/topic_discussion/communication_parallelism/expert_parallel_hotspots.svg)

## Stage 5: Moving from Total Communication Time to Exposed Communication

The total duration of all NCCL kernels cannot directly explain a slower step or request. Collective communication must be placed back on the timeline to check which communication has been effectively covered by computation and which is still on the critical path, while also observing the slowest rank time, call frequency, and load imbalance.

See [06 Communication Profiling and Communication–Computation Overlap](./06_communication_profiling_and_overlap.md).

![From total communication time to exposed communication time](../../docs/public/topic_discussion/communication_parallelism/communication_overlap_timeline.svg)

## Stage 6: Checking Combination, Recovery, and Multi-GPU Benefit

First check the product of parallelism degrees, per-rank capacity, process group topology, and checkpoint recovery conditions for a candidate, and then move on to real multi-GPU measurement. Training-state parallelism, model-internal parallelism, MoE expert parallelism, and distributed inference have different metrics, but all must fix the model, input, hardware, topology, and execution conditions. The final conclusion must simultaneously explain capacity benefit, communication cost, recovery conditions, and failure scope.

See [07 Benchmark and Parallel Decision](./07_benchmark_and_parallel_decision.md). When encountering a specific anomaly, use the [communication and parallelism troubleshooting manual](./casebook.md) to return to the corresponding mechanism page.
