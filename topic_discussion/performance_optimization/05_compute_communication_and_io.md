# 05 Cross-Path: Computation, Communication, and I/O

## Section Guide

Computation, data movement, collective communication, and queuing can appear on the timeline at the same time, but only the events that extend the completion time lie on the critical path. If a local event becomes shorter while the waiting shifts to another stage, the end-to-end time still does not improve.

For an already-selected training or inference workload, rebuild the dependencies by input, model artifact, runtime state, and output write-back, then distinguish total time from exposed time. This determines whether prefetching, caching, asynchronous transfer, or communication overlap truly shortens the completion time.

## Which Objects and Dependencies Extend the Completion Time

[PERF-TRACE](../../02_PyTorch_Algorithms/PERF-TRACE_Trace_Dependencies_and_Critical_Path.ipynb) rebuilds event predecessors, while [PERF-IO](../../02_PyTorch_Algorithms/PERF-IO_Artifact_State_and_Output_IO_Critical_Path.ipynb) compares stage-wise overhead with the total pipeline time. First clarify whether the measurement includes loading, computation, or output write-back, then judge from the same interval whether the waiting has decreased.

| Object | Key dependency | Wait that may be exposed | Conditions that must be maintained |
|:---|:---|:---|:---|
| Input | Read → CPU preprocessing → batching → H2D → computation | Batch fetching, pinned memory, or synchronous copy | Data distribution, sample order, and batching rules |
| Model artifact | Read → deserialization → conversion → first H2D → warm-up | Cold start, format conversion, and first compilation | Version, format, and load integrity |
| Runtime state | Create/update → serialization → transfer → consumption | KV, activation, checkpoint, or weight refresh | State version, capacity, and numerical consistency |
| Output | Generation → buffering → network/storage write-back | Streaming output, logs, checkpoints, and backpressure | Order, integrity, and failure recovery |
| Multi-GPU computation | Local computation → collective communication → subsequent computation | AllReduce, AllGather, All-to-All, or idling | Topology, load, and correctness |

## When Overlap Can Shorten the Critical Path

Overlap requires three conditions at the same time: no unmet dependency exists between the events, the device or link resources can execute concurrently, and the extra scheduling and buffers do not cancel out the gain.

| Candidate | Overlappable stage | Valid evidence | Common cause of failure |
|:---|:---|:---|:---|
| Input prefetch | CPU preparing the next batch and the current batch computing | Batch-fetch wait and total step time drop at the same time | CPU, storage, or host memory becomes the new limit |
| Asynchronous H2D | Transfer of the next batch and computation of the current batch | Exposed H2D shrinks and computation does not slow down | Missing pinned memory, synchronous dependency, or bandwidth contention |
| Communication-computation overlap | Gradient-bucket communication and other backward computation | Exposed communication and step time drop | Bucketing mismatch, unmet dependency, or SM contention |
| State-handoff pipeline | Computation of the current stage and transfer of the next piece of state | Handoff wait and end-to-end latency drop | The consumer must wait for the complete state, or the network is congested |
| Asynchronous output | Computation of the next step and output write-back of the previous batch | Tail wait drops and the output is complete | Queue backpressure, ordering errors, or lost failures |

![I/O critical path of input, artifact, state, and output](../../docs/public/topic_discussion/performance_optimization/io_critical_path.svg)

## What Cost Communication and I/O Candidates Transfer

| Candidate | Expected reduction | New constraint it may transfer to | Re-measurement field |
|:---|:---|:---|:---|
| ZeRO / state sharding | Per-device parameters, gradients, or optimizer state | Gathering, Reduce-Scatter, synchronization, and recovery | Peak, step time, exposed communication, recovery time |
| Tensor/expert/context parallelism | Per-device weights, experts, or sequence state | High-frequency collective communication, load imbalance, and temporary buffers | Capacity, scaling efficiency, tail latency, correctness |
| Artifact cache or conversion cache | Cold-start reads and conversion | Storage capacity, invalidation, and version consistency | Cold start, steady state, hit rate, and artifact identity |
| State compression | Transfer bytes and residency capacity | Compression/decompression, error, and compute path | Exposed transfer, quality, and total time |
| Batched output or logs | Write calls and tail wait | Buffer capacity, backpressure, and failure recovery | P99, integrity, queue depth, and failure records |

## Whether the Exposed Time Truly Drops

| What must be compared | What it can confirm | What it cannot replace |
|:---|:---|:---|
| End-to-end time before and after the candidate | Whether the user or the training step truly becomes faster | Why a specific event changed |
| Total event time and exposed time | Whether the wait is hidden behind other work | Correctness, quality, and capacity checks |
| Critical-path predecessor relations | Which event extends the completion time | Re-measurement under different loads and topologies |
| Resource utilization and newly added buffers | Whether the overlap introduces contention or a capacity cost | Stability and failure recovery |
| Cold-start and steady-state results | Whether loading/compilation and sustained execution are conflated | Behavior under peak requests or long jobs |
