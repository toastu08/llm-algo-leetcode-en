# 05. Dynamic Routing and Load

## Learning Questions

Static partitioning first determines which rank a tensor or sequence belongs to; dynamic routing instead decides where work lands based on the state of the current batch. EP sends tokens to experts, and serving routing sends requests to model replicas. The two have different objects and communication, but both must control capacity, locality, load skew, and the slowest execution unit at the same time.

![How expert routing forms All-to-All and load hotspots](../../docs/public/topic_discussion/communication_parallelism/expert_parallel_hotspots.svg)

## Core Mechanics

### The Full Path from Router to Output

| Stage | State change | Mechanism evidence to record |
|:---|:---|:---|
| route | tokens select top-k experts | expert counts, routing entropy |
| capacity | each expert accepts a limited number of tokens | capacity factor, overflow / dropped tokens |
| dispatch | tokens are rearranged across ranks by target expert | send / receive counts, All-to-All bytes |
| expert compute | each rank executes its local experts | tokens per rank, compute time, peak memory |
| combine | expert outputs return to the original token order and are weighted | reverse All-to-All, combine time, correctness |

### Uneven Load Determines the Slowest Rank

The average token count cannot explain EP performance. What actually limits step time is the hotspot rank; even when the total payload is unchanged, imbalance can congest some ranks' computation and communication while other ranks wait idle.

| Symptom | Check first | Direction that can be adjusted |
|:---|:---|:---|
| rising overflow | capacity, top-k, router distribution | capacity factor, routing regularization, number of experts |
| jitter in All-to-All time | send / receive counts, topology | expert placement, hierarchical communication, routing constraints |
| uneven expert compute | max / mean load, slowest rank | load balancing, shared expert, token redistribution |
| throughput rises but quality falls | dropped tokens, router stability | quality threshold and overflow policy |

### Request Routing Is Another Kind of Dynamic Division of Work

A serving replica does not perform expert All-to-All, nor does it need training gradient synchronization. The scheduler needs to read replica queues, estimated available times, Prefix Cache ownership, and Session state at the same time. Choosing only by queue may lose cache reuse, while choosing only by cache ownership may keep sending requests into a hotspot replica.

| Routing candidate | Main signal | Benefit obtained | Main risk | Evidence that should be retained |
|:---|:---|:---|:---|:---|
| shortest queue | queue length, available time | reduces queueing wait | ignores Prefix Cache and migration cost | per-replica queue, wait time, P95/P99 |
| cache-aware | prefix owner, cache hit | reduces repeated Prefill | hotspot prefixes cause sticky congestion | hit rate, reused tokens, hotspot replica load |
| Session stickiness | session owner, conversation state | avoids state moving | a long session occupies the same replica for a long time | session length, migration count, tail latency |
| constrained locality | cache gain and wait tolerance | trades off between reuse and balance | after threshold mismatch, neither side wins | makespan, TTFT, hit benefit and wait cost |

| Routing object | Capacity signal | Locality signal | Source of long tail | Mechanism entry |
|:---|:---|:---|:---|:---|
| token → expert | expert capacity, overflow | expert placement | popular experts and the slowest rank | [46 Expert Parallel](../../02_PyTorch_Algorithms/46_MoE_Expert_Parallel.ipynb) |
| request → replica | queue, available time | prefix / session owner | hotspot replicas and sticky waiting | [PAR-REPLICA](../../02_PyTorch_Algorithms/PAR-REPLICA_Serving_Replica_Routing.ipynb) |

## Selection Conditions and Verification Evidence

| Purpose | Entry |
|:---|:---|
| Understand the router and the balancing objective | [Part 02 · 06 MoE Router](../../02_PyTorch_Algorithms/06_MoE_Router.ipynb), [07 Load Balancing](../../02_PyTorch_Algorithms/07_MoE_Load_Balancing_Loss.ipynb) |
| Verify dispatch / combine | [Part 02 · 46 Expert Parallel](../../02_PyTorch_Algorithms/46_MoE_Expert_Parallel.ipynb) |
| Compare request routing and replica load | [PAR-REPLICA](../../02_PyTorch_Algorithms/PAR-REPLICA_Serving_Replica_Routing.ipynb) |
| Locate communication hotspots | [06 Communication Profiling and Overlap](./06_communication_profiling_and_overlap.md) |

## Related Reading

- [Switch Transformer](https://arxiv.org/abs/2101.03961)
- [DeepSpeed-MoE](https://arxiv.org/abs/2201.05596)
