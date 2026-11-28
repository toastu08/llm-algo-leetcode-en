# 14. Ring AllReduce Deep Dive | 环形全归约的通信量与步骤

**Difficulty:** Advanced | **Environment:** [CPU-first](#runtime-environment) | **Tags:** `Ring-AllReduce`, `Reduce-Scatter`, `All-Gather` | **Audience:** learners who understand collective communication

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/14_Ring_AllReduce_Deep_Dive.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

All-Reduce must give every rank the complete reduction result, so why does the ring algorithm not need to send the entire input every time? After splitting the input into equal-length shards, it can accumulate while passing data along, then propagate only the result shards that are already complete.

This section follows the sends and receives of one rank among four, then accounts for the send bytes of a single rank and of the whole system. After finishing, you should be able to answer "how much data was sent" and "how many rounds were used" separately, and explain which link and scheduling information is still needed to estimate the completion time.

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercise:** Python 3; derive the communication rounds and byte counts of the ring algorithm on the CPU.
- **Collective semantics check:** see [13 Collective Communication](./13_Distributed_Communication_Primitives.md), where multiple local processes exchange CPU tensors through the Gloo backend; that page explains what Gloo does and how the processes are started.

## Prerequisite Reading

First look at the data semantics of All-Reduce and rank in [13. Distributed Communication Primitives](./13_Distributed_Communication_Primitives.md), then follow how the same operation is split into Reduce-Scatter and All-Gather.
## Step 1: Shards are reduced first, then the complete result is propagated

rank is the process's index in the communication group. Suppose the group has $P$ ranks, each rank holds a complete input of $S$ bytes, and the input is split at the same positions into $P$ shards of $S/P$ bytes each. Here S is counted per rank and the input can be divided evenly; the whole system holds P such inputs.

Reduce-Scatter performs $P-1$ rounds of neighbor communication and adds the shards at the same position step by step. At the end of the phase, each rank keeps only one complete reduction result, and different ranks hold different shards. All-Gather then takes $P-1$ more rounds to propagate these result shards to the other ranks. The first stage sums the data at the same position, the second distributes those sums, and together the two stages implement All-Reduce. For example, with P=4 and S=400 bytes, each shard is 100 bytes. The discussion below uses one result-ownership numbering: after reduce-scatter, rank0 holds the sum of A, rank1 holds the sum of B, and so on; other numbering conventions can also implement the same semantics.

![Change of shard ownership in ring reduction](../public/04_CUDA_and_System_Optimization/ring_shard_ownership.svg)

## Step 2: Each round sends one shard; how do you get the total byte count

Each phase sends $P-1$ times, each time $S/P$ bytes, so the phase send volume of a single rank and the total for both phases are:

$$
V_{RS}=V_{AG}=\frac{P-1}{P}S,\qquad V_{rank}=2\frac{P-1}{P}S
$$

With P=4 and S=400 bytes, each phase sends 300 bytes and both phases together send 600 bytes; the whole-system send volume is $P V_{rank}=2400$ bytes. In this uniform ring model, each rank receives as much as it sends; counting "send plus receive" multiplies the figure by two again. So when recording traffic, state both the single-rank / whole-system scope and the send / send-receive scope. With S fixed and P increasing, the single-rank send volume approaches 2S while the round count $2(P-1)$ keeps growing; more launches and synchronizations, together with link bandwidth, topology, and the algorithm choice of the communication library, jointly affect the completion time.

## Step 3: Among four ranks, how does rank0 reduce round by round

Let the neighbor direction be rank0→rank1→rank2→rank3→rank0, and let $A_i$ denote the A shard in the input of rank i. Choosing, in the first round, to have rank i send the shard numbered $(i+3)\bmod4$ lets rank0 end up holding the sum of A. Each round sends the shard accumulated in the previous round, receives the next shard, and adds the local data at the same position.

After reduce-scatter ends, rank0 already has $A_\Sigma$; during all-gather it receives $D_\Sigma$, $C_\Sigma$, and $B_\Sigma$ in turn and does not reduce them again. The figure below tracks only the reduce-scatter of rank0; the other ranks rotate accordingly. Real communication libraries do not necessarily use this Ring algorithm or this numbering convention.

![rank0 forwarding partial sums across three reduce-scatter rounds](../public/04_CUDA_and_System_Optimization/14_ring_rank0_round_handoff.svg)

## Step 4: Compute the ring send volume of a single rank

The input checks are already given: the byte count must be a non-negative integer, the rank count must be at least 2, and the input size must be evenly divisible. Complete the shard bytes, the phase send volume, and the two-phase total; use only integer arithmetic and preserve large-integer precision. This exercise does not start communication.

| TODO / function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `ring_allreduce_send_bytes` | Compute `shard_bytes` | A single shard's bytes, not the whole input | Various rank counts, zero input, and large integers |
| TODO 2 / `ring_allreduce_send_bytes` | Compute `per_phase` | Each phase sends P−1 shards | Phase results and world-size changes |
| TODO 3 / `ring_allreduce_send_bytes` | Compute `total` | Both phases each count once | Equality of the two phases and integer scaling |


```python
# This section only does CPU integer byte accounting; no communication backend is needed.

```


```python
def ring_allreduce_send_bytes(payload_bytes, world_size):
    """Compute the phase and total send bytes of a single rank in a Ring with uniform sharding."""
    if isinstance(payload_bytes, bool) or not isinstance(payload_bytes, int) or payload_bytes < 0:
        raise ValueError("payload_bytes must be a non-negative integer")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 2:
        raise ValueError("world_size must be an integer of at least two")
    if payload_bytes % world_size:
        raise ValueError("payload_bytes must be divisible by world_size")
    # TODO 1: shard_bytes; total input bytes payload_bytes, shard count world_size.
    shard_bytes = None
    if shard_bytes is None:
        raise NotImplementedError("请完成 TODO 1：shard_bytes")
    # TODO 2: per_phase; each phase has world_size - 1 rounds, sending one shard per round.
    per_phase = None
    if per_phase is None:
        raise NotImplementedError("请完成 TODO 2：per_phase")
    # TODO 3: total; combined send volume of reduce-scatter and all-gather.
    total = None
    if total is None:
        raise NotImplementedError("请完成 TODO 3：total")
    return {"reduce_scatter": per_phase, "all_gather": per_phase, "total": total}

```

## Tests

```python
def test_ring_allreduce_send_bytes():
    """Check the phase convention, scaling invariants, and invalid non-divisible input."""
    assert ring_allreduce_send_bytes(400, 4) == {"reduce_scatter": 300, "all_gather": 300, "total": 600}
    assert ring_allreduce_send_bytes(400, 2) == {"reduce_scatter": 200, "all_gather": 200, "total": 400}
    for ranks in (2, 3, 4, 7, 16):
        for chunk in (0, 1, 17, 2**60 + 1):
            row = ring_allreduce_send_bytes(ranks * chunk, ranks)
            assert row["reduce_scatter"] == (ranks - 1) * chunk
            assert row["all_gather"] == row["reduce_scatter"]
            assert row["total"] == 2 * (ranks - 1) * chunk
            scaled = ring_allreduce_send_bytes(3 * ranks * chunk, ranks)
            assert scaled["total"] == 3 * row["total"]
    invalid = [(-4, 2), (3, 2), (4.0, 2), (True, 2), ("4", 2),
               (4, 1), (4, 0), (4, -2), (4, 2.0), (4, True), (4, "2")]
    for args in invalid:
        try:
            ring_allreduce_send_bytes(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError: {args}")
    print({"status": "passed", "balanced_cases": 20, "invalid_cases": len(invalid)})


test_ring_allreduce_send_bytes()

```

---

🛑 **STOP HERE** 🛑

Complete the exercise area first, then check the reference implementation.
## Reference Code and Analysis

### Code

```python
def ring_allreduce_send_bytes(payload_bytes, world_size):
    """Compute the phase and total send bytes of a single rank in a Ring with uniform sharding."""
    if isinstance(payload_bytes, bool) or not isinstance(payload_bytes, int) or payload_bytes < 0:
        raise ValueError("payload_bytes must be a non-negative integer")
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size < 2:
        raise ValueError("world_size must be an integer of at least two")
    if payload_bytes % world_size:
        raise ValueError("payload_bytes must be divisible by world_size")
    # TODO 1: shard_bytes; total input bytes payload_bytes, shard count world_size.
    shard_bytes = payload_bytes // world_size
    if shard_bytes is None:
        raise NotImplementedError("请完成 TODO 1：shard_bytes")
    # TODO 2: per_phase; each phase has world_size - 1 rounds, sending one shard per round.
    per_phase = shard_bytes * (world_size - 1)
    if per_phase is None:
        raise NotImplementedError("请完成 TODO 2：per_phase")
    # TODO 3: total; combined send volume of reduce-scatter and all-gather.
    total = 2 * per_phase
    if total is None:
        raise NotImplementedError("请完成 TODO 3：total")
    return {"reduce_scatter": per_phase, "all_gather": per_phase, "total": total}

```

### Analysis

#### TODO 1: Determine the shard size first

- In the uniform-sharding model, divide the total byte count by the number of ranks to get one shard; the skeleton has already checked divisibility, so keep using integer arithmetic afterward.
- The zero-input and large-integer cases beyond the exact floating-point range check the result and prevent losing byte precision through floating-point division.

#### TODO 2: Accumulate the send volume of one phase

- A phase has P−1 rounds, and a single rank sends one shard per round, so multiply the shard size by the round count; the quantity being accounted for is not the whole-system send-receive volume.
- For the same 400 bytes, 2 ranks send 200 bytes per phase and 4 ranks send 300 bytes; the world-size variation case exposes the error of returning the entire input directly.

#### TODO 3: Combine the two phases

- Reduce-scatter and all-gather each count one phase send volume, and adding them gives the single-rank total send volume.
- The test compares both phases and the total item by item, and checks that the total scales when the input is tripled; these assertions verify the byte model of uniform sharding. Real communication latency is measured separately by the target backend.

## Related Reading

Continue from the byte volume to analyze when communication waits can be hidden, or check the algorithm the actual backend uses.

- [15 Communication and Computation Overlap](./15_Communication_Computation_Overlap_Advanced_Scheduling.md): gradient readiness, overlap intervals, and exposed waits.
- [Part 01 · 20 NCCL and AllReduce](../01_Hardware_Math_and_Systems/20_NCCL_and_AllReduce_Basics.md): collective semantics, backend, and execution conditions.
