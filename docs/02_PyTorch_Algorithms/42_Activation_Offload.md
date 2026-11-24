# 42. Activation Offload | 激活卸载

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `memory optimization`, `activation`, `Offload` | **Audience:** memory optimization learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/42_Activation_Offload.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

The training forward pass produces activations on the GPU for use during backward. When these intermediate states approach the memory budget, activation offload can move the states that are temporarily unused to CPU or host memory and fetch them back when backward needs them; GPU memory pressure therefore drops, but data movement enters the training critical path.

This section starts from the inter-device lifecycle of activations, first decides which states are worth moving out, then converts the moved volume into transfer time, and finally completes a CPU implementation of the budget and strategy decision. The optional GPU re-measurement records memory, moved volume, time, and gradient consistency under a fixed workload; the cross-object unified training memory ledger is left to Section 43.

**Keywords:** `offload`, `transfer`, `bandwidth`

---

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** use [`BASE-CPU`](../guide.md#base-cpu) by default, and run the [problems and tests in Step 4](#mechanism-practice).
- **Framework check:** use [`TRAIN-CPU`](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cpu-quickstart), and after finishing Step 4 run the [framework conformance check](#framework-check).
- **GPU measurement:** use `TRAIN-CUDA-MECHANISM`, and configure and run it as described in [Step 5](#gpu-experiment).

---
## Prerequisite Reading

**Overview:** Before reading this section, first confirm that you can explain why activations are used during the backward stage, and how checkpointing reduces activation residency through recomputation; this section changes the cost from extra computation to inter-device movement within the same training chain.

- [09. Activation and Loss Backward](./09_Activation_and_Loss_Backward.md): understand how activations participate in backward propagation.
- [19. Activation Checkpointing](./19_Activation_Checkpointing.md): compare the other activation strategy of “trading recomputation for residency”.
- [Part 01 · 03. GPU Physical Architecture and Memory Hierarchy](../01_Hardware_Math_and_Systems/03_GPU_Architecture_and_Memory.md): review the data path and bandwidth hierarchy between the GPU and the host.

---
## Step 1: How activation offload changes the activation lifecycle

Activation offload deals with activations that “backward still needs but the current moment does not use”: after the forward pass it moves them from the GPU to CPU or host memory, and fetches them back to the GPU when backward reaches the corresponding position. The activations can still be read during backward throughout training; what changes is their residency location from the GPU to the host and then back to the GPU.

Take a chain of consecutive model Blocks as an example: activations produced by the forward pass first reside on the GPU. Here “cold” means that a relatively long stretch of computation still passes before backward reads the activation again; the selected cold activations can therefore be temporarily stored on the host during the wait. The table below compares the two paths that reduce GPU residency, and the main figure presents the inter-device movement of offload.

| Lifecycle stage | Checkpointing: trading recomputation for residency | Offload: trading movement for residency | Main cost |
| --- | --- | --- | --- |
| After the forward pass produces it | Save segment boundaries | Move cold activations from the GPU to the host | GPU residency drops; D2H movement |
| While waiting for backward | Activations inside the segment are not resident | Activations are temporarily stored on the host | Recompute range; host memory usage |
| When backward needs it | Recompute the corresponding segment | Prefetch the activations back to the GPU | Recomputation compute volume; H2D and waiting |

![Activation Offload: trading bandwidth for GPU memory](../public/02_PyTorch_Algorithms/42_activation_offload.svg)

## Step 2: How the moved volume turns into a time cost

Whether offload is worthwhile first depends on how much GPU space must be released, and then on how much waiting is exposed by moving these states out and back. Let the current total activation residency be $C_{total}$ and the GPU activation budget be $C_{budget}$; the minimum release volume is

$$
C_{release}=\max(C_{total}-C_{budget},0).
$$

A real strategy usually selects objects by activation chunk, so the actual moved volume $D$ may be larger than $C_{release}$. If the effective one-way bandwidth is $W$ bytes per second and the time that can be covered by computation is $T_{overlap}$, the theoretical round-trip time and exposed time are

$$
T_{round}=\frac{2D}{W},\qquad
T_{exposed}=\max(T_{round}-T_{overlap},0).
$$

The capacity ledger uses $C_{release}$ and $D$ to decide whether the budget can be met again, and the time ledger uses $T_{round}$ and $T_{exposed}$ to distinguish the total movement cost from the waiting that truly falls on the critical path. Real values are also affected by synchronization, prefetch timing, and link fluctuation.

| Ledger quantity | Computation relationship | What it explains | Subsequent use |
| --- | --- | --- | --- |
| Minimum release volume $C_{release}$ | $\max(C_{total}-C_{budget},0)$ | At least how much GPU space must be released | Decide whether activation residency must change |
| Actual moved volume $D$ | Sum of the capacities of the selected activation chunks | How much state the current plan actually moves | Check capacity feasibility and estimate transfer time |
| Round-trip time $T_{round}$ | $2D/W$ | The cost of moving out and back without considering overlap | Compare with the overlappable compute window |
| Exposed time $T_{exposed}$ | $\max(T_{round}-T_{overlap},0)$ | The waiting that may enter the training critical path | Join the memory benefit in the strategy decision |

![Capacity and transfer cost of Activation Offload](../public/02_PyTorch_Algorithms/42_offload_cost_model.svg)

## Step 3: How to select resident objects and make a budget decision

In real training, an offload scheduler combines when a state will next be read by backward, the link bandwidth, and the available host memory to decide when to move out and when to prefetch back to the GPU, and tries to overlap movement with computation. This section first selects candidates from the activations that can be moved and are farther from their next use, then checks whether the GPU budget is met after moving them out; `reuse_delay_layers` is only a teaching field approximating how cold or hot an activation is.

A feasible budget does not mean the strategy is worth adopting: the saving ratio must be judged together with the theoretical transfer time. The table below organizes candidate selection, capacity checking, movement estimation, and strategy output into one decision chain.

| Decision step | Question to answer | Observation in this problem | How to read it |
| --- | --- | --- | --- |
| Select objects | Which activations are farther from their next use and allowed to be moved? | How cold or hot the activations are, and whether movement is allowed | Colder ones are better to evaluate first, but this is not the real scheduling order |
| Compute capacity | Does the GPU return within budget after moving out? | Kept volume and over-budget volume | Still over budget means the current plan is infeasible |
| Compute movement | How much data must be moved to release space, and for how long? | Moved volume, one-way and round-trip theoretical time | Does not include overlap, synchronization, or real link fluctuation |
| Output strategy | Do the saving ratio and transfer cost reach the teaching thresholds? | Feasibility, saving ratio, strategy decision | Outputs `accept / tune / reject` under the current budget model |

![Activation Offload move-out and prefetch timeline](../public/02_PyTorch_Algorithms/42_offload_schedule_timeline.svg)

<a id="mechanism-practice"></a>

## Step 4: Implement activation selection and the movement budget

The problem area provides the skeleton for activation chunks, candidate ordering, and the checkpoint comparison. The learner implements three mechanisms: the actual moved-out volume, the theoretical round-trip time, and the offload strategy; the tests cover the capacity budget, unit conversion, invalid bandwidth, and `accept / tune / reject` respectively.

| TODO / function | Mechanism the learner implements | Constraint that must be satisfied | Test evidence |
|---|---|---|---|
| TODO 1 · `summarize_activation_offload` | Compute the activation bytes actually moved out under the budget | The moved-out volume comes from the difference between total residency and kept volume | Budget feasibility, candidate order, and tail pressure |
| TODO 2 · `estimate_round_trip_transfer_ms` | Convert moved bytes and bandwidth into round-trip time | Unify GiB/s and ms, and reject invalid bandwidth | Zero values, unit conversion, and invalid inputs |
| TODO 3 · `recommend_offload_policy` | Combine capacity benefit and movement cost into a strategy | Judge budget feasibility first, then distinguish adopt, tune, and reject | The three decision classes and threshold boundaries |

```python
from dataclasses import dataclass
```


```python
@dataclass
class ActivationChunkSpec:
    """Describe an activation chunk used for budget simulation.

    It records only the selection basis and the theoretical size, does not represent a real CUDA tensor, and does not include pinned memory,
    asynchronous copy, or the actual lifecycle."""
    name: str  # Activation chunk name, making it easy to explain who is finally moved out or kept
    bytes_: int  # Activation chunk size, in bytes
    reuse_delay_layers: int  # Estimated number of layers until the next use; larger means colder
    offloadable: bool = True  # Whether this strategy is allowed to move it out

@dataclass
class ActivationOffloadSummary:
    """Record the capacity, transfer, and feasibility results of one offload budget plan.

    `transfer_ms` is the one-way theoretical time; real training also measures the move back, synchronization, and overlap.
    `feasible` only means that the currently non-movable states do not exceed the GPU activation budget."""
    total_bytes: int
    gpu_budget_bytes: int
    kept_bytes: int
    offloaded_bytes: int
    transfer_ms: float
    pressure_ratio: float
    saved_ratio: float
    offloaded_names: list
    kept_names: list
    feasible: bool
    overflow_bytes: int


def summarize_activation_offload(chunks, gpu_budget_bytes, bandwidth_gbps=12.0):
    """Summarize one activation offload budget plan without performing real tensor movement.

    Args:
        chunks: A sequence of ActivationChunkSpec or equivalent dicts.
        gpu_budget_bytes: The activation budget allowed to remain on the GPU, in bytes.
        bandwidth_gbps: Theoretical effective bandwidth; the code interprets it as GiB/s.

    Returns:
        ActivationOffloadSummary; feasible means that even the non-movable objects do not exceed the budget.
    """
    if gpu_budget_bytes <= 0:
        raise ValueError("gpu_budget_bytes must be positive")
    if bandwidth_gbps <= 0:
        raise ValueError("bandwidth_gbps must be positive")

    normalized = []
    for c in chunks:
        if isinstance(c, ActivationChunkSpec):
            normalized.append(c)
        elif isinstance(c, dict):
            normalized.append(ActivationChunkSpec(**c))
        else:
            raise TypeError("chunks must contain ActivationChunkSpec or dict")

    names = [c.name for c in normalized]
    if len(names) != len(set(names)):
        raise ValueError("chunk names must be unique")
    if any(c.bytes_ < 0 for c in normalized):
        raise ValueError("chunk bytes must be non-negative")
    if any(c.reuse_delay_layers < 0 for c in normalized):
        raise ValueError("reuse_delay_layers must be non-negative")

    total_bytes = sum(c.bytes_ for c in normalized)
    kept_bytes = total_bytes
    offloaded_names = []

    candidates = sorted(
        [c for c in normalized if c.offloadable],
        key=lambda c: (-c.reuse_delay_layers, -c.bytes_, c.name),
    )

    for chunk in candidates:
        if kept_bytes <= gpu_budget_bytes:
            break
        kept_bytes -= chunk.bytes_
        offloaded_names.append(chunk.name)

    kept_names = [c.name for c in normalized if c.name not in offloaded_names]

    # ==========================================
    # TODO 1: Compute the actual moved-out volume
    # Purpose: use the GPU residency before and after moving out to obtain the bytes this plan transfers.
    # offloaded_bytes = ???  # The difference between total_bytes and kept_bytes
    # ==========================================
    overflow_bytes = max(kept_bytes - gpu_budget_bytes, 0)
    feasible = overflow_bytes == 0
    raise NotImplementedError("TODO 1：请计算 offloaded_bytes")
    transfer_ms = offloaded_bytes / (bandwidth_gbps * (1024 ** 3)) * 1000 if offloaded_bytes else 0.0
    pressure_ratio = total_bytes / gpu_budget_bytes
    saved_ratio = offloaded_bytes / total_bytes if total_bytes else 0.0

    return ActivationOffloadSummary(
        total_bytes=total_bytes,
        gpu_budget_bytes=gpu_budget_bytes,
        kept_bytes=kept_bytes,
        offloaded_bytes=offloaded_bytes,
        transfer_ms=round(transfer_ms, 2),
        pressure_ratio=round(pressure_ratio, 3),
        saved_ratio=round(saved_ratio, 3),
        offloaded_names=offloaded_names,
        kept_names=kept_names,
        feasible=feasible,
        overflow_bytes=overflow_bytes,
    )


def estimate_round_trip_transfer_ms(offloaded_bytes: int, bandwidth_gbps: float):
    """Estimate the theoretical time to move activations out of the GPU and back, without performing a real copy.

    Args:
        offloaded_bytes: The amount of data in a single movement, in bytes.
        bandwidth_gbps: The assumed effective bandwidth; the code interprets it as GiB/s.

    Returns:
        The theoretical time of moving out plus moving back, in ms; does not include synchronization or overlap effects."""
    if offloaded_bytes < 0:
        raise ValueError("offloaded_bytes must be non-negative")
    if bandwidth_gbps <= 0:
        raise ValueError("bandwidth_gbps must be positive")

    # ==========================================
    # TODO 2: Compute the round-trip movement time
    # Purpose: combine the theoretical cost of one move out and one move back into milliseconds.
    # Inputs: offloaded_bytes (one-way data volume, bytes) and bandwidth_gbps (interpreted as GiB/s).
    # Computation: one way is bytes / (bandwidth_gbps * 2**30), the round trip multiplies by 2; return 0.0 when the input is 0.
    # one_way_ms = ???  # One-way theoretical time, in ms
    # return_ms = ???   # Theoretical time of moving out plus moving back, in ms
    # ==========================================
    return round(return_ms, 2)


def recommend_offload_policy(summary: ActivationOffloadSummary, min_saved_ratio=0.25, max_transfer_ms=60.0):
    """Return a strategy recommendation based on the teaching thresholds.

    Args:
        summary: The budget summary returned by summarize_activation_offload.
        min_saved_ratio: The minimum memory saving ratio for teaching purposes.
        max_transfer_ms: The one-way theoretical transfer time ceiling for teaching purposes.

    Returns:
        'accept', 'tune', or 'reject'; does not represent a real engineering decision.
    """
    if summary.offloaded_bytes <= 0:
        return "reject"
    if min_saved_ratio < 0 or max_transfer_ms < 0:
        raise ValueError("policy thresholds must be non-negative")

    if not summary.feasible:
        return "reject"
    # ==========================================
    # TODO 3: Complete the strategy decision logic
    # Purpose: output a strategy recommendation based on budget feasibility, memory saving ratio, and theoretical transfer time.
    # Order: first reject infeasible or unprofitable plans; then judge the strict threshold for accept; finally judge the relaxed threshold for tune, and reject the rest.
    # Output: only accept, tune, or reject; this is a teaching decision, not a real GPU conclusion.
    # ==========================================
    # meets_strict = ???  # Strict thresholds that satisfy both the saving ratio and the one-way transfer time
    # meets_relaxed = ??? # Satisfy both the relaxed saving ratio and the transfer time thresholds
    # if meets_strict:
    #     return "accept"
    # if meets_relaxed:
    #     return "tune"

    return "reject"


def compare_offload_vs_checkpointing(offload_summary: ActivationOffloadSummary, checkpoint_saved_bytes, checkpoint_extra_ms):
    """Make a teaching comparison by dividing the theoretical saved bytes by the theoretical extra cost.

    Args:
        offload_summary: The offload budget summary.
        checkpoint_saved_bytes: The theoretical bytes saved by checkpointing.
        checkpoint_extra_ms: The theoretical extra time of checkpointing, in ms.

    Returns:
        A dict containing the two scores and preferred; does not replace a real benchmark.
    """
    if checkpoint_saved_bytes < 0 or checkpoint_extra_ms < 0:
        raise ValueError("checkpoint values must be non-negative")
    # The comparison function is fully provided: it only unifies the teaching cost basis of the two routes.
    offload_score = offload_summary.offloaded_bytes / max(offload_summary.transfer_ms, 1e-6)
    checkpoint_score = checkpoint_saved_bytes / max(checkpoint_extra_ms, 1e-6)
    preferred = "offload" if offload_score >= checkpoint_score else "checkpointing"
    return {
        "offload_score": round(offload_score, 3),
        "checkpoint_score": round(checkpoint_score, 3),
        "preferred": preferred,
    }

```

## Test

Run the CPU mechanism tests below to check that offload candidate selection, the budget and transfer ledger, the strategy decision, and the checkpoint comparison are consistent.

```python
# Test design: verify the four-stage mechanism chain with the same set of activation metadata.
# TODO 1 capacity change → TODO 2 round-trip time → TODO 3 strategy branch; finally check the fully provided checkpoint comparison.


def build_activation_fixture():
    """Return the activation metadata shared by all mechanism tests."""
    return [
        ActivationChunkSpec("embed", 256 * 1024 * 1024, 0),
        ActivationChunkSpec("mid_a", 192 * 1024 * 1024, 2),
        ActivationChunkSpec("mid_b", 160 * 1024 * 1024, 3),
        ActivationChunkSpec("tail", 128 * 1024 * 1024, 1),
    ]


def test_offload_ledger(chunks):
    """TODO 1: Verify the candidate order, capacity ledger, and input contract."""
    summary = summarize_activation_offload(
        chunks, gpu_budget_bytes=384 * 1024 * 1024, bandwidth_gbps=8.0
    )
    assert summary.total_bytes == 736 * 1024 * 1024
    assert summary.offloaded_bytes == 352 * 1024 * 1024
    assert summary.kept_bytes == 384 * 1024 * 1024
    assert summary.offloaded_names == ["mid_b", "mid_a"]
    assert summary.kept_names == ["embed", "tail"]
    assert 42.0 < summary.transfer_ms < 44.0
    assert summary.pressure_ratio == 1.917
    assert 0.47 < summary.saved_ratio < 0.49

    zero_total = summarize_activation_offload([], gpu_budget_bytes=1024, bandwidth_gbps=8.0)
    assert zero_total.total_bytes == 0
    assert zero_total.pressure_ratio == 0.0
    assert zero_total.saved_ratio == 0.0

    blocked = summarize_activation_offload(
        [ActivationChunkSpec("fixed", 512 * 1024 * 1024, 0, offloadable=False)],
        gpu_budget_bytes=256 * 1024 * 1024,
        bandwidth_gbps=8.0,
    )
    assert blocked.feasible is False
    assert blocked.overflow_bytes == 256 * 1024 * 1024

    invalid_specs = [
        [ActivationChunkSpec("bad", -1, 0)],
        [ActivationChunkSpec("bad", 1, -1)],
        [ActivationChunkSpec("dup", 1, 0), ActivationChunkSpec("dup", 1, 1)],
    ]
    for invalid in invalid_specs:
        try:
            summarize_activation_offload(invalid, gpu_budget_bytes=1, bandwidth_gbps=1.0)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid activation metadata should be rejected")
    return summary, blocked


def test_round_trip_cost(summary):
    """TODO 2: Verify the conversion from one-way bytes to round-trip time."""
    assert estimate_round_trip_transfer_ms(summary.offloaded_bytes, 8.0) == 85.94
    assert estimate_round_trip_transfer_ms(0, 8.0) == 0.0
    for args in [(-1, 8.0), (1, 0.0)]:
        try:
            estimate_round_trip_transfer_ms(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid transfer input should be rejected")


def test_offload_policy(chunks, summary, blocked):
    """TODO 3: Verify the three strategy branches accept, tune, and reject."""
    assert recommend_offload_policy(summary) == "accept"
    assert recommend_offload_policy(blocked) == "reject"

    tuned = summarize_activation_offload(
        chunks, gpu_budget_bytes=384 * 1024 * 1024, bandwidth_gbps=4.0
    )
    rejected = summarize_activation_offload(
        chunks, gpu_budget_bytes=384 * 1024 * 1024, bandwidth_gbps=1.0
    )
    empty = summarize_activation_offload(
        chunks, gpu_budget_bytes=1024 * 1024 * 1024, bandwidth_gbps=8.0
    )
    assert recommend_offload_policy(tuned) == "tune"
    assert recommend_offload_policy(rejected) == "reject"
    assert empty.offloaded_bytes == 0
    assert recommend_offload_policy(empty) == "reject"

    for kwargs in [{"min_saved_ratio": -0.1}, {"max_transfer_ms": -1.0}]:
        try:
            recommend_offload_policy(summary, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("negative policy thresholds should be rejected")


def test_offload_vs_checkpointing(summary):
    """Verify that the fully provided comparison function uses the same teaching cost basis."""
    better_offload = compare_offload_vs_checkpointing(
        summary, checkpoint_saved_bytes=300 * 1024 * 1024, checkpoint_extra_ms=80.0
    )
    better_ckpt = compare_offload_vs_checkpointing(
        summary, checkpoint_saved_bytes=500 * 1024 * 1024, checkpoint_extra_ms=20.0
    )
    assert better_offload["preferred"] == "offload"
    assert better_ckpt["preferred"] == "checkpointing"

    for args in [(summary, -1, 10.0), (summary, 100, -1.0)]:
        try:
            compare_offload_vs_checkpointing(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("negative checkpoint values should be rejected")


def run_activation_offload_tests():
    """Run the capacity, transfer, strategy, and route comparison tests in mechanism order."""
    try:
        chunks = build_activation_fixture()
        summary, blocked = test_offload_ledger(chunks)
        test_round_trip_cost(summary)
        test_offload_policy(chunks, summary, blocked)
        test_offload_vs_checkpointing(summary)
    except NotImplementedError:
        print("请先完成 TODO 部分的代码！")
        raise
    except Exception as error:
        print(f"❌ 测试失败: {error}")
        raise
    print("✅ CPU 机制测试通过：容量账本、传输时间、策略分支与 checkpoint 对照均符合预期。")


run_activation_offload_tests()
```

## Reference Code and Analysis

### Code

```python
@dataclass
class ActivationChunkSpec:
    name: str  # Activation chunk name, making it easy to explain who is finally moved out or kept
    bytes_: int  # Activation chunk size, in bytes
    reuse_delay_layers: int  # Estimated number of layers until the next use; larger means colder
    offloadable: bool = True  # Whether this strategy is allowed to move it out

@dataclass
class ActivationOffloadSummary:
    """Record the capacity, transfer, and feasibility results of one offload budget plan.

    `transfer_ms` is the one-way theoretical time; real training also measures the move back, synchronization, and overlap.
    `feasible` only means that the currently non-movable states do not exceed the GPU activation budget."""
    total_bytes: int
    gpu_budget_bytes: int
    kept_bytes: int
    offloaded_bytes: int
    transfer_ms: float
    pressure_ratio: float
    saved_ratio: float
    offloaded_names: list
    kept_names: list
    feasible: bool
    overflow_bytes: int


def summarize_activation_offload(chunks, gpu_budget_bytes, bandwidth_gbps=12.0):
    """Summarize one activation offload budget plan without performing real tensor movement.

    Args:
        chunks: A sequence of ActivationChunkSpec or equivalent dicts.
        gpu_budget_bytes: The GPU activation budget, in bytes.
        bandwidth_gbps: Theoretical effective bandwidth; the code interprets it as GiB/s.

    Returns:
        ActivationOffloadSummary; feasible means the final kept volume does not exceed the budget.
    """
    if gpu_budget_bytes <= 0:
        raise ValueError("gpu_budget_bytes must be positive")
    if bandwidth_gbps <= 0:
        raise ValueError("bandwidth_gbps must be positive")

    normalized = []
    for c in chunks:
        if isinstance(c, ActivationChunkSpec):
            normalized.append(c)
        elif isinstance(c, dict):
            normalized.append(ActivationChunkSpec(**c))
        else:
            raise TypeError("chunks must contain ActivationChunkSpec or dict")

    names = [c.name for c in normalized]
    if len(names) != len(set(names)):
        raise ValueError("chunk names must be unique")
    if any(c.bytes_ < 0 for c in normalized):
        raise ValueError("chunk bytes must be non-negative")
    if any(c.reuse_delay_layers < 0 for c in normalized):
        raise ValueError("reuse_delay_layers must be non-negative")

    total_bytes = sum(c.bytes_ for c in normalized)
    kept_bytes = total_bytes
    offloaded_names = []

    candidates = sorted(
        [c for c in normalized if c.offloadable],
        key=lambda c: (-c.reuse_delay_layers, -c.bytes_, c.name),
    )

    for chunk in candidates:
        if kept_bytes <= gpu_budget_bytes:
            break
        kept_bytes -= chunk.bytes_
        offloaded_names.append(chunk.name)

    kept_names = [c.name for c in normalized if c.name not in offloaded_names]

    # ==========================================
    # TODO 1 (capacity change): Compute the GPU resident bytes reduced before and after the selection.
    overflow_bytes = max(kept_bytes - gpu_budget_bytes, 0)
    feasible = overflow_bytes == 0
    # TODO 1: Compute the activation bytes actually moved out.
    offloaded_bytes = total_bytes - kept_bytes
    transfer_ms = offloaded_bytes / (bandwidth_gbps * (1024 ** 3)) * 1000 if offloaded_bytes else 0.0
    pressure_ratio = total_bytes / gpu_budget_bytes
    saved_ratio = offloaded_bytes / total_bytes if total_bytes else 0.0

    return ActivationOffloadSummary(
        total_bytes=total_bytes,
        gpu_budget_bytes=gpu_budget_bytes,
        kept_bytes=kept_bytes,
        offloaded_bytes=offloaded_bytes,
        transfer_ms=round(transfer_ms, 2),
        pressure_ratio=round(pressure_ratio, 3),
        saved_ratio=round(saved_ratio, 3),
        offloaded_names=offloaded_names,
        kept_names=kept_names,
        feasible=feasible,
        overflow_bytes=overflow_bytes,
    )


def estimate_round_trip_transfer_ms(offloaded_bytes: int, bandwidth_gbps: float):
    """Estimate the theoretical time to move activations out of the GPU and back, without performing a real copy.

    Args:
        offloaded_bytes: The amount of data in a single movement, in bytes.
        bandwidth_gbps: The assumed effective bandwidth; the code interprets it as GiB/s.

    Returns:
        The theoretical time of moving out plus moving back, in ms; does not include synchronization or overlap effects."""
    if offloaded_bytes < 0:
        raise ValueError("offloaded_bytes must be non-negative")
    if bandwidth_gbps <= 0:
        raise ValueError("bandwidth_gbps must be positive")
    # TODO 2: Compute the round-trip movement time
    # Compute the one-way time first, then combine the move-out and move-back costs into return_ms.
    one_way_ms = offloaded_bytes / (bandwidth_gbps * (1024 ** 3)) * 1000
    # TODO 2: Combine the theoretical time of one move out and one move back.
    return_ms = 2 * one_way_ms
    return round(return_ms, 2)


def recommend_offload_policy(summary: ActivationOffloadSummary, min_saved_ratio=0.25, max_transfer_ms=60.0):
    """Return a strategy recommendation based on the teaching thresholds.

    Args:
        summary: The budget summary returned by summarize_activation_offload.
        min_saved_ratio: The minimum memory saving ratio for teaching purposes.
        max_transfer_ms: The one-way theoretical transfer time ceiling for teaching purposes.

    Returns:
        'accept', 'tune', or 'reject'; does not represent a real engineering decision.
    """
    if summary.offloaded_bytes <= 0:
        return "reject"
    if min_saved_ratio < 0 or max_transfer_ms < 0:
        raise ValueError("policy thresholds must be non-negative")

    # ==========================================
    # TODO 3: Complete the strategy decision logic
    # Order: first reject infeasible or unprofitable plans, then judge the strict threshold for accept, and finally the relaxed threshold for tune.
    # ==========================================
    if not summary.feasible:
        return "reject"
    # TODO 3: Judge whether both the saving ratio and the one-way transfer time meet the strict thresholds.
    meets_strict = (
        summary.kept_bytes <= summary.gpu_budget_bytes
        and summary.saved_ratio >= min_saved_ratio
        and summary.transfer_ms <= max_transfer_ms
    )
    if meets_strict:
        return "accept"
    # TODO 3: Judge the plans to be tuned whose benefit or transfer cost is close to the thresholds.
    meets_relaxed = summary.saved_ratio >= min_saved_ratio / 2 and summary.transfer_ms <= max_transfer_ms * 2
    if meets_relaxed:
        return "tune"

    return "reject"


def compare_offload_vs_checkpointing(offload_summary: ActivationOffloadSummary, checkpoint_saved_bytes, checkpoint_extra_ms):
    """Make a teaching comparison by dividing the theoretical saved bytes by the theoretical extra cost.

    Args:
        offload_summary: The offload budget summary.
        checkpoint_saved_bytes: The theoretical bytes saved by checkpointing.
        checkpoint_extra_ms: The theoretical extra time of checkpointing, in ms.

    Returns:
        A dict containing the two scores and preferred; does not replace a real benchmark.
    """
    if checkpoint_saved_bytes < 0 or checkpoint_extra_ms < 0:
        raise ValueError("checkpoint values must be non-negative")
    # Full comparison: compare the “theoretical saved bytes / theoretical extra time” score of the two routes.
    # This score is only used to rank the current simulated configurations and does not equal real throughput or end-to-end benefit.
    offload_score = offload_summary.offloaded_bytes / max(offload_summary.transfer_ms, 1e-6)
    checkpoint_score = checkpoint_saved_bytes / max(checkpoint_extra_ms, 1e-6)
    preferred = "offload" if offload_score >= checkpoint_score else "checkpointing"
    return {
        "offload_score": round(offload_score, 3),
        "checkpoint_score": round(checkpoint_score, 3),
        "preferred": preferred,
    }
```

### Analysis

#### TODO 1: Compute the actual moved-out volume

- Use `total_bytes - kept_bytes` to obtain the number of activation bytes this plan moves out.
- The one-way `transfer_ms`, the budget pressure, and the saving ratio are computed uniformly by the skeleton; the learner is only responsible for the capacity change corresponding to the selection result.

#### TODO 2: Estimate the round-trip movement time

- The one-way time is obtained by dividing the byte count by the GiB/s bandwidth; moving out and moving back each happen once, so the round-trip time is about twice the one-way time.
- This does not include pinned memory, asynchronous copy, transfer overlap, or synchronization scheduling.

#### TODO 3: Form the budget strategy

- First reject plans that move out no activations or are still over budget, then use the saving ratio and theoretical transfer time to distinguish `accept`, `tune`, and `reject`.

#### Checkpoint comparison: unified cost basis

- Both routes are ranked by the “theoretical saved bytes / theoretical extra time” score.
- The score is used to compare the capacity–time trade-off under the current configuration and does not alone decide the final adopted strategy.
<a id="framework-check"></a>

## Framework Conformance Check (Optional)

The following compares the ordinary backward pass with the PyTorch `saved_tensors_hooks` replacement path on the same input and computation graph, checking whether saved tensors go through pack/unpack and whether the output and gradients stay consistent after the replacement.

| Check target | This section's implementation | Mature framework entry point | Pass condition |
| --- | --- | --- | --- |
| Saved-state entry point | activation candidates and the movement ledger | `torch.autograd.graph.saved_tensors_hooks` | At least one backward saved tensor is captured, and the pack/unpack counts match |
| Saved capacity | activation byte summary | `numel × element_size` in the hook | The captured byte count is positive and matches the item-by-item sum of the records |
| Computation semantics | output and gradients of the resident path | output and gradients after the hook replaces the saved tensors | Under the same input, the output and input gradients match |

```python
from importlib.metadata import version

import torch


def check_activation_offload_framework_conformance():
    """Check the saved-state entry point, byte ledger, and backward semantics of the saved-tensor hook."""
    torch.manual_seed(42)
    weight = torch.randn(8, 8)
    resident_input = torch.randn(4, 8, requires_grad=True)
    hooked_input = resident_input.detach().clone().requires_grad_(True)

    def workload(value):
        hidden = torch.tanh(value @ weight)
        return hidden.square().mean()

    resident_loss = workload(resident_input)
    resident_loss.backward()

    packed_bytes = []
    unpacked_bytes = []

    def pack_hook(tensor):
        byte_count = tensor.numel() * tensor.element_size()
        packed_bytes.append(byte_count)
        return tensor.detach().cpu().clone()

    def unpack_hook(payload):
        unpacked_bytes.append(payload.numel() * payload.element_size())
        return payload

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
        hooked_loss = workload(hooked_input)
        hooked_loss.backward()

    checks = {
        'saved_tensors_observed': len(packed_bytes) > 0,
        'pack_unpack_count_match': len(packed_bytes) == len(unpacked_bytes),
        'saved_bytes_match': sorted(packed_bytes) == sorted(unpacked_bytes) and sum(packed_bytes) > 0,
        'output_match': bool(torch.allclose(resident_loss, hooked_loss, atol=1e-7, rtol=1e-6)),
        'input_gradient_match': bool(torch.allclose(resident_input.grad, hooked_input.grad, atol=1e-7, rtol=1e-6)),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f'框架一致性核对失败：{failed}')
    return {
        'status': 'passed',
        'check_kind': 'framework_conformance',
        'versions': {'torch': version('torch')},
        'checks': checks,
        'saved_tensor_count': len(packed_bytes),
        'saved_bytes': sum(packed_bytes),
    }


framework_check = check_activation_offload_framework_conformance()
framework_check
```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU Experiment — Activation Offload Memory–Time Comparison

The CPU problems confirm the capacity ledger, transfer time, and strategy thresholds; the GPU experiment further compares the gradients, peak memory, transfer volume, and training step time of the activation-resident path and the saved-tensor hook movement path.

| Learning question | Already confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Whether activation offload can lower the real GPU peak with acceptable movement time | Offloadable capacity, theoretical round-trip time, and strategy thresholds | Whether saved states really undergo D2H/H2D, whether outputs/gradients match, and whether the capacity benefit covers the synchronous movement cost; the result can enter a combined-strategy re-measurement |

#### 5.1 Environment and Fixed Workload

This experiment uses `TRAIN-CUDA-MECHANISM`. On the first run, complete the [topic Quickstart](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cuda-mechanism-quickstart) first; an existing environment must first pass the Profile pre-check of the same name. This page downloads a fixed Qwen2.5-0.5B checkpoint and constructs training batches from fixed text; it does not download an external dataset.

| Configuration layer | Fixed basis in this section | Modification rule |
| --- | --- | --- |
| Runtime environment | A single CUDA GPU; `TRAIN-CUDA-MECHANISM`; the CPU can receive offloaded tensors | Stop the experiment when the Profile pre-check does not return `status=ok` |
| Resource tier | At least 8 GiB GPU and 16 GiB host memory recommended | Both resident and offload must succeed; when GPU memory or host memory is insufficient, reduce the sequence length and batch in order and use a new label |
| Workload | `Qwen/Qwen2.5-0.5B`; batch 2; sequence length 512 | Use a new run label after changing the model, commit, length, or repeat count |
| Paired variable | GPU resident → non-parameter backward saved tensors synchronously offloaded to CPU | Share the model state, input, dtype, loss, and random seed |
| Measurement method | loss / global gradient norm difference; D2H/H2D; step median/P95; peak memory | Pass the correctness gate first, then explain the capacity and movement cost |
| Result asset | `benchmarks/results/train_activation_offload/<semantic_id>_<run_label>.json` | Formal re-measurement uses a unique label and keeps the old results |


```python
RUN_MODE = "dry_run"  # Default dry_run: only check the configuration; change to real_gpu to run the real GPU matrix.
RUN_LABEL = "default"  # Default default; formal re-measurement uses a unique label, and the verified result uses b2s512_default1.
PROFILE_ID = "TRAIN-CUDA-MECHANISM"  # Default environment Profile; this section does not support mixing it with other topic environments.
SEMANTIC_ID = "TRAIN-OFFLOAD"  # Default stable mechanism ID; result aggregation and cross-page references both use this value.
MODEL_ID = "Qwen/Qwen2.5-0.5B"  # Default real model; the four sections share the same checkpoint.
MODEL_REVISION = "main"  # Default request for the main branch; 5.2 resolves and records the immutable commit.
LOCAL_FILES_ONLY = False  # Default False: allows the first download; after confirming that the same commit is cached it can be changed to True.
GPU_CONFIG = {
    "dtype": "bfloat16", # Default bfloat16; reduces the overflow risk of a direct FP16 backward pass.
    "batch_size": 2,      # Default 2; together with sequence 512 it amplifies the pressure on saved states.
    "seq_len": 512,       # Default 512 Token; used to observe the capacity–time trade-off of synchronous offload.
    "warmup": 1,          # Default 1; warmup rounds that are not counted in the statistics.
    "repeats": 20,        # Default 20; used to compare median and P95 stably.
    "min_memory_reduction_mb": 32.0,  # Reduce by at least 32 MB to rule out small allocator fluctuations.
    "min_memory_reduction_ratio": 0.01, # Only a reduction of at least 1% counts as a usable capacity benefit.
    "max_median_time_ratio": 2.0,       # Only when the candidate median is no more than 2x the baseline does it pass the performance gate.
    "seed": 42,           # Default 42; fixes model initialization and inputs.
    "prompts": ["Explain activation offload between GPU and CPU."],  # Fixed training text.
}
RESULTS_RELATIVE_DIR = "benchmarks/results/train_activation_offload"  # Default result directory; formal results are saved per RUN_LABEL.

```

#### 5.2 Execute and Save JSON

Running the cell below loads the GPU-resident and CPU offload paths separately from the same Qwen checkpoint. Parameter storage stays on the GPU, and the candidate only moves the remaining backward saved tensors; the loss, global gradient norm, number of moved tensors, bidirectional bytes, and resource metrics are written into the same result JSON.


```python
from pathlib import Path
import gc
import json
import torch
from tools.project_runtime import resolve_project_root
from tools.training_mechanism_runtime import (
    cuda_hardware_snapshot, gradient_l2_norm, load_causal_lm, median_and_p95, move_batch, prepare_causal_lm_batch,
)

REPO_ROOT = resolve_project_root()
RESULTS_DIR = REPO_ROOT / RESULTS_RELATIVE_DIR

if RUN_MODE == "real_gpu":
    if not torch.cuda.is_available():
        raise RuntimeError('需要 CUDA GPU；无 GPU 时保持 RUN_MODE="dry_run"。')
    DEVICE = torch.device("cuda")
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    DTYPE = dtype_map[GPU_CONFIG["dtype"]]
    if DTYPE == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 GPU 不支持 BF16；请改用 float16 或 float32。")
    torch.manual_seed(GPU_CONFIG["seed"])
    torch.cuda.manual_seed_all(GPU_CONFIG["seed"])
    prepared = prepare_causal_lm_batch(
        MODEL_ID, MODEL_REVISION, GPU_CONFIG["prompts"], GPU_CONFIG["batch_size"], GPU_CONFIG["seq_len"],
        local_files_only=LOCAL_FILES_ONLY,
    )
    resolved_commit = prepared.pop("resolved_model_commit")
    resolution_source = prepared.pop("revision_resolution_source")
    tokenizer_class = prepared.pop("tokenizer_class")
    class SavedTensorTransferCounter:
        """Move the non-parameter backward saved tensors and record the bidirectional byte counts.

        This is a teaching hook: synchronous copy makes bytes and time easy to observe and does not represent a production offload scheduler.
        """
        def __init__(self, parameter_storage_ptrs):
            self.parameter_storage_ptrs = set(parameter_storage_ptrs)
            self.d2h_bytes = 0
            self.h2d_bytes = 0
            self.offloaded_tensors = 0

        def pack(self, tensor):
            storage_ptr = tensor.untyped_storage().data_ptr()
            if not tensor.is_cuda or tensor.is_leaf or storage_ptr in self.parameter_storage_ptrs:
                return ('resident', tensor, tensor.device, 0)
            bytes_ = tensor.numel() * tensor.element_size()
            self.d2h_bytes += bytes_
            self.offloaded_tensors += 1
            return ('offloaded', tensor.detach().to("cpu", non_blocking=False), tensor.device, bytes_)

        def unpack(self, packed):
            placement, saved_tensor, device, bytes_ = packed
            if placement == 'resident':
                return saved_tensor
            self.h2d_bytes += bytes_
            return saved_tensor.to(device, non_blocking=False)

    def _run_offload_gpu_step(model, batch, use_offload):
        model.zero_grad(set_to_none=True)
        parameter_storage_ptrs = {parameter.untyped_storage().data_ptr() for parameter in model.parameters()}
        counter = SavedTensorTransferCounter(parameter_storage_ptrs)
        torch.cuda.synchronize(DEVICE)
        torch.cuda.reset_peak_memory_stats(DEVICE)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        if use_offload:
            with torch.autograd.graph.saved_tensors_hooks(counter.pack, counter.unpack):
                loss = model(**batch).loss
                loss.backward()
        else:
            loss = model(**batch).loss
            loss.backward()
        end.record()
        torch.cuda.synchronize(DEVICE)
        peak_allocated_mb = torch.cuda.max_memory_allocated(DEVICE) / 2**20
        peak_reserved_mb = torch.cuda.max_memory_reserved(DEVICE) / 2**20
        gradient_norm = gradient_l2_norm(model.parameters())
        return {
            "loss": float(loss.detach()),
            "gradient_l2_norm": gradient_norm,
            "gradient_is_finite": bool(torch.isfinite(torch.tensor(gradient_norm)).item()),
            "step_ms": start.elapsed_time(end),
            "peak_allocated_mb": peak_allocated_mb,
            "peak_reserved_mb": peak_reserved_mb,
            "d2h_mb": counter.d2h_bytes / 2**20,
            "h2d_mb": counter.h2d_bytes / 2**20,
            "offloaded_tensors": counter.offloaded_tensors,
        }

    def _measure_offload_gpu_path(label, use_offload):
        model = load_causal_lm(
            MODEL_ID, resolved_commit, DEVICE, parameter_dtype=DTYPE, local_files_only=LOCAL_FILES_ONLY,
        )
        model.train()
        batch = move_batch(prepared, DEVICE)
        for _ in range(GPU_CONFIG["warmup"]):
            _run_offload_gpu_step(model, batch, use_offload)
        samples = [_run_offload_gpu_step(model, batch, use_offload) for _ in range(GPU_CONFIG["repeats"])]
        last = samples[-1]
        median_ms, p95_ms = median_and_p95([item["step_ms"] for item in samples])
        result = {
            "label": label,
            "step_median_ms": median_ms,
            "step_p95_ms": p95_ms,
            "peak_allocated_mb": max(item["peak_allocated_mb"] for item in samples),
            "peak_reserved_mb": max(item["peak_reserved_mb"] for item in samples),
            "d2h_mb": max(item["d2h_mb"] for item in samples),
            "h2d_mb": max(item["h2d_mb"] for item in samples),
            "offloaded_tensors": max(item["offloaded_tensors"] for item in samples),
            "loss": last["loss"],
            "gradient_l2_norm": last["gradient_l2_norm"],
            "gradient_is_finite": last["gradient_is_finite"],
        }
        del model, batch
        gc.collect(); torch.cuda.empty_cache()
        return result

    GPU_RESULTS = {
        "GPU 驻留": _measure_offload_gpu_path("GPU 驻留", use_offload=False),
        "CPU offload": _measure_offload_gpu_path("CPU offload", use_offload=True),
    }
    baseline, offload = GPU_RESULTS["GPU 驻留"], GPU_RESULTS["CPU offload"]
    loss_abs_diff = abs(baseline["loss"] - offload["loss"])
    gradient_norm_abs_diff = abs(baseline["gradient_l2_norm"] - offload["gradient_l2_norm"])
    for result in GPU_RESULTS.values():
        print(f"{result['label']}: median={result['step_median_ms']:.2f} ms, p95={result['step_p95_ms']:.2f} ms, allocated={result['peak_allocated_mb']:.1f} MB, reserved={result['peak_reserved_mb']:.1f} MB, D2H={result['d2h_mb']:.1f} MB, H2D={result['h2d_mb']:.1f} MB, tensors={result['offloaded_tensors']}")

    def _offload_metrics(result):
        keys = ("step_median_ms", "step_p95_ms", "peak_allocated_mb", "peak_reserved_mb", "d2h_mb", "h2d_mb")
        metrics = {key: round(float(result[key]), 4) for key in keys}
        metrics["offloaded_tensors"] = int(result["offloaded_tensors"])
        metrics["loss"] = round(float(result["loss"]), 6)
        metrics["gradient_l2_norm"] = round(float(result["gradient_l2_norm"]), 6)
        metrics["gradient_is_finite"] = result["gradient_is_finite"]
        return metrics

    memory_reduction_mb = baseline["peak_allocated_mb"] - offload["peak_allocated_mb"]
    memory_reduction_ratio = memory_reduction_mb / max(baseline["peak_allocated_mb"], 1e-12)
    resource_gate_passed = (
        memory_reduction_mb >= GPU_CONFIG["min_memory_reduction_mb"]
        and memory_reduction_ratio >= GPU_CONFIG["min_memory_reduction_ratio"]
    )
    gradient_norm_relative_diff = gradient_norm_abs_diff / max(abs(baseline["gradient_l2_norm"]), 1e-12)
    correctness_passed = (
        baseline["gradient_is_finite"]
        and offload["gradient_is_finite"]
        and loss_abs_diff <= 5e-3
        and gradient_norm_relative_diff <= 1e-3
    )
    transfer_gate_passed = (
        offload["offloaded_tensors"] > 0
        and offload["d2h_mb"] > 0
        and offload["h2d_mb"] > 0
    )
    median_time_ratio = offload["step_median_ms"] / max(baseline["step_median_ms"], 1e-12)
    performance_gate_passed = median_time_ratio <= GPU_CONFIG["max_median_time_ratio"]
    record = {
        "schema_version": "training-mechanism-gpu/v4",
        "semantic_id": SEMANTIC_ID,
        "profile_id": PROFILE_ID,
        "run_label": RUN_LABEL,
        "model": {"id": MODEL_ID, "requested_revision": MODEL_REVISION, "resolved_commit": resolved_commit, "resolution_source": resolution_source, "tokenizer_class": tokenizer_class},
        "workload": GPU_CONFIG,
        "hardware": cuda_hardware_snapshot(),
        "metrics": {"baseline": _offload_metrics(baseline), "candidate": _offload_metrics(offload)},
        "correctness": {"loss_abs_diff": loss_abs_diff, "gradient_norm_abs_diff": gradient_norm_abs_diff, "gradient_norm_relative_diff": gradient_norm_relative_diff, "passed": correctness_passed},
        "transfer_gate": {"offloaded_tensors": offload["offloaded_tensors"], "d2h_mb": offload["d2h_mb"], "h2d_mb": offload["h2d_mb"], "passed": transfer_gate_passed},
        "resource_gate": {"memory_reduction_mb": memory_reduction_mb, "memory_reduction_ratio": memory_reduction_ratio, "passed": resource_gate_passed},
        "performance_gate": {"median_time_ratio": median_time_ratio, "max_median_time_ratio": GPU_CONFIG["max_median_time_ratio"], "passed": performance_gate_passed},
        "failure": None,
        "evidence_level": "real_model_mechanism_benchmark",
        "decision": "accept" if correctness_passed and transfer_gate_passed and resource_gate_passed and performance_gate_passed else ("tune" if correctness_passed and transfer_gate_passed else "reject"),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_PATH = RESULTS_DIR / f"{SEMANTIC_ID.lower()}_{RUN_LABEL}.json"
    RESULT_PATH.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"结果已保存：{RESULT_PATH}")
else:
    print('GPU 实验默认关闭；完成 Profile 预检后设置 RUN_MODE="real_gpu"。')

```

#### 5.3 Read the Results

Read the stable result file for the same `RUN_LABEL`; this cell does not re-execute the model. First check the evidence level and numerical consistency, then compare memory, step time, and D2H/H2D movement volume.


```python
if RUN_MODE == "real_gpu":
    result_path = RESULTS_DIR / f"{SEMANTIC_ID.lower()}_{RUN_LABEL}.json"
    if not Path(result_path).is_file():
        raise FileNotFoundError(f"未找到结果，请先运行 5.2：{result_path}")
    record = json.loads(Path(result_path).read_text(encoding="utf-8"))
    baseline_metrics = record["metrics"]["baseline"]
    candidate_metrics = record["metrics"]["candidate"]
    print(f"resident: median={baseline_metrics['step_median_ms']:.2f} ms, p95={baseline_metrics['step_p95_ms']:.2f} ms, {baseline_metrics['peak_allocated_mb']:.1f} MB")
    print(f"offload: median={candidate_metrics['step_median_ms']:.2f} ms, p95={candidate_metrics['step_p95_ms']:.2f} ms, {candidate_metrics['peak_allocated_mb']:.1f} MB, D2H={candidate_metrics['d2h_mb']:.1f} MB, H2D={candidate_metrics['h2d_mb']:.1f} MB")
    print(f"correctness={record['correctness']} | transfer_gate={record['transfer_gate']} | resource_gate={record['resource_gate']}")
    print(f"performance_gate={record['performance_gate']}")
    print(f"decision={record['decision']} | evidence={record['evidence_level']}")
else:
    print("dry_run：没有读取 GPU 结果。")

```

#### 5.4 Interpret the Evidence and Decision

`b2s512_default1` has completed a paired re-measurement on an RTX 5070 Ti Laptop GPU. The loss and global gradient norm of GPU residency and synchronous CPU offload are exactly identical; the candidate moved 584 saved tensors, with about 2949.9 MB each for D2H and H2D, and the allocated peak dropped from 4222.1 MB to 2775.6 MB.

Synchronous offload raised the median step time from 154.0 ms to 904.3 ms, about 5.87 times the baseline, and did not pass the 2x performance gate. This workload is therefore judged `tune`: the capacity mechanism holds, but the offloaded objects, pinned memory, asynchronous copy, and computation overlap must be screened before re-measurement.

| Observation item | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run and basis | `failure`, `profile_id`, `workload` | No failure; Qwen2.5-0.5B, batch 2 × 512, BF16 | Use a new label after changing the model, shape, dtype, or link |
| Mechanism and path | `offloaded_tensors`, `d2h_mb`, `h2d_mb` | 584; 2949.9 / 2949.9 MB | Saved states did complete synchronous round-trip movement |
| Correctness | loss, global gradient norm | Both differences are 0, check passed | No semantic drift was observed under the current deterministic workload |
| Resource and performance | allocated peak, step median/P95 | Peak −34.3%; median 5.87×; P95 6.01× | The capacity benefit is significant, but the exposed time of synchronous movement is too high |
| Evidence and decision | The three mechanism gates, performance gate, `decision` | Mechanism gates passed; performance gate failed; `tune` | Optimize movement and overlap first, then enter the combined project re-measurement |

## Related Reading

Offload is best understood when placed back into the memory-budget and performance-evidence chain: first look at the inter-device transfer mechanism, then use a real workload to judge whether the memory benefit is worth the latency cost.

- [PyTorch `saved_tensors_hooks` official documentation](https://pytorch.org/docs/stable/autograd.html#saved-tensors-hooks)
- [ZeRO-Infinity original paper: state tiering and offload extension](https://arxiv.org/abs/2104.07857)
- [DeepSpeed Activation Checkpointing documentation: comparison with the recomputation route](https://deepspeed.readthedocs.io/en/latest/activation-checkpointing.html)
- [Part 01 · 07. CPU/GPU Heterogeneous Scheduling](../01_Hardware_Math_and_Systems/07_CPU_GPU_Heterogeneous_Scheduling.md)
- [19. Activation Checkpointing](./19_Activation_Checkpointing.md)
- [73. Training Performance Analysis](./73_Training_Performance_Analysis.md)
- [75. Memory Budget Compression Project](./75_Memory_Budget_Compression_Project.md)
- [76. Checkpoint and Offload Comparison Project](./76_Activation_Checkpoint_Offload_Benchmark.md)
