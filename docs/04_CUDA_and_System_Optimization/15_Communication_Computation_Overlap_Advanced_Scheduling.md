# 15. Communication Computation Overlap Advanced Scheduling | 通信与计算重叠

**Difficulty:** Advanced | **Environment:** [CPU-first](#runtime-environment) | **Tags:** `gradient bucketing`, `All-Reduce`, `critical path` | **Audience:** learners who understand backward propagation and collective communication

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/15_Communication_Computation_Overlap_Advanced_Scheduling.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

The backward pass has not finished yet; can gradients computed earlier start synchronizing first? Gradient bucketing gives communication a chance to start early, but the last batch of gradients and the last communication can still make the optimizer wait.

This section analyzes a simplified timeline along "gradient ready → start communication → wait for the synchronized result", and computes which communication time is covered and which still extends the completion time. The CPU computation checks the time relationships; real gains still have to return to multi-GPU execution and check contention, synchronization, and total step time.

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercise:** Python 3; compute the timeline and critical path on the CPU.
- **Multi-GPU extension:** follow the [Communication and Parallelism Quickstart](../topic_discussion/communication_parallelism/quickstart.md) to prepare at least two GPUs and the NCCL (NVIDIA Collective Communications Library) backend, and collect device communication times separately. For the Gloo communication entry point for CPU tensors, see [13 Collective Communication](./13_Distributed_Communication_Primitives.md).

## Prerequisite Reading

First look at the data that collective communication changes in [13. Distributed Communication Primitives](./13_Distributed_Communication_Primitives.md), then look at the per-phase transfer volume in [14 Ring-AllReduce](./14_Ring_AllReduce_Deep_Dive.md); this page focuses on when communication starts on the timeline.
## Step 1: When can a gradient bucket start communication

The backward pass computes gradients layer by layer from the output side toward the input side. At runtime, multiple gradients are aggregated into buckets; only after the gradients of a bucket are all present does it meet the data condition for starting All-Reduce, and other layers can continue backpropagating at this time. Before reading the gradients of that bucket, the optimizer must also wait for the corresponding communication to finish; "gradient ready", "communication submitted", and "result available" are three different points in time.

For example, the backward computation runs from 0 to 10 ms, a bucket becomes ready at 6 ms, and the communication takes 6 ms. If it can start immediately and the phase duration does not change because of contention, the communication runs from 6 to 12 ms, overlapping for 4 ms, and there is still a 2 ms wait at the end. A constructed timeline is used here to demonstrate the ready time and the tail wait.

![Gradient readiness and tail synchronization wait](../public/04_CUDA_and_System_Optimization/communication_overlap_timeline.svg)

## Step 2: Why overlap time can only be subtracted once

Let the backward computation time be $T_b$, the communication busy time be $T_c$, and the total length of the interval in which both execute be $T_o$. In the two-phase model with no extra idle gaps, adding the two durations directly counts the overlap interval twice, so subtracting it once gives the combined completion time; subtracting the overlap interval from the communication time gives the exposed communication. The interval length must satisfy $0\le T_o\le\min(T_b,T_c)$.

$$
T_{backward+comm}=T_b+T_c-T_o,\qquad T_{exposed}=T_c-T_o
$$

10 ms of computation, 6 ms of communication, and 4 ms of overlap give a 12 ms completion time and 2 ms of exposed communication; if the 6 ms of communication is fully covered by computation, the completion time is 10 ms. After swapping the phase lengths, 4 ms of computation covers at most 4 ms of the 10 ms of communication, still leaving a 6 ms wait. Multiple buckets also require tracking their own ready times: when two buckets each communicate for 4 ms and the backward pass is 10 ms, executing them in sequence on the single communication stream as in the figure below finishes at 12 ms if they become ready at 3 and 8 ms, and at 14 ms if they instead become ready at 6 and 10 ms. When scheduling gaps or complex dependencies appear, compute the critical path along the full timeline.

![The same communication work produces different tail waits depending on bucket ready times](../public/04_CUDA_and_System_Optimization/15_bucket_ready_and_tail.svg)

## Step 3: How to choose gradient buckets and observe the whole-step time

Small buckets become ready earlier but involve more calls and scheduling; large buckets reduce calls but must wait for more gradients to accumulate. Each process must also issue collective communications in a compatible order, so after one rank becomes ready early it may still wait for the other participants.

Communication and computation share device execution resources and memory bandwidth, and phase durations after concurrency may change with contention. For analysis, track item by item along each bucket's gradient readiness, the start and end of communication, the final wait, and the whole-step completion time: when the overlap interval grows but the whole step becomes slower, check whether the extra calls and phase durations offset the wait that was hidden.

| Observed symptom | Reason to keep checking |
| --- | --- |
| The first batch of communication starts very late | Gradient readiness, bucket size, and submission overhead |
| Some ranks always wait | Load imbalance and collective communication call order |
| The timeline has overlap, but the whole step is still slower | Resource contention, more calls, or changed phase durations |
| The backward pass has ended, but communication is still running | Remaining communication volume and the tail that cannot be covered |

## Step 4: Compute the combined completion time and the exposed communication

The skeleton provides time type, finiteness, and interval checks. Complete `critical_path_ms` and `exposed_communication_ms`, keeping both in milliseconds; the tests cover no overlap, partial overlap, both kinds of phase bottleneck, zero time, and invalid input.

| TODO / function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `communication_critical_path_ms` | Compute `critical_path_ms` | The overlap interval is counted only once | No / partial / full overlap and swapped phases |
| TODO 2 / `communication_critical_path_ms` | Compute `exposed_communication_ms` | Subtract the covered part from the communication | Longer communication, zero time, scaling, and difference invariants |


```python
from math import isclose, isfinite
from numbers import Real

```


```python
def communication_critical_path_ms(backward_ms, communication_ms, overlap_ms):
    """Compute the two-phase completion time and exposed communication with no extra idle gaps, in milliseconds."""
    values = (backward_ms, communication_ms, overlap_ms)
    try:
        valid = all(not isinstance(value, bool) and isinstance(value, Real)
                    and isfinite(value) and value >= 0 for value in values)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("times must be finite non-negative real numbers")
    if overlap_ms > min(backward_ms, communication_ms):
        raise ValueError("overlap cannot exceed either stage duration")
    # TODO 1: critical_path_ms; combine the two durations, counting the joint execution interval only once.
    critical_path_ms = None
    if critical_path_ms is None:
        raise NotImplementedError("请完成 TODO 1：critical_path_ms")
    # TODO 2: exposed_communication_ms; the part of communication not covered by computation.
    exposed_communication_ms = None
    if exposed_communication_ms is None:
        raise NotImplementedError("请完成 TODO 2：exposed_communication_ms")
    return {"critical_path_ms": critical_path_ms,
            "exposed_communication_ms": exposed_communication_ms}

```

## Tests

```python
def test_communication_critical_path():
    """Check phase bottlenecks, overlap boundaries, unit scaling, and invalid times."""
    cases = [(10, 6, 0, 16, 6), (10, 6, 4, 12, 2), (10, 6, 6, 10, 0),
             (4, 10, 4, 10, 6), (0, 0, 0, 0, 0), (0, 5, 0, 5, 5),
             (5, 0, 0, 5, 0), (6, 6, 6, 6, 0), (0.3, 0.2, 0.1, 0.4, 0.1)]
    for backward, communication, overlap, critical, exposed in cases:
        row = communication_critical_path_ms(backward, communication, overlap)
        assert isclose(row["critical_path_ms"], critical, abs_tol=1e-12)
        assert isclose(row["exposed_communication_ms"], exposed, abs_tol=1e-12)
        assert isclose(row["critical_path_ms"], backward + row["exposed_communication_ms"])
        assert row["critical_path_ms"] >= max(backward, communication)
        reverse = communication_critical_path_ms(communication, backward, overlap)
        assert isclose(reverse["critical_path_ms"], row["critical_path_ms"])
        scaled = communication_critical_path_ms(7 * backward, 7 * communication, 7 * overlap)
        assert isclose(scaled["critical_path_ms"], 7 * critical, abs_tol=1e-12)
    invalid = [(-1, 2, 0), (1, -2, 0), (1, 2, -1), (1, 2, 1.01),
               (2, 1, 1.01), (float("nan"), 2, 0), (1, float("inf"), 0),
               (1, 2, float("inf")), (True, 2, 0), (1, 2, False),
               ("1", 2, 0), (1, None, 0), (1j, 2, 0)]
    for args in invalid:
        try:
            communication_critical_path_ms(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError: {args}")
    print({"status": "passed", "timeline_cases": len(cases), "invalid_cases": len(invalid)})


test_communication_critical_path()

```

---

🛑 **STOP HERE** 🛑

Complete the exercise area first, then check the reference implementation.
## Reference Code and Analysis

### Code

```python
def communication_critical_path_ms(backward_ms, communication_ms, overlap_ms):
    """Compute the two-phase completion time and exposed communication with no extra idle gaps, in milliseconds."""
    values = (backward_ms, communication_ms, overlap_ms)
    try:
        valid = all(not isinstance(value, bool) and isinstance(value, Real)
                    and isfinite(value) and value >= 0 for value in values)
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("times must be finite non-negative real numbers")
    if overlap_ms > min(backward_ms, communication_ms):
        raise ValueError("overlap cannot exceed either stage duration")
    # TODO 1: critical_path_ms; combine the two durations, counting the joint execution interval only once.
    critical_path_ms = backward_ms + communication_ms - overlap_ms
    if critical_path_ms is None:
        raise NotImplementedError("请完成 TODO 1：critical_path_ms")
    # TODO 2: exposed_communication_ms; the part of communication not covered by computation.
    exposed_communication_ms = communication_ms - overlap_ms
    if exposed_communication_ms is None:
        raise NotImplementedError("请完成 TODO 2：exposed_communication_ms")
    return {"critical_path_ms": critical_path_ms,
            "exposed_communication_ms": exposed_communication_ms}

```

### Analysis

#### TODO 1: Combine the execution intervals of the two phases

- Add the backward time and the communication time, then subtract the joint execution interval once, to get the combined completion time of the model without extra gaps; the overlap part must not be counted twice.
- The no-overlap cases require adding the two durations, and full coverage of the shorter phase requires taking the longer phase; swapping the two phases and scaling them uniformly checks that the result does not depend on phase order or a fixed unit.

#### TODO 2: Keep the communication that computation does not cover

- Subtract the covered part from the communication duration to leave the exposed communication; when communication is longer, even full coverage of the shorter computation phase still extends the completion time.
- With 4 ms of computation, 10 ms of communication, and 4 ms of overlap, 6 ms of exposed communication remains; the difference invariant then checks "computation + exposed communication = combined time". These assertions verify the time relationships for the given intervals; real contention and scheduling gaps must be analyzed together with the execution timeline.

## Related Reading

Compare cross-stream dependencies and DDP gradient buckets to understand how real frameworks connect readiness and waiting.

- [10 CUDA Streams and Transfers](./10_PyTorch_CUDA_Streams_and_Transfer.md): the difference between event dependencies and submission versus completion.
- [PyTorch 2.11: DDP design notes](https://docs.pytorch.org/docs/2.11/notes/ddp.html): compare gradient bucket readiness, asynchronous reduction, and compatible collective call order.
