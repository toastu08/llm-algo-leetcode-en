# PERF-MEMORY-TIMELINE. Memory Residency and Peak Overlap | 显存驻留与峰值重叠

**Difficulty:** Medium | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `performance analysis` `memory timeline` `object residency` | **Audience:** learners who need to locate the sources of memory peaks

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PERF-MEMORY-TIMELINE_Memory_Residency_and_Peak_Overlap.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

In one training step, the input, activations, and temporary workspace may occupy device memory at the same time. Even if a tensor variable is deleted, a shared view may still reference the same block of underlying storage.

Find the storages that are still live at the peak along creation, sharing, and release events, then judge whether release or recomputation can lower the actual peak.

**Keywords:** lifecycle, shared storage, active bytes, peak residency, allocator reservation

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** use [BASE-CPU](../guide.md#base-cpu), and run the [problems and tests in Step 4](#mechanism-practice).
- **Framework check:** also use [BASE-CPU](../guide.md#base-cpu), and after finishing Step 4 run the [framework conformance check](#framework-check).
- **GPU measurement:** read [Step 5](#gpu-experiment); the environment and fixed workload are described in 5.1 there.
## Prerequisite Reading

First understand the allocated and reserved amounts of the memory allocator, then study the ledger of parameters, gradients, and optimizer state.

- [Part 00 · 18 Memory Analysis](../00_Prerequisites/18_Memory_Profiling_and_Optimization.md)
- [Part 02 · 43 Training Memory Ledger](./43_Unified_Training_Memory_Ledger.md)
## Step 1: How object references enter and leave the residency set

A tensor creation may request new storage, or it may only establish a view of existing storage. After an object reference is released, the relevant storage can return to the allocator's reusable set only when it is no longer held by other objects or by asynchronous use; the allocator may still keep these blocks and does not have to return them to the device driver immediately.

Storage that already exists before the observation window starts must also be registered as initial state. Model parameters that are still live when the window ends are a normal state; a leak cannot be judged merely from the absence of a release event.

| Object or event | Relationship that must be recorded | How it affects capacity |
| --- | --- | --- |
| Object reference | Which underlying storage it points to, and when it is created and released | Multiple references may share the same bytes |
| Independent storage | Capacity, category, and current references | Counted toward the model while at least one reference is live; shared storage is counted only once |
| Event order | Timestamps and the true order within the same instant | Releasing then requesting and requesting then releasing can produce different instantaneous peaks |
| Allocator state | Active allocations, blocks waiting for asynchronous completion, and the reserved cache | Different from the reference model and must be checked against runtime statistics |

![From reference changes to the independent-storage peak](../public/02_PyTorch_Algorithms/perf_memory_timeline_overview.svg)
## Step 2: How shared storage counts toward active bytes

First find the independent storages that still have references, then sum their capacities. Let $t$ be the observation instant, $O(t)$ the set of objects live at that time; $g(o)$ denotes the underlying storage that object $o$ points to, and $S(t)$ is the set of independent storages jointly referenced by these objects. The capacity of storage $s$ is $b_s$, in bytes, and the active storage amount $M(t)$ is:

$$
S(t)=\{g(o):o\in O(t)\},\qquad
M(t)=\sum_{s\in S(t)} b_s.
$$

The element bytes of a view do not equal the capacity of the underlying storage; when multiple aliases share the same storage, it must not be added repeatedly. Category statistics are charged once per storage allocation, and the same storage must not be counted in different categories at the same time. The teaching model removes storage after the last reference is released, while real CUDA usage must also account for unfinished work on streams.

| Change | Change in the object set | Change in the independent storage amount |
| --- | --- | --- |
| Create an independent tensor | Adds an object and storage | Adds the corresponding storage bytes |
| Create a shared view | Adds an object that references existing storage | Does not add again |
| Release one alias | Removes one object reference | Does not decrease while other references are still live |
| Release the last reference | Removes the last logical holder | The teaching model subtracts the storage bytes; the real reuse instant is confirmed by the runtime |
## Step 3: Which residency overlaps form the peak

The peak is the maximum of independent storage bytes within the same state. Let $\mathcal{T}$ be the post-event states arranged in chronological order within the observation window, and let the active bytes of state $k$ be $M_k$; the peak $M_{\mathrm{peak}}$ and the index $k^*$ of the first state to reach it are:

$$
M_{\mathrm{peak}}=\max_{k\in\mathcal{T}} M_k,\qquad
k^*=\min\{k\in\mathcal{T}:M_k=M_{\mathrm{peak}}\}.
$$

For a non-empty event stream, the peak time, objects, storages, and categories are all read from the same state $k^*$. If several events share a timestamp, their actual order is still preserved; they must not be re-sorted by object name or action type. When the maximum persists for a period, it is called the peak residency interval, and the first peak time in the report is the start of that interval or a single instantaneous state.

The figure below uses constructed data for independent storage, and the active bytes are the sum of the capacity annotated for each category. After shortening the lifecycle of an object that crosses the peak, you still need to check whether another instant forms an equal or higher new peak.

| Observation | Judgment it can support | What to keep checking |
| --- | --- | --- |
| The active peak drops after an earlier release | The original overlap was reduced and no higher new peak exists | The actual device peak, outputs, and time cost |
| Deleting a reference leaves the active capacity unchanged | An alias may still hold the same storage | The underlying storage identity, other references, and asynchronous use |
| Allocated memory drops while reserved memory stays unchanged | The blocks may still remain in the allocator cache | Fragmentation improvement or memory already returned to the driver cannot be judged from this |
| Different phases each have their largest category | Each category has its own peak instant | Their maxima must not be added together as the overall peak |

![Independent-storage residency intervals and the active-byte peak](../public/02_PyTorch_Algorithms/perf_memory_peak_overlap.svg)
<a id="mechanism-practice"></a>

## Step 4: Implement reference changes, storage deduplication, and peak attribution

Input events contain a millisecond timestamp, object identity, action, storage bytes, and category; the optional `storage_id` denotes shared storage, and when it is not provided each object is assumed to own its storage exclusively. Here `allocate/free` mean creation and release of an object reference; the bytes and category of shared storage must agree, and a partial view size must not be passed off as the whole storage block. Events with the same timestamp are processed in input order; if the order is lost during collection, the true instantaneous peak cannot be recovered.

The skeleton handles field validation, sorting, and snapshot assembly; you will complete the illegal-state check, the independent-storage summary, and the peak selection. The tests cover same-instant event order, release of the last reference, duplicate peaks, unreleased state, and invalid input.

| TODO / function | Mechanism the learner implements | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Check reference state transitions<br>`normalize_memory_events` | Identify duplicate allocation and unknown release | Time is finite and bytes are positive integers; same-instant events follow input order; release metadata matches allocation | Illegal fields, duplicate references, unknown release, metadata conflict, and same-instant order |
| TODO 2: Compute residency by independent storage<br>`build_residency_timeline` | Deduplicate by storage, then compute active bytes | Multiple aliases count only once; the category and the object set belong to the same post-event state | Two aliases, releasing one and the last reference, storage reallocation |
| TODO 3: Select the same peak state<br>`peak_overlap_report` | Find the maximum bytes and the first state to reach the peak | Do not add the independent maxima of each category; an empty timeline has no peak | The 180-byte peak, first of equal peaks, category sum, and empty-chart rejection |

```python
from collections import defaultdict
from math import isfinite
from typing import Dict, List, Sequence
```


```python
def normalize_memory_events(events: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Validate the lifecycle of object references and underlying storage by time and by the original order within the same instant."""
    normalized = []
    for order, event in enumerate(events):
        action = event.get("action")
        object_id = event.get("object_id")
        category = event.get("category")
        storage_id = event.get("storage_id", object_id)
        size = event.get("bytes")
        try:
            time_ms = float(event.get("time_ms", -1.0))
        except (TypeError, ValueError) as error:
            raise ValueError("invalid event time") from error
        if (action not in {"allocate", "free"} or not isfinite(time_ms) or time_ms < 0
                or not all(isinstance(value, str) and value.strip()
                           for value in (object_id, category, storage_id))
                or not isinstance(size, int) or isinstance(size, bool) or size <= 0):
            raise ValueError("invalid memory event")
        normalized.append({
            "time_ms": time_ms, "event_order": order, "object_id": object_id,
            "storage_id": storage_id, "action": action, "bytes": size, "category": category,
        })
    normalized.sort(key=lambda event: (event["time_ms"], event["event_order"]))
    live = {}
    for event in normalized:
        object_id = event["object_id"]
        # ==========================================
        # TODO 1: Check reference state transitions
        # ==========================================
        # duplicate_allocation = ???  # Create a duplicate reference for an object that is already live.
        # unknown_free = ???  # Release an object reference that is not live.
        raise NotImplementedError("TODO 1：请检查引用状态转移")
        if duplicate_allocation or unknown_free:
            raise ValueError("invalid object lifecycle transition")
        if event["action"] == "allocate":
            for item in live.values():
                if item["storage_id"] == event["storage_id"]:
                    if (item["bytes"], item["category"]) != (event["bytes"], event["category"]):
                        raise ValueError("shared storage metadata must agree")
            live[object_id] = event
        else:
            allocation = live[object_id]
            if any(event[key] != allocation[key] for key in ("storage_id", "bytes", "category")):
                raise ValueError("free metadata does not match allocation")
            del live[object_id]
    return normalized


def build_residency_timeline(events: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Measure by independent storage after each reference change, keeping the object and storage sets."""
    events = normalize_memory_events(events)
    live = {}
    timeline = []
    for event in events:
        if event["action"] == "allocate":
            live[event["object_id"]] = event
        else:
            del live[event["object_id"]]
        # ==========================================
        # TODO 2: Compute residency by independent storage
        # ==========================================
        # unique_storages = ???  # Deduplicate by storage_id; aliases share the same underlying storage.
        # active_bytes = ???  # Total bytes of independent storage; do not add each alias repeatedly.
        raise NotImplementedError("TODO 2：请按独立存储计算驻留量")
        category_bytes = defaultdict(int)
        for item in unique_storages.values():
            category_bytes[item["category"]] += item["bytes"]
        timeline.append({
            "time_ms": event["time_ms"], "event_order": event["event_order"],
            "active_bytes": active_bytes, "live_object_ids": sorted(live),
            "live_storage_ids": sorted(unique_storages),
            "category_bytes": dict(sorted(category_bytes.items())),
        })
    return timeline


def peak_overlap_report(timeline: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Report the same post-event state at the first time the maximum storage bytes is reached."""
    if not timeline:
        raise ValueError("timeline must not be empty")
    # ==========================================
    # TODO 3: Select the same peak state
    # ==========================================
    # peak_bytes = ???  # Maximum active storage bytes across the whole timeline.
    # peak = ???  # The complete post-event state that first reaches the peak.
    raise NotImplementedError("TODO 3：请选择同一峰值状态")
    return {
        "peak_time_ms": peak["time_ms"], "peak_event_order": peak["event_order"],
        "peak_bytes": peak_bytes, "live_object_ids": list(peak["live_object_ids"]),
        "live_storage_ids": list(peak["live_storage_ids"]),
        "category_bytes": dict(peak["category_bytes"]),
    }
```

## Tests

```python
def _memory_events():
    """Construct events where weights stay resident across the window and the input and activation jointly form the peak."""
    return [
        {"time_ms": 0.0, "object_id": "weights", "action": "allocate", "bytes": 100, "category": "model"},
        {"time_ms": 1.0, "object_id": "input", "action": "allocate", "bytes": 20, "category": "batch"},
        {"time_ms": 2.0, "object_id": "activation", "action": "allocate", "bytes": 60, "category": "activation"},
        {"time_ms": 3.0, "object_id": "input", "action": "free", "bytes": 20, "category": "batch"},
        {"time_ms": 4.0, "object_id": "activation", "action": "free", "bytes": 60, "category": "activation"},
    ]


def _assert_memory_error(function, events):
    """Require illegal lifecycles to raise ValueError explicitly."""
    try:
        function(events)
    except ValueError:
        return
    raise AssertionError("非法事件必须被拒绝")


def test_normalize_memory_events():
    """Events at different times are sorted by time, and live objects may still remain at the end of the window."""
    events = normalize_memory_events(list(reversed(_memory_events())))
    assert events[0]["object_id"] == "weights"
    assert events[-1]["action"] == "free"
    assert all(event["storage_id"] == event["object_id"] for event in events)


def test_invalid_memory_events():
    """Cover illegal fields, non-finite times, duplicate references, unknown releases, and metadata conflicts."""
    allocation = _memory_events()[0]
    for change in [
        {"action": "resize"}, {"object_id": ""}, {"category": ""},
        {"bytes": 0}, {"bytes": 1.5}, {"bytes": True},
        {"time_ms": -1}, {"time_ms": float("nan")}, {"time_ms": float("inf")},
    ]:
        _assert_memory_error(normalize_memory_events, [{**allocation, **change}])
    _assert_memory_error(normalize_memory_events, [allocation, dict(allocation)])
    _assert_memory_error(normalize_memory_events, [{**allocation, "action": "free"}])
    _assert_memory_error(normalize_memory_events, [
        allocation, {**allocation, "time_ms": 1, "action": "free", "bytes": 99},
    ])
    _assert_memory_error(normalize_memory_events, [
        {**allocation, "storage_id": "shared"},
        {**allocation, "object_id": "view", "storage_id": "shared", "bytes": 50},
    ])


def test_residency_and_peak():
    """Check the per-step bytes, the peak composition, and the category sum within the same state."""
    timeline = build_residency_timeline(_memory_events())
    assert [point["active_bytes"] for point in timeline] == [100, 120, 180, 160, 100]
    peak = peak_overlap_report(timeline)
    assert peak["peak_bytes"] == 180 and peak["peak_time_ms"] == 2.0
    assert peak["live_object_ids"] == ["activation", "input", "weights"]
    assert sum(peak["category_bytes"].values()) == peak["peak_bytes"]
    assert timeline[0]["category_bytes"] == {"model": 100}


def test_same_time_event_order():
    """Releasing then allocating and allocating then releasing at the same instant have different true instantaneous peaks."""
    first = {"time_ms": 0, "object_id": "z", "action": "allocate", "bytes": 100, "category": "workspace"}
    free = {**first, "time_ms": 1, "action": "free"}
    second = {**first, "time_ms": 1, "object_id": "a"}
    reuse = build_residency_timeline([first, free, second])
    overlap = build_residency_timeline([first, second, free])
    assert [point["active_bytes"] for point in reuse] == [100, 0, 100]
    assert [point["active_bytes"] for point in overlap] == [100, 200, 100]
    assert peak_overlap_report(reuse)["peak_bytes"] == 100
    assert peak_overlap_report(overlap)["peak_bytes"] == 200


def test_shared_storage_release():
    """Two objects sharing storage count only once, and bytes are subtracted only after the last reference is released."""
    owner = {"time_ms": 0, "object_id": "owner", "storage_id": "s", "action": "allocate", "bytes": 100, "category": "model"}
    view = {**owner, "time_ms": 1, "object_id": "view"}
    timeline = build_residency_timeline([
        owner, view, {**owner, "time_ms": 2, "action": "free"},
        {**view, "time_ms": 3, "action": "free"},
    ])
    assert [point["active_bytes"] for point in timeline] == [100, 100, 100, 0]
    assert timeline[1]["live_object_ids"] == ["owner", "view"]
    assert timeline[1]["live_storage_ids"] == ["s"]
    assert timeline[2]["category_bytes"] == {"model": 100}
    assert timeline[-1]["live_storage_ids"] == []


def test_reallocation_after_release():
    """After all references and storage are released, identifiers can be reused and the allocation size can change."""
    first = _memory_events()[0]
    timeline = build_residency_timeline([
        first, {**first, "time_ms": 1, "action": "free"},
        {**first, "time_ms": 2, "bytes": 200},
    ])
    assert [point["active_bytes"] for point in timeline] == [100, 0, 200]


def test_peak_ties_and_category_maxima():
    """Equal peaks take the first state, and the independent maxima of categories must not be stitched into one peak."""
    events = _memory_events() + [
        {"time_ms": 5, "object_id": "workspace", "action": "allocate", "bytes": 80, "category": "workspace"},
    ]
    timeline = build_residency_timeline(events)
    peak = peak_overlap_report(timeline)
    assert timeline[-1]["active_bytes"] == peak["peak_bytes"] == 180
    assert peak["peak_time_ms"] == 2.0
    assert "workspace" not in peak["category_bytes"]
    assert peak["category_bytes"] == {"activation": 60, "batch": 20, "model": 100}


def test_empty_memory_timeline():
    """An empty event stream can be normalized and rebuilt, but has no attributable peak state."""
    assert normalize_memory_events([]) == []
    assert build_residency_timeline([]) == []
    _assert_memory_error(peak_overlap_report, [])


def run_memory_timeline_tests():
    """Check event order, shared storage, peak consistency, and illegal boundaries."""
    test_normalize_memory_events()
    test_invalid_memory_events()
    test_residency_and_peak()
    test_same_time_event_order()
    test_shared_storage_release()
    test_reallocation_after_release()
    test_peak_ties_and_category_maxima()
    test_empty_memory_timeline()
    print("✅ 事件顺序、共享存储与峰值归因测试通过")


run_memory_timeline_tests()
```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please try to complete the code and get the tests passing on your own first.<br>
> If you get stuck, scroll down to the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
from collections import defaultdict
from math import isfinite
from typing import Dict, List, Sequence


def normalize_memory_events(events: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Validate the lifecycle of object references and underlying storage by time and by the original order within the same instant."""
    normalized = []
    for order, event in enumerate(events):
        action = event.get("action")
        object_id = event.get("object_id")
        category = event.get("category")
        storage_id = event.get("storage_id", object_id)
        size = event.get("bytes")
        try:
            time_ms = float(event.get("time_ms", -1.0))
        except (TypeError, ValueError) as error:
            raise ValueError("invalid event time") from error
        if (action not in {"allocate", "free"} or not isfinite(time_ms) or time_ms < 0
                or not all(isinstance(value, str) and value.strip()
                           for value in (object_id, category, storage_id))
                or not isinstance(size, int) or isinstance(size, bool) or size <= 0):
            raise ValueError("invalid memory event")
        normalized.append({
            "time_ms": time_ms, "event_order": order, "object_id": object_id,
            "storage_id": storage_id, "action": action, "bytes": size, "category": category,
        })
    normalized.sort(key=lambda event: (event["time_ms"], event["event_order"]))
    live = {}
    for event in normalized:
        object_id = event["object_id"]
        # TODO 1: Check reference state transitions
        duplicate_allocation = event["action"] == "allocate" and object_id in live
        unknown_free = event["action"] == "free" and object_id not in live
        if duplicate_allocation or unknown_free:
            raise ValueError("invalid object lifecycle transition")
        if event["action"] == "allocate":
            for item in live.values():
                if item["storage_id"] == event["storage_id"]:
                    if (item["bytes"], item["category"]) != (event["bytes"], event["category"]):
                        raise ValueError("shared storage metadata must agree")
            live[object_id] = event
        else:
            allocation = live[object_id]
            if any(event[key] != allocation[key] for key in ("storage_id", "bytes", "category")):
                raise ValueError("free metadata does not match allocation")
            del live[object_id]
    return normalized


def build_residency_timeline(events: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Measure by independent storage after each reference change, keeping the object and storage sets."""
    events = normalize_memory_events(events)
    live = {}
    timeline = []
    for event in events:
        if event["action"] == "allocate":
            live[event["object_id"]] = event
        else:
            del live[event["object_id"]]
        # TODO 2: Compute residency by independent storage
        unique_storages = {item["storage_id"]: item for item in live.values()}
        active_bytes = sum(item["bytes"] for item in unique_storages.values())
        category_bytes = defaultdict(int)
        for item in unique_storages.values():
            category_bytes[item["category"]] += item["bytes"]
        timeline.append({
            "time_ms": event["time_ms"], "event_order": event["event_order"],
            "active_bytes": active_bytes, "live_object_ids": sorted(live),
            "live_storage_ids": sorted(unique_storages),
            "category_bytes": dict(sorted(category_bytes.items())),
        })
    return timeline


def peak_overlap_report(timeline: Sequence[Dict[str, object]]) -> Dict[str, object]:
    """Report the same post-event state at the first time the maximum storage bytes is reached."""
    if not timeline:
        raise ValueError("timeline must not be empty")
    # TODO 3: Select the same peak state
    peak_bytes = max(point["active_bytes"] for point in timeline)
    peak = next(point for point in timeline if point["active_bytes"] == peak_bytes)
    return {
        "peak_time_ms": peak["time_ms"], "peak_event_order": peak["event_order"],
        "peak_bytes": peak_bytes, "live_object_ids": list(peak["live_object_ids"]),
        "live_storage_ids": list(peak["live_storage_ids"]),
        "category_bytes": dict(peak["category_bytes"]),
    }
```

### Analysis

#### TODO 1: Check reference state transitions

- A live object cannot be created again, and an object that was never created or has already been released cannot be released again; identical timestamps also do not mean the actions can be swapped.
- The answer judges duplicate allocation and unknown release separately, and the skeleton continues to verify the metadata; the illegal-event and same-instant order cases prevent bad input and reordering from manufacturing a fake peak.

#### TODO 2: Compute residency by independent storage

- Capacity belongs to the underlying storage rather than the object name; releasing one alias does not remove bytes still held by other objects.
- The answer deduplicates by storage identity before summing, and the snapshot keeps objects and storages separately; the shared-reference case requires the active bytes to last until the final release, and the reallocation case checks identifier reuse after release.

#### TODO 3: Select the same peak state

- The peak bytes together with their categories and objects must come from the same post-event state, and when the peak is reached several times the first one is taken.
- The answer first finds the maximum, then selects the first matching state; the tied-peak case simultaneously creates a situation where the category maxima do not coexist, preventing a stitched peak, and the empty-input test requires an explicit error.
<a id="framework-check"></a>

## Framework conformance check (optional)

Use real PyTorch CPU tensors, slice views, and clones, read the public storage interface, and record explicit reference changes as a Step 4 event stream. The shared input is 12 FP32 elements and an offset view of 4 of them; only the storage accounting corresponding to the reference table is checked, without measuring Python object collection, process memory, or the actual release of the CUDA allocator.

| Check item | Step 4 teaching implementation | Mature-framework CPU path | Shared input and pass condition |
| --- | --- | --- | --- |
| Offset view shares storage | References with the same `storage_id` count only once | Slicing and `Tensor.untyped_storage().data_ptr()` | The data start address of the view is offset, but the underlying storage identity is the same as the original tensor |
| View element amount and storage capacity | The event `bytes` uses the whole storage capacity | `numel()`, `element_size()`, `untyped_storage().nbytes()` | The view elements occupy 16 Byte, while the underlying storage remains 48 Byte |
| Removing the original reference and creating a clone | `build_residency_timeline` keeps the alias, and the clone uses new storage | The reference table removes the original tensor, and `clone()` creates independent storage | The view can still be read; the post-event bytes are 48, 48, 48, 64, 16, 0 in order |
| Peak objects and capacity | `peak_overlap_report` reads objects and bytes from the same state | The reference table holds the storage observations of both the view and the clone | The peak is 64 Byte, and the coexisting objects are the view and the clone |

```python
from importlib.metadata import version

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    framework_check = {
        "status": "skipped",
        "reason": "缺少 PyTorch；按 docs/guide.md#base-cpu 准备 BASE-CPU 后运行本单元。",
    }
else:
    def check_shared_storage_framework_conformance():
        """Check the teaching residency accounting with the storage identity and capacity of real CPU tensors."""
        live, events, observed_bytes = {}, [], []
        bytes_per_value = torch.empty((), dtype=torch.float32, device="cpu").element_size()

        def snapshot():
            # Observe the storage still held by the explicit reference table; not a measurement of process memory or allocator release.
            storages = {tensor.untyped_storage().data_ptr(): tensor.untyped_storage().nbytes()
                        for tensor in live.values()}
            observed_bytes.append(sum(storages.values()))

        def add(name, tensor):
            live[name] = tensor
            storage = tensor.untyped_storage()
            events.append({"time_ms": len(events), "action": "allocate", "object_id": name,
                           "storage_id": str(storage.data_ptr()), "bytes": storage.nbytes(),
                           "category": "activation"})
            snapshot()

        def remove(name):
            tensor = live.pop(name)
            storage = tensor.untyped_storage()
            events.append({"time_ms": len(events), "action": "free", "object_id": name,
                           "storage_id": str(storage.data_ptr()), "bytes": storage.nbytes(),
                           "category": "activation"})
            snapshot()

        add("owner", torch.arange(12, dtype=torch.float32, device="cpu"))
        add("view", live["owner"][2:6])
        owner_storage = live["owner"].untyped_storage().data_ptr()
        view_storage = live["view"].untyped_storage().data_ptr()
        view_size = live["view"].numel() * live["view"].element_size()
        view_storage_size = live["view"].untyped_storage().nbytes()
        offset_view = live["view"].data_ptr() != live["owner"].data_ptr()
        remove("owner")
        view_survives = torch.equal(live["view"], torch.arange(2, 6, dtype=torch.float32, device="cpu"))
        add("clone", live["view"].clone())
        clone_is_independent = live["clone"].untyped_storage().data_ptr() != view_storage
        remove("view")
        remove("clone")

        timeline = build_residency_timeline(events)
        peak = peak_overlap_report(timeline)
        expected = [12, 12, 12, 16, 4, 0]
        expected_bytes = [count * bytes_per_value for count in expected]
        checks = {
            "offset_view_shares_owner_storage": owner_storage == view_storage and offset_view,
            "view_elements_smaller_than_backing_storage": view_size == 4 * bytes_per_value
                                                         and view_storage_size == 12 * bytes_per_value,
            "view_survives_owner_reference_removal": view_survives,
            "clone_uses_independent_storage": clone_is_independent,
            "reference_table_bytes_match_expected": observed_bytes == expected_bytes,
            "teaching_timeline_matches_tensor_storage": [point["active_bytes"] for point in timeline]
                                                        == observed_bytes,
            "peak_state_matches_coexisting_storages": peak["peak_bytes"] == 16 * bytes_per_value
                                                       and peak["live_object_ids"] == ["clone", "view"],
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise AssertionError(f"框架一致性核对失败：{failed}")
        return {
            "status": "passed", "check_kind": "framework_conformance",
            "versions": {"torch": version("torch")}, "checks": checks,
            "storage_bytes_by_event": observed_bytes, "peak_bytes": peak["peak_bytes"],
        }

    framework_check = check_shared_storage_framework_conformance()

framework_check
```

<a id="gpu-experiment"></a>

## Step 5: GPU mechanism experiment — compare residency overlap and recomputation cost

Allocator caching, temporary tensors, and computation time on a real device change the capacity trade-off. This experiment either lets the activation overlap with the workspace, or releases the activation before the workspace is created, and compares the peak and the recomputation overhead.

| Learning question | Confirmed on CPU | To confirm on GPU and how it is used later |
| --- | --- | --- |
| Whether shortening the residency overlap can reduce the real allocation peak | Event order, shared-storage deduplication, and peak selection; real CPU tensor storage relationships | The current comparison measures the allocated/reserved peak, the last-round checksum, and time as the basis for a capacity candidate; it does not cover alias release or the complete allocation timeline |

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

This experiment uses `PERF-CUDA-MECHANISM`; for the first run, create and preflight the environment according to the [topic Quickstart](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart). The fixed input and current registration are in the [experiment asset table](../topic_discussion/performance_analysis/experiment_assets.md).

| Configuration layer | Content that must be stated | Modification rule |
| --- | --- | --- |
| Runtime environment | A single CUDA GPU; `PERF-CUDA-MECHANISM`; reference memory 8 GiB | Stop when the profile preflight does not pass |
| Model / data source | A randomly constructed FP32 resident tensor; both paths share this input, with no external data download | The current protocol does not fix the random seed, so a re-measurement does not guarantee an element-wise identical input |
| Workload | An 8192 × 2048 tensor, about 64 MiB per major tensor | Use a new label after changing the shape or data type |
| Paired variable | Keep the activation and create the squared output → release the activation, clone the resident tensor, and recompute in place | The input and the computation target are the same; check the trade-off between the active peak and time |
| Measurement method | 5 warmup runs and 20 measured runs per path; CUDA event time, allocated/reserved peak, last-round checksum | Reset the peak after synchronization; group sampling is not per-round alternating pairing, and the checksum is not equal to an element-wise `allclose` |
| Result asset | `benchmarks/results/perf_memory_timeline/<workload_id>_<run_label>.json` | A new run does not overwrite old results, and 5.3 can read it independently |

```python
RUN_MODE = "dry_run"  # Default is dry_run; change to real_gpu to run the real memory-peak comparison.
RUN_LABEL = "default"  # Default is default; a formal re-measurement uses a unique label and keeps historical results.
ENVIRONMENT_PROFILE = "PERF-CUDA-MECHANISM"  # Environment configuration ID that must pass before running.
SEMANTIC_ID = "PERF-MEMORY-TIMELINE"  # Stable identifier of the mechanism page.
WORKLOAD_ID = "perf-memory-peak-overlap"  # Stable identifier of the lifecycle and peak-overlap experiment.
WORKLOAD_VERSION = "v2"  # Default v2 measurement protocol; the overlap and recompute paths keep peak and time samples separately.
ROWS = 8192  # Default 8192 rows, a positive integer; increasing it raises storage and recomputation overhead, so use a new label after changing it.
HIDDEN_SIZE = 2048  # Default 2048 columns, a positive integer; after a change it is not interpreted together with the old shape.
WARMUP_STEPS = 5  # Default 5 warmup runs, a positive integer; not counted in the formal samples.
REPEAT_STEPS = 20  # Default 20 measured runs per path, a positive integer; affects the statistical scale.
RESULT_RELATIVE_DIR = "benchmarks/results/perf_memory_timeline"  # Repository-relative directory for the result JSON.
```

### 5.2 Execute and save JSON

After the preflight passes, execute the two residency paths and save the allocated peak, the reserved peak, the latency, and the checksum of each measurement separately. Stop when a result with the same label already exists, without overwriting historical data; this unit does not automatically rebuild the object lifecycle from a CUDA allocator snapshot.

```python
from pathlib import Path
import json
import statistics
import sys
import subprocess

if RUN_MODE not in {"dry_run", "real_gpu"}:
    raise ValueError("RUN_MODE 只能为 dry_run 或 real_gpu")
for name, value in {"ROWS": ROWS, "HIDDEN_SIZE": HIDDEN_SIZE,
                    "WARMUP_STEPS": WARMUP_STEPS, "REPEAT_STEPS": REPEAT_STEPS}.items():
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} 必须为正整数")

if RUN_MODE == "real_gpu":
    import torch
    from tools.project_runtime import resolve_project_root, save_json_record_once

    if not RUN_LABEL or RUN_LABEL == "default" or Path(RUN_LABEL).name != RUN_LABEL:
        raise ValueError("正式运行需要不含目录分隔符的唯一 RUN_LABEL")
    project_root = resolve_project_root()
    subprocess.run([sys.executable, str(project_root / "tools/environment_preflight.py"),
                    "--profile", ENVIRONMENT_PROFILE], check=True)
    result_dir = project_root / RESULT_RELATIVE_DIR
    result_path = result_dir / f"{WORKLOAD_ID}_{RUN_LABEL}.json"
    if result_path.exists():
        raise FileExistsError("同标签结果已存在：读取已有结果，或更换 RUN_LABEL 后重测")
    result_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("PERF-MEMORY-TIMELINE 真实实验需要 CUDA GPU")

    device = torch.device("cuda")
    persistent = torch.randn(ROWS, HIDDEN_SIZE, device=device)

    def run_path(recompute):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        activation = persistent * 2.0
        if recompute:
            del activation
            workspace = persistent.clone()
            workspace.mul_(2.0).square_()
        else:
            workspace = activation.square()
        checksum = workspace.sum()
        end.record()
        end.synchronize()
        sample = {
            "latency_ms": float(start.elapsed_time(end)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "checksum": float(checksum.item()),
        }
        del workspace
        return sample

    for _ in range(WARMUP_STEPS):
        run_path(False)
        run_path(True)
    overlap_samples = [run_path(False) for _ in range(REPEAT_STEPS)]
    recompute_samples = [run_path(True) for _ in range(REPEAT_STEPS)]
    quality_passed = abs(overlap_samples[-1]["checksum"] - recompute_samples[-1]["checksum"]) <= 1e-3 * abs(overlap_samples[-1]["checksum"])

    def summarize(samples):
        return {
            "latency_median_ms": statistics.median(item["latency_ms"] for item in samples),
            "peak_allocated_bytes": max(item["peak_allocated_bytes"] for item in samples),
            "peak_reserved_bytes": max(item["peak_reserved_bytes"] for item in samples),
        }

    baseline = summarize(overlap_samples)
    candidate = summarize(recompute_samples)
    comparison = {
        "allocated_reduction_ratio": 1.0 - candidate["peak_allocated_bytes"] / baseline["peak_allocated_bytes"],
        "reserved_reduction_ratio": 1.0 - candidate["peak_reserved_bytes"] / baseline["peak_reserved_bytes"],
        "latency_ratio": candidate["latency_median_ms"] / baseline["latency_median_ms"],
    }
    record = {
        "schema_version": "performance-memory-timeline-mechanism/v2",
        "profile_id": ENVIRONMENT_PROFILE,
        "semantic_id": SEMANTIC_ID,
        "run_label": RUN_LABEL,
        "framework": {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda},
        "hardware": {"device": torch.cuda.get_device_name(0), "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory},
        "workload": {"id": WORKLOAD_ID, "version": WORKLOAD_VERSION, "rows": ROWS, "hidden_size": HIDDEN_SIZE, "warmup_steps": WARMUP_STEPS, "repeat_steps": REPEAT_STEPS},
        "baseline": {"name": "overlap_activation_workspace", **baseline},
        "candidate": {"name": "release_then_recompute", **candidate},
        "comparison": comparison,
        "quality": {"checksum_close": bool(quality_passed)},
        "samples": {"baseline": overlap_samples, "candidate": recompute_samples},
        "failure": None,
        "evidence_level": "local_mechanism_benchmark",
        "decision": "accept_for_peak_reduction" if quality_passed and candidate["peak_allocated_bytes"] < baseline["peak_allocated_bytes"] else "tune",
    }
    save_json_record_once(result_path, record)
else:
    print("⏭️ RUN_MODE=dry_run；未执行 GPU 显存时间线实验。")
```

### 5.3 Read the results

After setting an existing label, the result can be read directly without running a GPU. First check the workload, the run version, failure, and the original decision, then display all samples of the two paths; peak bytes and latency are interpreted separately, and the summary rows are not treated as a complete timeline.

```python
from pathlib import Path
import json
from tools.project_runtime import resolve_project_root

result_path = resolve_project_root() / RESULT_RELATIVE_DIR / f"{WORKLOAD_ID}_{RUN_LABEL}.json"
if not result_path.is_file():
    if RUN_MODE == "real_gpu":
        raise FileNotFoundError(f"未找到结果：{result_path}")
    memory_record = {"status": "not_run", "result_path": str(result_path)}
    print(memory_record)
else:
    memory_record = json.loads(result_path.read_text(encoding="utf-8"))
    print(json.dumps({key: memory_record.get(key) for key in (
        "schema_version", "run_label", "framework", "hardware", "workload",
        "failure", "evidence_level", "decision", "quality",
    )}, ensure_ascii=False, indent=2))
    print("路径 | 延迟中位数 ms | 分配峰值 bytes | 保留峰值 bytes")
    for name in ("baseline", "candidate"):
        item = memory_record.get(name, {})
        print(name, item.get("latency_median_ms"), item.get("peak_allocated_bytes"),
              item.get("peak_reserved_bytes"))
    print("派生对比：", memory_record.get("comparison"))
    print("路径 | 轮次 | 延迟 ms | 分配峰值 bytes | 保留峰值 bytes | 校验和")
    for name, samples in memory_record.get("samples", {}).items():
        for index, sample in enumerate(samples, 1):
            print(name, index, sample.get("latency_ms"), sample.get("peak_allocated_bytes"),
                  sample.get("peak_reserved_bytes"), sample.get("checksum"))
```

### 5.4 Interpret the evidence and make a decision

The current registration is [rtx5070ti_memory_v1](../../benchmarks/results/perf_memory_timeline/perf-memory-peak-overlap_rtx5070ti_memory_v1.json), with workload version v2. The raw result has no failures, the last-round checksums are close, and recomputation after releasing the activation lowers the active allocation peak while clearly increasing the computation time.

This result illustrates the trade-off between capacity and recomputation; it does not record element-wise error, shared-alias behavior, or the complete allocation timeline. The allocator reserved peak is unchanged, so this cannot be used to judge that fragmentation has already improved.

| Observation | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Numerical check | `quality.checksum_close` and `failure` | The last-round checksum check passes, with no failures | Close output sums do not mean element-wise agreement; add a numerical comparison before adoption |
| Active allocation peak | `peak_allocated_bytes` | 201.33 → 134.22 MB, a drop of about 33.3% | Limited to this constructed tensor; use the target-model workload when real training gains are needed |
| Time cost | Median latency and `latency_ratio` | 0.80 → 1.49 ms, becoming about 1.86 times the baseline | The original decision targets only the peak drop; adoption also depends on the throughput budget |
| Allocator reservation | `peak_reserved_bytes` | Both paths are about 203.42 MB | The reserved amount did not drop, so do not claim that memory has been returned to the driver or that fragmentation has improved |
## Related Reading

When applying the storage lifecycle to activation checkpointing and offload, continue with the recomputation and transfer costs in training.

- [Part 02 · 19 Activation Checkpointing](./19_Activation_Checkpointing.md): Apply the lifecycle trade-off to the backward pass.
- [Backpropagation and Training Mechanism · Checkpointing and Offload](../topic_discussion/backpropagation_training_mechanism/05_checkpointing_and_offload.md): Compare real training state and recomputation overhead.