# PERF-TRACE. Trace Dependencies and Critical Path | 执行轨迹依赖与关键路径

**Difficulty:** Medium | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `performance analysis` `execution trace` `critical path` | **Audience:** learners who need to distinguish compute time from waiting

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PERF-TRACE_Trace_Dependencies_and_Critical_Path.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Low GPU utilization only shows that the device is not continuously busy; it does not explain why. Host submission, data copies, synchronization, and predecessor events can all make computation start late.

Rebuild the completion chain from event start/end times and dependencies, find the intervals that are still not started after becoming ready, and then verify the cause with a single-variable comparison.

**Keywords:** execution trace, event dependencies, serial lane, critical path, exposed waiting

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercise:** use [BASE-CPU](../guide.md#base-cpu) and run [the Step 4 problem and tests](#mechanism-practice).
- **GPU measurement:** read [Step 5](#gpu-experiment); the environment and fixed workload are in 5.1.
## Prerequisite Reading

First learn PyTorch traces and CUDA asynchronous execution to become familiar with event times and execution lanes.

- [Part 00 · 17 PyTorch Profiling Basics](../00_Prerequisites/17_PyTorch_Profiling_Basics.md)
- [Part 01 · 17 CUDA Streams and Asynchronous Execution](../01_Hardware_Math_and_Systems/17_CUDA_Stream_and_Asynchrony.md)
## Step 1: Find the waiting relationships from the event timeline

An execution trace records CPU, copy, and device-compute events at the same time. First choose the observation window, convert the times to a common origin and unit, then identify the execution lanes by thread or serial stream, add the output-consumption and synchronization relationships, and finally judge which chain extended the completion time.

| Observation object | What you need to know | Judgment you can make |
| --- | --- | --- |
| Event interval | Start, end, and execution lane | Duration and time overlap |
| Data and synchronization relationships | Which predecessor must finish before execution can continue | When the successor earliest becomes eligible to execute |
| Observed completion chain | Predecessor completion, actual start, and end | Which events and intervals lead to the final completion |
| Single-variable comparison | Change one submission or waiting condition under the same workload | Whether the original explanation is supported by actual results |

![Locating the completion chain from event intervals and dependencies](../public/02_PyTorch_Algorithms/perf_trace_evidence_layers.svg)
## Step 2: How serial lanes and data dependencies constrain the start time

Non-nested events within the same CPU thread or serial CUDA stream execute in order; different streams, even on the same GPU, cannot be given a serial relationship based only on start times. Data dependencies cross lanes and connect the producer of an output with its consumer. Parent scope annotations and inner operators may nest, so you must first select events at the same granularity to avoid double counting.

Let the actual start, end, and duration of event $i$ be $s_i$, $e_i$, and $d_i$, all in milliseconds, with time relative to the observation window origin 0. The predecessor set is $\mathcal{P}(i)$, and the completion time of predecessor $j$ is $C_j$. The ready time $r_i$ determined by all known predecessors is:

$$
d_i=e_i-s_i,\qquad
r_i=\max\left(\{C_j:j\in\mathcal{P}(i)\}\cup\{0\}\right),
\qquad s_i\ge r_i.
$$

With no predecessors, the ready time is 0; if a successor starts before its declared predecessor completes, check the clock, the event granularity, or an erroneous dependency. The event graph must be acyclic; otherwise it cannot form a valid ordering.

| Relationship | Basis | Constraint on the successor | Common misjudgment |
| --- | --- | --- | --- |
| Data dependency | The successor uses the predecessor's output | Wait for the required output to become ready | Inferring a dependency from visual adjacency alone |
| Resource serialization | Non-nested events within the same thread or serial stream | The next event executes only after the previous one completes | Treating the whole GPU or all CPU threads as one lane |
| Synchronization dependency | Unfinished work within the synchronized scope | The sync point can be crossed only after the related predecessors complete | Treating a local stream sync as a device-wide sync |
## Step 3: Which intervals on the completion chain still need an explanation

Event durations and waiting intervals must be computed separately to distinguish execution cost from gaps that are not yet explained. The interval by which the actual start is later than the ready time of the known dependencies is denoted $w_i$; it is only the residual interval under the current dependency graph and cannot be attributed directly to synchronization or I/O.

Using the notation from the previous section, the event completion time $C_i$ and the final completion time $T$ within the observation window are:

$$
w_i=\max(s_i-r_i,0),\qquad
C_i=r_i+w_i+d_i,\qquad
T=\max\left(\{C_i:i\in V\}\cup\{0\}\right).
$$

$V$ is the set of all events in the window. Tracing back from the final completion event along the latest-completing predecessor gives the completion chain of this observation; parallel branches cannot simply be added to the main chain. Only intervals on the chain can affect the completion time of that chain, and whether a change shortens the total time still requires re-measurement. A reconstruction algorithm that fixes the actual start times does not predict the new schedule after a wait is removed.

The figure below uses a uniform time scale: read 0–2 ms, prepare 2.5–4 ms, copy 4–6 ms, compute 7–12 ms. The 0.5 ms before prepare and the 1 ms before compute are intervals to be explained; the log branch ends at 5 ms and does not extend the final completion at 12 ms.

| Observation | What can be confirmed | Next check |
| --- | --- | --- |
| An event takes a long time | The single-event execution cost is high | Whether it is on the completion chain and whether a parallel branch covers it |
| Still not started after becoming ready | The known predecessors are insufficient to explain the start time | Hidden dependencies, submission delay, queueing, and resource contention |
| Waiting on the completion chain decreases | The composition or timing of this chain changed | Total time and failures under the same workload |
| A branch outside the chain becomes shorter | Local overhead decreased | Whether it affects subsequent shared resources or a new completion chain |

![Event dependencies and waiting intervals under a uniform time scale](../public/02_PyTorch_Algorithms/perf_trace_critical_path.svg)
<a id="mechanism-practice"></a>

## Step 4: Implement event validation, serial dependencies, and completion chain reconstruction

The input is a set of simplified events with aligned clocks, where each resource identifier represents one serial lane. The skeleton provides the event dictionary, resource grouping, topological traversal, and path backtracking; you complete the time-interval validation, the adjacent serial edges, and the completion-time formula. The tests cover parallel streams, duplicate dependencies, empty input, cycles, and time contradictions respectively, and do not treat a real trace file directly as a known dependency graph.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Validate the time interval<br>`normalize_trace_events` | Decide whether the event times are valid and compute the duration | Times finite, non-negative, and the end not earlier than the start; zero duration allowed | Normal sorting, zero duration, duplicate identifiers, unknown predecessors, NaN and infinity |
| TODO 2: Fill in the resource serial edges<br>`build_trace_dependencies` | Add adjacent edges by lane and merge them with the explicit dependencies | Events on the same lane do not overlap and edges are not duplicated; different streams are not forced into an order | Serial edges are generated even without explicit predecessors; parallel streams may overlap; overlap on the same lane is rejected |
| TODO 3: Rebuild the completion chain and the waiting<br>`critical_path_report` | Compute the predecessor ready time, the waiting interval, and the completion time | Dependencies are acyclic and consistent with the observed times; an empty graph returns a zero-length report | 12 ms completion chain, 0.5/1 ms intervals, non-critical branches, empty graph, cycles, and unknown edges |

```python
from collections import defaultdict, deque
from math import isfinite
from typing import Dict, List, Sequence, Tuple
```


```python
def normalize_trace_events(events: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Check the event identifiers, relative times, and predecessors, and add the millisecond duration."""
    raw_ids = [str(event.get("event_id", "")).strip() for event in events]
    if any(not event_id for event_id in raw_ids) or len(raw_ids) != len(set(raw_ids)):
        raise ValueError("event_id must be non-empty and unique")
    known_ids = set(raw_ids)
    normalized = []
    for event, event_id in zip(events, raw_ids):
        start, end = float(event["start_ms"]), float(event["end_ms"])
        resource = str(event.get("resource", "")).strip()
        if not resource:
            raise ValueError("resource must identify one serial lane")
        predecessors = [str(item).strip() for item in event.get("predecessors", [])]
        if event_id in predecessors or any(item not in known_ids for item in predecessors):
            raise ValueError("unknown or self predecessor")
        # ==========================================
        # TODO 1: Validate the time interval
        # ==========================================
        # valid_interval = ???  # Both times are finite, and the interval is non-negative with the start and end ordered.
        # duration_ms = ???  # Duration of this event, in ms; zero duration is allowed.
        raise NotImplementedError("TODO 1：请校验时间区间")
        if not valid_interval:
            raise ValueError("event times must be finite, non-negative and ordered")
        normalized.append({
            **event, "event_id": event_id, "resource": resource,
            "start_ms": start, "end_ms": end, "duration_ms": duration_ms,
            "predecessors": predecessors,
        })
    return sorted(normalized, key=lambda event: (event["start_ms"], event["event_id"]))


def build_trace_dependencies(events: Sequence[Dict[str, object]]) -> List[Tuple[str, str]]:
    """Merge the explicit predecessors with the adjacent-event edges on each serial execution lane."""
    edges = {
        (str(predecessor), str(event["event_id"]))
        for event in events for predecessor in event.get("predecessors", [])
    }
    by_resource = defaultdict(list)
    for event in events:
        by_resource[str(event["resource"])].append(event)
    for resource_events in by_resource.values():
        ordered = sorted(resource_events, key=lambda event: (event["start_ms"], event["event_id"]))
        for left, right in zip(ordered, ordered[1:]):
            if left["end_ms"] > right["start_ms"]:
                raise ValueError("events overlap on one serial lane")
        # ==========================================
        # TODO 2: Fill in the resource serial edges
        # ==========================================
        # serialization_edges = ???  # Set of adjacent predecessor—successor edges on the same serial lane.
        # edges = ???  # Set after merging with the explicit dependencies and removing duplicates.
        raise NotImplementedError("TODO 2：请补齐资源串行边")
    return sorted(edges)


def critical_path_report(
    events: Sequence[Dict[str, object]], edges: Sequence[Tuple[str, str]]
) -> Dict[str, object]:
    """Rebuild the completion chain and the post-ready intervals from the observed times, without predicting the schedule after a change."""
    if not events:
        if edges:
            raise ValueError("edge references unknown event")
        return {"critical_path": [], "critical_path_ms": 0.0, "exposed_wait_ms": {}}
    event_map = {str(event["event_id"]): event for event in events}
    successors, predecessors = defaultdict(list), defaultdict(list)
    indegree = {event_id: 0 for event_id in event_map}
    for left, right in sorted(set(edges)):
        if left not in event_map or right not in event_map:
            raise ValueError("edge references unknown event")
        successors[left].append(right)
        predecessors[right].append(left)
        indegree[right] += 1
    queue = deque(sorted(event_id for event_id, degree in indegree.items() if degree == 0))
    order = []
    while queue:
        event_id = queue.popleft()
        order.append(event_id)
        for successor in sorted(successors[event_id]):
            indegree[successor] -= 1
            if indegree[successor] == 0:
                queue.append(successor)
    if len(order) != len(event_map):
        raise ValueError("trace dependency graph must be acyclic")
    completion, parent, exposed_wait = {}, {}, {}
    for event_id in order:
        event = event_map[event_id]
        # ==========================================
        # TODO 3: Rebuild the completion chain and the waiting
        # ==========================================
        # ready_at = ???  # Ready time after all known predecessors complete, in ms.
        # exposed_wait[event_id] = ???  # Non-negative interval of the actual start relative to the ready time.
        # completion[event_id] = ???  # Completion time after counting the interval and the execution.
        raise NotImplementedError("TODO 3：请重建完成链与等待")
        if event["start_ms"] < ready_at:
            raise ValueError("successor starts before its predecessor completes")
        if predecessors[event_id]:
            parent[event_id] = max(
                sorted(predecessors[event_id]), key=lambda item: completion[item]
            )
    tail = max(sorted(completion), key=lambda item: completion[item])
    path = []
    while True:
        path.append(tail)
        if tail not in parent:
            break
        tail = parent[tail]
    path.reverse()
    return {
        "critical_path": path, "critical_path_ms": completion[path[-1]],
        "exposed_wait_ms": exposed_wait,
    }
```

## Tests

```python
def _trace_fixture():
    """Build an observed timeline with a CPU log branch, a copy, and a compute dependency."""
    return [
        {"event_id": "load", "resource": "cpu:0", "start_ms": 0.0, "end_ms": 2.0, "predecessors": []},
        {"event_id": "prepare", "resource": "cpu:0", "start_ms": 2.5, "end_ms": 4.0, "predecessors": ["load"]},
        {"event_id": "h2d", "resource": "copy:0", "start_ms": 4.0, "end_ms": 6.0, "predecessors": ["prepare"]},
        {"event_id": "compute", "resource": "cuda:0", "start_ms": 7.0, "end_ms": 12.0, "predecessors": ["h2d"]},
        {"event_id": "log", "resource": "cpu:0", "start_ms": 4.2, "end_ms": 5.0, "predecessors": ["prepare"]},
    ]


def _assert_value_error(function, *args):
    """Confirm that invalid input is explicitly rejected rather than returning a partial report."""
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError("非法输入必须触发 ValueError")


def test_normalize_trace_events():
    """Verify sorting, the millisecond duration, and zero-duration events."""
    events = normalize_trace_events(list(reversed(_trace_fixture())))
    assert [event["event_id"] for event in events] == ["load", "prepare", "h2d", "log", "compute"]
    assert events[0]["duration_ms"] == 2.0
    point = {"event_id": "point", "resource": "cpu:1", "start_ms": 3.0, "end_ms": 3.0}
    assert normalize_trace_events([point])[0]["duration_ms"] == 0.0
    assert normalize_trace_events([]) == []


def test_invalid_trace_events():
    """Reject duplicate or empty identifiers, unknown predecessors, non-finite times, and reversed time intervals."""
    fixture = _trace_fixture()
    _assert_value_error(normalize_trace_events, fixture + [dict(fixture[0])])
    for changes in [
        {"event_id": ""}, {"resource": ""}, {"end_ms": -1.0},
        {"start_ms": float("nan")}, {"end_ms": float("inf")},
        {"predecessors": ["unknown"]}, {"predecessors": ["load"]},
    ]:
        _assert_value_error(normalize_trace_events, [{**fixture[0], **changes}])


def test_trace_dependencies():
    """Explicit edges merge with the resource serial edges, and duplicate declarations do not produce duplicate edges."""
    events = normalize_trace_events(_trace_fixture())
    edges = build_trace_dependencies(events)
    assert set(edges) == {
        ("load", "prepare"), ("prepare", "h2d"),
        ("prepare", "log"), ("h2d", "compute"),
    }
    assert len(edges) == len(set(edges))


def test_serial_edges_without_explicit_predecessors():
    """Only adjacent serial edges are added on the same lane; the test cannot rely on the input already declaring predecessors."""
    events = [
        {"event_id": "b", "resource": "cpu:0", "start_ms": 2.0, "end_ms": 3.0},
        {"event_id": "a", "resource": "cpu:0", "start_ms": 0.0, "end_ms": 1.0},
    ]
    assert build_trace_dependencies(normalize_trace_events(events)) == [("a", "b")]


def test_independent_lanes_can_overlap():
    """Different CUDA streams may overlap in time and must not be forced into serial edges just because they share a GPU."""
    events = normalize_trace_events([
        {"event_id": "a", "resource": "cuda:0", "start_ms": 0.0, "end_ms": 5.0},
        {"event_id": "b", "resource": "cuda:1", "start_ms": 0.0, "end_ms": 3.0},
    ])
    assert build_trace_dependencies(events) == []
    assert critical_path_report(events, [])["critical_path_ms"] == 5.0
    events[1]["resource"] = "cuda:0"
    _assert_value_error(build_trace_dependencies, events)


def test_critical_path_report():
    """Verify the completion chain, the 0.5/1.0 ms intervals, and the non-critical log branch."""
    events = normalize_trace_events(_trace_fixture())
    report = critical_path_report(events, build_trace_dependencies(events))
    assert report["critical_path"] == ["load", "prepare", "h2d", "compute"]
    assert report["critical_path_ms"] == 12.0
    assert report["exposed_wait_ms"]["prepare"] == 0.5
    assert report["exposed_wait_ms"]["compute"] == 1.0
    assert "log" not in report["critical_path"]


def test_dependency_failures():
    """Reject unknown edges, cycles, and successors that start before their predecessor completes."""
    events = normalize_trace_events(_trace_fixture())
    _assert_value_error(critical_path_report, events, [("missing", "load")])
    _assert_value_error(critical_path_report, events, [("load", "prepare"), ("prepare", "load")])
    impossible = normalize_trace_events([
        {"event_id": "a", "resource": "cpu:0", "start_ms": 0.0, "end_ms": 5.0},
        {"event_id": "b", "resource": "cuda:0", "start_ms": 4.0, "end_ms": 6.0},
    ])
    _assert_value_error(critical_path_report, impossible, [("a", "b")])


def test_empty_trace_report():
    """An empty observation window returns a zero-length report but must not carry dangling dependency edges."""
    assert critical_path_report([], []) == {
        "critical_path": [], "critical_path_ms": 0.0, "exposed_wait_ms": {},
    }
    _assert_value_error(critical_path_report, [], [("a", "b")])


def run_perf_trace_tests():
    """Verify the time interval, serial lanes, dependencies, and completion chain in turn."""
    test_normalize_trace_events()
    test_invalid_trace_events()
    test_trace_dependencies()
    test_serial_edges_without_explicit_predecessors()
    test_independent_lanes_can_overlap()
    test_critical_path_report()
    test_dependency_failures()
    test_empty_trace_report()
    print("✅ 执行事件、串行通道、完成链与异常边界测试通过")


run_perf_trace_tests()
```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please first try to complete the code yourself and get the tests passing.<br>
> If you get stuck, look down at the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
from collections import defaultdict, deque
from math import isfinite
from typing import Dict, List, Sequence, Tuple


def normalize_trace_events(events: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Check the event identifiers, relative times, and predecessors, and add the millisecond duration."""
    raw_ids = [str(event.get("event_id", "")).strip() for event in events]
    if any(not event_id for event_id in raw_ids) or len(raw_ids) != len(set(raw_ids)):
        raise ValueError("event_id must be non-empty and unique")
    known_ids = set(raw_ids)
    normalized = []
    for event, event_id in zip(events, raw_ids):
        start, end = float(event["start_ms"]), float(event["end_ms"])
        resource = str(event.get("resource", "")).strip()
        if not resource:
            raise ValueError("resource must identify one serial lane")
        predecessors = [str(item).strip() for item in event.get("predecessors", [])]
        if event_id in predecessors or any(item not in known_ids for item in predecessors):
            raise ValueError("unknown or self predecessor")
        # TODO 1: Validate the time interval
        valid_interval = isfinite(start) and isfinite(end) and 0.0 <= start <= end
        duration_ms = end - start
        if not valid_interval:
            raise ValueError("event times must be finite, non-negative and ordered")
        normalized.append({
            **event, "event_id": event_id, "resource": resource,
            "start_ms": start, "end_ms": end, "duration_ms": duration_ms,
            "predecessors": predecessors,
        })
    return sorted(normalized, key=lambda event: (event["start_ms"], event["event_id"]))


def build_trace_dependencies(events: Sequence[Dict[str, object]]) -> List[Tuple[str, str]]:
    """Merge the explicit predecessors with the adjacent-event edges on each serial execution lane."""
    edges = {
        (str(predecessor), str(event["event_id"]))
        for event in events for predecessor in event.get("predecessors", [])
    }
    by_resource = defaultdict(list)
    for event in events:
        by_resource[str(event["resource"])].append(event)
    for resource_events in by_resource.values():
        ordered = sorted(resource_events, key=lambda event: (event["start_ms"], event["event_id"]))
        for left, right in zip(ordered, ordered[1:]):
            if left["end_ms"] > right["start_ms"]:
                raise ValueError("events overlap on one serial lane")
        # TODO 2: Fill in the resource serial edges
        serialization_edges = {
            (str(left["event_id"]), str(right["event_id"]))
            for left, right in zip(ordered, ordered[1:])
        }
        edges.update(serialization_edges)
    return sorted(edges)


def critical_path_report(
    events: Sequence[Dict[str, object]], edges: Sequence[Tuple[str, str]]
) -> Dict[str, object]:
    """Rebuild the completion chain and the post-ready intervals from the observed times, without predicting the schedule after a change."""
    if not events:
        if edges:
            raise ValueError("edge references unknown event")
        return {"critical_path": [], "critical_path_ms": 0.0, "exposed_wait_ms": {}}
    event_map = {str(event["event_id"]): event for event in events}
    successors, predecessors = defaultdict(list), defaultdict(list)
    indegree = {event_id: 0 for event_id in event_map}
    for left, right in sorted(set(edges)):
        if left not in event_map or right not in event_map:
            raise ValueError("edge references unknown event")
        successors[left].append(right)
        predecessors[right].append(left)
        indegree[right] += 1
    queue = deque(sorted(event_id for event_id, degree in indegree.items() if degree == 0))
    order = []
    while queue:
        event_id = queue.popleft()
        order.append(event_id)
        for successor in sorted(successors[event_id]):
            indegree[successor] -= 1
            if indegree[successor] == 0:
                queue.append(successor)
    if len(order) != len(event_map):
        raise ValueError("trace dependency graph must be acyclic")
    completion, parent, exposed_wait = {}, {}, {}
    for event_id in order:
        event = event_map[event_id]
        # TODO 3: Rebuild the completion chain and the waiting
        ready_at = max((completion[item] for item in predecessors[event_id]), default=0.0)
        exposed_wait[event_id] = max(event["start_ms"] - ready_at, 0.0)
        completion[event_id] = ready_at + exposed_wait[event_id] + event["duration_ms"]
        if event["start_ms"] < ready_at:
            raise ValueError("successor starts before its predecessor completes")
        if predecessors[event_id]:
            parent[event_id] = max(
                sorted(predecessors[event_id]), key=lambda item: completion[item]
            )
    tail = max(sorted(completion), key=lambda item: completion[item])
    path = []
    while True:
        path.append(tail)
        if tail not in parent:
            break
        tail = parent[tail]
    path.reverse()
    return {
        "critical_path": path, "critical_path_ms": completion[path[-1]],
        "exposed_wait_ms": exposed_wait,
    }
```

### Analysis

#### TODO 1: Validate the time interval

- A duration is meaningful only when the start and end times are finite, non-negative, and ordered; zero-duration events may be kept.
- The answer checks the interval before computing the duration; the sorting and zero-duration tests check the normal boundaries, and the invalid-event test covers duplicate identifiers, missing predecessors, and non-finite times.

#### TODO 2: Fill in the resource serial edges

- The serial constraint belongs to a specific thread or serial stream, not to the GPU device category; adjacent edges are enough to express the order within that lane.
- The answer merges the adjacent edges into the set and removes duplicates; the case without explicit predecessors prevents missing edges, and the parallel-stream and same-lane-overlap cases distinguish valid parallelism from incorrect modeling.

#### TODO 3: Rebuild the completion chain and the waiting

- The latest completion time of the known predecessors determines the ready time, and only the difference between the actual start and that time is the interval to be explained; a successor that starts early means a contradiction in the record or the dependencies.
- The answer updates in topological order and backtracks the completion chain; the known-timeline test checks the intervals and the log branch, and the empty-graph, cycle, unknown-edge, and early-start tests prevent a seemingly valid partial report.
<a id="gpu-experiment"></a>

## Step 5: GPU mechanism experiment — compare synchronization placement with a real execution trace

The CPU exercise validates the dependency graph and the critical path algorithm; the GPU experiment uses `torch.profiler` to record CPU preparation, host-to-device (H2D) copies, CUDA compute, and host synchronization, and confirms the ordering and exposed gaps of these events on a real timeline.

| Learning question | Confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Whether host synchronization exposes device work onto the critical path | The computation rules for event dependencies, the critical path, and exposed waiting | Compare the timeline, synchronization events, and phase latency of per-step synchronization and deferred synchronization under the same device workload |

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

This experiment uses `PERF-CUDA-MECHANISM`. For the first run, create and preflight the environment according to the [topic Quickstart](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart); the inputs and the currently registered results are in the [experiment asset table](../topic_discussion/performance_analysis/experiment_assets.md).

| Configuration layer | Fixed setting in this section | Modification rule |
| --- | --- | --- |
| Runtime environment | A single CUDA GPU; `PERF-CUDA-MECHANISM` | Stop the experiment when the Profile preflight does not return `status=ok` |
| Workload | 2048 × 2048 FP32 matrices; each round performs the same host-to-device copy and matrix multiplication | Change only per-step synchronization or end-of-loop synchronization; keep the shape, data type, and device workload the same |
| Measurement protocol | 5 warmup runs; 10 paired timing rounds with alternating order; 10 steps of CPU and CUDA activity recorded per path | Save the paired statistics and the execution trace separately; warmup does not enter the formal results |
| Result assets | `benchmarks/results/perf_trace/<workload_id>_<run_label>.json` and `.trace.json` | 5.3 reads them independently from a fixed relative path and does not depend on the in-memory state of 5.2 |

```python
RUN_MODE = "dry_run"  # Default dry_run; set to real_gpu to generate a real Trace.
RUN_LABEL = "default"  # Default default; use a unique label for a formal re-measurement and keep the existing JSON and trace.
ENVIRONMENT_PROFILE = "PERF-CUDA-MECHANISM"  # Environment identifier that must pass the preflight.
SEMANTIC_ID = "PERF-TRACE"  # Stable identifier of the mechanism page.
WORKLOAD_ID = "perf-trace-critical-path"  # Stable workload identifier.
WORKLOAD_VERSION = "v4"  # Default v4 protocol; paired synchronization paths, with CPU/GPU annotations recorded separately.
MATRIX_SIZE = 2048  # Default side length 2048; positive integer, and a new label is required for a new comparison after changing it.
WARMUP_STEPS = 5  # Default 5 warmup runs; they do not enter the formal samples, and a new measurement condition is recorded after changing it.
PROFILE_STEPS = 10  # Default 10 steps per path; positive integer, and the synchronization event counts also change after changing it.
BENCHMARK_REPEATS = 10  # Default 10 paired rounds; positive integer, with the in-round order alternating each round.
RESULT_RELATIVE_DIR = "benchmarks/results/perf_trace"  # Repository-relative directory of the summary JSON and the execution trace file.
```

### 5.2 Execute and save JSON

First verify the run mode, parameters, output path, and Profile, then execute the two synchronization paths with the same workload. The independent timing and the Profiler capture are performed separately; the JSON saves the statistics, and the execution trace is saved as a separate file with the same label. The CPU annotation count check can only confirm the capture scope and cannot replace a CUDA dependency or output-correctness check.

```python
from pathlib import Path
import json
import sys
import time
import statistics
import subprocess

if RUN_MODE not in {"dry_run", "real_gpu"}:
    raise ValueError("RUN_MODE 只能为 dry_run 或 real_gpu")
for name, value in {"MATRIX_SIZE": MATRIX_SIZE, "WARMUP_STEPS": WARMUP_STEPS,
                    "PROFILE_STEPS": PROFILE_STEPS, "BENCHMARK_REPEATS": BENCHMARK_REPEATS}.items():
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
    trace_path = result_dir / f"{WORKLOAD_ID}_{RUN_LABEL}.trace.json"
    result_path = result_dir / f"{WORKLOAD_ID}_{RUN_LABEL}.json"
    if result_path.exists() or trace_path.exists():
        raise FileExistsError("同标签结果已存在：读取已有结果，或更换 RUN_LABEL 后重测")
    result_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("PERF-TRACE 真实实验需要 CUDA GPU")
    from torch.profiler import ProfilerActivity, profile, record_function

    device = torch.device("cuda")
    host_left = torch.randn(MATRIX_SIZE, MATRIX_SIZE, pin_memory=True)
    right = torch.randn(MATRIX_SIZE, MATRIX_SIZE, device=device)
    for _ in range(WARMUP_STEPS):
        left = host_left.to(device, non_blocking=True)
        output = left @ right
        _ = float(output[0, 0].item())
    torch.cuda.synchronize()

    def measure_path(sync_each_step):
        torch.cuda.synchronize()
        wall_start = time.perf_counter()
        for _ in range(PROFILE_STEPS):
            left = host_left.to(device, non_blocking=True)
            output = left @ right
            if sync_each_step:
                _ = float(output[0, 0].item())
        if not sync_each_step:
            _ = float(output[0, 0].item())
        torch.cuda.synchronize()
        return (time.perf_counter() - wall_start) * 1000.0

    timing_samples = {"sync_each_step": [], "sync_at_end": []}
    for repeat in range(BENCHMARK_REPEATS):
        order = (("sync_each_step", True), ("sync_at_end", False))
        if repeat % 2:
            order = tuple(reversed(order))
        for path_name, sync_each_step in order:
            timing_samples[path_name].append(measure_path(sync_each_step))
    wall_time_ms = {name: statistics.median(values) for name, values in timing_samples.items()}

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
        for path_name, sync_each_step in (("sync_each_step", True), ("sync_at_end", False)):
            torch.cuda.synchronize()
            with record_function(path_name):
                checksum = 0.0
                for _ in range(PROFILE_STEPS):
                    with record_function(f"{path_name}.h2d_copy"):
                        left = host_left.to(device, non_blocking=True)
                    with record_function(f"{path_name}.cuda_matmul"):
                        output = left @ right
                    if sync_each_step:
                        with record_function(f"{path_name}.host_sync"):
                            checksum += float(output[0, 0].item())
                if not sync_each_step:
                    with record_function(f"{path_name}.host_sync"):
                        checksum = float(output[0, 0].item())
            torch.cuda.synchronize()
    prof.export_chrome_trace(str(trace_path))
    averages = prof.key_averages()
    selected_events = {}
    for item in averages:
        if not (item.key.startswith("sync_each_step") or item.key.startswith("sync_at_end")):
            continue
        entry = selected_events.setdefault(item.key, {
            "cpu_time_total_us": 0.0, "cuda_time_total_us": 0.0,
            "cpu_annotation_count": 0, "gpu_annotation_count": 0,
        })
        cpu_time = float(item.cpu_time_total)
        device_time = float(getattr(item, "device_time_total", 0.0))
        entry["cpu_time_total_us"] += cpu_time
        entry["cuda_time_total_us"] += device_time
        if cpu_time > 0:
            entry["cpu_annotation_count"] += int(item.count)
        if device_time > 0:
            entry["gpu_annotation_count"] += int(item.count)
    required_events = {
        "sync_each_step", "sync_each_step.h2d_copy", "sync_each_step.cuda_matmul",
        "sync_each_step.host_sync", "sync_at_end", "sync_at_end.h2d_copy",
        "sync_at_end.cuda_matmul", "sync_at_end.host_sync",
    }
    missing_events = sorted(required_events - set(selected_events))
    expected_cpu_counts = {
        "sync_each_step.h2d_copy": PROFILE_STEPS,
        "sync_each_step.cuda_matmul": PROFILE_STEPS,
        "sync_each_step.host_sync": PROFILE_STEPS,
        "sync_at_end.h2d_copy": PROFILE_STEPS,
        "sync_at_end.cuda_matmul": PROFILE_STEPS,
        "sync_at_end.host_sync": 1,
    }
    count_mismatches = {
        name: {"expected": expected, "actual": selected_events.get(name, {}).get("cpu_annotation_count", 0)}
        for name, expected in expected_cpu_counts.items()
        if selected_events.get(name, {}).get("cpu_annotation_count", 0) != expected
    }
    trace_complete = trace_path.stat().st_size > 0 and not missing_events and not count_mismatches
    record = {
        "schema_version": "performance-trace-mechanism/v4",
        "profile_id": ENVIRONMENT_PROFILE,
        "semantic_id": SEMANTIC_ID,
        "run_label": RUN_LABEL,
        "workload": {
            "id": WORKLOAD_ID,
            "version": WORKLOAD_VERSION,
            "matrix_size": MATRIX_SIZE,
            "warmup_steps": WARMUP_STEPS,
            "profile_steps": PROFILE_STEPS,
            "benchmark_repeats": BENCHMARK_REPEATS,
        },
        "framework": {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda},
        "hardware": {"device": torch.cuda.get_device_name(0), "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory},
        "metrics": {
            "wall_time_ms": wall_time_ms,
            "timing_samples_ms": timing_samples,
            "sync_at_end_speedup": wall_time_ms["sync_each_step"] / wall_time_ms["sync_at_end"],
            "selected_events": selected_events,
            "event_groups": len(averages),
            "missing_required_events": missing_events,
            "cpu_annotation_count_mismatches": count_mismatches,
        },
        "artifacts": {"trace_path": str(trace_path), "trace_bytes": trace_path.stat().st_size},
        "failure": None,
        "evidence_level": "local_mechanism_trace",
        "decision": "ready_for_trace_interpretation" if trace_complete else "tune_trace_capture",
    }
    save_json_record_once(result_path, record)
else:
    print("⏭️ RUN_MODE=dry_run；未执行 GPU Trace。")
```

### 5.3 Read the results

After setting an existing run label you can read the result directly; this cell does not execute on the GPU. It first shows the conditions and the original decision, then lists all timing samples and annotation counts of the two paths; the trace location prefers the same-named file inside the repository and does not depend on an absolute path saved on another machine.

```python
from pathlib import Path
import json
from tools.project_runtime import resolve_project_root

result_path = resolve_project_root() / RESULT_RELATIVE_DIR / f"{WORKLOAD_ID}_{RUN_LABEL}.json"
if not result_path.is_file():
    if RUN_MODE == "real_gpu":
        raise FileNotFoundError(f"未找到结果：{result_path}")
    trace_record = {"status": "not_run", "result_path": str(result_path)}
    print(trace_record)
else:
    trace_record = json.loads(result_path.read_text(encoding="utf-8"))
    print(json.dumps({key: trace_record.get(key) for key in (
        "schema_version", "run_label", "workload", "framework", "hardware",
        "failure", "evidence_level", "decision",
    )}, ensure_ascii=False, indent=2))
    metrics = trace_record.get("metrics", {})
    print("路径 | 中位时间 ms | 全部计时样本 ms")
    for name, samples in metrics.get("timing_samples_ms", {}).items():
        print(name, metrics.get("wall_time_ms", {}).get(name), samples)
    print("注解 | CPU 数量 | GPU 数量 | CPU 总时间 us | CUDA 总时间 us")
    for name, event in metrics.get("selected_events", {}).items():
        print(name, event.get("cpu_annotation_count"), event.get("gpu_annotation_count"),
              event.get("cpu_time_total_us"), event.get("cuda_time_total_us"))
    local_trace = result_path.with_suffix(".trace.json")
    print("本地轨迹：", local_trace, "存在：", local_trace.is_file())
    print("缺失事件：", metrics.get("missing_required_events"))
    print("CPU 计数不匹配：", metrics.get("cpu_annotation_count_mismatches"))
```

### 5.4 Interpret the evidence and make a decision

The current registration is [rtx5070ti_trace_v3](../../benchmarks/results/perf_trace/perf-trace-critical-path_rtx5070ti_trace_v3.json), with workload version v4; the run label and the protocol version are recorded separately. The result has no run failure, the required events and CPU annotation counts pass the check, and the two synchronization paths use the same device workload.

The median time of end-of-loop synchronization is slightly lower, but only 5 of the 10 pairs are faster, so the current interpretation is that this is a local trace from which the synchronization placement and the waiting can be read; deferred synchronization is not adopted on that basis. The adoption wording in the raw JSON is preserved and cannot replace the sample judgment above; the trace capture also did not complete automatic CUDA dependency extraction or a full output-consistency verification.

| Observation | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Execution trace completeness | Trace, required events, CPU counts, and `failure` | [Trace file](../../benchmarks/results/perf_trace/perf-trace-critical-path_rtx5070ti_trace_v3.trace.json) 150585 bytes; no missing events or CPU count mismatches | You can continue checking the submission, compute, and synchronization placement; the annotation count does not mean the CUDA dependencies are verified |
| Synchronization comparison | Wall-clock time and paired samples of the two paths | Per-step synchronization 25.89 ms; end-of-loop synchronization 25.32 ms; speedup 1.023×, latency reduction about 2.20% | Only 5 of the 10 pairs are faster, so no stable speedup is concluded; interpret the capture and the timing separately |
| Numerical and path scope | H2D, matrix multiplication, and synchronization annotations | The trace contains the relevant scopes, but there is no complete output-error record | To adopt the strategy, add output consistency and a wider-load comparison; to explain a specific wait, check the actual CUDA events and dependencies |
## Related Reading

To explain how I/O service time becomes actual waiting, continue with the I/O analysis on the critical path.

- [PERF-IO · I/O critical path](./PERF-IO_Artifact_State_and_Output_IO_Critical_Path.md): distinguish transfer service time from exposed waiting.
- [Performance Analysis · Timeline and critical path](../topic_discussion/performance_analysis/03_time_breakdown_and_trace_reading.md): interpret the execution trace together with the phase timing.