# 47. Communication Profiling with NCCL | NCCL 通信剖析
**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `parallel communication`, `NCCL`, `performance profiling` | **Audience:** parallel communication learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/47_Communication_Profiling_with_NCCL.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

ZeRO, Pipeline Parallelism, and Tensor Parallelism all make multiple ranks cooperate to complete one training or inference run. The next question to answer is: where does communication actually spend its time, and which time is truly exposed on the critical path.

Starting from a communication timeline, this section teaches how to distinguish compute from collectives, compute effective overlap, and use exposed communication time to locate the hotspots that should be handled first. You will converge scattered event records into one explainable communication bottleneck analysis chain.

**Keywords:** `nccl`, `all-reduce`, `communication profiling`, `overlap`

---

## Prerequisite Reading

**Introduction:** First learn how common collectives move data across GPUs; while reading this section, put those collectives back into the compute—communication timeline to observe them.

- [P1: 05. Communication Topologies](../01_Hardware_Math_and_Systems/05_Communication_Topologies.md)
- [P1: 20. NCCL and AllReduce Basics](../01_Hardware_Math_and_Systems/20_NCCL_and_AllReduce_Basics.md)
- [29. Tensor Parallelism Sim (optional review)](./29_Tensor_Parallelism_Sim.md)

---
### Step 1: Why communication enters the critical path

In multi-GPU training or inference, observing GPU utilization alone cannot tell whether the system is limited by communication: some ranks may be waiting for a collective to finish, while other ranks are still computing. Only by putting compute and collectives on the same timeline can you judge whether communication is extending the completion time of a training step or a request.

Communication profiling needs to establish three kinds of evidence:

- **Communication object:** all-reduce, broadcast, reduce-scatter, or another collective;
- **Time and transfer volume:** how long each kind of collective took, how many bytes it moved, and whether different ranks differ;
- **Critical path position:** how communication and compute intervals such as forward / backward appear relative to each other on the timeline.

Before entering the timeline, first use one unified approximation to explain communication cost:

```text
single_collective_time ≈ startup_latency + payload_bytes / effective_bandwidth
total_communication_time ≈ sync_count × single_collective_time
```

`startup_latency` is the fixed cost of launching one collective, and `effective_bandwidth` already includes the effects of topology, contention, and implementation efficiency. A small payload is more likely to be dominated by startup latency; a large payload is more likely to be dominated by bandwidth; and communication that is not slow per call but synchronizes too frequently also accumulates into the critical path.

| Collective | Common payload | Semantics | Check first |
|---|---|---|---|
| AllReduce | gradients or partial outputs | All ranks get the aggregated result | payload, sync count, topology |
| AllGather | parameter/activation shards | Collect the shards of each rank | shard size, peak and wait |
| ReduceScatter | gradients or partial sums | Aggregate and keep this rank's shard | shard balance, downstream dependencies |
| All-to-All | token / expert payload | Each rank exchanges data by destination | load skew, cross-node traffic |

![NCCL communication analysis overview](../public/02_PyTorch_Algorithms/47_nccl_profiling_overview.svg)

### Step 2: What the communication timeline needs to record

Real NCCL, PyTorch Profiler, or Nsight Systems output comes in different forms, but all of it can be organized into unified timeline events. The `start / end / duration` of the CPU events in this section are uniformly in milliseconds; when connecting a real trace, unit normalization must be completed first. The following four kinds of fields together describe what happened, how long it lasted, how much was transferred, and which time was not hidden by compute.

| Evidence | Typical fields | Purpose |
|------|----------|------|
| Compute interval | `name`, `start`, `end` | Mark the periods such as forward and backward that can cover communication |
| Communication interval | `collective`, `start`, `end`, `bytes` | Determine which collective moved how much data and when |
| Execution context | `rank`, `stream`, synchronization points | Help explain why a rank waits or cannot overlap |
| Aggregate metric | `count`, `time`, `exposed_time` | Compare the frequency, total cost, and critical-path cost of each collective |

### Step 3: Time overlap, exposed communication time, and hotspot attribution

If a piece of communication lies entirely to the left or right of a compute interval, it does not overlap; in all other cases there is a time intersection. What really matters for performance judgment is not the Boolean "whether it overlaps" but how much communication time this intersection actually covers.

When judging communication cost from the timeline, focus on four concepts:

- **Total communication duration:** the sum of the durations of all collectives;
- **Effective overlap time:** the duration during which communication actually falls within the range covered by compute;
- **Overlap ratio:** the share of effective overlap time in the total communication duration, used to judge how much can be hidden;
- **Exposed communication time:** the communication time not covered by compute, used to decide which collective to inspect first.

Effective overlap time comes from the intersection of the communication interval with the compute intervals, while exposed communication time is the remaining part of the communication that is not covered. If several compute intervals overlap each other, the same piece of communication must not be counted twice; therefore merge the coverage ranges first, then judge the hideable time.

![How communication events are read from the timeline](../public/02_PyTorch_Algorithms/47_collective_trace.svg)

### Step 4: CPU mechanism implementation — from timeline to hotspot

The problem area provides the skeleton for communication cost estimation, event recording, and timeline export. You need to complete four mechanism judgments: estimate the theoretical cost of one kind of collective, compute the effective overlap, aggregate exposed time by collective, and find the priority hotspot from the aggregated results.

| TODO | Function / mechanism | Input and key variables | Output and invariant | Test focus |
| --- | --- | --- | --- | --- |
| 1 | `estimate_collective_time`: communication cost | `payload_bytes`, `startup_latency`, `bandwidth`, `sync_count` | Return the estimate where startup and transfer cost accumulate with the sync count | small payload, zero sync, invalid bandwidth |
| 2 | `_overlap_duration`: effective overlap | communication `start / end`, `compute_events`, intersection intervals | Return the merged coverage duration; the same period must not be counted twice | multiple compute intervals covering the same communication interval |
| 3 | `summarize`: collective attribution | `events`, `by_op`, `exposed_time` | Each op aggregates `count / time / bytes / exposed_time` | whether multiple events of the same op merge correctly |
| 4 | `find_priority_hotspot`: hotspot selection | `summary['by_op']`, exposed time of each op | Return the op with the largest exposed time and its evidence | whether the hotspot is decided by exposed time rather than total time |


```python
from dataclasses import dataclass
from typing import Any, Dict, List

```


```python
@dataclass
class CommEvent:
    """One CPU timeline event; the units of start / end are uniformly milliseconds."""
    op: str
    start: float
    end: float
    bytes: int
    overlap_with_compute: bool = False

    @property
    def duration(self) -> float:
        return max(self.end - self.start, 0.0)


class NCCLProfilerSim:
    """A minimal NCCL communication profiling simulator."""

    def __init__(self):
        self.events: List[CommEvent] = []
        self.compute_events: List[Dict[str, float]] = []

    @staticmethod
    def estimate_collective_time(payload_bytes: int, startup_latency: float, bandwidth_bytes_per_s: float, sync_count: int = 1) -> float:
        """Estimate the total time of repeated collectives; the time unit matches `startup_latency`."""
        if payload_bytes < 0 or startup_latency < 0 or bandwidth_bytes_per_s <= 0 or sync_count < 0:
            raise ValueError("payload/latency/sync_count 必须非负，bandwidth 必须为正")
        # ==========================================
        # TODO 1: Compute the startup cost and the payload / bandwidth transfer cost, and multiply by the sync count.
        # Hint: first compute the time of one collective, then accumulate it by sync_count.
        # ==========================================
        # single_collective_time = ???
        raise NotImplementedError

    def add_compute(self, name: str, start: float, end: float) -> None:
        """Record one compute interval; `name` is only used for timeline explanation."""
        self.compute_events.append({"name": name, "start": start, "end": end})

    def add_comm(self, op: str, start: float, end: float, bytes: int) -> None:
        """Record one collective; `bytes` is the transfer volume of that collective."""
        event = CommEvent(op=op, start=start, end=end, bytes=bytes)
        event.overlap_with_compute = self._has_overlap(event.start, event.end)
        self.events.append(event)

    def _has_overlap(self, start: float, end: float) -> bool:
        return any(not (end <= c["start"] or start >= c["end"]) for c in self.compute_events)

    def _overlap_duration(self, start: float, end: float) -> float:
        """Return the effective duration of the communication interval covered by compute, avoiding double counting across multiple compute intervals."""
        intersections = sorted(
            (max(start, c["start"]), min(end, c["end"]))
            for c in self.compute_events
            if max(start, c["start"]) < min(end, c["end"])
        )
        if not intersections:
            return 0.0
        # ==========================================
        # TODO 2: Merge the overlapping intersection intervals to obtain the effective overlap duration.
        # Hint: compare the start of the current interval with the end of the last merged interval in order;
        # extend end when they intersect, otherwise start a new interval.
        # ==========================================
        # merged = ???
        raise NotImplementedError

    def summarize(self) -> Dict[str, Any]:
        total_comm_time = sum(e.duration for e in self.events)
        overlap_time = sum(self._overlap_duration(e.start, e.end) for e in self.events)
        by_op: Dict[str, Dict[str, float]] = {}
        for e in self.events:
            exposed_time = e.duration - self._overlap_duration(e.start, e.end)
            # ==========================================
            # TODO 3: Aggregate count, time, bytes, and exposed_time by collective.
            # Hint: first use setdefault to obtain the statistics bucket, then accumulate the four fields on the same bucket;
            # exposed_time represents the time of this op that is not hidden by compute.
            # ==========================================
            # item = ???
            raise NotImplementedError
        return {
            "num_comm_events": len(self.events),
            "total_comm_time": total_comm_time,
            "overlap_time": overlap_time,
            "overlap_ratio": min(overlap_time, total_comm_time) / max(total_comm_time, 1e-8),
            "exposed_comm_time": max(total_comm_time - overlap_time, 0.0),
            "by_op": by_op,
        }

    @staticmethod
    def export_hotspot_events(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Convert the summary of this section into the hotspot event fields that Section 48 can consume directly."""
        events: List[Dict[str, Any]] = []
        for collective, item in summary["by_op"].items():
            total_comm_ms = float(item["time"])
            exposed_comm_ms = float(item["exposed_time"])
            hidden_comm_ms = max(total_comm_ms - exposed_comm_ms, 0.0)
            events.append({
                "collective": collective,
                "sync_count": int(item["count"]),
                "total_comm_ms": total_comm_ms,
                "exposed_comm_ms": exposed_comm_ms,
                "payload_bytes": int(item["bytes"]),
                "overlap_ratio": hidden_comm_ms / max(total_comm_ms, 1e-8),
                "rank_imbalance_ratio": None,
                "rank_imbalance_observed": False,
            })
        return events

    def find_priority_hotspot(self, summary: Dict[str, Any]) -> Dict[str, Any]:
        """Find the exposed communication hotspot that should be handled first from the evidence aggregated by op."""
        # ==========================================
        # TODO 4: Select the collective with the largest exposed_time, and return op, exposed_time, and bytes.
        # Hint: the keys of `summary["by_op"]` are collective names, and the values are statistics buckets.
        # ==========================================
        # op, item = ???
        raise NotImplementedError

    def timeline(self) -> List[Dict[str, Any]]:
        records = []
        for e in sorted(self.events, key=lambda x: (x.start, x.end, x.op)):
            records.append({"op": e.op, "start": e.start, "end": e.end, "duration": e.duration, "bytes": e.bytes, "overlap": e.overlap_with_compute})
        return records

```


```python
# Test your implementation: the cost model, timeline, attribution, and boundary conditions are verified separately.
def test_collective_cost_model():
    try:
        estimated = NCCLProfilerSim.estimate_collective_time(100, 0.1, 1000.0, sync_count=3)
        assert round(estimated, 6) == 0.6
        assert NCCLProfilerSim.estimate_collective_time(100, 0.1, 1000.0, sync_count=0) == 0.0
        try:
            NCCLProfilerSim.estimate_collective_time(100, 0.1, 0.0)
            raise AssertionError('bandwidth 为零时应拒绝估算')
        except ValueError:
            pass
    except NotImplementedError as e:
        raise NotImplementedError('请先完成 TODO 1：通信成本模型。') from e

def _build_profiler_fixture():
    profiler = NCCLProfilerSim()
    profiler.add_compute('forward', 0.0, 2.0)
    profiler.add_comm('all_reduce', 1.0, 2.5, 128 * 1024)
    profiler.add_comm('broadcast', 2.6, 3.0, 64 * 1024)
    profiler.add_compute('backward', 3.0, 5.0)
    profiler.add_comm('reduce_scatter', 3.5, 4.3, 96 * 1024)
    profiler.add_comm('all_reduce', 4.5, 5.5, 32 * 1024)
    return profiler

def test_nccl_event_timeline():
    try:
        profiler = _build_profiler_fixture()
        timeline = profiler.timeline()
        assert len(timeline) == 4
        assert timeline[0]['op'] == 'all_reduce'
        assert timeline[0]['overlap'] is True
        assert timeline[1]['overlap'] is False
    except NotImplementedError as e:
        raise NotImplementedError('请先完成 TODO 代码！') from e
    except (AttributeError, NameError, TypeError, ValueError, AssertionError) as e:
        raise NotImplementedError('请先完成 TODO 代码！') from e

def test_nccl_summary_contract():
    try:
        summary = _build_profiler_fixture().summarize()
        assert summary['num_comm_events'] == 4
        assert round(summary['total_comm_time'], 6) == 3.7
        assert round(summary['overlap_time'], 6) == 2.3
        assert round(summary['exposed_comm_time'], 6) == 1.4
        assert summary['by_op']['all_reduce']['count'] == 2
        assert summary['by_op']['all_reduce']['bytes'] == 160 * 1024
        hotspot = _build_profiler_fixture().find_priority_hotspot(summary)
        assert hotspot['op'] == 'all_reduce'
        assert round(hotspot['exposed_time'], 6) == 1.0
        exported = NCCLProfilerSim.export_hotspot_events(summary)
        all_reduce = next(item for item in exported if item['collective'] == 'all_reduce')
        assert all_reduce['sync_count'] == 2
        assert all_reduce['payload_bytes'] == 160 * 1024
        assert round(all_reduce['total_comm_ms'], 6) == 2.5
        assert round(all_reduce['exposed_comm_ms'], 6) == 1.0
        assert all_reduce['rank_imbalance_ratio'] is None
        assert all_reduce['rank_imbalance_observed'] is False
    except NotImplementedError as e:
        raise NotImplementedError('请先完成 TODO 代码！') from e
    except (AttributeError, NameError, TypeError, ValueError, AssertionError) as e:
        raise NotImplementedError('请先完成 TODO 代码！') from e


def test_overlap_duration_does_not_double_count_compute():
    try:
        profiler = NCCLProfilerSim()
        profiler.add_compute('forward', 0.0, 3.0)
        profiler.add_compute('backward', 2.0, 4.0)
        assert profiler._overlap_duration(1.0, 5.0) == 3.0
        assert profiler._overlap_duration(4.0, 5.0) == 0.0
    except NotImplementedError:
        raise
    except (AttributeError, NameError, TypeError, ValueError, AssertionError) as e:
        raise NotImplementedError('请先完成 TODO 代码！') from e

test_collective_cost_model()
test_nccl_event_timeline()
test_nccl_summary_contract()
test_overlap_duration_does_not_double_count_compute()
print('✅ NCCLProfilerSim 测试通过')

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please first try to complete the code yourself and get the tests passing.<br>
> If you are running in Colab and are stuck without ideas, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Analysis

### Code


```python
# TODO: The following is the reference implementation for the problem area.

@dataclass
class CommEvent:
    """One CPU timeline event; the units of start / end are uniformly milliseconds."""
    op: str
    start: float
    end: float
    bytes: int
    overlap_with_compute: bool = False

    @property
    def duration(self) -> float:
        return max(self.end - self.start, 0.0)


class NCCLProfilerSim:
    """A minimal NCCL communication profiling simulator."""

    def __init__(self):
        self.events: List[CommEvent] = []
        self.compute_events: List[Dict[str, float]] = []

    @staticmethod
    def estimate_collective_time(payload_bytes: int, startup_latency: float, bandwidth_bytes_per_s: float, sync_count: int = 1) -> float:
        """Estimate the total time of repeated collectives; the time unit matches `startup_latency`."""
        if payload_bytes < 0 or startup_latency < 0 or bandwidth_bytes_per_s <= 0 or sync_count < 0:
            raise ValueError("payload/latency/sync_count 必须非负，bandwidth 必须为正")
        # ==========================================
        # TODO 1: Compute the startup cost and the payload / bandwidth transfer cost, and multiply by the sync count.
        # Hint: first compute the time of one collective, then accumulate it by sync_count.
        # ==========================================
        # single_collective_time = ???
        single_collective_time = startup_latency + payload_bytes / bandwidth_bytes_per_s
        return sync_count * single_collective_time

    def add_compute(self, name: str, start: float, end: float) -> None:
        """Record one compute interval; `name` is only used for timeline explanation."""
        self.compute_events.append({"name": name, "start": start, "end": end})

    def add_comm(self, op: str, start: float, end: float, bytes: int) -> None:
        """Record one collective; `bytes` is the transfer volume of that collective."""
        event = CommEvent(op=op, start=start, end=end, bytes=bytes)
        event.overlap_with_compute = self._has_overlap(event.start, event.end)
        self.events.append(event)

    def _has_overlap(self, start: float, end: float) -> bool:
        return any(not (end <= c["start"] or start >= c["end"]) for c in self.compute_events)

    def _overlap_duration(self, start: float, end: float) -> float:
        """Return the effective duration of the communication interval covered by compute, avoiding double counting across multiple compute intervals."""
        intersections = sorted(
            (max(start, c["start"]), min(end, c["end"]))
            for c in self.compute_events
            if max(start, c["start"]) < min(end, c["end"])
        )
        if not intersections:
            return 0.0
        # ==========================================
        # TODO 2: Merge the overlapping intersection intervals to obtain the effective overlap duration.
        # Hint: compare the start of the current interval with the end of the last merged interval in order;
        # extend end when they intersect, otherwise start a new interval.
        # ==========================================
        # merged = ???
        merged = [list(intersections[0])]
        for seg_start, seg_end in intersections[1:]:
            if seg_start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], seg_end)
            else:
                merged.append([seg_start, seg_end])
        return sum(seg_end - seg_start for seg_start, seg_end in merged)

    def summarize(self) -> Dict[str, Any]:
        total_comm_time = sum(e.duration for e in self.events)
        overlap_time = sum(self._overlap_duration(e.start, e.end) for e in self.events)
        by_op: Dict[str, Dict[str, float]] = {}
        for e in self.events:
            exposed_time = e.duration - self._overlap_duration(e.start, e.end)
            # ==========================================
            # TODO 3: Aggregate count, time, bytes, and exposed_time by collective.
            # Hint: first use setdefault to obtain the statistics bucket, then accumulate the four fields on the same bucket;
            # exposed_time represents the time of this op that is not hidden by compute.
            # ==========================================
            # item = ???
            item = by_op.setdefault(e.op, {"count": 0, "time": 0.0, "bytes": 0, "exposed_time": 0.0})
            item["count"] += 1
            item["time"] += e.duration
            item["bytes"] += e.bytes
            item["exposed_time"] += exposed_time
        return {
            "num_comm_events": len(self.events),
            "total_comm_time": total_comm_time,
            "overlap_time": overlap_time,
            "overlap_ratio": min(overlap_time, total_comm_time) / max(total_comm_time, 1e-8),
            "exposed_comm_time": max(total_comm_time - overlap_time, 0.0),
            "by_op": by_op,
        }

    @staticmethod
    def export_hotspot_events(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Convert the summary of this section into the hotspot event fields that Section 48 can consume directly."""
        events: List[Dict[str, Any]] = []
        for collective, item in summary["by_op"].items():
            total_comm_ms = float(item["time"])
            exposed_comm_ms = float(item["exposed_time"])
            hidden_comm_ms = max(total_comm_ms - exposed_comm_ms, 0.0)
            events.append({
                "collective": collective,
                "sync_count": int(item["count"]),
                "total_comm_ms": total_comm_ms,
                "exposed_comm_ms": exposed_comm_ms,
                "payload_bytes": int(item["bytes"]),
                "overlap_ratio": hidden_comm_ms / max(total_comm_ms, 1e-8),
                "rank_imbalance_ratio": None,
                "rank_imbalance_observed": False,
            })
        return events

    def find_priority_hotspot(self, summary: Dict[str, Any]) -> Dict[str, Any]:
        """Find the exposed communication hotspot that should be handled first from the evidence aggregated by op."""
        # ==========================================
        # TODO 4: Select the collective with the largest exposed_time, and return op, exposed_time, and bytes.
        # Hint: the keys of `summary["by_op"]` are collective names, and the values are statistics buckets.
        # ==========================================
        # op, item = ???
        op, item = max(summary["by_op"].items(), key=lambda pair: pair[1]["exposed_time"])
        return {"op": op, "exposed_time": item["exposed_time"], "bytes": item["bytes"]}

    def timeline(self) -> List[Dict[str, Any]]:
        records = []
        for e in sorted(self.events, key=lambda x: (x.start, x.end, x.op)):
            records.append({"op": e.op, "start": e.start, "end": e.end, "duration": e.duration, "bytes": e.bytes, "overlap": e.overlap_with_compute})
        return records

```

### Analysis

This problem first uses the latency–bandwidth model to estimate communication cost, then organizes the observed events into a timeline, successively computes the effective overlap, attributes by collective, and selects the communication hotspot that should be inspected first. The answer code keeps the data flow of the problem area and only completes the four mechanism judgments.

**TODO 1: Estimate collective cost**

- One communication consists of two parts: a fixed startup latency and `payload / effective_bandwidth`.
- `sync_count` shows learners that communication which is not slow per call does not imply a low total cost for frequent synchronization.

**TODO 2: Merge effective overlap intervals**

- First clip the intersection of the communication interval with each compute interval, then merge the pieces that intersect each other.
- This way, when multiple compute intervals cover the same communication interval, the hideable time is not counted twice.

**TODO 3: Aggregate exposed time by collective**

- For the same kind of collective, accumulate the occurrence count, total duration, transfer volume, and the time not covered by compute.
- A larger total duration does not necessarily affect throughput the most; exposed time is the direct evidence for comparing critical-path cost.

**TODO 4: Select the priority hotspot**

- Select the object with the largest exposed time from the aggregated results of each collective.
- The timeline is still used to explain why this object is exposed, for example because there is no overlapping compute or some ranks arrive later.

### Step 5: Optional GPU re-measurement — NCCL collective size benchmark

First use the CPU experiment to understand "what time becomes exposed on the critical path", then in a real multi-GPU environment compare how collective time and effective bandwidth grow with payload, and distinguish the requested NCCL algorithm from the algorithm actually observed in the logs.

| Learning question | Confirmed on CPU | To confirm on GPU and use afterward |
| --- | --- | --- |
| How collective type, payload, and algorithm choice change communication cost | Time intervals, effective overlap, aggregation by op, and priority hotspots | Compare All-Reduce, explicit Reduce-Scatter + All-Gather, other collectives, and Auto/Ring/Tree, then cross-check against real workload traces in 48 and 79 |

#### 5.1 Environment and fixed workload

See the communication topic Quickstart for installation and the dual-GPU precheck. This unit only fixes the world size, dtype, payload gradient, warmup, repeat count, and run label used for this comparison.

| Category | Fields fixed and recorded | Purpose |
| --- | --- | --- |
| Runtime environment | GPU count, PyTorch / CUDA, NCCL, world size | Confirm that collectives can launch |
| workload | backend, per-rank payload, warmup, repeats | Fix the communication size and run mode |
| Algorithm evidence | `algorithm_requested`, `algorithm_observed`, NCCL logs | The requested value is not the same as actual execution evidence |
| Comparison matrix | collective × payload × Auto/Ring/Tree | Distinguish the startup-latency region, bandwidth-dominated region, and algorithm-applicable region |
| Output | Per-algorithm JSON and logs, switch off by default | Save metrics, failure, and algorithm evidence |

```python
from pathlib import Path

RUN_MODE = 'dry_run'  # Default dry_run; change to real_gpu after the dual-GPU profile precheck passes.
RUN_LABEL = 'default'  # Default default; for a formal re-measurement use a unique label and keep the historical JSON.
ENVIRONMENT_PROFILE = 'PAR-CUDA-MECHANISM'  # The dual-GPU environment used uniformly by the communication mechanism page.
WORKLOAD_ID = 'par-nccl-collective-matrix'  # Collective × payload × NCCL algorithm pairing matrix.
WORLD_SIZE = 2  # A real NCCL collective needs at least two ranks.
BACKEND = 'nccl'  # GPU collectives use NCCL.
NCCL_ALGORITHMS = ['Auto', 'Ring', 'Tree']  # Auto does not set NCCL_ALGO; the other candidates are requested explicitly.
DTYPE = 'float32'  # Fix the element type so the payload byte count does not vary with the candidate.
PAYLOAD_ELEMENTS = [256 * 1024, 1024 * 1024, 4 * 1024 * 1024]  # Element-count gradient per rank.
WARMUP = 5  # Warmup rounds per candidate, not included in the statistics.
REPEATS = 20  # Formal repeat rounds per candidate, used for median / P95.
RESULTS_DIR = Path('benchmarks/results/47_communication_profiling')
TRACE_PATHS = {name: RESULTS_DIR / f'gpu_nccl_{name.lower()}_{RUN_LABEL}.json' for name in NCCL_ALGORITHMS}
LOG_PATHS = {name: RESULTS_DIR / f'gpu_nccl_{name.lower()}_{RUN_LABEL}.log' for name in NCCL_ALGORITHMS}
TORCHRUN_BASE = [
    'torchrun', '--standalone', '--nproc_per_node', str(WORLD_SIZE),
    'tools/run_parallel_mechanism_benchmark.py', '--mode', 'collective_matrix',
    '--payload-elements', ','.join(map(str, PAYLOAD_ELEMENTS)), '--dtype', DTYPE,
    '--warmup', str(WARMUP), '--repeats', str(REPEATS),
]
print({'run_mode': RUN_MODE, 'profile': ENVIRONMENT_PROFILE, 'world_size': WORLD_SIZE, 'algorithms': NCCL_ALGORITHMS, 'payload_elements': PAYLOAD_ELEMENTS, 'results': {k: str(v) for k, v in TRACE_PATHS.items()}})
```

#### 5.2 Execute collectives and save results

Each algorithm candidate launches `torchrun` once separately. Rank 0 writes the JSON, and the parent process keeps the NCCL log and scans it for Ring/Tree evidence; if the log does not state the algorithm, `algorithm_observed` stays `unconfirmed`, and the requested value must not replace the observed value.

```python
if RUN_MODE == 'real_gpu':
    import json
    import os
    import re
    import subprocess
    import torch
    if torch.cuda.device_count() < WORLD_SIZE:
        raise RuntimeError(f'需要至少 {WORLD_SIZE} 张 CUDA GPU，当前只有 {torch.cuda.device_count()} 张。')
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for algorithm in NCCL_ALGORITHMS:
        env = os.environ.copy()
        env['NCCL_DEBUG'] = 'INFO'
        if algorithm == 'Auto':
            env.pop('NCCL_ALGO', None)
        else:
            env['NCCL_ALGO'] = algorithm
        command = TORCHRUN_BASE + [
            '--run-label', RUN_LABEL, '--workload-id', WORKLOAD_ID,
            '--output', str(TRACE_PATHS[algorithm]),
        ]
        completed = subprocess.run(command, env=env, text=True, capture_output=True)
        log_text = completed.stdout + '\n' + completed.stderr
        LOG_PATHS[algorithm].write_text(log_text, encoding='utf-8')
        if completed.returncode != 0:
            raise RuntimeError(f'{algorithm} benchmark 失败；查看 {LOG_PATHS[algorithm]}')
        record = json.loads(TRACE_PATHS[algorithm].read_text(encoding='utf-8'))
        observed = sorted({item.title() for item in re.findall(r'(?i)\b(ring|tree)\b', log_text)})
        record['workload']['algorithm_observed'] = observed if observed else 'unconfirmed'
        record['artifacts'] = {'nccl_log': str(LOG_PATHS[algorithm])}
        TRACE_PATHS[algorithm].write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
else:
    print('dry_run：完成配置检查后，将 RUN_MODE 改为 real_gpu 再执行 5.2。')
```

#### 5.3 Read results

Read the results and log evidence of each requested algorithm, and expand the raw rows by `collective` and payload. The interpretation and decisions are concentrated in 5.4.

```python
import json

available = {name: path for name, path in TRACE_PATHS.items() if path.exists()}
if not available:
    print(f'尚无 GPU 结果：先运行 5.2，预期目录为 {RESULTS_DIR}')
else:
    for algorithm, path in available.items():
        record = json.loads(path.read_text(encoding='utf-8'))
        workload = record.get('workload', {})
        print({
            'algorithm_requested': workload.get('algorithm_requested'),
            'algorithm_observed': workload.get('algorithm_observed'),
            'decision': record.get('decision'),
            'evidence_level': record.get('evidence_level'),
            'failure': record.get('failure'),
            'rows': record.get('metrics', {}).get('rows', []),
        })
```

#### 5.4 Interpret evidence and form decisions

A small payload more easily exposes the collective startup cost, while a large payload better reflects link bandwidth. Explicit Reduce-Scatter + All-Gather is used to verify the two-stage semantics and does not mean NCCL internally chooses Ring; a requested algorithm can be written as an observed execution path only when supported by the log or Profiler.

| Observation | Fields to read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run and comparability | `failure`, `world_size`, `dtype`, `warmup`, `repeats` | Fill in after running | Keep the log on failure and do not compare timings |
| Algorithm path | `algorithm_requested`, `algorithm_observed` | Fill in after running | Mark `unconfirmed` when not observed, and do not substitute the requested value |
| Startup and bandwidth regions | `collective`, `payload_bytes_per_rank`, `median_max_rank_ms`, `p95_max_rank_ms`, `effective_payload_gbps` | Fill in after running | Find the latency knee and the bandwidth plateau as payload grows |
| Next step | `evidence_level`, `decision` | Fill in after running | After passing, go to 48 to verify exposed communication in real scheduling |
## Related Reading

To apply the timeline judgments of this section to real workloads, you can continue with profiler tools, communication hotspot attribution, and multi-GPU project evidence.

- [NCCL official repository](https://github.com/NVIDIA/nccl)
- [PyTorch Profiler documentation](https://pytorch.org/docs/stable/profiler.html)
- [NVIDIA Nsight Systems documentation](https://docs.nvidia.com/nsight-systems/)
- [48. Communication Hotspots and Mitigation](./48_Communication_Hotspots_and_Mitigation.md)
- [46. MoE Expert Parallel](./46_MoE_Expert_Parallel.md)
- [79. Distributed Parallel Benchmark](./79_Distributed_Parallel_Benchmark.md)
