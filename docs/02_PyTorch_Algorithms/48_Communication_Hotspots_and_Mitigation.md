# 48. Communication Hotspots and Mitigation | 通信热点与缓解策略
**Difficulty:** Medium | **Environment:** CPU-first | **Tags:** `parallel communication`, `hotspot analysis`, `mitigation strategy` | **Audience:** parallel communication learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/48_Communication_Hotspots_and_Mitigation.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

When a multi-GPU program shows communication waiting, you cannot treat the collective with the largest single-call time as the hotspot. Payload determines how heavy one transfer is, sync frequency determines how many times it repeats, and compute overlap determines how much of that time is truly exposed on the critical path. This section further combines the rank arrival time difference and turns these evidence items into re-measurable mitigation actions.

**Keywords:** `collective`, `wait time`, `hotspot`, `communication plan`

---

## Prerequisite Reading

**Introduction:** First read collectives, compute overlap, and exposed communication time from the timeline; this section continues by judging whether these signals point to transfer volume, synchronization, or load imbalance.
- [05. Communication Topologies](../01_Hardware_Math_and_Systems/05_Communication_Topologies.md)
- [20. NCCL and AllReduce Basics](../01_Hardware_Math_and_Systems/20_NCCL_and_AllReduce_Basics.md)
- [47. Communication Profiling with NCCL](./47_Communication_Profiling_with_NCCL.md)

---

### Step 1: Establish hotspot evidence from the timeline

Total communication duration only shows that a kind of collective is busy; it does not show that it is necessarily slowing the critical path. When judging a hotspot, observe the following signals at the same time:

| Evidence | What it shows | Common follow-up question |
|------|------------|--------------|
| Exposed communication time | How much communication is not hidden by compute | Whether the synchronization point is too early or the overlappable compute is insufficient |
| payload and sync frequency | The per-call transfer volume and the number of calls per step | Whether the bucket, tensor layout, routing traffic, or sync granularity is too large |
| Overlap ratio | How much compute covers communication | Whether the scheduling order leaves communication in a compute gap |
| rank imbalance | The difference in arrival or completion of communication across ranks; kept as unknown when not collected | Whether the stage split, expert routing, or data distribution is imbalanced |

![Communication hotspot identification overview](../public/02_PyTorch_Algorithms/48_comm_hotspot_overview.svg)

### Step 2: Identify which pattern the hotspot belongs to

Communication may be slow for different root causes. Only by classifying by evidence into a pattern can you avoid attributing every problem to insufficient bandwidth.

| Hotspot pattern | Typical evidence | Primary inspection direction |
|----------|----------|--------------|
| Transfer volume / routing pressure | Large payload, frequent `all_to_all`, or many cross-rank tokens | Reduce routing traffic, adjust experts or data grouping |
| Exposed communication pressure | High exposed time, low overlap ratio, or too frequent small synchronizations | Delay synchronization, adjust the bucket, find overlappable compute |
| rank imbalance | Individual ranks clearly arrive or finish later | Adjust the split, expert capacity, or load-balancing strategy |

### Step 3: Choose mitigation actions and design re-measurement

A mitigation action is not a conclusion but a candidate for the next round of controlled experiments. Every adjustment must keep the workload unchanged and record the new cost it may bring. Dual Batch Overlap (DBO) in the table below is used to illustrate a Serving scheduling candidate; the GPU experiment in this section only verifies the overlap of collectives with synthetic compute and does not write the result as measured DBO evidence.

| Hotspot pattern | Candidate action | Re-measurement metric | Possible cost |
|----------|----------|----------|----------|
| Transfer volume / routing pressure | Reduce cross-rank tokens, merge messages, or adjust grouping | payload, cross-rank ratio, throughput | routing quality, capacity overflow, or load skew |
| Exposed communication pressure | Adjust synchronization timing, the bucket, or compute—communication overlap | sync count, exposed time, overlap ratio, step time | memory residency, scheduling complexity |
| rank imbalance | Adjust the split, expert capacity, or load balancing | maximum rank time, load skew, P95 | extra routing or communication overhead |
| Inference batch preparation blocking execution | Split the batch into interleavable sub-batches, for example Dual Batch Overlap (DBO) | scheduling gap, exposed communication, throughput and tail latency | sub-batches that are too small increase scheduling and synchronization overhead |

![From communication hotspot to mitigation action](../public/02_PyTorch_Algorithms/48_mitigation_decision.svg)

### Step 4: CPU mechanism implementation — hotspot attribution and mitigation advice

The problem area provides a set of simplified trace events. You first need to aggregate the call count, payload, exposed time, overlap, and imbalance by collective, then choose a mitigation action according to the hotspot pattern, and finally give the decision for the next round of re-measurement.

| TODO | Function / mechanism | Input and key variables | Output and invariant | Test focus |
| --- | --- | --- | --- | --- |
| 1 | `summarize_comm_hotspots`: hotspot aggregation | collective, sync count, exposed time, payload, overlap, rank imbalance | Aggregate the same kind of collective first; priority must be the item with the largest total exposed time | the frequency of repeated collectives, traffic aggregation, and the priority hotspot |
| 2 | `choose_comm_mitigation`: action matching | the payload, overlap, and rank imbalance of priority | Return the strategy, target collective, and re-measurement fields; imbalance has the highest priority | routing, low overlap, and imbalance branches |
| 3 | `recommend_comm_followup`: experiment decision | priority, mitigation, exposed communication intensity | Return `accept / tune / collect_more_evidence` and the next-round fields | missing trace, low exposure versus high exposure |


```python
from typing import Any, Dict, List

```


```python
def summarize_comm_hotspots(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregate trace events by collective, and select the priority hotspot with the largest exposed communication time.

    Each event contains at least collective, exposed_comm_ms, payload_bytes, overlap_ratio,
    and rank_imbalance_ratio; the aggregated events from Section 47 also carry sync_count and
    total_comm_ms. For the same collective, accumulate the sync count, total communication time,
    exposed time, and transfer volume, while keeping the worst overlap ratio and the largest rank imbalance.
    """
    if not events:
        return {'by_collective': {}, 'priority': None, 'num_events': 0}

    by_collective: Dict[str, Dict[str, float]] = {}
    for event in events:
        collective = str(event['collective'])
        exposed_ms = float(event['exposed_comm_ms'])
        payload_bytes = int(event['payload_bytes'])
        overlap_ratio = float(event['overlap_ratio'])
        imbalance_value = event.get('rank_imbalance_ratio')
        imbalance_observed = bool(event.get('rank_imbalance_observed', imbalance_value is not None))
        imbalance_ratio = float(imbalance_value) if imbalance_observed else 0.0
        sync_count = int(event.get('sync_count', 1))
        total_comm_ms = float(event.get('total_comm_ms', exposed_ms))

        # TODO 1: Create or obtain the statistics bucket for the current collective, and update hotspot evidence such as the sync frequency.
        # bucket = ???
        raise NotImplementedError

    # priority_collective = ???
    # priority = ???
    raise NotImplementedError


def choose_comm_mitigation(summary: Dict[str, Any]) -> Dict[str, Any]:
    """
    Choose a mitigation action and next-round re-measurement metrics based on the pattern of the priority hotspot.

    The priority order is: rank imbalance > exposed communication with low overlap > all-to-all routing traffic.
    """
    priority = summary.get('priority')
    if priority is None:
        return {'strategy': 'collect_trace', 'target': None, 'next_measurements': ['rank_elapsed_ms']}

    # TODO 2: Decide the strategy based on rank_imbalance_ratio, overlap_ratio, collective, and payload_bytes.
    # strategy = ???
    # next_measurements = ???
    raise NotImplementedError


def recommend_comm_followup(summary: Dict[str, Any], mitigation: Dict[str, Any]) -> Dict[str, Any]:
    """
    Form an accept / tune / collect_more_evidence decision based on the hotspot severity.
    """
    priority = summary.get('priority')
    # TODO 3: Give a decision and reason for the three cases: no trace, relatively low exposed communication, and clearly high exposed communication.
    # decision = ???
    # reason = ???
    raise NotImplementedError

```


```python
def _comm_hotspot_fixture():
    """A simplified trace containing repeated all-reduce and high-traffic all-to-all."""
    return [
        {'collective': 'all_reduce', 'exposed_comm_ms': 8.0, 'payload_bytes': 1024, 'overlap_ratio': 0.60, 'rank_imbalance_ratio': 0.00},
        {'collective': 'all_reduce', 'exposed_comm_ms': 6.0, 'payload_bytes': 2048, 'overlap_ratio': 0.45, 'rank_imbalance_ratio': 0.05},
        {'collective': 'all_to_all', 'exposed_comm_ms': 20.0, 'payload_bytes': 65536, 'overlap_ratio': 0.60, 'rank_imbalance_ratio': 0.05},
        {'collective': 'broadcast', 'exposed_comm_ms': 5.0, 'payload_bytes': 512, 'overlap_ratio': 0.90, 'rank_imbalance_ratio': 0.00},
    ]

def _summary_with_priority(**priority):
    return {'by_collective': {priority['collective']: priority}, 'priority': priority, 'num_events': 1}

def test_collective_aggregation_and_priority():
    """Repeated collectives must be aggregated first, then the hotspot is selected by exposed communication time."""
    try:
        summary = summarize_comm_hotspots(_comm_hotspot_fixture())
        all_reduce = summary['by_collective']['all_reduce']
        assert all_reduce['count'] == 2
        assert all_reduce['sync_count'] == 2
        assert all_reduce['payload_bytes'] == 3072
        assert all_reduce['exposed_comm_ms'] == 14.0
        assert summary['priority']['collective'] == 'all_to_all'
        assert summary['priority']['exposed_comm_ms'] == 20.0
        exported = summarize_comm_hotspots([{
            'collective': 'all_reduce', 'sync_count': 3, 'total_comm_ms': 12.0,
            'exposed_comm_ms': 5.0, 'payload_bytes': 4096,
            'overlap_ratio': 7.0 / 12.0, 'rank_imbalance_ratio': 0.0,
        }])
        assert exported['priority']['sync_count'] == 3
        assert exported['priority']['total_comm_ms'] == 12.0
    except NotImplementedError:
        raise
    except (AttributeError, KeyError, NameError, TypeError, ValueError, AssertionError) as error:
        raise NotImplementedError('请先完成 TODO 1：按 collective 汇总热点证据。') from error

def test_mitigation_matches_hotspot_pattern():
    """Routing traffic, low overlap, and rank imbalance should lead to different actions."""
    try:
        routing = choose_comm_mitigation(summarize_comm_hotspots(_comm_hotspot_fixture()))
        assert routing['strategy'] == 'reduce_routing_traffic'

        exposed = _summary_with_priority(collective='all_reduce', exposed_comm_ms=16.0, payload_bytes=4096, overlap_ratio=0.10, rank_imbalance_ratio=0.00)
        assert choose_comm_mitigation(exposed)['strategy'] == 'increase_overlap_or_delay_sync'

        imbalanced = _summary_with_priority(collective='all_to_all', exposed_comm_ms=12.0, payload_bytes=8192, overlap_ratio=0.60, rank_imbalance_ratio=0.35)
        assert choose_comm_mitigation(imbalanced)['strategy'] == 'rebalance_ranks_or_experts'
    except NotImplementedError:
        raise
    except (AttributeError, KeyError, NameError, TypeError, ValueError, AssertionError) as error:
        raise NotImplementedError('请先完成 TODO 2：按热点模式选择缓解动作。') from error

def test_followup_decision():
    """The decision should distinguish three states: missing evidence, acceptable, and needs tuning."""
    try:
        empty = summarize_comm_hotspots([])
        assert recommend_comm_followup(empty, choose_comm_mitigation(empty))['decision'] == 'collect_more_evidence'

        low = _summary_with_priority(collective='broadcast', exposed_comm_ms=2.0, payload_bytes=512, overlap_ratio=0.90, rank_imbalance_ratio=0.00)
        assert recommend_comm_followup(low, choose_comm_mitigation(low))['decision'] == 'accept'

        high = summarize_comm_hotspots(_comm_hotspot_fixture())
        decision = recommend_comm_followup(high, choose_comm_mitigation(high))
        assert decision['decision'] == 'tune'
        assert 'dispatch_payload_bytes' in decision['next_measurements']
    except NotImplementedError:
        raise
    except (AttributeError, KeyError, NameError, TypeError, ValueError, AssertionError) as error:
        raise NotImplementedError('请先完成 TODO 3：形成下一轮复测决策。') from error

test_collective_aggregation_and_priority()
test_mitigation_matches_hotspot_pattern()
test_followup_decision()
print('✅ 通信热点归因、缓解动作与复测决策通过。')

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
def summarize_comm_hotspots(events: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate trace events by collective, and select the priority hotspot with the largest exposed communication time."""
    if not events:
        return {'by_collective': {}, 'priority': None, 'num_events': 0}

    by_collective: Dict[str, Dict[str, float]] = {}
    for event in events:
        collective = str(event['collective'])
        exposed_ms = float(event['exposed_comm_ms'])
        payload_bytes = int(event['payload_bytes'])
        overlap_ratio = float(event['overlap_ratio'])
        imbalance_value = event.get('rank_imbalance_ratio')
        imbalance_observed = bool(event.get('rank_imbalance_observed', imbalance_value is not None))
        imbalance_ratio = float(imbalance_value) if imbalance_observed else 0.0
        sync_count = int(event.get('sync_count', 1))
        total_comm_ms = float(event.get('total_comm_ms', exposed_ms))

        # TODO 1: Events of the same kind of collective must be merged first before comparing total exposed time.
        bucket = by_collective.setdefault(
            collective,
            {'count': 0, 'sync_count': 0, 'total_comm_ms': 0.0, 'exposed_comm_ms': 0.0, 'payload_bytes': 0, 'overlap_ratio': 1.0, 'rank_imbalance_ratio': 0.0, 'rank_imbalance_observed': False},
        )
        bucket['count'] += 1
        bucket['sync_count'] += sync_count
        bucket['total_comm_ms'] += total_comm_ms
        bucket['exposed_comm_ms'] += exposed_ms
        bucket['payload_bytes'] += payload_bytes
        bucket['overlap_ratio'] = min(bucket['overlap_ratio'], overlap_ratio)
        bucket['rank_imbalance_ratio'] = max(bucket['rank_imbalance_ratio'], imbalance_ratio)
        bucket['rank_imbalance_observed'] = bucket['rank_imbalance_observed'] or imbalance_observed

    priority_collective, priority_bucket = max(
        by_collective.items(), key=lambda item: item[1]['exposed_comm_ms']
    )
    priority = {'collective': priority_collective, **priority_bucket}
    return {'by_collective': by_collective, 'priority': priority, 'num_events': len(events)}


def choose_comm_mitigation(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Choose a mitigation action and next-round re-measurement metrics based on the pattern of the priority hotspot."""
    priority = summary.get('priority')
    if priority is None:
        return {'strategy': 'collect_trace', 'target': None, 'next_measurements': ['rank_elapsed_ms', 'payload_bytes']}

    collective = priority['collective']
    if priority.get('rank_imbalance_observed', True) and priority['rank_imbalance_ratio'] > 0.20:
        return {'strategy': 'rebalance_ranks_or_experts', 'target': collective, 'next_measurements': ['rank_elapsed_ms', 'expert_load_skew', 'cross_rank_token_ratio']}
    if priority['overlap_ratio'] < 0.30 and priority['exposed_comm_ms'] > 0:
        return {'strategy': 'increase_overlap_or_delay_sync', 'target': collective, 'next_measurements': ['exposed_comm_ms', 'overlap_ratio', 'step_time_ms']}
    if collective == 'all_to_all' and priority['payload_bytes'] > 0:
        return {'strategy': 'reduce_routing_traffic', 'target': collective, 'next_measurements': ['dispatch_payload_bytes', 'cross_rank_token_ratio', 'throughput_tokens_per_s']}
    return {'strategy': 'inspect_collective_payload_and_schedule', 'target': collective, 'next_measurements': ['payload_bytes', 'exposed_comm_ms', 'rank_elapsed_ms']}


def recommend_comm_followup(summary: Dict[str, Any], mitigation: Dict[str, Any]) -> Dict[str, Any]:
    """Form an accept / tune / collect_more_evidence decision based on the hotspot severity."""
    priority = summary.get('priority')
    if priority is None:
        return {'decision': 'collect_more_evidence', 'reason': '尚未采集到可比较的 collective trace。', 'next_measurements': mitigation['next_measurements']}
    if priority['exposed_comm_ms'] <= 5.0:
        return {'decision': 'accept', 'reason': '当前优先热点的暴露通信时间较低。', 'next_measurements': mitigation['next_measurements']}
    return {
        'decision': 'tune',
        'reason': f"{priority['collective']} 的暴露通信时间为 {priority['exposed_comm_ms']:.1f} ms。",
        'next_measurements': mitigation['next_measurements'],
    }

```

### Analysis

**TODO 1: Aggregate hotspot evidence by collective**

- The same kind of collective may appear several times in one step; first accumulate `sync_count`, exposed communication time, and payload, then compare hotspots.
- Keep the worst overlap ratio and the largest rank imbalance so that averages do not hide the worst path.

**TODO 2: Choose actions by hotspot pattern**

- rank imbalance points first to the split, expert capacity, or load balancing; low overlap points to synchronization timing and compute—communication overlap.
- For high-traffic all-to-all, check cross-rank tokens and routing traffic first, and record the corresponding re-measurement metrics.

**TODO 3: Form the next-round re-measurement decision**

- When there is no trace, collect evidence first; when exposed communication is relatively low, accept the current plan; when exposed communication is clearly high, enter tuning.
- The decision must include the next-round measurement items so that you can verify whether the action really reduced critical-path communication.

### Step 5: Optional multi-GPU re-measurement — communication and compute overlap

The CPU timeline explains how to compute overlap; this experiment further verifies whether an asynchronous collective really shortens the step time of the maximum rank. It uses synthetic matrix computation and a real NCCL `all_reduce`, and does not mean that a complete training framework already achieves the same overlap.

| Value of the CPU mechanism | Value of the GPU experiment | What still cannot be inferred |
| --- | --- | --- |
| Verify the calculation definition of overlap and exposed communication | Compare serial scheduling with asynchronous collective—compute scheduling | Real model buckets, dependencies, and framework scheduling gains |

#### 5.1 Environment and fixed workload

See the communication topic Quickstart for installation and the dual-GPU precheck. This unit fixes the communication payload, matrix computation size, and repeat protocol; the serial and overlap candidates only change the scheduling relationship.

```python
RUN_MODE = 'dry_run'  # Default dry_run; change to real_gpu after the dual-GPU profile precheck passes.
RUN_LABEL = 'default'  # Default default; for a formal re-measurement use a unique label and keep the historical JSON.
ENVIRONMENT_PROFILE = 'PAR-CUDA-MECHANISM'  # The dual-GPU mechanism environment shared with 47.
WORKLOAD_ID = 'par-overlap-allreduce-matmul'  # Paired experiment of serial and asynchronous All-Reduce—Matmul.
WORLD_SIZE = 2  # Number of NCCL ranks; the current mechanism experiment starts from two GPUs.
DTYPE = 'bfloat16'  # Keep the data type of the communication payload and the matrix computation the same.
PAYLOAD_ELEMENTS = 4 * 1024 * 1024  # Number of all-reduce elements per rank.
COMPUTE_DIM = 2048  # Dimension of the square matrix multiplication executed in parallel with communication.
WARMUP = 3  # Exclude the first initialization and kernel warmup.
REPEATS = 10  # Collect repeated steps; the result takes the average time of the maximum rank.
RESULT_PATH = f'benchmarks/results/48_communication_overlap_{RUN_LABEL}.json'  # The run label enters the file name to avoid overwriting historical results.
print({'run_mode': RUN_MODE, 'profile': ENVIRONMENT_PROFILE, 'world_size': WORLD_SIZE, 'payload_elements': PAYLOAD_ELEMENTS, 'compute_dim': COMPUTE_DIM, 'result': RESULT_PATH})

```

#### 5.2 Execute serial and overlap scheduling


```python
# Only change the scheduling relationship between collectives and compute; keep the rest of the workload unchanged.
if RUN_MODE == 'real_gpu':
    import subprocess
    command = [
        'torchrun', '--standalone', '--nproc_per_node', str(WORLD_SIZE),
        'tools/run_parallel_mechanism_benchmark.py', '--mode', 'comm_overlap',
        '--payload-elements', str(PAYLOAD_ELEMENTS), '--compute-dim', str(COMPUTE_DIM),
        '--dtype', DTYPE, '--warmup', str(WARMUP), '--repeats', str(REPEATS),
        '--run-label', RUN_LABEL, '--workload-id', WORKLOAD_ID,
        '--output', RESULT_PATH,
    ]
    subprocess.run(command, check=True)
else:
    print('dry_run：完成配置检查后，将 RUN_MODE 改为 real_gpu 再执行 5.2。')

```

#### 5.3 Read results


```python
import json
from pathlib import Path
result_path = Path(RESULT_PATH)
if result_path.exists():
    result = json.loads(result_path.read_text(encoding='utf-8'))
    required = {'workload', 'hardware', 'metrics', 'evidence_level', 'failure', 'decision'}
    missing = required - set(result)
    if missing:
        raise ValueError(f'结果 JSON 缺少字段：{sorted(missing)}')
    print(result)
else:
    print(f'尚无 overlap 结果：{RESULT_PATH}')

```

#### 5.4 Interpret evidence and form decisions

Serial and overlap use the same payload, computation size, dtype, and repeat protocol. Only when both median and P95 improve and no new long tail appears in the per-rank times can the scheduling be considered to have reduced exposed communication; synthetic matrix results cannot replace real training buckets or Serving timelines.

| Observation | Fields to read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run status | `failure`, `environment_profile` | Fill in after running | Keep the log on failure and do not form an overlap conclusion |
| Fixed identity | `rows[].collective`, `rows[].payload_bytes_per_rank` | Fill in after running | Must match the collective and payload definitions of 47 |
| Median gain | `median_max_rank_ms` and `comparison.saved_ms` of the serial/overlap rows | Fill in after running | Judge whether overlap shortens the critical path |
| Tail and rank difference | `p95_max_rank_ms` and `rank_mean_ms` of the two rows | Fill in after running | Continue scheduling and load investigation when P95 worsens or rank dispersion grows |
| Evidence exit | `comparison.overlap_gain_ratio`, `evidence_level`, `decision` | Fill in after running | This value is the paired scheduling gain and does not stand in for the exposed communication ratio of a real trace |
## Related Reading

After completing the judgments of collectives, wait time, and mitigation actions, you can continue using NCCL tools and distributed benchmarks to verify whether the hotspot really turns into a gain.

- [NCCL official repository](https://github.com/NVIDIA/nccl)
- [NCCL Tests official repository](https://github.com/NVIDIA/nccl-tests)
- [79. Distributed Parallel Benchmark](./79_Distributed_Parallel_Benchmark.md)
- [80. MoE Expert Parallel Benchmark](./80_MoE_Expert_Parallel_Benchmark.md)
