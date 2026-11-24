# 70. Serving Scheduler Benchmark | 推理服务调度基准
**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `inference optimization`, `inference serving`, `scheduling`, `benchmark comparison` | **Audience:** readers who understand request scheduling and serving metrics

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/70_Serving_Scheduler_Benchmark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---
## Section Guide

When short and long requests sit in the same queue, first-come first-served can make short requests wait a long time; raising business priority can instead shift the wait onto other requests. Comparing scheduling policies requires seeing at the same time who starts first, who finishes first, and whether the throughput of the whole request group changes.

Starting from a fixed request stream, the section first uses a CPU queue model to explain ordering and waiting, then compares first-come first-served and business priority as a pair on the same backend. Only by placing the gains of high-priority requests next to the long tail of low-priority requests can you judge whether this ordering change is worth adopting.

**Keywords:** `serving scheduler`, `TTFT`, `TPOT`, `throughput`, `fairness`, `utilization`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercise:** use [`BASE-CPU`](../guide.md#base-cpu) to run the queue simulation and the candidate judgment.
- **GPU measurement:** use the isolated vLLM environment declared in Step 5; see 5.1 for the model, request stream, and configuration.

## Prerequisite Reading

First understand request ordering, cache capacity, and the prefill/decode budget, and distinguish "whom to select", "whether admission is possible", and "how much work one round executes".

- [36. Decode Scheduling](./36_Decode_Scheduling.md)
- [37. KV Cache Lifecycle and Capacity Control](./37_KV_Cache_Lifecycle_and_Capacity_Control.md)
- [38. Prefill/Decode Scheduling](./38_Prefill_Decode_Scheduling.md)

---
## Step 1: Record the request stream, admission policy, and execution backend separately

A serving scheduler continuously processes the same state chain: a request enters pending after arrival, enters active after being selected into a batch, and enters completed when it finishes. The request selection policy decides who obtains execution eligibility first; the backend's continuous batching, preemption, block management, and execution kernels decide how this batch runs. The CPU model uses the end of the whole batch as the release boundary: the slowest request determines the batch window, and requests in the batch exit together when the window ends; continuous batching in a real backend can fill slots at round boundaries instead. Both the priority policy here and the backend experiment use the convention that a smaller value means higher priority.

| State or action | What happens | What it affects |
|:---|:---|:---|
| pending | The request has arrived and has not yet been admitted for execution | queue wait, queue length |
| Selection policy | FIFO, shortest, or priority selects requests from the ready queue | Completion order and fairness |
| active batch | At most batch_size requests share one service window | Batch duration, utilization, throughput |
| completed | After the batch ends, the request completes and is removed from the queue | E2E, completion count, and waiting in the next round |
| Policy comparison | Compare baseline and candidate on the same request stream | Whether to accept, keep tuning, or reject |

![Instance-level serving scheduling: request arrival, queueing, batch organization, and policy decisions](../public/02_PyTorch_Algorithms/70_serving_scheduler_scope.svg)

## Step 2: Verify admission invariants and backend execution evidence

The CPU model fixes the request stream and service costs, and checks that execution happens only after arrival, that each request completes exactly once, and that a batch never exceeds capacity. The real-backend comparison fixes the model, request stream, concurrency, generation parameters, and hardware, and changes only the declared scheduling policy; the configuration record and the first-token order are used together to judge whether the policy took effect. The client records submission, first-token, and completion times but does not directly observe the server's internal admission moment, so TTFT cannot be treated as pure queue waiting.

| Comparison object | Fixed conditions | Only change | Invariant that must hold |
|:---|:---|:---|:---|
| FIFO baseline | Request stream, single worker, service cost | FIFO, batch_size=1 | Each request completes exactly once |
| Policy comparison | Same request stream and batch limit | FIFO / shortest / priority | A request that has not arrived cannot be selected early |
| Batch comparison | Same request stream and selection policy | batch_size or batch_speedup | The batch does not exceed the limit; unselected requests stay in the queue |
| Arrival-pattern comparison | Same service cost and policy | arrival_ms | Only arrived requests can take part in the current round |


## Step 3: Separate queue waiting from first-token latency

Request arrival, admission for execution, receipt of the first token, and completion are four different events. Queue waiting ends at admission; time to first token (TTFT) also includes the time to produce and return the first token. The CPU model has only whole-batch service windows and no first-token event, so its waiting value cannot be treated as a real TTFT; the backend experiment uses the client-measured TTFT and the average time per output token (TPOT).

Higher throughput can still make some requests wait longer. Before adopting a candidate, first confirm that the same request stream was actually executed under different policies, then check completion, latency thresholds, and throughput. The fairness in the table below is only a teaching score constructed from the waiting spread and is not equivalent to a general fairness definition; complete resource records also do not mean the memory limit has been met.

| Metric | Unit | Definition and comparison condition |
|:---|:---|:---|
| `queue_wait_ms` | ms | The wait from arrival to admission in the CPU model; the legacy field `ttft_ms` is kept only as a compatibility alias with the same value |
| `makespan_ms` | ms | The observation window from the arrival of the first request to the completion of the last request, not an absolute completion instant |
| `throughput_tps` | token/s | Total output tokens divided by the observation window, judged together with request waiting |
| `utilization` | 0–1 | The share of the window during which the simulated worker is busy, not GPU SM utilization |
| `fairness` | 0–1 | The waiting spread divided by the average wait of at least 1 ms, then 1 minus that ratio, clipped to non-negative; used only in this exercise |
| `completed_count` | requests | Equal to the number of input requests, with every completed ID checked item by item for duplicates or loss |

![Scheduling candidate: from request evidence to adoption status](../public/02_PyTorch_Algorithms/70_serving_metrics_decision.svg)

## Step 4: Implement the CPU scheduling mechanism and decision

The problem area first uses the queue-advance model to explain state changes, focusing on whether the request streams are comparable, whether the request completion list is complete, and whether the scheduling candidate can satisfy the latency, completion-rate, and fairness thresholds at the same time.

| Task and purpose | Given conditions | Completion criterion | Test verification |
|:---|:---|:---|:---|
| TODO 1: Verify the scheduling comparison contract | Request stream, model, backend, and the single scheduling change | The fixed conditions match and only the policy changes | Request-set mismatch, multi-variable change, and backend difference |
| TODO 2: Build trace evidence | Request and completion IDs, run status, and service metrics | The request lists on both sides match, each request completes exactly once, and the key metrics are complete | Duplicate completions, lost requests, and trace gaps |
| TODO 3: Form the adoption status | TTFT, TPOT, throughput, completion rate, fairness, and resource records | Adopt only when user experience and service capability both pass | `accept`, `tune`, `reject` |


```python
from typing import Dict, List
```


```python
# Queue selection, state advancement, and metric aggregation form the mechanism base; the TODOs focus on pairing, trace, and adoption status.
# The CPU model explains the invariants; the real serving gains come from the backend comparison in Step 5.

def select_next_batch(queue: List[Dict[str, float]], policy: str, batch_size: int) -> tuple[list[Dict[str, float]], list[Dict[str, float]]]:
    """Select an active batch that does not exceed the limit from the arrived pending queue.

    ``shortest`` sorts by ``service_ms``, ``priority`` prefers a smaller priority,
    and ``fifo`` keeps arrival and input order. The return values are this round's
    active batch and the remaining pending queue, respectively.
    """
    if policy not in {'fifo', 'shortest', 'priority'}:
        raise ValueError('policy 只能是 fifo、shortest 或 priority')
    if batch_size < 1:
        raise ValueError('batch_size 必须 >= 1')
    if policy == 'shortest':
        ordered = sorted(queue, key=lambda item: (item['service_ms'], item['_index']))
    elif policy == 'priority':
        ordered = sorted(queue, key=lambda item: (item.get('priority', 0.0), item['arrival_ms'], item['_index']))
    else:
        ordered = list(queue)
    return ordered[:batch_size], ordered[batch_size:]

# Mechanism: advance request states, batching, and completion times.
def simulate_serving_scheduler(requests: List[Dict[str, float]], policy: str = 'fifo', batch_size: int = 1, batch_speedup: float = 1.0) -> Dict[str, object]:
    """Advance the pending, active, and completed states with a single-worker CPU model.

    A request can be selected only after it arrives; each round selects at most
    ``batch_size`` requests. The slowest request in the batch determines the service
    window, and ``batch_speedup`` represents the batching benefit in the teaching
    model; ``queue_wait_ms`` is the queue wait from arrival to admission, and
    ``batch_trace`` records each active window.
    """
    if policy not in {'fifo', 'shortest', 'priority'}:
        raise ValueError('policy 只能是 fifo、shortest 或 priority')
    if batch_size < 1 or batch_speedup <= 0:
        raise ValueError('batch_size 必须 >= 1，batch_speedup 必须 > 0')
    if not isinstance(requests, list):
        raise TypeError('requests 必须是 list[dict]')
    if not requests:
        return {'request_count': 0, 'completed_count': 0, 'makespan_ms': 0.0, 'throughput_tps': 0.0, 'utilization': 0.0, 'fairness': 1.0, 'requests': []}
    pending = []
    seen_ids = set()
    for index, item in enumerate(requests):
        request_id = item.get('request_id', f'request-{index}')
        if not isinstance(request_id, str) or not request_id or request_id in seen_ids:
            raise ValueError('request_id 必须是唯一的非空字符串')
        seen_ids.add(request_id)
        arrival = float(item.get('arrival_ms', 0.0))
        service = float(item.get('service_ms', 0.0))
        tokens = int(item.get('output_tokens', 0))
        if arrival < 0 or service <= 0 or tokens < 0:
            raise ValueError('arrival_ms >= 0，service_ms > 0，output_tokens >= 0')
        pending.append({**item, 'request_id': request_id, '_index': index, 'arrival_ms': arrival, 'service_ms': service, 'output_tokens': tokens})
    pending.sort(key=lambda item: (item['arrival_ms'], item['_index']))
    queue, completed, batch_trace, cursor = [], [], [], 0
    now = busy = 0.0
    while cursor < len(pending) or queue:
        if not queue and cursor < len(pending):
            now = max(now, pending[cursor]['arrival_ms'])
        while cursor < len(pending) and pending[cursor]['arrival_ms'] <= now:
            queue.append(pending[cursor]); cursor += 1
        batch, queue = select_next_batch(queue, policy, batch_size)
        start = now
        duration = max(item['service_ms'] for item in batch) / batch_speedup
        batch_trace.append({'start_ms': round(start, 4), 'duration_ms': round(duration, 4), 'request_ids': [item.get('request_id', f"request-{item['_index']}") for item in batch]})
        now += duration; busy += duration
        for item in batch:
            completed.append({
                'request_id': item.get('request_id', f"request-{item['_index']}"),
                'arrival_ms': item['arrival_ms'],
                'admitted_ms': start,
                'finished_ms': now,
                'queue_wait_ms': round(start - item['arrival_ms'], 4),
                # Alias compatible with the old example; not a measured first-token value.
                'ttft_ms': round(start - item['arrival_ms'], 4),
                'e2e_ms': round(now - item['arrival_ms'], 4),
                'output_tokens': item['output_tokens'],
            })
    makespan = now - min(item['arrival_ms'] for item in pending)
    waits = [item['queue_wait_ms'] for item in completed]
    mean_wait = sum(waits) / len(waits) if waits else 0.0
    spread = (max(waits) - min(waits)) if waits else 0.0
    fairness = max(0.0, 1.0 - spread / max(mean_wait, 1.0))
    total_tokens = sum(item['output_tokens'] for item in completed)
    avg_queue_wait_ms = sum(item['queue_wait_ms'] for item in completed) / len(completed) if completed else 0.0
    return {
        'request_count': len(pending), 'completed_count': len(completed),
        'makespan_ms': round(makespan, 4),
        'throughput_tps': round(total_tokens / (makespan / 1000.0), 4) if makespan else 0.0,
        'utilization': round(busy / makespan, 4) if makespan else 0.0,
        'avg_queue_wait_ms': round(avg_queue_wait_ms, 4),
        'fairness': round(fairness, 4), 'batch_trace': batch_trace, 'requests': completed,
    }

# Helper function: aggregate scheduling run results
def summarize_serving_scheduler_runs(runs: List[Dict[str, float]]) -> Dict[str, object]:
    """Aggregate scheduling run results under the same request stream and batch configuration."""
    if not isinstance(runs, list):
        raise TypeError('runs 必须是 list[dict]')
    required = {'name', 'ttft_ms', 'throughput_tps'}
    for index, item in enumerate(runs):
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError(f'第 {index} 条 run 必须包含 {sorted(required)}')
    run_count = len(runs)
    avg_throughput_tps = sum(item['throughput_tps'] for item in runs) / run_count if run_count else 0.0
    best = min(runs, key=lambda item: item['ttft_ms']) if runs else None
    return {'run_count': run_count, 'best_latency_run': best.get('name', 'run') if best else None, 'avg_throughput_tps': avg_throughput_tps}

# Helper function: compare baseline and candidate
def compare_scheduler_to_baseline(baseline: Dict[str, float], candidate: Dict[str, float]) -> Dict[str, float]:
    """Compute the latency, throughput, fairness, and utilization changes of candidate relative to baseline."""
    required = {'ttft_ms', 'tpot_ms', 'throughput_tps', 'fairness', 'utilization'}
    for name, item in (('baseline', baseline), ('candidate', candidate)):
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError(f'{name} 必须包含 {sorted(required)}')
    delta_specs = [
        ('ttft_ms', 'ttft_delta_ms'),
        ('tpot_ms', 'tpot_delta_ms'),
        ('throughput_tps', 'throughput_gain_tps'),
        ('fairness', 'fairness_delta'),
        ('utilization', 'utilization_delta'),
    ]
    comparison = {
        output_key: round(candidate[source_key] - baseline[source_key], 4)
        for source_key, output_key in delta_specs
    }
    return comparison

def validate_scheduler_contract(baseline, candidate):
    """Check whether the request stream, model, backend, and measurement process are consistent."""
    fixed_fields = ('model_id', 'revision', 'backend', 'request_stream_id', 'measurement_key')
    mismatches = [field for field in fixed_fields
                  if baseline.get(field) in (None, '') or candidate.get(field) in (None, '')
                  or baseline.get(field) != candidate.get(field)]
    # TODO 1: Only when the fixed conditions match and the scheduling policy actually changes may the policy gain be explained.
    # fixed_ok: the fixed fields have no differences.
    # changed_once: the policy on both sides is non-empty and different.
    raise NotImplementedError('TODO 1：请核对调度对照契约')


def build_scheduler_trace_evidence(baseline, candidate):
    """Check the pairing contract, the request-completion invariants, and the key service metrics."""
    contract = validate_scheduler_contract(baseline, candidate)
    request_ids = list(candidate.get('request_ids', []))
    completed_ids = list(candidate.get('completed_ids', []))
    required_metrics = ('ttft_p95_ms', 'tpot_p95_ms', 'throughput_tps', 'completion_rate', 'fairness', 'peak_memory_gb')
    missing = [field for field in required_metrics if candidate.get(field) is None]
    # TODO 2: Contract mismatch, duplicates, or a known loss are hard failures; an uncollected trace and metrics are missing evidence.
    # trace_complete: non-empty request and completion lists have been collected; check completion uniqueness on both sides and the shared request stream separately.
    raise NotImplementedError('TODO 2：请建立调度轨迹证据')


def decide_scheduler_candidate(evidence, max_ttft_p95_ms, max_tpot_p95_ms, min_throughput_gain, min_completion_rate, min_fairness):
    """Form the adoption status from failures, missing evidence, user experience, and service capability."""
    # TODO 3: hard failure -> reject; missing evidence or some threshold not passed -> tune; all passed -> accept.
    # latency_ok: both the TTFT and TPOT P95 are within bounds.
    # service_ok: throughput gain, completion rate, and fairness all pass; handle hard failures and missing evidence first, then compare values.
    raise NotImplementedError('TODO 3：请形成调度候选状态')


def recommend_serving_scheduler_run(
    baseline: Dict[str, float], candidate: Dict[str, float], min_throughput_gain: float, min_fairness: float
) -> Dict[str, object]:
    """Choose a scheduler action from latency, throughput, utilization and fairness.

    min_throughput_gain is candidate minus baseline token/s; min_fairness is an
    absolute candidate fairness floor. Accept requires all user-facing metrics
    to pass, while tune retains a candidate with partial capacity improvement.
    """
    if min_throughput_gain < 0:
        raise ValueError('min_throughput_gain 不能为负数')
    if not 0 <= min_fairness <= 1:
        raise ValueError('min_fairness 必须位于 [0, 1]')
    comparison = compare_scheduler_to_baseline(baseline, candidate)
    throughput_ok = comparison['throughput_gain_tps'] >= min_throughput_gain
    fairness_ok = candidate['fairness'] >= min_fairness
    latency_ok = comparison['ttft_delta_ms'] < 0 and comparison['tpot_delta_ms'] <= 0
    # Decision: interactive latency, service capability, and fairness are judged together.
    if latency_ok and throughput_ok and fairness_ok:
        return {'decision': 'accept', 'reason': '延迟、吞吐和公平性都达标，适合进入真实 serving 验证', 'next_action': 'promote_to_serving_rollout'}
    if comparison['throughput_gain_tps'] >= 0 and comparison['utilization_delta'] >= 0:
        return {'decision': 'tune', 'reason': '吞吐和利用率已有改善，但公平性或延迟边界还不够稳', 'next_action': 'refine_queue_rules_or_worker_split'}
    return {'decision': 'reject', 'reason': 'candidate 没有形成可信的 serving 调度收益', 'next_action': 'fallback_to_scheduler_audit'}
```

## Test

First check the relationship between CPU states and time, then check the pairing conditions, the completion list, and the decision.


```python
# Test your implementation
# Test goal: separately verify queue state transitions, run aggregation, baseline comparison, and the accept/tune/reject decision.
# These assertions check the mechanism contract and the metric direction, and do not treat CPU teaching times as real GPU serving performance.
REQUESTS = [
    {'request_id': 'r1', 'arrival_ms': 0, 'service_ms': 10, 'output_tokens': 20, 'priority': 5},
    {'request_id': 'r2', 'arrival_ms': 0, 'service_ms': 2, 'output_tokens': 20, 'priority': 0},
    {'request_id': 'r3', 'arrival_ms': 1, 'service_ms': 3, 'output_tokens': 20, 'priority': 2},
]

BASELINE = {
    'name': 'fifo',
    'ttft_ms': 220,
    'tpot_ms': 42,
    'throughput_tps': 180,
    'fairness': 0.78,
    'utilization': 0.70,
}

CANDIDATE = {
    'name': 'priority_scheduler',
    'ttft_ms': 180,
    'tpot_ms': 36,
    'throughput_tps': 205,
    'fairness': 0.81,
    'utilization': 0.79,
}


def _assert_value_error(callable_, message):
    """Assert that the call raises ValueError."""
    try:
        callable_()
    except ValueError:
        return
    raise AssertionError(message)


def test_serving_simulation_contract():
    """Verify the contract among single completion, waiting time, and aggregate metrics."""
    simulation = simulate_serving_scheduler(REQUESTS, policy='fifo', batch_size=1)
    assert simulation['request_count'] == 3
    assert simulation['completed_count'] == 3
    assert simulation['makespan_ms'] == 15.0
    assert simulation['throughput_tps'] == 4000.0
    assert simulation['utilization'] == 1.0
    assert simulation['avg_queue_wait_ms'] == round((0.0 + 10.0 + 11.0) / 3, 4)
    assert simulation['requests'][0]['queue_wait_ms'] == 0.0
    for row in simulation['requests']:
        assert row['arrival_ms'] <= row['admitted_ms'] <= row['finished_ms']
        assert row['queue_wait_ms'] == round(row['admitted_ms'] - row['arrival_ms'], 4)
    shifted = [{**row, 'arrival_ms': row['arrival_ms'] + 100} for row in REQUESTS]
    assert simulate_serving_scheduler(shifted)['makespan_ms'] == simulation['makespan_ms']
    _assert_value_error(lambda: simulate_serving_scheduler([REQUESTS[0], REQUESTS[0]]), '重复请求编号应拒绝')
    for row in simulation['requests']:
        assert row['arrival_ms'] <= row['admitted_ms'] <= row['finished_ms']
        assert row['queue_wait_ms'] == round(row['admitted_ms'] - row['arrival_ms'], 4)
    shifted = [{**row, 'arrival_ms': row['arrival_ms'] + 100} for row in REQUESTS]
    assert simulate_serving_scheduler(shifted)['makespan_ms'] == simulation['makespan_ms']
    _assert_value_error(lambda: simulate_serving_scheduler([REQUESTS[0], REQUESTS[0]]), '重复请求编号应拒绝')
    assert simulation['requests'][1]['ttft_ms'] == 10.0
    assert [trace['request_ids'] for trace in simulation['batch_trace']] == [['r1'], ['r2'], ['r3']]
    assert 0.0 <= simulation['fairness'] <= 1.0


def test_policy_batching_and_input_guards():
    """Verify FIFO/shortest, batch boundaries, empty input, and invalid configuration."""
    shortest = simulate_serving_scheduler(REQUESTS, policy='shortest', batch_size=1)
    assert shortest['requests'][0]['request_id'] == 'r2'
    assert shortest['requests'][-1]['request_id'] == 'r1'
    priority = simulate_serving_scheduler(REQUESTS, policy='priority', batch_size=1)
    assert priority['requests'][0]['request_id'] == 'r2'
    assert priority['batch_trace'][0]['request_ids'] == ['r2']
    batched = simulate_serving_scheduler(REQUESTS, policy='fifo', batch_size=2, batch_speedup=1.0)
    assert batched['completed_count'] == len(REQUESTS)
    assert batched['makespan_ms'] == 13.0
    assert batched['makespan_ms'] < 15.0
    empty = simulate_serving_scheduler([])
    assert empty['request_count'] == 0 and empty['completed_count'] == 0
    _assert_value_error(lambda: simulate_serving_scheduler(REQUESTS, policy='unknown'), '非法调度策略应明确拒绝！')
    for invalid in ({'batch_size': 0}, {'batch_speedup': 0.0}):
        _assert_value_error(lambda invalid=invalid: simulate_serving_scheduler(REQUESTS, **invalid), '非法 batch 参数应明确拒绝！')


def test_result_summary_contract():
    """Verify run aggregation and the lowest-TTFT selection for the same workload."""
    summary = summarize_serving_scheduler_runs([BASELINE, CANDIDATE])
    assert summary['run_count'] == 2
    assert summary['best_latency_run'] == 'priority_scheduler'
    assert summary['avg_throughput_tps'] == 192.5
    assert summarize_serving_scheduler_runs([]) == {
        'run_count': 0,
        'best_latency_run': None,
        'avg_throughput_tps': 0.0,
    }


def test_baseline_comparison_contract():
    """Verify the direction of the candidate-baseline deltas and the metric interpretation."""
    comparison = compare_scheduler_to_baseline(BASELINE, CANDIDATE)
    assert comparison['ttft_delta_ms'] == -40
    assert comparison['tpot_delta_ms'] == -6
    assert comparison['throughput_gain_tps'] == 25
    assert comparison['fairness_delta'] == 0.03
    assert comparison['utilization_delta'] == 0.09
    assert comparison['throughput_gain_tps'] > 0
    assert comparison['fairness_delta'] > 0


def test_decision_policy_contract():
    """Verify the three decisions: all thresholds met, partial improvement, and no gain."""
    decision = recommend_serving_scheduler_run(
        BASELINE,
        CANDIDATE,
        min_throughput_gain=20,
        min_fairness=0.8,
    )
    assert decision['decision'] == 'accept'
    assert decision['next_action'] == 'promote_to_serving_rollout'

    weak_candidate = {
        'name': 'aggressive_batching',
        'ttft_ms': 195,
        'tpot_ms': 38,
        'throughput_tps': 202,
        'fairness': 0.76,
        'utilization': 0.82,
    }
    weak_decision = recommend_serving_scheduler_run(
        BASELINE,
        weak_candidate,
        min_throughput_gain=20,
        min_fairness=0.8,
    )
    assert weak_decision['decision'] == 'tune'

    bad_candidate = {
        'name': 'overfit_scheduler',
        'ttft_ms': 260,
        'tpot_ms': 48,
        'throughput_tps': 170,
        'fairness': 0.60,
        'utilization': 0.66,
    }
    bad_decision = recommend_serving_scheduler_run(
        BASELINE,
        bad_candidate,
        min_throughput_gain=20,
        min_fairness=0.8,
    )
    assert bad_decision['decision'] == 'reject'


def _scheduler_project_record(policy, throughput_tps, ttft_p95_ms, tpot_p95_ms, fairness):
    """Construct a scheduling project record for the same request stream."""
    request_ids = ['r1', 'r2', 'r3']
    return {'model_id': 'target', 'revision': 'commit', 'backend': 'vllm',
            'request_stream_id': 'mixed-v1', 'measurement_key': 'warm2-repeat5',
            'scheduler_policy': policy, 'request_ids': request_ids, 'completed_ids': list(request_ids),
            'ttft_p95_ms': ttft_p95_ms, 'tpot_p95_ms': tpot_p95_ms,
            'throughput_tps': throughput_tps, 'completion_rate': 1.0,
            'fairness': fairness, 'peak_memory_gb': 7.0, 'failure': None}


def test_scheduler_project_contract_and_trace():
    """Verify the scheduling contract, the completion trace, and the adoption thresholds."""
    baseline = _scheduler_project_record('fifo', 180.0, 220.0, 42.0, 0.78)
    candidate = _scheduler_project_record('priority', 205.0, 180.0, 36.0, 0.82)
    assert validate_scheduler_contract(baseline, candidate)['contract_ok']
    assert not validate_scheduler_contract(baseline, {**candidate, 'backend': 'other'})['contract_ok']
    evidence = build_scheduler_trace_evidence(baseline, candidate)
    assert evidence['hard_failures'] == [] and evidence['missing_evidence'] == []
    assert decide_scheduler_candidate(evidence, 200.0, 40.0, 20.0, 1.0, 0.8)['decision'] == 'accept'
    broken = build_scheduler_trace_evidence(baseline, {**candidate, 'completed_ids': ['r1', 'r1', 'r3']})
    assert decide_scheduler_candidate(broken, 200.0, 40.0, 20.0, 1.0, 0.8)['decision'] == 'reject'
    missing = build_scheduler_trace_evidence(baseline, {**candidate, 'ttft_p95_ms': None, 'throughput_tps': None})
    assert decide_scheduler_candidate(missing, 200.0, 40.0, 20.0, 1.0, 0.8)['decision'] == 'tune'
    empty = build_scheduler_trace_evidence(baseline, {**candidate, 'request_ids': [], 'completed_ids': []})
    assert decide_scheduler_candidate(empty, 200.0, 40.0, 20.0, 1.0, 0.8)['decision'] != 'accept'
    no_model = dict(candidate)
    no_model.pop('model_id')
    no_model_baseline = dict(baseline)
    no_model_baseline.pop('model_id')
    assert not validate_scheduler_contract(no_model_baseline, no_model)['contract_ok']


def test_serving_scheduler_benchmark_template():
    """Run all CPU scheduling tests in this section."""
    test_serving_simulation_contract()
    test_policy_batching_and_input_guards()
    test_result_summary_contract()
    test_baseline_comparison_contract()
    test_decision_policy_contract()
    test_scheduler_project_contract_and_trace()
    print('测试通过：调度对照契约、请求轨迹与采用状态均通过。')


test_serving_scheduler_benchmark_template()
```

---

🛑 **STOP HERE**

Please finish the exercises and run the tests before looking at the reference code and analysis.

## Reference Code and Analysis

### Code

```python
from typing import Dict, List
def select_next_batch(queue: List[Dict[str, float]], policy: str, batch_size: int) -> tuple[list[Dict[str, float]], list[Dict[str, float]]]:
    """Select an active batch that does not exceed the limit from the arrived pending queue.

    ``shortest`` sorts by ``service_ms``, ``priority`` prefers a smaller priority,
    and ``fifo`` keeps arrival and input order. The return values are this round's
    active batch and the remaining pending queue, respectively.
    """
    if policy not in {'fifo', 'shortest', 'priority'}:
        raise ValueError('policy 只能是 fifo、shortest 或 priority')
    if batch_size < 1:
        raise ValueError('batch_size 必须 >= 1')
    # Mechanism: split the batch after a stable sort; the remaining requests keep waiting.
    if policy == 'shortest':
        ordered = sorted(queue, key=lambda item: (item['service_ms'], item['_index']))
    elif policy == 'priority':
        ordered = sorted(queue, key=lambda item: (item.get('priority', 0.0), item['arrival_ms'], item['_index']))
    else:
        ordered = list(queue)
    return ordered[:batch_size], ordered[batch_size:]

# Mechanism: advance request states, batching, and completion times.
def simulate_serving_scheduler(requests: List[Dict[str, float]], policy: str = 'fifo', batch_size: int = 1, batch_speedup: float = 1.0) -> Dict[str, object]:
    """Advance the pending, active, and completed states with a single-worker CPU model.

    A request can be selected only after it arrives; each round selects at most
    ``batch_size`` requests. The slowest request in the batch determines the service
    window, and ``batch_speedup`` represents the batching benefit in the teaching
    model; ``queue_wait_ms`` is the queue wait from arrival to admission, and
    ``batch_trace`` records each active window.
    """
    if policy not in {'fifo', 'shortest', 'priority'}:
        raise ValueError('policy 只能是 fifo、shortest 或 priority')
    if batch_size < 1 or batch_speedup <= 0:
        raise ValueError('batch_size 必须 >= 1，batch_speedup 必须 > 0')
    if not isinstance(requests, list):
        raise TypeError('requests 必须是 list[dict]')
    if not requests:
        return {'request_count': 0, 'completed_count': 0, 'makespan_ms': 0.0, 'throughput_tps': 0.0, 'utilization': 0.0, 'fairness': 1.0, 'requests': []}
    pending = []
    seen_ids = set()
    for index, item in enumerate(requests):
        request_id = item.get('request_id', f'request-{index}')
        if not isinstance(request_id, str) or not request_id or request_id in seen_ids:
            raise ValueError('request_id 必须是唯一的非空字符串')
        seen_ids.add(request_id)
        arrival = float(item.get('arrival_ms', 0.0))
        service = float(item.get('service_ms', 0.0))
        tokens = int(item.get('output_tokens', 0))
        if arrival < 0 or service <= 0 or tokens < 0:
            raise ValueError('arrival_ms >= 0，service_ms > 0，output_tokens >= 0')
        pending.append({**item, 'request_id': request_id, '_index': index, 'arrival_ms': arrival, 'service_ms': service, 'output_tokens': tokens})
    pending.sort(key=lambda item: (item['arrival_ms'], item['_index']))
    queue, completed, batch_trace, cursor = [], [], [], 0
    now = busy = 0.0
    while cursor < len(pending) or queue:
        if not queue and cursor < len(pending):
            now = max(now, pending[cursor]['arrival_ms'])
        while cursor < len(pending) and pending[cursor]['arrival_ms'] <= now:
            queue.append(pending[cursor]); cursor += 1
        batch, queue = select_next_batch(queue, policy, batch_size)
        start = now
        # Mechanism: the service window of the same active batch is determined by the slowest request.
        duration = max(item['service_ms'] for item in batch) / batch_speedup
        batch_trace.append({'start_ms': round(start, 4), 'duration_ms': round(duration, 4), 'request_ids': [item.get('request_id', f"request-{item['_index']}") for item in batch]})
        now += duration; busy += duration
        for item in batch:
            completed.append({
                'request_id': item.get('request_id', f"request-{item['_index']}"),
                'arrival_ms': item['arrival_ms'],
                'admitted_ms': start,
                'finished_ms': now,
                'queue_wait_ms': round(start - item['arrival_ms'], 4),
                # Alias compatible with the old example; not a measured first-token value.
                'ttft_ms': round(start - item['arrival_ms'], 4),
                'e2e_ms': round(now - item['arrival_ms'], 4),
                'output_tokens': item['output_tokens'],
            })
    makespan = now - min(item['arrival_ms'] for item in pending)
    waits = [item['queue_wait_ms'] for item in completed]
    mean_wait = sum(waits) / len(waits) if waits else 0.0
    spread = (max(waits) - min(waits)) if waits else 0.0
    fairness = max(0.0, 1.0 - spread / max(mean_wait, 1.0))
    total_tokens = sum(item['output_tokens'] for item in completed)
    avg_queue_wait_ms = sum(item['queue_wait_ms'] for item in completed) / len(completed) if completed else 0.0
    return {
        'request_count': len(pending), 'completed_count': len(completed),
        'makespan_ms': round(makespan, 4),
        'throughput_tps': round(total_tokens / (makespan / 1000.0), 4) if makespan else 0.0,
        'utilization': round(busy / makespan, 4) if makespan else 0.0,
        'avg_queue_wait_ms': round(avg_queue_wait_ms, 4),
        'fairness': round(fairness, 4), 'batch_trace': batch_trace, 'requests': completed,
    }

# Helper function: aggregate scheduling run results
def summarize_serving_scheduler_runs(runs: List[Dict[str, float]]) -> Dict[str, object]:
    """Aggregate scheduling run results under the same request stream and batch configuration."""
    if not isinstance(runs, list):
        raise TypeError('runs 必须是 list[dict]')
    required = {'name', 'ttft_ms', 'throughput_tps'}
    for index, item in enumerate(runs):
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError(f'第 {index} 条 run 必须包含 {sorted(required)}')
    run_count = len(runs)
    avg_throughput_tps = sum(item['throughput_tps'] for item in runs) / run_count if run_count else 0.0
    best = min(runs, key=lambda item: item['ttft_ms']) if runs else None
    return {'run_count': run_count, 'best_latency_run': best.get('name', 'run') if best else None, 'avg_throughput_tps': avg_throughput_tps}

# Helper function: compare baseline and candidate
def compare_scheduler_to_baseline(baseline: Dict[str, float], candidate: Dict[str, float]) -> Dict[str, float]:
    """Compute the latency, throughput, fairness, and utilization changes of candidate relative to baseline."""
    required = {'ttft_ms', 'tpot_ms', 'throughput_tps', 'fairness', 'utilization'}
    for name, item in (('baseline', baseline), ('candidate', candidate)):
        if not isinstance(item, dict) or not required.issubset(item):
            raise ValueError(f'{name} 必须包含 {sorted(required)}')
    delta_specs = [
        ('ttft_ms', 'ttft_delta_ms'),
        ('tpot_ms', 'tpot_delta_ms'),
        ('throughput_tps', 'throughput_gain_tps'),
        ('fairness', 'fairness_delta'),
        ('utilization', 'utilization_delta'),
    ]
    comparison = {
        output_key: round(candidate[source_key] - baseline[source_key], 4)
        for source_key, output_key in delta_specs
    }
    return comparison

def validate_scheduler_contract(baseline, candidate):
    """Check whether the request stream, model, backend, and measurement process are consistent."""
    fixed_fields = ('model_id', 'revision', 'backend', 'request_stream_id', 'measurement_key')
    mismatches = [field for field in fixed_fields
                  if baseline.get(field) in (None, '') or candidate.get(field) in (None, '')
                  or baseline.get(field) != candidate.get(field)]
    # TODO 1: The fixed conditions match, and the only declared change is the scheduling policy.
    fixed_ok = not mismatches
    changed_once = (bool(baseline.get('scheduler_policy')) and bool(candidate.get('scheduler_policy'))
                    and baseline['scheduler_policy'] != candidate['scheduler_policy'])
    issues = list(mismatches) + ([] if changed_once else ['scheduler_policy'])
    return {'contract_ok': fixed_ok and changed_once, 'issues': issues}


def build_scheduler_trace_evidence(baseline, candidate):
    """Check the pairing contract, the request-completion invariants, and the key service metrics."""
    contract = validate_scheduler_contract(baseline, candidate)
    request_ids = list(candidate.get('request_ids', []))
    completed_ids = list(candidate.get('completed_ids', []))
    required_metrics = ('ttft_p95_ms', 'tpot_p95_ms', 'throughput_tps', 'completion_rate', 'fairness', 'peak_memory_gb')
    missing = [f'{name}.{field}' for name, record in (('baseline', baseline), ('candidate', candidate))
               for field in required_metrics if record.get(field) is None]
    # TODO 2: Every request must complete exactly once; a trace gap cannot masquerade as a performance gain.
    trace_complete = bool(request_ids) and bool(completed_ids)
    hard_failures = list(contract['issues'])
    if baseline.get('failure'):
        hard_failures.append('baseline')
    if candidate.get('failure'):
        hard_failures.append('candidate')
    for name, record in (('baseline', baseline), ('candidate', candidate)):
        expected = list(record.get('request_ids', []))
        actual = list(record.get('completed_ids', []))
        if expected and len(expected) != len(set(expected)):
            hard_failures.append(f'{name}.duplicate_request_ids')
        if actual and (len(actual) != len(set(actual)) or (expected and set(actual) != set(expected))):
            hard_failures.append(f'{name}.invalid_completed_ids')
        if not expected or not actual:
            missing.append(f'{name}.request_trace')
    if baseline.get('request_ids') != candidate.get('request_ids'):
        hard_failures.append('request_ids')
    throughput_gain = (candidate['throughput_tps'] - baseline['throughput_tps']
                       if candidate.get('throughput_tps') is not None
                       and baseline.get('throughput_tps') is not None else None)
    missing_evidence = list(missing) + ([] if trace_complete else ['request_trace'])
    return {'hard_failures': hard_failures, 'missing_evidence': missing_evidence,
            'ttft_p95_ms': candidate.get('ttft_p95_ms'), 'tpot_p95_ms': candidate.get('tpot_p95_ms'),
            'throughput_gain': throughput_gain,
            'completion_rate': candidate.get('completion_rate'), 'fairness': candidate.get('fairness')}


def decide_scheduler_candidate(evidence, max_ttft_p95_ms, max_tpot_p95_ms, min_throughput_gain, min_completion_rate, min_fairness):
    """Form the adoption status from failures, missing evidence, user experience, and service capability."""
    # TODO 3: Interactive latency and service capability must both pass.
    if evidence['hard_failures']:
        return {'decision': 'reject', 'next_action': 'repair_contract_or_backend'}
    if evidence['missing_evidence']:
        return {'decision': 'tune', 'next_action': 'collect_request_trace'}
    latency_ok = evidence['ttft_p95_ms'] <= max_ttft_p95_ms and evidence['tpot_p95_ms'] <= max_tpot_p95_ms
    service_ok = (evidence['throughput_gain'] >= min_throughput_gain
                  and evidence['completion_rate'] >= min_completion_rate
                  and evidence['fairness'] >= min_fairness)
    if latency_ok and service_ok:
        return {'decision': 'accept', 'next_action': 'promote_to_deployment_comparison'}
    return {'decision': 'tune', 'next_action': 'adjust_queue_or_batch_policy'}


def recommend_serving_scheduler_run(
    baseline: Dict[str, float], candidate: Dict[str, float], min_throughput_gain: float, min_fairness: float
) -> Dict[str, object]:
    """Give a teaching decision against the latency, throughput, and fairness thresholds."""
    if min_throughput_gain < 0:
        raise ValueError('min_throughput_gain 不能为负数')
    if not 0 <= min_fairness <= 1:
        raise ValueError('min_fairness 必须位于 [0, 1]')
    comparison = compare_scheduler_to_baseline(baseline, candidate)
    throughput_ok = comparison['throughput_gain_tps'] >= min_throughput_gain
    fairness_ok = candidate['fairness'] >= min_fairness
    latency_ok = comparison['ttft_delta_ms'] < 0 and comparison['tpot_delta_ms'] <= 0
    # Decision: adopt only when interactive latency, throughput gain, and fairness are satisfied at the same time.
    if latency_ok and throughput_ok and fairness_ok:
        return {'decision': 'accept', 'reason': '延迟、吞吐和公平性都达标，适合进入真实 serving 验证', 'next_action': 'promote_to_serving_rollout'}
    if comparison['throughput_gain_tps'] >= 0 and comparison['utilization_delta'] >= 0:
        return {'decision': 'tune', 'reason': '吞吐和利用率已有改善，但公平性或延迟边界还不够稳', 'next_action': 'refine_queue_rules_or_worker_split'}
    return {'decision': 'reject', 'reason': 'candidate 没有形成可信的 serving 调度收益', 'next_action': 'fallback_to_scheduler_audit'}
```

### Analysis

#### TODO 1: Verify the scheduling comparison contract

- The model, backend, request stream, and measurement process must be consistent; the only explanatory variable is the scheduling policy.
- The tests separately check backend mismatch, an unchanged policy, and a model identity missing on both sides, so that a missing value is not treated as consistency.

#### TODO 2: Build request trace evidence

- The completion set must match the request set, and each request may complete only once; otherwise the completion rate and the latency distribution are unreliable.
- Duplicate completions or a known lost request lead to rejection; when the completion list has not been collected or metrics are missing, collect more evidence. What is checked here is the completion list; the real execution order still requires backend events.

#### TODO 3: Form the scheduling candidate status

- The P95 of TTFT and the P95 of TPOT jointly constrain user experience; throughput gain, completion rate, and fairness jointly constrain service capability.
- Handle failures and missing evidence first, then compare values; the missing-metric test ensures that a collect-more-evidence status is returned instead of triggering a null comparison error.

## Step 5 (Optional): Single-GPU scheduling policy comparison
| Verified on CPU | Single-GPU supplement | Output of this page |
|:---|:---|:---|
| Admission after arrival, capacity limit, completion uniqueness, and decision thresholds | Paired comparison of FCFS and priority under the same vLLM version | Two sets of raw JSON, per-request first-token/completion order, and the adoption judgment |
### 5.1 Environment, request stream, and fixed conditions

Use the `INF-VLLM-011-CU128` profile; the hardware minimum is a single 12 GB NVIDIA GPU. On the first run, first create the environment following the [inference optimization Quickstart](../topic_discussion/inference_optimization/quickstart.md#inf-vllm-quickstart). The configuration is collected in the next cell: G0 and G1 fix the model, request stream, concurrency, generation length, queue capacity, and repeat count, and change only vLLM's `scheduling-policy`; only G1 sends the priority field in the workload to the service. The small fixed `max_num_seqs` is used to form an observable waiting queue.

| Group | Server-side policy | Request priority | Question answered |
|:---|:---|:---|:---|
| G0 | FCFS | Not sent, but the label is kept for offline statistics | What are the default completion order and service metrics |
| G1 | priority | Sent; a smaller value is earlier | Whether interactive requests finish earlier without unacceptable overall regression |

```python
# 5.1: The only editable configuration. For a formal re-measurement, modify only this cell and use a new value for RUN_LABEL.
RUN_REAL_BACKEND = False  # After changing it to True, 5.4 starts G0 and G1 sequentially; do not start other vLLM services in advance.
RUN_LABEL = 'rtx5070ti_scheduler_priority_v4'  # Use a new label for each re-measurement and keep the old JSON.
SEMANTIC_ID = 'INF-SERVING-SCHEDULER'
SCHEMA_VERSION = 'inference-benchmark/v1'
PROFILE_ID = 'INF-VLLM-011-CU128'  # vLLM 0.11 + CUDA 12.8 isolated environment.
MODEL_ID = 'Qwen/Qwen2.5-0.5B-Instruct'  # Both groups use the same model asset.
MODEL_SOURCE = 'auto'  # Prefer reusing model_cache; when it is missing, the shared resolver handles it.
DTYPE = 'bfloat16'
WORKLOAD = 'benchmarks/workloads/scheduler_priority.jsonl'  # Frozen mixed interactive/batch request stream.
NUM_PROMPTS = 8  # Matches the number of workload lines to avoid duplicate request_ids.
MAX_TOKENS = 96
CONCURRENCY = 8  # Submit all requests synchronously so that client submission jitter does not dominate arrival order.
MAX_NUM_SEQS = 2  # Both groups limit the number of concurrently running sequences so that the remaining requests enter the waiting queue.
WARMUP = 2
REPEATS = 5
MAX_MODEL_LEN = 2048
GPU_MEMORY_UTILIZATION = 0.80
ENFORCE_EAGER = True  # The first round reduces environment variables outside CUDA Graph; graph mode can be compared separately later.
MIN_PRIORITY_ORDER_GAIN = 0.15  # The high-priority first-token order score of G1 improves by at least 0.15.
MAX_THROUGHPUT_REGRESSION = 0.10  # Total output throughput regresses by at most 10%.
MAX_TTFT_P95_REGRESSION = 0.25  # The overall TTFT P95 regresses by at most 25%.
MAX_LOW_PRIORITY_E2E_REGRESSION = 0.50  # The low-priority E2E P95 regresses by at most 50%.
GROUPS = (
    {'name': 'g0_fcfs', 'role': 'baseline', 'scheduler_policy': 'fcfs', 'send_priority': False},
    {'name': 'g1_priority', 'role': 'candidate', 'scheduler_policy': 'priority', 'send_priority': True},
)
```

### 5.2 Environment and input preflight

This cell only checks the current kernel, GPU, vLLM command, fixed request stream, and profile identity; it does not download the model or start the service.

```python
# 5.2: Read-only preflight; on failure, fix the environment or the input before proceeding to the candidate check.
import json
import shutil
import sys
from pathlib import Path
import torch
from tools.inference_project_runtime import locate_repo_root

REPO_ROOT = locate_repo_root()
WORKLOAD_PATH = REPO_ROOT / WORKLOAD
preflight = {
    'profile_id': PROFILE_ID,
    'python': sys.executable,
    'torch': torch.__version__,
    'cuda_available': torch.cuda.is_available(),
    'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    'gpu_memory_gb': (round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
                      if torch.cuda.is_available() else None),
    'vllm_command': shutil.which('vllm'),
    'workload_exists': WORKLOAD_PATH.is_file(),
}
if RUN_REAL_BACKEND and (not preflight['cuda_available'] or not preflight['vllm_command'] or not preflight['workload_exists']):
    raise RuntimeError(f'真实实验预检失败：{preflight}')
print(json.dumps(preflight, ensure_ascii=False, indent=2))
```

### 5.3 Candidate and comparability check

Read the frozen request stream and check request_id, priority, and the group definitions. This cell only derives the result paths; it does not start the backend.

```python
# 5.3: Check same-workload pairing and the distinguishability of priority.
records = [json.loads(line) for line in WORKLOAD_PATH.read_text(encoding='utf-8').splitlines() if line.strip()]
request_ids = [item.get('request_id') for item in records]
priorities = [item.get('priority') for item in records]
if len(records) != NUM_PROMPTS:
    raise ValueError(f'NUM_PROMPTS={NUM_PROMPTS}，但冻结 workload 有 {len(records)} 行')
if None in request_ids or len(request_ids) != len(set(request_ids)):
    raise ValueError('每条调度请求必须有唯一 request_id')
if None in priorities or len(set(priorities)) < 2:
    raise ValueError('调度 workload 至少需要两个 priority 层级')
if {group['scheduler_policy'] for group in GROUPS} != {'fcfs', 'priority'}:
    raise ValueError('本页必须保留 FCFS 与 priority 两个策略组')
if any(value <= 0 for value in (NUM_PROMPTS, MAX_TOKENS, CONCURRENCY, MAX_NUM_SEQS, REPEATS)) or WARMUP < 0:
    raise ValueError('请求数、生成长度、并发和重复次数必须为正，预热不能为负')
if CONCURRENCY < NUM_PROMPTS:
    raise ValueError('同步发车要求 CONCURRENCY 不小于 NUM_PROMPTS')
if MAX_NUM_SEQS >= NUM_PROMPTS:
    raise ValueError('MAX_NUM_SEQS 必须小于请求数，否则不能形成等待队列')
RESULT_DIR = REPO_ROOT / 'benchmarks/results/70_serving_scheduler'
RESULT_PATHS = {
    group['name']: RESULT_DIR / f"{group['name']}_{RUN_LABEL}.json"
    for group in GROUPS
}
RAW_RESULT_PATHS = {
    group['name']: RESULT_DIR / f"{group['name']}_raw_{RUN_LABEL}.json"
    for group in GROUPS
}
print({'request_ids': request_ids, 'priority_levels': sorted(set(priorities)),
       'groups': GROUPS, 'result_paths': {k: str(v) for k, v in RESULT_PATHS.items()}})
```

### 5.4 Run the two real services sequentially

Each group starts vLLM separately, completes warmup and repeated measurements, saves per-request results, and then releases GPU memory. Both success and failure are written to the corresponding JSON; this cell does not form an adoption conclusion.

```python
# 5.4: Run FCFS and priority sequentially; do not start the two services in parallel.
import importlib
from tools import backend_runtime
from tools import inference_project_runtime as inference_runtime
backend_runtime = importlib.reload(backend_runtime)  # First refresh the underlying vLLM launch wrapper.
inference_runtime = importlib.reload(inference_runtime)  # Then refresh the project runtime so that the kernel does not use an old signature.
start_optional_vllm = inference_runtime.start_optional_vllm
stop_optional_vllm = inference_runtime.stop_optional_vllm
run_backend_benchmark = inference_runtime.run_backend_benchmark
from tools.project_runtime import save_json_record_once

RESULT_DIR.mkdir(parents=True, exist_ok=True)
if RUN_REAL_BACKEND:
    collisions = [path for path in (*RESULT_PATHS.values(), *RAW_RESULT_PATHS.values()) if path.exists()]
    if collisions:
        raise FileExistsError(f'当前 RUN_LABEL 已有结果，请更换标签：{collisions}')
    for group in GROUPS:
        output_path = RESULT_PATHS[group['name']]
        raw_output_path = RAW_RESULT_PATHS[group['name']]
        server = log_handle = None
        try:
            server, log_handle, port, selected_dtype, model_path = start_optional_vllm(
                model_id=MODEL_ID, model_source=MODEL_SOURCE, dtype=DTYPE,
                max_model_len=MAX_MODEL_LEN,
                gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
                enforce_eager=ENFORCE_EAGER,
                served_model_name=MODEL_ID,
                scheduling_policy=group['scheduler_policy'],
                max_num_seqs=MAX_NUM_SEQS,
                log_path=RESULT_DIR / f"{group['name']}_{RUN_LABEL}.log",
            )
            report = run_backend_benchmark(
                project='70', base_url=f'http://127.0.0.1:{port}', model=MODEL_ID,
                label=group['name'], output=raw_output_path, workload=WORKLOAD,
                num_prompts=NUM_PROMPTS, max_tokens=MAX_TOKENS,
                concurrency=CONCURRENCY, warmup=WARMUP, repeats=REPEATS,
                backend='vllm', dtype=selected_dtype, role=group['role'],
                include_requests=True,
                send_workload_priority=group['send_priority'],
                synchronize_start=True,
            )
            report.update({'schema_version': SCHEMA_VERSION, 'semantic_id': SEMANTIC_ID, 'run_label': RUN_LABEL, 'run_mode': 'real_backend', 'raw_result_path': str(raw_output_path)})
            report['scheduler_identity'] = {
                **group, 'model_path': model_path, 'profile_id': PROFILE_ID,
                'workload': WORKLOAD, 'concurrency': CONCURRENCY,
                'max_num_seqs': MAX_NUM_SEQS, 'synchronized_start': True,
            }
            save_json_record_once(output_path, report)
        except Exception as exc:
            failure = {
                'schema_version': 'serving-scheduler-run/v1', 'semantic_id': SEMANTIC_ID,
                'run_label': RUN_LABEL, 'run_mode': 'real_backend',
                'scheduler_identity': group, 'status': 'failed',
                'failure': {'type': type(exc).__name__, 'message': str(exc)},
            }
            if not output_path.exists():
                save_json_record_once(output_path, failure)
            print(failure)
        finally:
            if server is not None:
                stop_optional_vllm(server, log_handle)
else:
    print('实验未启动：确认 5.1 后将 RUN_REAL_BACKEND 改为 True。')
```

### 5.5 Read the paired evidence

Read only the two JSON files and check the policy identity, request completion rate, non-empty output, first-token order of each round, and service metrics. Completion order is kept only as a diagnostic field, and missing fields stay missing.

```python
# 5.5: Read the raw results and form a unified view; do not start the service or rewrite JSON.
def percentile(values, q):
    """Return the linearly interpolated percentile of a small sample; return None for an empty sequence."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight

loaded = {}
for name, path in RESULT_PATHS.items():
    loaded[name] = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None

scheduler_rows = {}
for name, record in loaded.items():
    if record is None or record.get('failure'):
        scheduler_rows[name] = {'status': 'missing_or_failed', 'failure': None if record is None else record.get('failure')}
        continue
    metrics = record.get('metrics', {})
    runs = record.get('runs') or [record]
    request_runs = [run.get('results') or [] for run in runs]
    requests = [item for request_run in request_runs for item in request_run]
    low_priority_p95_by_run = [
        percentile([item['e2e_ms'] for item in request_run
                    if item.get('ok') and item.get('priority') == 5], 0.95)
        for request_run in request_runs
    ]
    low_priority_p95_by_run = [value for value in low_priority_p95_by_run if value is not None]
    scheduler_rows[name] = {
        'status': 'ok', 'identity': record.get('scheduler_identity'),
        'successful_requests': metrics.get('successful_requests'),
        'failed_requests': metrics.get('failed_requests'),
        'output_nonempty': all(bool(item.get('output_text', '').strip()) for item in requests if item.get('ok')),
        'priority_first_token_order_score': metrics.get('priority_first_token_order_score'),
        'priority_first_token_scores_by_run': [
            (run.get('metrics') or {}).get('priority_first_token_order_score') for run in runs
        ],
        'priority_completion_order_score': metrics.get('priority_order_score'),
        'throughput_tps': metrics.get('output_token_throughput_per_s'),
        'ttft_p95_ms': (metrics.get('ttft_ms') or {}).get('p95'),
        'tpot_p95_ms': (metrics.get('tpot_ms') or {}).get('p95'),
        'low_priority_e2e_p95_ms': (sum(low_priority_p95_by_run) / len(low_priority_p95_by_run)
                                        if low_priority_p95_by_run else None),
        'request_metric_runs': len(request_runs),
    }
print(json.dumps(scheduler_rows, ensure_ascii=False, indent=2))
```

### 5.6 Form the scheduling adoption judgment

First reject backend failures or incomparable results, then check the completion rate and output; finally use the first-token order to judge whether high-priority requests obtain service earlier, and check whether throughput, overall TTFT, and the low-priority long tail remain within the thresholds. Completion order is kept only as a diagnostic metric, so that generation length does not leak into the scheduling adoption threshold. If priority improves some requests but causes obvious starvation, the candidate can only continue to be tuned.

Write the paired results, the adoption judgment, and the re-measurement boundary into a separate evidence file; the raw G0/G1 JSON stays unchanged.

**Current registered results**

| Field | Registered content |
| --- | --- |
| Project and label | Section 70 priority scheduling; `rtx5070ti_scheduler_priority_v4` |
| Run conditions | RTX 5070 Ti Laptop GPU; paired request stream for FCFS and priority |
| Raw evidence | [FCFS log](../../benchmarks/results/70_serving_scheduler/g0_fcfs_rtx5070ti_scheduler_priority_v4.log), [priority log](../../benchmarks/results/70_serving_scheduler/g1_priority_rtx5070ti_scheduler_priority_v4.log) |
| Formal evidence | [G0](../../benchmarks/results/70_serving_scheduler/g0_fcfs_rtx5070ti_scheduler_priority_v4.json), [G1](../../benchmarks/results/70_serving_scheduler/g1_priority_rtx5070ti_scheduler_priority_v4.json), [evidence record](../../benchmarks/results/70_serving_scheduler/70_evidence_record_rtx5070ti_scheduler_priority_v4.json) |
| Manifest and handoff | The evidence record is referenced by sections 72 and 81 |
| Conclusion | `accept` (limited to the current priority-mixed workload): the first-token order of high-priority requests improves; the throughput and TTFT thresholds pass, and the low-priority E2E P95 increases by about 6.9%, still within the configured limit |

```python
# 5.6: Form accept / tune / reject from the read-only view in 5.5.
baseline = scheduler_rows.get('g0_fcfs', {})
candidate = scheduler_rows.get('g1_priority', {})
if baseline.get('status') != 'ok' or candidate.get('status') != 'ok':
    scheduler_decision = {'decision': 'reject', 'reason': 'FCFS 或 priority 后端失败或结果缺失',
                          'next_action': '修复失败组后使用新 RUN_LABEL 复测'}
elif baseline.get('identity', {}).get('workload') != candidate.get('identity', {}).get('workload'):
    scheduler_decision = {'decision': 'reject', 'reason': '两组请求流不一致',
                          'next_action': '恢复同一冻结 workload'}
elif any(row.get('successful_requests') != NUM_PROMPTS or row.get('failed_requests') != 0 or not row.get('output_nonempty')
         for row in (baseline, candidate)):
    scheduler_decision = {'decision': 'reject', 'reason': '请求完成率或输出检查失败',
                          'next_action': '检查逐请求失败与输出'}
else:
    required = ('priority_first_token_order_score', 'throughput_tps', 'ttft_p95_ms', 'low_priority_e2e_p95_ms')
    missing = [field for field in required if baseline.get(field) is None or candidate.get(field) is None]
    if missing:
        scheduler_decision = {'decision': 'tune', 'reason': f'缺少配对指标：{missing}',
                              'next_action': '补齐逐请求结果后复测'}
    else:
        order_gain = candidate['priority_first_token_order_score'] - baseline['priority_first_token_order_score']
        paired_order_gains = [
            candidate_score - baseline_score
            for baseline_score, candidate_score in zip(
                baseline.get('priority_first_token_scores_by_run', []),
                candidate.get('priority_first_token_scores_by_run', []),
            )
            if baseline_score is not None and candidate_score is not None
        ]
        throughput_ratio = candidate['throughput_tps'] / baseline['throughput_tps']
        ttft_ratio = candidate['ttft_p95_ms'] / baseline['ttft_p95_ms']
        low_priority_ratio = candidate['low_priority_e2e_p95_ms'] / baseline['low_priority_e2e_p95_ms']
        gates = {
            'priority_first_token_order_gain_ok': order_gain >= MIN_PRIORITY_ORDER_GAIN,
            'throughput_ok': throughput_ratio >= 1 - MAX_THROUGHPUT_REGRESSION,
            'ttft_p95_ok': ttft_ratio <= 1 + MAX_TTFT_P95_REGRESSION,
            'low_priority_tail_ok': low_priority_ratio <= 1 + MAX_LOW_PRIORITY_E2E_REGRESSION,
        }
        scheduler_decision = {
            'decision': 'accept' if all(gates.values()) else 'tune',
            'reason': ('高优先级首 token 顺序改善且整体服务门槛通过' if all(gates.values())
                       else '优先级收益、整体延迟、吞吐或低优先级长尾尚未同时达标'),
            'gates': gates,
            'comparison': {'priority_first_token_order_gain': round(order_gain, 4),
                           'priority_first_token_gains_by_run': [round(value, 4) for value in paired_order_gains],
                           'throughput_ratio': round(throughput_ratio, 4),
                           'ttft_p95_ratio': round(ttft_ratio, 4),
                           'low_priority_e2e_p95_ratio': round(low_priority_ratio, 4)},
            'next_action': ('交给 72 做部署候选复核' if all(gates.values())
                            else '调整 priority 分层或服务容量后复测'),
        }
print(json.dumps(scheduler_decision, ensure_ascii=False, indent=2))
```


```python
# 5.7: Register independent evidence only when the G0/G1 results exist; do not overwrite the raw measurements.
from tools.project_runtime import save_json_record_once
EVIDENCE_PATH = RESULT_DIR / f'70_evidence_record_{RUN_LABEL}.json'
baseline_record = loaded.get('g0_fcfs') or {}
candidate_record = loaded.get('g1_priority') or {}
candidate_normalized = candidate_record.get('normalized_result') or {}
pair_ok = baseline.get('status') == candidate.get('status') == 'ok'
failure_reason = None if pair_ok else '; '.join(
    f"{name}: {(record.get('failure') or {}).get('message', 'missing result')}"
    for name, record in (('g0_fcfs', baseline_record), ('g1_priority', candidate_record))
    if record.get('failure') or not record
)
evidence_record = {
    'schema_version': SCHEMA_VERSION,
    'semantic_id': SEMANTIC_ID,
    'project': '70',
    'run_label': RUN_LABEL,
    'run_mode': 'real_backend' if RUN_REAL_BACKEND else 'read_only',
    'strategy': 'priority_scheduler',
    'role': 'candidate',
    'config': {
        'model': MODEL_ID, 'backend': 'vllm', 'dtype': DTYPE,
        'generated_tokens': MAX_TOKENS, 'batch': 1, 'concurrency': CONCURRENCY,
        'cache_policy': 'default', 'workload': WORKLOAD,
        **(candidate_normalized.get('config') or {}),
        'scheduler_policy': 'priority',
        'baseline_scheduler_policy': 'fcfs',
        'max_num_seqs': MAX_NUM_SEQS,
        'synchronized_start': True,
        'repeats': REPEATS,
    },
    'workload': candidate_record.get('workload') or {
        'source': WORKLOAD, 'requests': NUM_PROMPTS, 'max_tokens': MAX_TOKENS,
        'concurrency': CONCURRENCY, 'warmup': WARMUP, 'repeats': REPEATS,
        'workload_priority_sent': True, 'synchronized_start': True,
    },
    'metrics': candidate_normalized.get('metrics') or candidate_record.get('metrics'),
    'quality': {
        'status': 'passed' if pair_ok else 'incomplete',
        'output_completeness': baseline.get('output_nonempty') and candidate.get('output_nonempty'),
        'paired_runs': min(baseline.get('request_metric_runs', 0), candidate.get('request_metric_runs', 0)),
    },
    'status': 'measured' if pair_ok else 'failed',
    'evidence_level': 'real_backend_scheduler_pair' if pair_ok else 'backend_failure_record',
    'failure': {
        'failure_reason': failure_reason,
        'retest_path': None if pair_ok else '重载运行时后使用新 RUN_LABEL 复测',
    },
    'decision': scheduler_decision,
    'strategy_metrics': {
        'priority_first_token_order_score': candidate.get('priority_first_token_order_score'),
        'baseline_first_token_order_score': baseline.get('priority_first_token_order_score'),
        'priority_completion_order_score': candidate.get('priority_completion_order_score'),
        'baseline_completion_order_score': baseline.get('priority_completion_order_score'),
        'low_priority_e2e_p95_ms': candidate.get('low_priority_e2e_p95_ms'),
        'baseline_low_priority_e2e_p95_ms': baseline.get('low_priority_e2e_p95_ms'),
    },
    'source_paths': {name: str(path.relative_to(REPO_ROOT)) for name, path in RESULT_PATHS.items()},
}
save_json_record_once(EVIDENCE_PATH, evidence_record)
print(f'调度证据已保存: {EVIDENCE_PATH.relative_to(REPO_ROOT)}')
```

## Related Reading

After completing the serving scheduler benchmark, you can continue by observing scheduler implementations, load sweeps, and distributed resource organization. The project link below connects to the following parallel experiment, and the open-source implementation and developer documentation are used to compare scheduling and batching behavior in a real serving system.
- [79. Distributed Parallel Benchmark](./79_Distributed_Parallel_Benchmark.md)
- [vLLM Scheduler open-source implementation](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py)
- [SGLang Benchmark and Profiling developer documentation](https://github.com/sgl-project/sglang/blob/main/docs_new/docs/developer_guide/benchmark_and_profiling.mdx)
- [SGLang Server Arguments: scheduling and batching configuration](https://github.com/sgl-project/sglang/blob/main/docs/advanced_features/server_arguments.md)
