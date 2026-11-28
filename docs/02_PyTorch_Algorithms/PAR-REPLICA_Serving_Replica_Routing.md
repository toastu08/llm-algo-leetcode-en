# PAR-REPLICA. Serving Replica Routing | Serving 副本与请求路由

**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `parallel communication`, `serving replica`, `request routing` | **Audience:** learners of inference and parallel systems

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PAR-REPLICA_Serving_Replica_Routing.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Training Data Parallelism lets multiple replicas process different data and synchronize gradients at update time; Serving replicas also copy the model, but their main job is to distribute mutually independent requests to suitable instances. They usually do not need gradient synchronization every round, but they do have to deal with queue skew, cache locality, session continuity, and tail latency.

This section compares Round-Robin, Queue-Aware, and Prefix / Session-Aware routing. The learning focus is the conflict between routing goals: choosing an idle replica can shorten the wait, and choosing a replica that already has the cache can avoid repeated Prefill, but waiting too long for a cache hit also hurts P95 / P99.

**Keywords:** `replica routing`, `queue wait`, `cache locality`, `sticky session`, `tail latency`

---

## Prerequisite Reading

**Introduction:** First understand request-level scheduling, Prefix Cache, and queue waiting, then raise these signals to the multi-replica routing layer.

- [24. Prefix Cache Matching and Reuse](./24_Prefix_Cache_Matching_and_Reuse.md)
- [36. Decode Scheduling](./36_Decode_Scheduling.md)
- [70. Serving Scheduler Benchmark](./70_Serving_Scheduler_Benchmark.md)

---
### Step 1: Distinguish training data parallelism from Serving replicas

Both copy the model, but the objects they coordinate differ. Training replicas must jointly complete one parameter update; Serving replicas usually execute requests independently, and the routing layer decides which queue a request enters.

| Comparison dimension | Training Data Parallel | Serving Replica |
|---|---|---|
| Unit of work | batch / micro-batch | independent request or session |
| Cross-replica coordination | gradient reduction, parameter consistency | request distribution, state and cache location |
| Main balancing goal | similar computation per rank | queue wait, throughput, and tail latency |
| State locality | optimizer and training state | Prefix Cache, session, and adapter |
| Main failure mode | straggler, synchronization wait | hot replica, cache thrashing, session migration |

![Serving Replica: from the request entrance to multi-replica execution](../public/02_PyTorch_Algorithms/par_replica_overview.svg)

### Step 2: Compare three routing signals

Round-Robin does not read runtime state and is suitable as a low-cost baseline; Queue-Aware selects the replica expected to become available earliest; Locality-Aware prefers to reuse a session or Prefix Cache but must set a wait tolerance. If the cached replica's expected start time is much later than that of the idlest replica, locality should be abandoned and the decision should return to queue priority.

| Strategy | Signal used | Main benefit | Scenario prone to misjudgment |
|---|---|---|---|
| Round-Robin | request sequence number | simple, stateless implementation | hot spots when request costs are uneven |
| Queue-Aware | `available_at`, arrival | reduces queuing and load skew | ignores Prefix Cache and session migration |
| Prefix / Session-Aware | queue, prefix, session, slack | reuses state and reduces repeated Prefill | waits too long for a hit, increasing tail latency instead |

![Serving Replica: routing decisions driven by queues and cache locality](../public/02_PyTorch_Algorithms/par_replica_routing.svg)

### Step 3: Judge jointly by load, locality, and tail latency

More replicas do not guarantee linear throughput growth. The routing result should record at least Queue Wait, P95 / P99, throughput, Cache Hit Rate, and replica load skew at the same time; looking only at mean latency hides a small number of long-waiting requests that were wrongly pinned.

| Evidence | Question answered | Typical risk |
|---|---|---|
| Queue Wait and P95 / P99 | Do requests wait at the entrance for a long time? | hot replica or an overly strong sticky session |
| Cache Hit Rate | Does routing preserve state locality? | high hit rate but longer queues |
| Requests per replica and busy time | Is the load balanced? | balancing only by request count while ignoring request cost |
| Throughput | Speed at which requests complete within a fixed workload | sacrificing tail latency for total volume |
| Routing reason | Whether the decision came from queue, prefix, or session | unable to explain why the policy degrades |

### Step 4: CPU implementation — multi-replica routing and discrete-event simulation

This exercise simulates multiple replicas with a request stream that carries arrival times, service times, Prefix, and Session. The skeleton already provides replica state and event fields; you will complete the route selection, the queue timeline advance, the metric summary, and the strategy comparison.

The test section covers Round-Robin order, the earliest-available choice of Queue-Aware, the locality slack, timeline invariants, and a unified workload comparison of the three strategies.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
|---|---|---|---|
| TODO 1 · `select_replica` | Apply the locality wait threshold | Keep only candidates whose wait does not exceed `shortest + slack` | Three strategy classes and fallback |
| TODO 2 · `simulate_replica_routing` | Advance the request and replica timeline | Compute the start, cache hit, and effective service time, then update state | Timeline, hit, and state updates |
| TODO 3 · `summarize_replica_service` | Compute service metrics | Use a unified observation window and preserve the empty-input convention | P95, throughput, and load skew |


```python
import math
from copy import deepcopy
from typing import Any, Dict, List, Tuple
```


```python
def select_replica(
    request: Dict[str, Any],
    replicas: List[Dict[str, Any]],
    strategy: str,
    round_robin_index: int,
    session_owner: Dict[str, int],
    locality_slack_ms: float,
) -> Tuple[int, str]:
    """Select a replica and return an explainable routing reason."""
    if strategy not in {'round_robin', 'queue_aware', 'locality_aware'}:
        raise ValueError(f'未知路由策略: {strategy}')
    if not replicas:
        raise ValueError('至少需要一个副本')

    if strategy == 'round_robin':
        return round_robin_index % len(replicas), 'round_robin'

    arrival_ms = float(request['arrival_ms'])
    waits = [max(0.0, replica['available_at_ms'] - arrival_ms) for replica in replicas]
    queue_choice = min(range(len(replicas)), key=lambda index: (waits[index], index))
    if strategy == 'queue_aware':
        return queue_choice, 'shortest_queue'

    locality_candidates: List[Tuple[int, str]] = []
    session_id = request.get('session_id')
    if session_id in session_owner:
        locality_candidates.append((session_owner[session_id], 'sticky_session'))
    prefix_key = request.get('prefix_key')
    locality_candidates.extend(sorted(
        ((index, 'prefix_locality') for index, replica in enumerate(replicas)
         if prefix_key is not None and prefix_key in replica['cached_prefixes']),
        key=lambda item: (waits[item[0]], item[0]),
    ))
    # TODO 1 (locality threshold): keep candidates whose wait does not exceed the shortest queue + slack, and select in session, prefix order.
    # eligible_candidates = ???
    # selected_replica, route_reason = ???
    raise NotImplementedError


def simulate_replica_routing(
    requests: List[Dict[str, Any]],
    num_replicas: int,
    strategy: str,
    locality_slack_ms: float = 5.0,
    cache_hit_speedup: float = 0.30,
) -> List[Dict[str, Any]]:
    """Simulate replica queues, cache hits, and session ownership in arrival order."""
    if num_replicas <= 0:
        raise ValueError('num_replicas 必须为正整数')
    replicas = [
        {'replica_id': index, 'available_at_ms': 0.0, 'cached_prefixes': set(), 'request_count': 0}
        for index in range(num_replicas)
    ]
    session_owner: Dict[str, int] = {}
    records: List[Dict[str, Any]] = []

    ordered_requests = sorted(requests, key=lambda request: (request['arrival_ms'], request['request_id']))
    for request_index, request in enumerate(ordered_requests):
        replica_id, route_reason = select_replica(
            request, replicas, strategy, request_index, session_owner, locality_slack_ms
        )
        replica = replicas[replica_id]
        arrival_ms = float(request['arrival_ms'])
        # TODO 2 (timeline advance): compute the start time, the cache hit, and the effective service time.
        # start_ms = ???
        # cache_hit = ???
        # effective_service_ms = ???
        finish_ms = start_ms + effective_service_ms
        records.append({
            **request, 'replica_id': replica_id, 'route_reason': route_reason,
            'cache_hit': cache_hit, 'start_ms': start_ms, 'finish_ms': finish_ms,
            'queue_wait_ms': start_ms - arrival_ms, 'effective_service_ms': effective_service_ms,
        })
        replica['available_at_ms'] = finish_ms
        replica['request_count'] += 1
        if request.get('prefix_key') is not None:
            replica['cached_prefixes'].add(request['prefix_key'])
        if request.get('session_id') is not None:
            session_owner[request['session_id']] = replica_id
    return records


def summarize_replica_service(records: List[Dict[str, Any]], num_replicas: int) -> Dict[str, Any]:
    """Summarize queue, tail latency, throughput, hit rate, and replica load skew."""
    if not records:
        return {'request_count': 0, 'mean_queue_wait_ms': 0.0, 'p95_queue_wait_ms': 0.0,
                'p99_queue_wait_ms': 0.0, 'throughput_requests_per_s': 0.0,
                'cache_hit_rate': 0.0, 'load_skew_ratio': 0.0}

    waits = sorted(float(record['queue_wait_ms']) for record in records)
    counts = [0] * num_replicas
    for record in records:
        counts[record['replica_id']] += 1
    window_ms = max(record['finish_ms'] for record in records) - min(record['arrival_ms'] for record in records)
    mean_count = len(records) / num_replicas

    def nearest_rank(quantile: float) -> float:
        index = max(0, math.ceil(quantile * len(waits)) - 1)
        return waits[index]

    # TODO 3 (service metrics): compute P95, throughput, and replica load skew.
    # p95_queue_wait_ms = ???
    # throughput_requests_per_s = ???
    # load_skew_ratio = ???
    return {
        'request_count': len(records),
        'mean_queue_wait_ms': sum(waits) / len(waits),
        'p95_queue_wait_ms': p95_queue_wait_ms,
        'p99_queue_wait_ms': nearest_rank(0.99),
        'throughput_requests_per_s': throughput_requests_per_s,
        'cache_hit_rate': sum(bool(record['cache_hit']) for record in records) / len(records),
        'load_skew_ratio': load_skew_ratio,
    }


def compare_replica_strategies(requests: List[Dict[str, Any]], num_replicas: int, locality_slack_ms: float = 5.0) -> List[Dict[str, Any]]:
    """Compare the three routing strategies on the same request stream, sorted by P95 and then by throughput."""
    comparisons = []
    for strategy in ('round_robin', 'queue_aware', 'locality_aware'):
        records = simulate_replica_routing(
            deepcopy(requests), num_replicas, strategy, locality_slack_ms=locality_slack_ms
        )
        comparisons.append({
            'strategy': strategy,
            'metrics': summarize_replica_service(records, num_replicas),
        })
    return sorted(
        comparisons,
        key=lambda item: (item['metrics']['p95_queue_wait_ms'], -item['metrics']['throughput_requests_per_s']),
    )
```


```python
def _routing_requests():
    return [
        {'request_id': 'r0', 'arrival_ms': 0.0, 'service_ms': 20.0, 'prefix_key': 'a', 'session_id': 's0'},
        {'request_id': 'r1', 'arrival_ms': 1.0, 'service_ms': 8.0, 'prefix_key': 'b', 'session_id': 's1'},
        {'request_id': 'r2', 'arrival_ms': 2.0, 'service_ms': 8.0, 'prefix_key': 'a', 'session_id': 's2'},
        {'request_id': 'r3', 'arrival_ms': 3.0, 'service_ms': 6.0, 'prefix_key': 'b', 'session_id': 's1'},
    ]


def test_replica_selection_contract():
    """The three strategy classes should read the signals they need and respect the locality slack."""
    replicas = [
        {'replica_id': 0, 'available_at_ms': 20.0, 'cached_prefixes': {'a'}, 'request_count': 1},
        {'replica_id': 1, 'available_at_ms': 5.0, 'cached_prefixes': set(), 'request_count': 1},
    ]
    request = {'arrival_ms': 0.0, 'prefix_key': 'a', 'session_id': 'new'}
    assert select_replica(request, replicas, 'round_robin', 3, {}, 5.0)[0] == 1
    assert select_replica(request, replicas, 'queue_aware', 0, {}, 5.0)[0] == 1
    assert select_replica(request, replicas, 'locality_aware', 0, {}, 20.0) == (0, 'prefix_locality')
    assert select_replica(request, replicas, 'locality_aware', 0, {}, 5.0) == (1, 'queue_fallback')


def test_routing_timeline_contract():
    """Requests on the same replica must not overlap, and cache hits and session ownership must be traceable."""
    records = simulate_replica_routing(_routing_requests(), 2, 'locality_aware', locality_slack_ms=10.0)
    assert len(records) == 4
    for record in records:
        assert record['start_ms'] >= record['arrival_ms']
        assert record['finish_ms'] >= record['start_ms']
        assert record['queue_wait_ms'] == record['start_ms'] - record['arrival_ms']
    by_replica = {}
    for record in records:
        previous_finish = by_replica.get(record['replica_id'], 0.0)
        assert record['start_ms'] >= previous_finish
        by_replica[record['replica_id']] = record['finish_ms']
    assert any(record['cache_hit'] for record in records)


def test_service_metrics_and_strategy_comparison():
    """All strategies must use the same workload and emit comparable tail-latency and throughput fields."""
    original = deepcopy(_routing_requests())
    comparisons = compare_replica_strategies(original, 2, locality_slack_ms=10.0)
    assert original == _routing_requests()
    assert {item['strategy'] for item in comparisons} == {'round_robin', 'queue_aware', 'locality_aware'}
    assert comparisons == sorted(
        comparisons,
        key=lambda item: (item['metrics']['p95_queue_wait_ms'], -item['metrics']['throughput_requests_per_s']),
    )
    for item in comparisons:
        metrics = item['metrics']
        assert 0.0 <= metrics['cache_hit_rate'] <= 1.0
        assert metrics['throughput_requests_per_s'] > 0.0


test_replica_selection_contract()
test_routing_timeline_contract()
test_service_metrics_and_strategy_comparison()
print('✅ Serving 副本选择、时间线与策略对照验证通过。')
```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please try to complete the code yourself and get the tests passing first.<br>
> If you are running in Colab and encounter difficulties, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
def select_replica(request, replicas, strategy, round_robin_index, session_owner, locality_slack_ms):
    """Select a replica and return an explainable routing reason."""
    if strategy not in {'round_robin', 'queue_aware', 'locality_aware'}:
        raise ValueError(f'未知路由策略: {strategy}')
    if not replicas:
        raise ValueError('至少需要一个副本')
    if strategy == 'round_robin':
        return round_robin_index % len(replicas), 'round_robin'

    arrival_ms = float(request['arrival_ms'])
    waits = [max(0.0, replica['available_at_ms'] - arrival_ms) for replica in replicas]
    queue_choice = min(range(len(replicas)), key=lambda index: (waits[index], index))
    if strategy == 'queue_aware':
        return queue_choice, 'shortest_queue'

    session_id = request.get('session_id')
    if session_id in session_owner:
        owner = session_owner[session_id]
        if waits[owner] <= waits[queue_choice] + locality_slack_ms:
            return owner, 'sticky_session'
    prefix_key = request.get('prefix_key')
    prefix_candidates = [
        index for index, replica in enumerate(replicas)
        if prefix_key is not None and prefix_key in replica['cached_prefixes']
    ]
    if prefix_candidates:
        prefix_choice = min(prefix_candidates, key=lambda index: (waits[index], index))
        if waits[prefix_choice] <= waits[queue_choice] + locality_slack_ms:
            return prefix_choice, 'prefix_locality'
    return queue_choice, 'queue_fallback'


def simulate_replica_routing(requests, num_replicas, strategy, locality_slack_ms=5.0, cache_hit_speedup=0.30):
    """Simulate replica queues, cache hits, and session ownership in arrival order."""
    if num_replicas <= 0:
        raise ValueError('num_replicas 必须为正整数')
    replicas = [
        {'replica_id': index, 'available_at_ms': 0.0, 'cached_prefixes': set(), 'request_count': 0}
        for index in range(num_replicas)
    ]
    session_owner = {}
    records = []
    ordered_requests = sorted(requests, key=lambda request: (request['arrival_ms'], request['request_id']))
    for request_index, request in enumerate(ordered_requests):
        replica_id, route_reason = select_replica(
            request, replicas, strategy, request_index, session_owner, locality_slack_ms
        )
        replica = replicas[replica_id]
        arrival_ms = float(request['arrival_ms'])
        start_ms = max(arrival_ms, replica['available_at_ms'])
        cache_hit = request.get('prefix_key') in replica['cached_prefixes']
        service_ms = float(request['service_ms']) * (1.0 - cache_hit_speedup if cache_hit else 1.0)
        finish_ms = start_ms + service_ms
        record = {
            **request, 'replica_id': replica_id, 'route_reason': route_reason,
            'cache_hit': cache_hit, 'start_ms': start_ms, 'finish_ms': finish_ms,
            'queue_wait_ms': start_ms - arrival_ms, 'effective_service_ms': service_ms,
        }
        records.append(record)
        replica['available_at_ms'] = finish_ms
        replica['request_count'] += 1
        if request.get('prefix_key') is not None:
            replica['cached_prefixes'].add(request['prefix_key'])
        if request.get('session_id') is not None:
            session_owner[request['session_id']] = replica_id
    return records


def summarize_replica_service(records, num_replicas):
    """Summarize queue, tail latency, throughput, hit rate, and replica load skew."""
    if not records:
        return {'request_count': 0, 'mean_queue_wait_ms': 0.0, 'p95_queue_wait_ms': 0.0,
                'p99_queue_wait_ms': 0.0, 'throughput_requests_per_s': 0.0,
                'cache_hit_rate': 0.0, 'load_skew_ratio': 0.0}
    waits = sorted(float(record['queue_wait_ms']) for record in records)
    def nearest_rank(values, quantile):
        index = max(0, math.ceil(quantile * len(values)) - 1)
        return values[index]
    counts = [0] * num_replicas
    for record in records:
        counts[record['replica_id']] += 1
    window_ms = max(record['finish_ms'] for record in records) - min(record['arrival_ms'] for record in records)
    mean_count = len(records) / num_replicas
    return {
        'request_count': len(records),
        'mean_queue_wait_ms': sum(waits) / len(waits),
        'p95_queue_wait_ms': nearest_rank(waits, 0.95),
        'p99_queue_wait_ms': nearest_rank(waits, 0.99),
        'throughput_requests_per_s': len(records) * 1000.0 / window_ms,
        'cache_hit_rate': sum(bool(record['cache_hit']) for record in records) / len(records),
        'load_skew_ratio': (max(counts) - min(counts)) / mean_count if mean_count else 0.0,
    }


def compare_replica_strategies(requests, num_replicas, locality_slack_ms=5.0):
    """Compare the three routing strategies on the same request stream."""
    comparisons = []
    for strategy in ('round_robin', 'queue_aware', 'locality_aware'):
        records = simulate_replica_routing(
            deepcopy(requests), num_replicas, strategy, locality_slack_ms=locality_slack_ms
        )
        comparisons.append({
            'strategy': strategy,
            'metrics': summarize_replica_service(records, num_replicas),
        })
    return sorted(
        comparisons,
        key=lambda item: (item['metrics']['p95_queue_wait_ms'], -item['metrics']['throughput_requests_per_s']),
    )
```

### Analysis

**TODO 1: Replica selection**

- Queue-Aware compares the expected wait, not a simple request count; Locality-Aware also checks cache or session ownership.
- `locality_slack_ms` sets an upper bound on locality, preventing a request from being pinned to a persistently congested replica just to get a cache hit.

**TODO 2: Timeline advance**

- `start_ms` is constrained by both the request arrival time and the replica availability time; requests on the same replica must not overlap.
- A cache hit affects only the effective service time of the current request; the cache and the Session ownership are updated on the request completion path.

**TODO 3: Metric summary**

- P95 / P99 reveal a small number of long-waiting requests, and Cache Hit Rate plus load skew explain where those waits may come from.
- Throughput must use a unified observation window; results from different request streams cannot be compared directly.

**Strategy comparison skeleton**

- The three strategies must reuse the same request stream and replica count; sort by tail latency first, then use throughput to break ties.
- The CPU simulation verifies only the routing and timeline mechanisms; model execution, KV occupancy, and network cost of real replicas are verified by the distributed inference project.

### Step 5: Optional multi-GPU re-measurement — replica load distribution

The CPU simulation can explain queues and locality; this experiment assigns the same set of uneven request costs to two real GPU ranks and compares the maximum rank completion time of round-robin and least-loaded. It is a replica load mechanism experiment, not a vLLM or SGLang Serving benchmark.

| Value of the CPU mechanism | Value of the GPU experiment | What still cannot be concluded |
| --- | --- | --- |
| Verify arrival, queueing, caching, and routing rules | Verify load distribution and makespan under uneven GPU workloads | Model KV hits, network entrance, real backend scheduling, and online tail latency |

#### 5.1 Environment and fixed workload

Installation and the dual-GPU preflight are described in the [communication and parallelism experiment Quickstart](../topic_discussion/communication_parallelism/quickstart.md). This unit fixes the request cost sequence and the amount of computation per cost unit, and compares only the replica allocation strategies.

```python
from tools.project_runtime import resolve_project_root

PROJECT_ROOT = resolve_project_root()
RUN_MODE = 'dry_run'  # Defaults to dry_run; change to real_gpu after the dual-GPU Profile preflight passes.
RUN_LABEL = 'default'  # Defaults to default; for a formal re-measurement use a unique label and keep the historical JSON.
ENVIRONMENT_PROFILE = 'PAR-CUDA-MECHANISM'  # Mechanism environment for independent GPU replicas.
WORKLOAD_ID = 'par-replica-load-routing'  # Replica allocation experiment with a fixed uneven request-cost sequence.
WORLD_SIZE = 2  # Number of replicas; the current fixed cost sequence targets a dual-GPU comparison.
COMPUTE_DIM = 768  # Each cost unit performs one square matrix multiplication.
DTYPE = 'bfloat16'  # Data type of the matrix computation used by each cost unit.
WARMUP = 2  # Warmup rounds, excluded from statistics.
REPEATS = 5  # Number of formal repetition rounds.
RESULT_PATH = str(PROJECT_ROOT / f'benchmarks/results/par_replica_routing_{RUN_LABEL}.json')  # Label isolates historical results.
print({'run_mode': RUN_MODE, 'profile': ENVIRONMENT_PROFILE, 'replicas': WORLD_SIZE, 'compute_dim': COMPUTE_DIM, 'result': RESULT_PATH})

```

#### 5.2 Execute the two replica allocation strategies


```python
if RUN_MODE == 'real_gpu':
    import subprocess
    command = [
        'torchrun', '--standalone', '--nproc_per_node', str(WORLD_SIZE),
        str(PROJECT_ROOT / 'tools/run_parallel_mechanism_benchmark.py'), '--mode', 'replica_routing',
        '--compute-dim', str(COMPUTE_DIM), '--dtype', DTYPE,
        '--warmup', str(WARMUP), '--repeats', str(REPEATS),
        '--run-label', RUN_LABEL, '--workload-id', WORKLOAD_ID, '--output', RESULT_PATH,
    ]
    subprocess.run(command, check=True)
else:
    print('dry_run：完成配置检查后，将 RUN_MODE 改为 real_gpu 再执行 5.2。')

```

#### 5.3 Read the results

#### 5.4 Interpret the evidence and make a decision

round-robin and least-loaded use the same request cost sequence and GPU computation. Comparing the maximum rank completion time, the work per rank, and the throughput proxy verifies the load-distribution mechanism; the KV hits, network entrance, and online P99 of a real model still need to be re-measured in a vLLM / SGLang project.

| Observation | Field to read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run status | `failure`, `environment_profile` | Fill in after running | Do not compare routing strategies on failure |
| Load distribution | `request_cost_units_per_rank`, `rank_elapsed_ms` | Fill in after running | Judge whether routing reduces the pressure on the slowest replica |
| Completion time and capacity | `max_rank_makespan_ms`, `throughput_requests_per_s_proxy` | Fill in after running | Judge whether the balancing benefit is stable |
| Evidence exit | `evidence_level`, `decision` | Fill in after running | Proceed to a real Serving project after the mechanism passes |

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
    print(f'尚无 Replica Routing 结果：{RESULT_PATH}')

```

## Related Reading

- [SGLang: HiCache and cache-aware scheduling](https://docs.sglang.ai/advanced_features/hicache_best_practices.html)
- [vLLM: Production Metrics](https://docs.vllm.ai/en/latest/design/metrics.html)
- [49. Parallelism Strategy Selection](./49_Parallelism_Strategy_Selection.md)
- [81. Distributed Inference Project](./81_Distributed_Inference_Project.md)