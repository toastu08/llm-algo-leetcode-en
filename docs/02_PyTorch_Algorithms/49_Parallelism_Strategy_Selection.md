# 49. Parallelism Strategy Selection | 并行策略选型
**Difficulty:** Medium | **Environment:** CPU-first | **Tags:** `parallel communication`, `parallel strategy`, `strategy selection` | **Audience:** parallel communication learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/49_Parallelism_Strategy_Selection.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Model training and inference can both run into single-GPU capacity, intra-layer compute, long-context, pipeline bubble, and load imbalance problems, but these pressures correspond to different partitioning dimensions. This section turns observation signals into TP, PP, CP, EP, training-state sharding, or Serving replica candidates, and keeps re-measurement evidence for combined plans.

**Keywords:** `ZeRO`, `TP`, `PP`, `CP`, `EP`, `replica routing`

---

## Prerequisite Reading

**Introduction:** First review what each of the four parallelism types partitions, then connect memory, communication, and load signals to the appropriate candidates.
- [27. ZeRO Optimizer Sim](./27_ZeRO_Optimizer_Sim.md)
- [28. Pipeline Parallelism MicroBatch](./28_Pipeline_Parallelism_MicroBatch.md)
- [29. Tensor Parallelism Sim](./29_Tensor_Parallelism_Sim.md)
- [PAR-CONTEXT. Context and Sequence Parallelism](./PAR-CONTEXT_Context_and_Sequence_Parallelism.md)
- [46. MoE Expert Parallel](./46_MoE_Expert_Parallel.md)
- [PAR-REPLICA. Serving Replica Routing](./PAR-REPLICA_Serving_Replica_Routing.md)

---

### Step 1: Identify the partitioning object from workload signals

First decide whether the pressure comes from training state, a single-layer tensor, model layers, sequence context, expert routing, or the Serving request queue. If the partitioning object is misjudged, the new collective or routing overhead will mask the original problem.

| Observed signal | Question to ask first | Common candidate direction |
| --- | --- | --- |
| optimizer state or high parameter memory | Can the state be sharded by rank? | DP + ZeRO |
| A single-layer matrix is too large and the interconnect is strong | Can the tensor dimension be split across GPUs? | TP |
| The model cannot fit on a single GPU and stage durations differ | Can the layers be segmented, and is the bubble acceptable? | PP |
| Uneven MoE token distribution | Can expert load and dispatch be balanced? | EP |
| Long context makes the single-rank sequence state too large | Does the sequence dimension need to be split across ranks? | CP / Sequence Parallel |
| Uneven Serving queue or replica load | Can requests be routed by queue, cache, or session? | Model replicas + request routing |

![Parallelism strategy selection overview](../public/02_PyTorch_Algorithms/49_parallel_strategy_overview.svg)

### Step 2: Generate parallel candidates from constraints

Parallelism modes are not a mutually exclusive menu. ZeRO handles training state, TP splits intra-layer tensors, PP splits model layers, CP splits long sequences, and EP splits experts; a Serving replica does not split the model but distributes independent requests. Candidate ranking must also satisfy the model structure, workload, and interconnect conditions.

| Candidate | Applicable constraints | Main benefit | Risk to re-measure first |
| --- | --- | --- | --- |
| DP + ZeRO | High state memory pressure | Shard parameters, gradients, or optimizer state | collective frequency and per-GPU peak memory |
| TP | Large linear layers with a strong interconnect | Split matrix computation and weights | all-reduce exposed time |
| PP | The model cannot fit on a single GPU | Place model layers in segments | bubble and stage imbalance |
| EP | MoE routing exists | Distribute expert computation | all-to-all and expert load skew |
| CP / Sequence Parallel | Long-context state becomes a single-rank bottleneck | Split sequence state and Attention work | all-gather, reduce-scatter, or ring communication |
| Serving replica | The model can be hosted by a single instance and requests can execute independently | Scale request throughput and isolate queues | cache locality, sticky session, and tail latency |

![Benefits and costs of parallel candidates](../public/02_PyTorch_Algorithms/49_strategy_tradeoff.svg)

### Step 3: Compare risks and design re-measurement

Ranking candidates is only the beginning. After fixing the same model, batch, sequence length, and precision for each candidate, read capacity, maximum rank time, communication volume, and load distribution. 47 provides `collective / payload_bytes_per_rank / median_max_rank_ms / p95_max_rank_ms`, and 48 adds the paired scheduling benefit on the same basis; only when a real trace provides `exposed_comm_ms` and step time do you compute the `comm_exposed_ratio` used by 49.

| When a plan has been ranked near the top | Evidence to keep | What requires revising the strategy |
| --- | --- | --- |
| DP + ZeRO | Per-GPU peak memory, collective time | Memory drops but synchronization time grows significantly |
| TP | all-reduce payload, exposed time, matrix throughput | Insufficient interconnect makes communication dominant |
| PP | bubble ratio, per-stage duration, micro-batch count | One stage slows the whole pipeline for a long time |
| EP | all-to-all time, expert token distribution | Hot experts or dispatch cause a long tail |
| CP / Sequence Parallel | Sequence communication volume, exposed communication time, single-rank state | Communication growth cancels the long-context capacity benefit |
| Serving replica | Per-replica queues, cache hits, P95 / P99 | Throughput increases but the request or cache distribution stays skewed |

### Step 4: CPU mechanism implementation — from constraints to candidate plans

The problem area uses normalized signals to simulate strategy selection: first identify the strongest pressure, then combine model capacity, interconnect, structure, context length, and Serving workload to generate candidates, and finally give the primary strategy, compatible candidates, and re-measurement evidence. The values of `signals` are between 0 and 1; `constraints` represents the model and cluster conditions.

| Task and purpose | Known conditions | Completion criteria | Test verification |
| --- | --- | --- | --- |
| TODO 1: Identify the primary pressure and keep secondary risks | `classify_parallel_bottleneck` already provides the signal-to-bottleneck mapping | Keep only one primary pressure; the remaining signals that reach the threshold become secondary risks | maximum signal, threshold boundary, and invalid input |
| TODO 2: Compute the relevance of candidates that satisfy the hard constraints and rank them | `rank_parallel_candidates` already provides each candidate's applicability conditions, target pressures, and risks | Infeasible candidates must not enter the list; a primary-pressure match takes precedence over secondary-risk matches | state, MoE, long-context, and Serving conditions |
| TODO 3: Combine compatible plans and form a re-measurement decision | `recommend_parallel_followup` already provides the compatibility relations and the measurement fields for each candidate type | Output the preferred plan, compatible candidates, and `accept / tune / collect_more_evidence` | no candidates, risk-free acceptance, risk tuning, and combination compatibility |


```python
from typing import Any, Dict, List

```


```python
def classify_parallel_bottleneck(signals: Dict[str, float]) -> Dict[str, Any]:
    """Identify the strongest parallelism pressure and keep secondary risks that reach the threshold."""
    if not signals or any(value < 0.0 or value > 1.0 for value in signals.values()):
        raise ValueError('signals 必须非空，且所有值都位于 0–1')
    signal_to_bottleneck = {
        'state_memory_pressure': 'state_memory',
        'activation_memory_pressure': 'activation_memory',
        'comm_exposed_ratio': 'communication',
        'pipeline_bubble_ratio': 'pipeline_bubble',
        'rank_imbalance_ratio': 'load_imbalance',
        'long_context_pressure': 'long_context',
        'serving_queue_pressure': 'serving_queue',
    }
    # TODO 1 (pressure attribution): find the strongest signal and keep the other risks that reach the threshold.
    # primary_signal, severity = ???  # the original signal name and its strength; the strength is the largest.
    # primary = ???  # the mechanism pressure obtained from the signal_to_bottleneck mapping.
    # secondary_risks = ???  # exclude the primary signal, and keep the original strength at or above 0.50.
    raise NotImplementedError
    return {'primary': primary, 'severity': severity, 'secondary_risks': secondary_risks}


def rank_parallel_candidates(summary: Dict[str, Any], constraints: Dict[str, bool]) -> List[Dict[str, Any]]:
    """Filter out plans that do not satisfy the hard constraints, then sort by pressure relevance."""
    primary = summary['primary']
    secondary = set(summary['secondary_risks'])
    profiles = [
        {'name': 'dp_zero', 'eligible': primary == 'state_memory', 'pressures': {'state_memory'}, 'risk_pressures': {'communication'}, 'risk': 'inspect_collective_frequency'},
        {'name': 'tp', 'eligible': constraints.get('large_linear_layer', False) and constraints.get('strong_interconnect', False), 'pressures': {'state_memory', 'communication'}, 'risk_pressures': {'communication'}, 'risk': 'inspect_all_reduce_exposure'},
        {'name': 'pp', 'eligible': primary in {'activation_memory', 'pipeline_bubble'} or not constraints.get('model_fits_single_gpu', True), 'pressures': {'activation_memory', 'pipeline_bubble'}, 'risk_pressures': {'pipeline_bubble'}, 'risk': 'inspect_bubble_and_stage_balance'},
        {'name': 'ep', 'eligible': constraints.get('has_moe', False), 'pressures': {'load_imbalance', 'communication'}, 'risk_pressures': {'load_imbalance', 'communication'}, 'risk': 'inspect_expert_load_and_all_to_all'},
        {'name': 'cp', 'eligible': constraints.get('long_context', False), 'pressures': {'long_context', 'communication'}, 'risk_pressures': {'communication'}, 'risk': 'inspect_sequence_collective_exposure'},
        {'name': 'replica', 'eligible': constraints.get('serving_workload', False) and constraints.get('model_fits_single_gpu', True), 'pressures': {'serving_queue', 'load_imbalance'}, 'risk_pressures': {'load_imbalance'}, 'risk': 'inspect_queue_balance_and_cache_locality'},
    ]
    candidates = []
    for profile in profiles:
        if not profile['eligible']:
            continue
        # TODO 2 (candidate ranking): a primary-pressure match weighs more than a secondary-risk match.
        # primary_match = ???  # whether the primary pressure belongs to the set of pressures the candidate can handle.
        # secondary_matches = ???  # the number of intersections between the secondary risks and the candidate's pressure set.
        # score = ???  # a primary-pressure match counts 3 points, and each secondary risk counts 1 point.
        raise NotImplementedError
        if score > 0:
            known_pressures = {primary} | secondary
            risk = profile['risk'] if known_pressures & profile['risk_pressures'] else None
            candidates.append({'name': profile['name'], 'score': score, 'risk': risk})
    return sorted(candidates, key=lambda item: (-item['score'], item['name']))


def recommend_parallel_followup(
    summary: Dict[str, Any],
    ranked: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Turn the preferred candidate, compatible combinations, and risks into the next round of re-measurement planning."""
    if not ranked or ranked[0]['score'] <= 0:
        return {
            'decision': 'collect_more_evidence',
            'plan': None,
            'reason': '没有足够强的约束支持某个并行候选',
            'compatible_plans': [],
            'required_measurements': ['peak_memory_mb', 'step_time_ms'],
        }

    candidate = ranked[0]
    compatibility = {
        'dp_zero': {'tp', 'pp'}, 'tp': {'dp_zero', 'pp', 'cp', 'ep'},
        'pp': {'dp_zero', 'tp'}, 'ep': {'dp_zero', 'tp'},
        'cp': {'dp_zero', 'tp'}, 'replica': {'tp', 'pp', 'cp', 'ep'},
    }
    measurements = {
        'dp_zero': ['peak_memory_mb_per_rank', 'payload_bytes_per_rank', 'median_max_rank_ms'],
        'tp': ['payload_bytes_per_rank', 'median_max_rank_ms', 'max_abs_error'],
        'pp': ['bubble_ratio', 'stage_time_ms', 'peak_memory_mb'],
        'ep': ['cross_rank_dispatch_bytes', 'load_skew_ratio', 'p95_max_rank_ms'],
        'cp': ['kv_exchange_bytes_per_rank', 'median_max_rank_ms', 'peak_memory_mb_per_rank'],
        'replica': ['queue_wait_p95_ms', 'cache_hit_rate', 'throughput_requests_per_s'],
    }
    # TODO 3 (re-measurement decision): combine only compatible candidates, and let a known risk trigger tune.
    # compatible_plans = ???  # the names of candidates in ranked[1:] that are compatible with the primary strategy.
    # needs_tuning = ???  # True when a candidate risk or a secondary risk exists.
    # decision = ???  # tune when needs_tuning is true, otherwise accept.
    raise NotImplementedError
    return {
        'decision': decision,
        'plan': candidate['name'],
        'reason': candidate['risk'] or '主压力与候选约束一致',
        'compatible_plans': compatible_plans,
        'required_measurements': measurements[candidate['name']],
    }

```


```python
def test_parallel_bottleneck_classification():
    """The maximum signal becomes the primary pressure; the other signals that reach the threshold are kept as secondary risks."""
    summary = classify_parallel_bottleneck({
        'state_memory_pressure': 0.85, 'activation_memory_pressure': 0.20,
        'comm_exposed_ratio': 0.40, 'pipeline_bubble_ratio': 0.10,
        'rank_imbalance_ratio': 0.55,
    })
    assert summary == {'primary': 'state_memory', 'severity': 0.85, 'secondary_risks': ['load_imbalance']}

def test_parallel_bottleneck_validation():
    """Empty signals and out-of-range strengths must not form parallel candidates."""
    for signals in ({}, {'state_memory_pressure': 1.1}):
        try:
            classify_parallel_bottleneck(signals)
        except ValueError:
            pass
        else:
            raise AssertionError('非法 signals 应抛出 ValueError')

def test_training_state_candidate_gate():
    """State pressure should keep ZeRO and exclude candidates that do not satisfy the hard constraints."""
    ranked = rank_parallel_candidates(
        {'primary': 'state_memory', 'severity': 0.85, 'secondary_risks': []},
        {'model_fits_single_gpu': True, 'strong_interconnect': False, 'large_linear_layer': False, 'has_moe': False},
    )
    assert ranked == [{'name': 'dp_zero', 'score': 3, 'risk': None}]

def test_specialized_candidate_ranking():
    """MoE, long-context, and Serving conditions should activate their respective candidates."""
    cases = [
        ({'primary': 'load_imbalance', 'severity': 0.8, 'secondary_risks': ['communication']}, {'model_fits_single_gpu': True, 'strong_interconnect': True, 'has_moe': True}, 'ep'),
        ({'primary': 'long_context', 'severity': 0.9, 'secondary_risks': ['communication']}, {'model_fits_single_gpu': False, 'strong_interconnect': True, 'long_context': True}, 'cp'),
        ({'primary': 'serving_queue', 'severity': 0.8, 'secondary_risks': []}, {'model_fits_single_gpu': True, 'serving_workload': True}, 'replica'),
    ]
    for summary, constraints, expected in cases:
        assert rank_parallel_candidates(summary, constraints)[0]['name'] == expected

def test_parallel_followup_accept_and_tune():
    """A risk-free candidate can be accepted, while an existing risk must enter tuning."""
    accepted = recommend_parallel_followup(
        {'primary': 'state_memory', 'severity': 0.85, 'secondary_risks': []},
        [{'name': 'dp_zero', 'score': 3, 'risk': None}],
    )
    assert accepted['decision'] == 'accept'
    assert 'peak_memory_mb_per_rank' in accepted['required_measurements']
    tuned = recommend_parallel_followup(
        {'primary': 'load_imbalance', 'severity': 0.80, 'secondary_risks': ['communication']},
        [{'name': 'ep', 'score': 4, 'risk': 'inspect_expert_load_and_all_to_all'}],
    )
    assert tuned['decision'] == 'tune'
    assert 'load_skew_ratio' in tuned['required_measurements']

def test_parallel_followup_compatibility_and_missing_evidence():
    """Combinations keep only compatible candidates; empty candidates require collecting more evidence."""
    combined = recommend_parallel_followup(
        {'primary': 'state_memory', 'severity': 0.90, 'secondary_risks': []},
        [{'name': 'dp_zero', 'score': 4, 'risk': None}, {'name': 'tp', 'score': 3, 'risk': None}, {'name': 'replica', 'score': 2, 'risk': None}],
    )
    assert combined['compatible_plans'] == ['tp']
    missing = recommend_parallel_followup({'primary': 'communication', 'severity': 0.10, 'secondary_risks': []}, [])
    assert missing['decision'] == 'collect_more_evidence'

test_parallel_bottleneck_classification()
test_parallel_bottleneck_validation()
test_training_state_candidate_gate()
test_specialized_candidate_ranking()
test_parallel_followup_accept_and_tune()
test_parallel_followup_compatibility_and_missing_evidence()
print('parallel strategy selection passed')

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please try to complete the code and pass the tests on your own first.<br>
> If you are running in Colab and get stuck without any idea, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Analysis

### Code


```python
def classify_parallel_bottleneck(signals: Dict[str, float]) -> Dict[str, Any]:
    """Identify the strongest parallelism pressure and keep secondary risks that reach the threshold."""
    if not signals or any(value < 0.0 or value > 1.0 for value in signals.values()):
        raise ValueError('signals 必须非空，且所有值都位于 0–1')
    signal_to_bottleneck = {
        'state_memory_pressure': 'state_memory',
        'activation_memory_pressure': 'activation_memory',
        'comm_exposed_ratio': 'communication',
        'pipeline_bubble_ratio': 'pipeline_bubble',
        'rank_imbalance_ratio': 'load_imbalance',
        'long_context_pressure': 'long_context',
        'serving_queue_pressure': 'serving_queue',
    }
    primary_signal, severity = max(signals.items(), key=lambda item: item[1])
    primary = signal_to_bottleneck[primary_signal]
    secondary_risks = [
        signal_to_bottleneck[name]
        for name, value in signals.items()
        if name != primary_signal and value >= 0.50
    ]
    return {'primary': primary, 'severity': severity, 'secondary_risks': secondary_risks}


def rank_parallel_candidates(summary: Dict[str, Any], constraints: Dict[str, bool]) -> List[Dict[str, Any]]:
    """Filter out plans that do not satisfy the hard constraints, then sort by pressure relevance."""
    primary = summary['primary']
    secondary = set(summary['secondary_risks'])
    profiles = [
        {'name': 'dp_zero', 'eligible': primary == 'state_memory', 'pressures': {'state_memory'}, 'risk_pressures': {'communication'}, 'risk': 'inspect_collective_frequency'},
        {'name': 'tp', 'eligible': constraints.get('large_linear_layer', False) and constraints.get('strong_interconnect', False), 'pressures': {'state_memory', 'communication'}, 'risk_pressures': {'communication'}, 'risk': 'inspect_all_reduce_exposure'},
        {'name': 'pp', 'eligible': primary in {'activation_memory', 'pipeline_bubble'} or not constraints.get('model_fits_single_gpu', True), 'pressures': {'activation_memory', 'pipeline_bubble'}, 'risk_pressures': {'pipeline_bubble'}, 'risk': 'inspect_bubble_and_stage_balance'},
        {'name': 'ep', 'eligible': constraints.get('has_moe', False), 'pressures': {'load_imbalance', 'communication'}, 'risk_pressures': {'load_imbalance', 'communication'}, 'risk': 'inspect_expert_load_and_all_to_all'},
        {'name': 'cp', 'eligible': constraints.get('long_context', False), 'pressures': {'long_context', 'communication'}, 'risk_pressures': {'communication'}, 'risk': 'inspect_sequence_collective_exposure'},
        {'name': 'replica', 'eligible': constraints.get('serving_workload', False) and constraints.get('model_fits_single_gpu', True), 'pressures': {'serving_queue', 'load_imbalance'}, 'risk_pressures': {'load_imbalance'}, 'risk': 'inspect_queue_balance_and_cache_locality'},
    ]
    candidates = []
    for profile in profiles:
        if not profile['eligible']:
            continue
        primary_match = primary in profile['pressures']
        secondary_matches = len(secondary & profile['pressures'])
        score = 3 * int(primary_match) + secondary_matches
        if score > 0:
            known_pressures = {primary} | secondary
            risk = profile['risk'] if known_pressures & profile['risk_pressures'] else None
            candidates.append({'name': profile['name'], 'score': score, 'risk': risk})
    return sorted(candidates, key=lambda item: (-item['score'], item['name']))


def recommend_parallel_followup(
    summary: Dict[str, Any],
    ranked: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Turn the preferred candidate, compatible combinations, and risks into the next round of re-measurement planning."""
    if not ranked or ranked[0]['score'] <= 0:
        return {
            'decision': 'collect_more_evidence',
            'plan': None,
            'reason': '没有足够强的约束支持某个并行候选',
            'compatible_plans': [],
            'required_measurements': ['peak_memory_mb', 'step_time_ms'],
        }

    candidate = ranked[0]
    compatibility = {
        'dp_zero': {'tp', 'pp'},
        'tp': {'dp_zero', 'pp', 'cp', 'ep'},
        'pp': {'dp_zero', 'tp'},
        'ep': {'dp_zero', 'tp'},
        'cp': {'dp_zero', 'tp'},
        'replica': {'tp', 'pp', 'cp', 'ep'},
    }
    compatible_plans = [
        item['name'] for item in ranked[1:]
        if item['name'] in compatibility[candidate['name']]
    ]
    measurements = {
        'dp_zero': ['peak_memory_mb_per_rank', 'payload_bytes_per_rank', 'median_max_rank_ms'],
        'tp': ['payload_bytes_per_rank', 'median_max_rank_ms', 'max_abs_error'],
        'pp': ['bubble_ratio', 'stage_time_ms', 'peak_memory_mb'],
        'ep': ['cross_rank_dispatch_bytes', 'load_skew_ratio', 'p95_max_rank_ms'],
        'cp': ['kv_exchange_bytes_per_rank', 'median_max_rank_ms', 'peak_memory_mb_per_rank'],
        'replica': ['queue_wait_p95_ms', 'cache_hit_rate', 'throughput_requests_per_s'],
    }
    needs_tuning = candidate['risk'] is not None or bool(summary['secondary_risks'])
    decision = 'tune' if needs_tuning else 'accept'
    return {
        'decision': decision,
        'plan': candidate['name'],
        'reason': candidate['risk'] or '主压力与候选约束一致',
        'compatible_plans': compatible_plans,
        'required_measurements': measurements[candidate['name']],
    }

```

### Analysis

The problem completes pressure attribution, candidate ranking, and re-measurement decision in sequence. The answer keeps the rule table and control flow of the problem area and only fills in the corresponding mechanism judgments.

**TODO 1: Identify the primary pressure and keep secondary risks**

- The maximum signal determines the single primary pressure, and the other signals that reach the threshold are kept as secondary risks; input validation prevents empty signals and out-of-range strengths from entering strategy selection.
- The attribution test verifies the primary pressure, threshold filtering, and invalid input at the same time.

**TODO 2: Rank candidates by hard constraints and pressure relevance**

- Candidates first pass the model structure, interconnect, and workload conditions, and then their match with the primary pressure and secondary risks is compared.
- The specialized tests cover training state, MoE, long context, and Serving respectively, confirming that infeasible candidates do not enter the list.

**TODO 3: Form compatible combinations and a re-measurement decision**

- `compatible_plans` keeps only candidates that can be stacked with the preferred plan; a known risk or secondary risk triggers `tune`.
- The decision test covers the four paths of acceptance, tuning, combination compatibility, and insufficient evidence.

## Related Reading

After comparing the partitioning objects of training state, tensors, layers, sequences, experts, and request replicas, you can continue reading parallel framework implementations and distributed benchmarks to verify whether the candidate combinations are reliable.

- [Megatron-LM original paper](https://arxiv.org/abs/2104.04473)
- [DeepSpeed official repository](https://github.com/microsoft/DeepSpeed)
- [79. Distributed Parallel Benchmark](./79_Distributed_Parallel_Benchmark.md)
- [80. MoE Expert Parallel Benchmark](./80_MoE_Expert_Parallel_Benchmark.md)
