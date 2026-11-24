# 69. Prefix Caching Benchmark | 前缀缓存基准

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `inference optimization`, `prefix cache`, `benchmark comparison` | **Audience:** learners who understand cache reuse and need to compare serving options

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/69_Prefix_Caching_Benchmark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

A repeated system prompt may save a large amount of prefill, or it may yield no benefit because actual hits are insufficient. Retaining more cache also consumes capacity and affects new requests. To decide whether to enable caching, you need to place the performance of the same request set with caching off and on side by side, rather than looking only at the hit rate.

This project starts from cache identity, continuous hits, and capacity records, checks real reuse, request completion, output equivalence, and latency benefit, and obtains a candidate decision under a fixed request distribution.

**Keywords:** cache identity, continuous prefix, hit rate, time to first token, output equivalence

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** use [BASE-CPU](../guide.md#base-cpu) to verify cache identity, prefix keys, and adoption rules.
- **Real serving experiments:** use [INF-VLLM-011-CU128](../topic_discussion/inference_optimization/quickstart.md#inf-vllm-quickstart); see 5.1 for the model and request set.

## Prerequisite Reading

First distinguish the logical prefix that can be reused from the cache blocks actually occupied, then compare whether hits can translate into request benefit.

- [Prefix Matching and Reuse](./24_Prefix_Cache_Matching_and_Reuse.md): the hittable range and the unhit suffix.
- [PagedAttention](./22_vLLM_PagedAttention.md): block granularity, tail-block slack, and physical capacity.
- [Inference Performance Comparison](./66_Inference_Performance_Comparison.md): request pairing, time to first token, and throughput basis.

## Step 1: From shared requests to a paired comparison of the cache switch

Prefix caching reuses K/V that has already been computed, not any fragment of identical text. Model weights, tokenization results, chat templates, adapters, position and attention configuration, cache precision, and access permissions jointly define the shareable state, called the cache namespace. Only when the leading tokens of a request are the same and the computation conditions are consistent is there an opportunity for reuse.

First fix the shared-prefix request set, treat caching off as the baseline and caching on as the candidate, then check backend records and output. Time to first token (TTFT) denotes the time from when a request is issued to when the first content token arrives; skipping repeated prefill may shorten it, but queuing, suffix computation, and output finalization still need to be observed separately.

| Project stage | Input and operation | Evidence to retain |
| --- | --- | --- |
| Define comparison conditions | Fix model version, input, generation rules, and measurement order | The same request and run conditions |
| Identify reusable state | Check cache identity and the range of continuous hits from the start | Actual switch, hits, and capacity observations |
| Real execution | Run the cache-off and cache-on services in sequence | Raw requests, logs, failures, and metrics |
| Form the candidate decision | Jointly check output, latency, throughput, and resources | Adoption, further measurement, or rejection and the next action |

![Prefix caching from identity checks to real reuse](../public/02_PyTorch_Algorithms/69_prefix_cache_benchmark_scope.svg)

## Step 2: The same block content must also belong to the same historical prefix

Full-block caching splits a request into blocks of a fixed token count; the model on this page registers only complete blocks, and the tail residual block continues to be computed. A block's key must include the preceding prefix, and cannot use only "block position + current block content". For example, after processing `[1,2,3,4]` and then `[9,9,5,6]`, the new request `[1,2,5,6]` can reuse only the leading `[1,2]`; the final `[5,6]` appeared in another context earlier and is not the K/V available for this request.

Only by fixing the request set, request order, and warmup process can repeated opportunities be explained. Record the initial prefix establishment and subsequent hot reuse separately; retaining cache occupies physical capacity, and the logical hit length is not equal to the freed memory. The least recently used (LRU) model on this page evicts entries in order of least recent access, while a real system also has to protect active references and in-flight accesses.

| Comparison object | Keep consistent | Change or observation |
| --- | --- | --- |
| Cache off and on | Model, tokenized input, generation rules, concurrency, and repeat count | Change only the prefix cache switch |
| Input distribution | Shared ratio, request order, cold start, and warmup conditions | Hit opportunities and initial establishment cost |
| Logical cache model | The same batch of tokens and namespace | Continuous full-prefix keys, capacity, and LRU eviction |
| Real serving records | Backend version and the same measurement basis | Direct hit counts, capacity, TTFT, and throughput |

## Step 3: Judge request completion, output equivalence, and performance benefit separately

A request returning a non-empty output successfully only confirms completion; a deterministic path also needs to check whether the output for the same request is equivalent, and whether multiple runs with the same configuration are stable. A backend hit record proves that reuse occurred, and the hit rate cannot be inferred backward from lower latency. The request-level hit rate is counted by the number of hit requests, while the token reuse ratio is counted by the number of reused tokens; the two denominators cannot be mixed.

Only after identity, requests, output checks, stability, and direct hit evidence are all present does the candidate compare TTFT and output throughput; physical capacity, eviction, and actual peak values must be looked at separately in the resource report. The current CPU rules do not include memory-limit prediction, and the presence of a cache capacity field does not mean a stress test has passed.

| Observed state | Decision | Next step |
| --- | --- | --- |
| Identity mismatch, real execution failure, or incomplete requests | Reject (reject) | Fix the matching or run problem and keep the failure record |
| Missing hit, metric, output equivalence, or stability evidence | Further measurement (tune) | Do not hand off an adopted candidate; collect the missing evidence |
| Requests complete, but output equivalence or repeat stability does not pass | Adjust (tune) | Keep the performance signal and re-pair after locating the difference |
| Hits hold, but latency and throughput improvements do not meet the target at the same time | Adjust (tune) | Recheck the load and cache maintenance cost |
| Output checks, stability, hits, and both performance goals all pass | Local adoption (accept) | Send only the candidate for the current request distribution to deployment retesting |

## Step 4: Implement cache identity, paired evidence, and the adoption decision

The exercise provides the skeleton for blocking, full prefix keys, LRU, and result statistics. You will complete namespace matching, evidence collection, and adoption rules; the input boolean facts are a summary of checks in a real report for request completion, output equivalence, and repeat stability, not a task semantic quality score. Tests include the same block across contexts, missing identity, missing evidence, and a single performance gate failing.

| Task and purpose | Known conditions | Completion criteria | Test verification |
| --- | --- | --- | --- |
| TODO 1: Check the cache namespace | Weights, tokenizer, template, adapter, position, precision, attention, and permissions | All identities have values and are consistent, and the switch forms an off/on contrast | Field changes, missing identity on both sides, and empty identity |
| TODO 2: Build paired evidence | Baseline, candidate, hits, and each output check | Failures, missing metrics, and quality facts are retained separately | Missing baseline metrics, missing hits, and output equivalence and stability not passing |
| TODO 3: Form the adoption state | Hit rate, TTFT, throughput, and evidence | Adopt only when quality facts pass and both benefits meet the target at the same time | Exact thresholds, a single item falling short, and missing evidence |


```python
from typing import Dict, List
```


```python
# Blocking, eviction, and metric aggregation form the mechanism foundation; the TODOs focus on the namespace, backend evidence, and adoption state.
# CPU results verify evidence relationships and do not replace real cache backend measurements.
def complete_token_blocks(tokens: List[int], block_size: int) -> List[tuple[int, ...]]:
    """Extract only complete token blocks; tokens in a trailing partial block do not participate in cache matching."""
    return [tuple(tokens[start:start + block_size]) for start in range(0, len(tokens) - block_size + 1, block_size)]


def _prefix_block_key(blocks, block_index):
    """The key contains the full history from position zero to the current block, avoiding accidental reuse across contexts."""
    return (block_index, tuple(tuple(block) for block in blocks[:block_index + 1]))


def count_continuous_prefix_hits(blocks, cache):
    """Return the number of continuous hits starting from block position 0.

    blocks is the full block list of the current request; the cache key contains the block position and the full prefix through the current block.
    Return the number of hits before the first miss; later accidental hits are not counted.
    """
    hit_blocks = 0
    for block_index, block in enumerate(blocks):
        if _prefix_block_key(blocks, block_index) not in cache:
            break
        hit_blocks += 1
    return hit_blocks


def write_blocks_with_lru(cache, blocks, clock, capacity_blocks):
    """Write the complete blocks of the current request and return the updated clock and eviction count.

    Writing an existing block again must also refresh its access time; return (clock, eviction_count).
    """
    eviction_count = 0
    for block_index, block in enumerate(blocks):
        clock += 1
        cache[_prefix_block_key(blocks, block_index)] = clock
        if len(cache) > capacity_blocks:
            oldest = min(cache, key=cache.get)
            del cache[oldest]
            eviction_count += 1
    return clock, eviction_count


def simulate_prefix_cache(token_sequences: List[List[int]], block_size: int = 4, capacity_blocks: int = 8) -> Dict[str, object]:
    """Simulate prefix reuse and LRU eviction for complete token blocks; does not measure real backend latency."""
    if block_size <= 0 or capacity_blocks <= 0:
        raise ValueError('block_size 和 capacity_blocks 必须为正数')
    if not isinstance(token_sequences, list) or not all(isinstance(tokens, list) for tokens in token_sequences):
        raise TypeError('token_sequences 必须是 list[list[int]]')
    cache, clock = {}, 0
    reused_tokens = total_prompt_tokens = hit_requests = eviction_count = 0
    for tokens in token_sequences:
        if not tokens:
            continue
        total_prompt_tokens += len(tokens)
        blocks = complete_token_blocks(tokens, block_size)
        hit_blocks = count_continuous_prefix_hits(blocks, cache)
        if hit_blocks:
            hit_requests += 1
        reused_tokens += hit_blocks * block_size
        clock, evicted = write_blocks_with_lru(cache, blocks, clock, capacity_blocks)
        eviction_count += evicted
    request_count = sum(bool(tokens) for tokens in token_sequences)
    return {'total_requests': request_count, 'total_prompt_tokens': total_prompt_tokens,
            'reused_tokens': reused_tokens, 'miss_tokens': total_prompt_tokens - reused_tokens,
            'hit_rate': hit_requests / request_count if request_count else 0.0,
            'token_reuse_rate': reused_tokens / total_prompt_tokens if total_prompt_tokens else 0.0,
            'prefill_work_reduction': reused_tokens / total_prompt_tokens if total_prompt_tokens else 0.0,
            'eviction_count': eviction_count, 'cache_size_blocks': len(cache)}


def summarize_prefix_cache(runs):
    """Aggregate cache run records for the same workload; keep only comparable evidence."""
    if not runs:
        return {'run_count': 0, 'best_hit_rate_run': None, 'avg_hit_rate': 0.0, 'avg_ttft_ms': 0.0}
    required = {'name', 'workload_id', 'hit_rate', 'ttft_ms'}
    if any(not required.issubset(item) for item in runs):
        raise KeyError(f'每条 run 必须包含 {sorted(required)}')
    if len({item['workload_id'] for item in runs}) != 1:
        raise ValueError('缓存汇总必须使用同一 workload_id')
    best = max(runs, key=lambda item: item['hit_rate'])
    return {'run_count': len(runs), 'best_hit_rate_run': best['name'],
            'avg_hit_rate': sum(item['hit_rate'] for item in runs) / len(runs),
            'avg_ttft_ms': sum(item['ttft_ms'] for item in runs) / len(runs)}


def compare_prefix_cache_to_baseline(baseline, candidate):
    """Compute the reuse, TTFT, and overhead changes of candidate relative to baseline under the same workload."""
    required = {'workload_id', 'hit_rate', 'ttft_ms', 'overhead'}
    if not required.issubset(baseline) or not required.issubset(candidate):
        raise KeyError(f'比较记录必须包含 {sorted(required)}')
    if baseline['workload_id'] != candidate['workload_id']:
        raise ValueError('baseline 与 candidate 必须使用同一 workload_id')
    return {'hit_rate_gain': candidate['hit_rate'] - baseline['hit_rate'],
            'ttft_delta_ms': candidate['ttft_ms'] - baseline['ttft_ms'],
            'overhead_delta': candidate['overhead'] - baseline['overhead']}


def prefix_cache_rank_key(candidate):
    """Return the ascending sort key for a cache configuration with qualified evidence.

    A larger hit_rate_gain and smaller ttft_delta_ms and overhead_delta should rank first;
    a negative ttft_delta_ms means the candidate has lower TTFT.
    """
    summary = candidate['comparison']
    return (-summary['hit_rate_gain'], summary['ttft_delta_ms'], summary['overhead_delta'])


def select_prefix_cache_candidate(candidates):
    """Rank after excluding candidates with no hit evidence, failures, or unqualified quality."""
    eligible = [item for item in candidates if item['evidence_ok'] and item['quality_ok']]
    eligible.sort(key=prefix_cache_rank_key)
    return {'candidate_count': len(candidates), 'eligible_count': len(eligible),
            'selected': eligible[0] if eligible else None,
            'rejected_names': [item['name'] for item in candidates if item not in eligible]}


def validate_cache_namespace(baseline, candidate):
    """Check the identities that affect K/V computation and sharing permissions; a missing identity cannot be treated as consistent."""
    namespace_fields = ('model_revision', 'tokenizer_id', 'chat_template', 'adapter_id',
                        'position_key', 'cache_dtype', 'attention_key', 'tenant_key')
    mismatches = [field for field in namespace_fields
                  if baseline.get(field) in (None, '') or candidate.get(field) in (None, '')
                  or baseline.get(field) != candidate.get(field)]
    # TODO 1: The namespace has values and is consistent, and the policy switch forms an off/on contrast.
    # ==========================================
    # TODO 1: Check cache identity and the switch contrast.
    # ==========================================
    # namespace_ok = ???  # All identities have values and are consistent.
    # change_ok = ???  # The baseline has caching off and the candidate has caching on.
    raise NotImplementedError("请完成 TODO 1：namespace_ok、change_ok")
    issues = list(mismatches) + ([] if change_ok else ['prefix_cache_enabled'])
    return {'contract_ok': namespace_ok and change_ok, 'issues': issues}


def build_prefix_cache_pair_evidence(baseline, candidate):
    """Check the metrics and output facts of both groups; keep missing metrics empty rather than filling them with zero."""
    contract = validate_cache_namespace(baseline, candidate)
    failures = [name for name, record in (('baseline', baseline), ('candidate', candidate)) if record.get('failure')]
    required_metrics = ('hit_rate', 'ttft_ms', 'throughput_tps', 'output_complete',
                        'cache_capacity_blocks', 'output_equivalent', 'repeat_stable')
    missing = [f'{name}.{field}' for name, record in (('baseline', baseline), ('candidate', candidate))
               for field in required_metrics if record.get(field) is None]
    # ==========================================
    # TODO 2: Distinguish hard failures from missing evidence.
    # ==========================================
    # hard_failures = ???  # The set of identity problems and run failures.
    # missing_evidence = ???  # Observed fields missing from either group.
    raise NotImplementedError("请完成 TODO 2：hard_failures、missing_evidence")
    if candidate.get('backend_cache_hit_observed') is not True:
        missing_evidence.append('backend_cache_hit')
    def difference(field, reverse=False):
        """Compute the candidate improvement when metrics from both sides are present."""
        left, right = baseline.get(field), candidate.get(field)
        return None if left is None or right is None else (left - right if reverse else right - left)
    return {'hard_failures': hard_failures, 'missing_evidence': missing_evidence,
            'hit_rate': candidate.get('hit_rate'),
            'ttft_gain_ms': difference('ttft_ms', reverse=True),
            'throughput_gain': difference('throughput_tps'),
            'output_ok': baseline.get('output_complete') is True and candidate.get('output_complete') is True,
            'output_equivalent': baseline.get('output_equivalent') is True and candidate.get('output_equivalent') is True,
            'repeat_stable': baseline.get('repeat_stable') is True and candidate.get('repeat_stable') is True,
            'cache_capacity_blocks': candidate.get('cache_capacity_blocks')}


def decide_prefix_cache_candidate(evidence, min_hit_rate, min_ttft_gain_ms, min_throughput_gain):
    """Form the local adoption state according to requests, output checks, hits, and the two performance goals."""
    if evidence['hard_failures']:
        return {'decision': 'reject', 'next_action': 'repair_namespace_or_backend'}
    if evidence['missing_evidence']:
        return {'decision': 'tune', 'next_action': 'collect_cache_execution_evidence'}
    if not evidence['output_ok']:
        return {'decision': 'reject', 'next_action': 'inspect_request_outputs'}
    if not evidence['output_equivalent'] or not evidence['repeat_stable']:
        return {'decision': 'tune', 'next_action': 'resolve_output_equivalence_and_stability'}
    # TODO 3: The three gates of hits, TTFT, and throughput must all be satisfied at the same time.
    # ==========================================
    # TODO 3: Combine the hit rate with the two performance gates.
    # ==========================================
    # reuse_ok = ???  # True when all three lower bounds are satisfied.
    raise NotImplementedError("请完成 TODO 3：reuse_ok")
    if reuse_ok:
        return {'decision': 'accept', 'next_action': 'promote_fixed_workload_result'}
    return {'decision': 'tune', 'next_action': 'inspect_workload_and_cache_cost'}

```

## Test

Check the prefix context, identity and switch, real hit evidence, and output checks and the joint performance gates separately.

```python
# This test section verifies the cache mechanism, candidate configuration ranking, and the report skeleton for the same workload.
def _prefix_cache_sequences():
    """Construct three requests: a shared prefix, a partial hit, and a completely unrelated one."""
    return [[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 9, 10], [20, 21, 22, 23, 24, 25, 26, 27]]

def _cache_report(name, hit_rate, ttft_ms, overhead, evidence=True, quality=True):
    """Construct an explicit metric record usable for cache configuration ranking under the same workload."""
    return {'name': name, 'workload_id': 'shared-prefix-v1', 'hit_rate': hit_rate, 'ttft_ms': ttft_ms,
            'overhead': overhead, 'evidence_ok': evidence, 'quality_ok': quality}

def test_continuous_block_hits():
    """Verify that continuous prefix hits cannot skip the first miss."""
    cache = {_prefix_block_key([(1, 2), (3, 4)], 0): 1,
             _prefix_block_key([(1, 2), (3, 4)], 1): 2}
    assert count_continuous_prefix_hits([(1, 2), (3, 4), (5, 6)], cache) == 2
    assert count_continuous_prefix_hits([(9, 9), (3, 4)], cache) == 0

def test_lru_write_and_eviction():
    """Verify the capacity limit, access-time refresh on re-access, and tail-block miss."""
    cache = {_prefix_block_key([(1, 2)], 0): 1}
    _, evicted = write_blocks_with_lru(cache, [(3, 4), (5, 6)], 1, 2)
    assert len(cache) == 2 and evicted == 1
    previous_clock = cache[_prefix_block_key([(3, 4)], 0)]
    refreshed_clock, no_extra_eviction = write_blocks_with_lru(cache, [(3, 4)], 3, 2)
    assert cache[_prefix_block_key([(3, 4)], 0)] == refreshed_clock > previous_clock and no_extra_eviction == 0
    simulated = simulate_prefix_cache(_prefix_cache_sequences(), block_size=2, capacity_blocks=4)
    assert simulated['reused_tokens'] == 6 and simulated['eviction_count'] > 0
    tail_case = simulate_prefix_cache([[1, 2, 3, 4, 5], [1, 2, 3, 4, 9]], block_size=4, capacity_blocks=8)
    assert tail_case['reused_tokens'] == 4
    for invalid in ({'block_size': 0}, {'capacity_blocks': 0}):
        try:
            simulate_prefix_cache([[1, 2]], **invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('非法缓存参数应明确拒绝')

def test_candidate_ranking_and_contract():
    """Verify that evidence and quality gates precede ranking by cache benefit."""
    baseline = _cache_report('off', 0., 130, 0.)
    small = _cache_report('small', .5, 100, .03)
    large = _cache_report('large', .7, 95, .08)
    candidates = [{'name': item['name'], 'evidence_ok': item['evidence_ok'], 'quality_ok': item['quality_ok'],
                   'comparison': compare_prefix_cache_to_baseline(baseline, item)} for item in [small, large]]
    assert select_prefix_cache_candidate(candidates)['selected']['name'] == 'large'
    blocked = {'name': 'blocked', 'evidence_ok': False, 'quality_ok': False,
               'comparison': {**candidates[1]['comparison'], 'hit_rate_gain': 99}}
    assert select_prefix_cache_candidate([blocked])['selected'] is None
    assert summarize_prefix_cache([baseline, small])['best_hit_rate_run'] == 'small'
    try:
        compare_prefix_cache_to_baseline(baseline, {**small, 'workload_id': 'other'})
    except ValueError:
        pass
    else:
        raise AssertionError('不同 workload 不应直接比较缓存收益')

def _cache_project_record(enabled, hit_rate, ttft_ms, throughput_tps, output_complete, cache_capacity_blocks):
    """Construct project records with a consistent namespace and only the cache switch differing."""
    return {'model_revision': 'commit', 'tokenizer_id': 'tokenizer', 'chat_template': 'template-v1',
            'adapter_id': 'none', 'position_key': 'rope-v1', 'prefix_cache_enabled': enabled,
            'backend_cache_hit_observed': enabled, 'hit_rate': hit_rate, 'ttft_ms': ttft_ms,
            'throughput_tps': throughput_tps, 'output_complete': output_complete,
            'cache_capacity_blocks': cache_capacity_blocks, 'failure': None,
            'cache_dtype': 'bfloat16', 'attention_key': 'causal', 'tenant_key': 'shared-scope',
            'output_equivalent': True, 'repeat_stable': True}


def test_cache_project_contract_and_evidence():
    """Verify the namespace, direct hits, output completeness, and serving benefit gates."""
    baseline = _cache_project_record(False, 0.0, 130.0, 80.0, True, 37000)
    candidate = _cache_project_record(True, 0.65, 95.0, 84.0, True, 37000)
    assert validate_cache_namespace(baseline, candidate)['contract_ok']
    assert not validate_cache_namespace(baseline, {**candidate, 'chat_template': 'other'})['contract_ok']
    evidence = build_prefix_cache_pair_evidence(baseline, candidate)
    assert evidence['hard_failures'] == [] and evidence['missing_evidence'] == []
    assert decide_prefix_cache_candidate(evidence, 0.5, 20.0, 2.0)['decision'] == 'accept'
    no_path = build_prefix_cache_pair_evidence(baseline, {**candidate, 'backend_cache_hit_observed': False})
    assert decide_prefix_cache_candidate(no_path, 0.5, 20.0, 2.0)['decision'] == 'tune'
    bad_output = build_prefix_cache_pair_evidence(baseline, {**candidate, 'output_complete': False})
    assert decide_prefix_cache_candidate(bad_output, 0.5, 20.0, 2.0)['decision'] == 'reject'


def test_prefix_keys_do_not_mix_histories():
    """Block content at the same position is identical, but different history still cannot be reused."""
    sequences = [[1, 2, 3, 4], [9, 9, 5, 6], [1, 2, 5, 6]]
    result = simulate_prefix_cache(sequences, block_size=2, capacity_blocks=16)
    assert result['reused_tokens'] == 2
    assert result['hit_rate'] == 1 / 3


def test_missing_identity_and_quality_cannot_pass():
    """Both missing identities is not the same; adoption is not allowed when quality facts are incomplete."""
    baseline = _cache_project_record(False, 0.0, 130., 80., True, 37000)
    candidate = _cache_project_record(True, 0.65, 95., 84., True, 37000)
    for key in ('model_revision', 'cache_dtype', 'tenant_key', 'attention_key'):
        left, right = dict(baseline), dict(candidate)
        left.pop(key); right.pop(key)
        assert not validate_cache_namespace(left, right)['contract_ok']
    for key in ('output_equivalent', 'repeat_stable'):
        evidence = build_prefix_cache_pair_evidence(baseline, {**candidate, key: False})
        assert decide_prefix_cache_candidate(evidence, 0.5, 20., 2.)['decision'] == 'tune'
    evidence = build_prefix_cache_pair_evidence({**baseline, 'ttft_ms': None}, candidate)
    assert 'baseline.ttft_ms' in evidence['missing_evidence']
    assert decide_prefix_cache_candidate(evidence, 0.5, 20., 2.)['decision'] == 'tune'
    for update in ({'ttft_ms': 125.}, {'throughput_tps': 81.}):
        evidence = build_prefix_cache_pair_evidence(baseline, {**candidate, **update})
        assert decide_prefix_cache_candidate(evidence, 0.5, 20., 2.)['decision'] == 'tune'


def test_prefix_cache_benchmark_template():
    """Run all CPU cache mechanism tests in this section."""
    test_continuous_block_hits()
    test_lru_write_and_eviction()
    test_candidate_ranking_and_contract()
    test_cache_project_contract_and_evidence()
    test_prefix_keys_do_not_mix_histories()
    test_missing_identity_and_quality_cannot_pass()
    print('测试通过：缓存命名空间、后端证据与采用状态均通过。')

try:
    test_prefix_cache_benchmark_template()
except NotImplementedError:
    print('请先完成 TODO 部分的代码！')
    raise
```

---

🛑 **STOP HERE**

Complete the exercise and run the tests first, then expand the reference code.

<br><br><br><br><br><br><br><br><br><br>
## Reference Code and Explanation

### Code


```python
# Blocking, eviction, and metric aggregation form the mechanism foundation; the TODOs focus on the namespace, backend evidence, and adoption state.
# CPU results verify evidence relationships and do not replace real cache backend measurements.
def complete_token_blocks(tokens: List[int], block_size: int) -> List[tuple[int, ...]]:
    """Extract only complete token blocks; tokens in a trailing partial block do not participate in cache matching."""
    return [tuple(tokens[start:start + block_size]) for start in range(0, len(tokens) - block_size + 1, block_size)]


def _prefix_block_key(blocks, block_index):
    """The key contains the full history from position zero to the current block, avoiding accidental reuse across contexts."""
    return (block_index, tuple(tuple(block) for block in blocks[:block_index + 1]))


def count_continuous_prefix_hits(blocks, cache):
    """Return the number of continuous hits starting from block position 0."""
    # Mechanism: position and token content together form the key; stop after the first miss.
    hit_blocks = 0
    for block_index, block in enumerate(blocks):
        if _prefix_block_key(blocks, block_index) not in cache:
            break
        hit_blocks += 1
    return hit_blocks


def write_blocks_with_lru(cache, blocks, clock, capacity_blocks):
    """Write the complete blocks of the current request and return the updated clock and eviction count."""
    # Mechanism: access refreshes the clock; when capacity is exceeded, evict the least recently accessed block.
    eviction_count = 0
    for block_index, block in enumerate(blocks):
        clock += 1
        cache[_prefix_block_key(blocks, block_index)] = clock
        while len(cache) > capacity_blocks:
            oldest = min(cache, key=cache.get)
            del cache[oldest]
            eviction_count += 1
    return clock, eviction_count


def simulate_prefix_cache(token_sequences: List[List[int]], block_size: int = 4, capacity_blocks: int = 8) -> Dict[str, object]:
    """Simulate prefix reuse and LRU eviction for complete token blocks; does not measure real backend latency."""
    if block_size <= 0 or capacity_blocks <= 0:
        raise ValueError('block_size 和 capacity_blocks 必须为正数')
    if not isinstance(token_sequences, list) or not all(isinstance(tokens, list) for tokens in token_sequences):
        raise TypeError('token_sequences 必须是 list[list[int]]')
    cache, clock = {}, 0
    reused_tokens = total_prompt_tokens = hit_requests = eviction_count = 0
    for tokens in token_sequences:
        if not tokens:
            continue
        total_prompt_tokens += len(tokens)
        blocks = complete_token_blocks(tokens, block_size)
        hit_blocks = count_continuous_prefix_hits(blocks, cache)
        if hit_blocks:
            hit_requests += 1
        reused_tokens += hit_blocks * block_size
        clock, evicted = write_blocks_with_lru(cache, blocks, clock, capacity_blocks)
        eviction_count += evicted
    request_count = sum(bool(tokens) for tokens in token_sequences)
    return {'total_requests': request_count, 'total_prompt_tokens': total_prompt_tokens,
            'reused_tokens': reused_tokens, 'miss_tokens': total_prompt_tokens - reused_tokens,
            'hit_rate': hit_requests / request_count if request_count else 0.0,
            'token_reuse_rate': reused_tokens / total_prompt_tokens if total_prompt_tokens else 0.0,
            'prefill_work_reduction': reused_tokens / total_prompt_tokens if total_prompt_tokens else 0.0,
            'eviction_count': eviction_count, 'cache_size_blocks': len(cache)}


def summarize_prefix_cache(runs):
    """Aggregate cache run records for the same workload; keep only comparable evidence."""
    if not runs:
        return {'run_count': 0, 'best_hit_rate_run': None, 'avg_hit_rate': 0.0, 'avg_ttft_ms': 0.0}
    required = {'name', 'workload_id', 'hit_rate', 'ttft_ms'}
    if any(not required.issubset(item) for item in runs):
        raise KeyError(f'每条 run 必须包含 {sorted(required)}')
    if len({item['workload_id'] for item in runs}) != 1:
        raise ValueError('缓存汇总必须使用同一 workload_id')
    best = max(runs, key=lambda item: item['hit_rate'])
    return {'run_count': len(runs), 'best_hit_rate_run': best['name'],
            'avg_hit_rate': sum(item['hit_rate'] for item in runs) / len(runs),
            'avg_ttft_ms': sum(item['ttft_ms'] for item in runs) / len(runs)}


def compare_prefix_cache_to_baseline(baseline, candidate):
    """Compute the reuse, TTFT, and overhead changes of candidate relative to baseline under the same workload."""
    required = {'workload_id', 'hit_rate', 'ttft_ms', 'overhead'}
    if not required.issubset(baseline) or not required.issubset(candidate):
        raise KeyError(f'比较记录必须包含 {sorted(required)}')
    if baseline['workload_id'] != candidate['workload_id']:
        raise ValueError('baseline 与 candidate 必须使用同一 workload_id')
    return {'hit_rate_gain': candidate['hit_rate'] - baseline['hit_rate'],
            'ttft_delta_ms': candidate['ttft_ms'] - baseline['ttft_ms'],
            'overhead_delta': candidate['overhead'] - baseline['overhead']}


def prefix_cache_rank_key(candidate):
    """Return the ascending sort key for a cache configuration with qualified evidence."""
    summary = candidate['comparison']
    # Ranking basis: more reuse, lower TTFT, and lower maintenance overhead rank first.
    return (-summary['hit_rate_gain'], summary['ttft_delta_ms'], summary['overhead_delta'])


def select_prefix_cache_candidate(candidates):
    """Rank after excluding candidates with no hit evidence, failures, or unqualified quality."""
    eligible = [item for item in candidates if item['evidence_ok'] and item['quality_ok']]
    eligible.sort(key=prefix_cache_rank_key)
    return {'candidate_count': len(candidates), 'eligible_count': len(eligible),
            'selected': eligible[0] if eligible else None,
            'rejected_names': [item['name'] for item in candidates if item not in eligible]}


def validate_cache_namespace(baseline, candidate):
    """Check the identities that affect K/V computation and sharing permissions; a missing identity cannot be treated as consistent."""
    namespace_fields = ('model_revision', 'tokenizer_id', 'chat_template', 'adapter_id',
                        'position_key', 'cache_dtype', 'attention_key', 'tenant_key')
    mismatches = [field for field in namespace_fields
                  if baseline.get(field) in (None, '') or candidate.get(field) in (None, '')
                  or baseline.get(field) != candidate.get(field)]
    # TODO 1: The namespace has values and is consistent, and the policy switch forms an off/on contrast.
    namespace_ok = not mismatches
    change_ok = baseline.get('prefix_cache_enabled') is False and candidate.get('prefix_cache_enabled') is True
    issues = list(mismatches) + ([] if change_ok else ['prefix_cache_enabled'])
    return {'contract_ok': namespace_ok and change_ok, 'issues': issues}


def build_prefix_cache_pair_evidence(baseline, candidate):
    """Check the metrics and output facts of both groups; keep missing metrics empty rather than filling them with zero."""
    contract = validate_cache_namespace(baseline, candidate)
    failures = [name for name, record in (('baseline', baseline), ('candidate', candidate)) if record.get('failure')]
    required_metrics = ('hit_rate', 'ttft_ms', 'throughput_tps', 'output_complete',
                        'cache_capacity_blocks', 'output_equivalent', 'repeat_stable')
    missing = [f'{name}.{field}' for name, record in (('baseline', baseline), ('candidate', candidate))
               for field in required_metrics if record.get(field) is None]
    hard_failures = list(contract['issues']) + failures
    missing_evidence = list(missing)
    if candidate.get('backend_cache_hit_observed') is not True:
        missing_evidence.append('backend_cache_hit')
    def difference(field, reverse=False):
        """Compute the candidate improvement when metrics from both sides are present."""
        left, right = baseline.get(field), candidate.get(field)
        return None if left is None or right is None else (left - right if reverse else right - left)
    return {'hard_failures': hard_failures, 'missing_evidence': missing_evidence,
            'hit_rate': candidate.get('hit_rate'),
            'ttft_gain_ms': difference('ttft_ms', reverse=True),
            'throughput_gain': difference('throughput_tps'),
            'output_ok': baseline.get('output_complete') is True and candidate.get('output_complete') is True,
            'output_equivalent': baseline.get('output_equivalent') is True and candidate.get('output_equivalent') is True,
            'repeat_stable': baseline.get('repeat_stable') is True and candidate.get('repeat_stable') is True,
            'cache_capacity_blocks': candidate.get('cache_capacity_blocks')}


def decide_prefix_cache_candidate(evidence, min_hit_rate, min_ttft_gain_ms, min_throughput_gain):
    """Form the local adoption state according to requests, output checks, hits, and the two performance goals."""
    if evidence['hard_failures']:
        return {'decision': 'reject', 'next_action': 'repair_namespace_or_backend'}
    if evidence['missing_evidence']:
        return {'decision': 'tune', 'next_action': 'collect_cache_execution_evidence'}
    if not evidence['output_ok']:
        return {'decision': 'reject', 'next_action': 'inspect_request_outputs'}
    if not evidence['output_equivalent'] or not evidence['repeat_stable']:
        return {'decision': 'tune', 'next_action': 'resolve_output_equivalence_and_stability'}
    # TODO 3: The three gates of hits, TTFT, and throughput must all be satisfied at the same time.
    reuse_ok = (evidence['hit_rate'] >= min_hit_rate
                and evidence['ttft_gain_ms'] >= min_ttft_gain_ms
                and evidence['throughput_gain'] >= min_throughput_gain)
    if reuse_ok:
        return {'decision': 'accept', 'next_action': 'promote_fixed_workload_result'}
    return {'decision': 'tune', 'next_action': 'inspect_workload_and_cache_cost'}

```

### Explanation

#### TODO 1: Constrain cache identity

- The same text may correspond to different K/V under different weights, positions, or adapters; a missing identity also cannot be interpreted as the same. The off/on switch is the only policy change in this experiment.
- The tests change identity fields one at a time, then remove fields from both sides at the same time, distinguishing "both unknown" from "confirmed consistent".

#### TODO 2: Preserve the distinction between failures and missing evidence

- Namespace errors and run failures block comparison; when hits, baseline metrics, or output checks are missing, the evidence that was not obtained should be kept, rather than filled in with zero values.
- The tests remove explicit metrics and hit records, and separately set output equivalence and repeat stability to fail, confirming that these facts enter the decision.

#### TODO 3: Satisfy both correct reuse and performance conditions

- Request completion does not equal output equivalence; after output checks and stability both pass, the three conditions of hit rate, TTFT improvement, and throughput improvement are judged with a conjunction.
- The tests make one performance improvement meet the target while the other does not, ensuring that adoption cannot rely on a single good number; the historical v4 continues to follow the tune in the real evidence record.

## Step 5 (Optional): GPU and backend experiments — a real prefix cache comparison

Run the cache-off and cache-on paths separately with the same shared-prefix requests; save the grouped JSON for each run, then read the evidence from the manifest and form the project decision.

| CPU verified | Supplemented by the real environment | Output of this page |
| --- | --- | --- |
| Full prefix identity, cache ledger, evidence, and adoption rules | Real hits, request outputs, latency, throughput, and resource records with caching off/on | Raw JSON, pairing manifest, and candidate decision under the current load |

### 5.1 Environment and fixed workload

Use [INF-VLLM-011-CU128](../topic_discussion/inference_optimization/quickstart.md#inf-vllm-quickstart); the fixed model and request configuration are registered for the single-GPU experiment, and actual capacity and execution capability are confirmed by the current preflight and real run.

This experiment answers one specific question: on the same set of shared-prefix requests, does enabling prefix cache bring an observable benefit. First record the experiment contract, then let G0 and G1 change only the cache policy; the model, backend, request distribution, generation length, concurrency, and measurement process remain consistent.

| Experiment element | Contract for this round | How G0 / G1 stay consistent | Evidence output |
|:---|:---|:---|:---|
| Experiment object | G0 cache off; G1 prefix cache | Use the same model revision, backend, and service version | Two comparable result sets |
| Fixed workload | shared-prefix request file, generation length, batch / concurrency | Use the same request order and tokenization result | Unified workload record |
| Measurement process | warmup, repeat count, timeout, and output length | Both groups use the same process | Reviewable JSON results |
| Sole variable | cache policy | G0 off, G1 enables only prefix cache | Hit, latency, throughput, and resource comparison |

![Prefix cache GPU/backend controlled experiment contract](../public/02_PyTorch_Algorithms/69_prefix_cache_gpu_contract.svg)


```python
# 5.1: The only editable configuration. Change this place first, then run 5.2–5.6.
RUN_REAL_BACKEND = False  # Default is False: change to True to start the real G0/G1 service comparison.
RUN_LABEL = 'replace_with_unique_label'  # Change to a unique label for a formal retest; JSON from old labels is kept as historical evidence.
SEMANTIC_ID = 'INF-PREFIX-CACHE'
SCHEMA_VERSION = 'inference-benchmark/v1'
MODEL_ID = 'Qwen/Qwen2.5-0.5B-Instruct'  # G0/G1 use the same model and revision.
WORKLOAD = 'benchmarks/workloads/prefix_reuse_long.jsonl'  # Long shared prefix; both groups must use the same frozen request set.
EXECUTION_ORDER = 'baseline_then_candidate'  # Options: baseline_then_candidate / candidate_then_baseline; a reverse retest needs a new label.
NUM_PROMPTS = 30  # Cycle the workload in a fixed order without changing the unique request set.
CONCURRENCY = 1  # Isolate prefix cache first; concurrency sweeps belong to 70 and are not mixed into this page.
REPEATS = 3  # Avoid treating a single serving fluctuation as a cache conclusion.
WARMUP = 5  # Warmup is not included in formal statistics; G1's warmup also establishes reusable entries.
MAX_TOKENS = 64  # Both groups keep the same generation length.
BACKEND = 'vllm'  # Changing the backend should form a new dedicated comparison.
DTYPE = 'bfloat16'  # Record the dtype actually selected by the backend; both groups must be consistent.

MAX_MODEL_LEN = 2048  # G0/G1 fix the same KV capacity limit.
GPU_MEMORY_UTILIZATION = 0.80
ENFORCE_EAGER = True
RUN_ID = RUN_LABEL  # Derived internal identifier; do not modify separately.
MANIFEST_PATH = f'benchmarks/results/69_manifest_{RUN_ID}.json'  # Comparison manifest.
CANONICAL_GROUPS = (
    {'name': 'g0_cache_off', 'role': 'baseline', 'cache_policy': 'off', 'enabled': False},
    {'name': 'g1_prefix_cache', 'role': 'candidate', 'cache_policy': 'prefix_cache', 'enabled': True},
)
GROUPS = CANONICAL_GROUPS if EXECUTION_ORDER == 'baseline_then_candidate' else tuple(reversed(CANONICAL_GROUPS))
```

### 5.2 Environment startup check

Confirm that the shared-prefix workload can be read, and record the backend, GPU, and cache switch. The preflight results are used to explain the cause of a subsequent startup failure or missing hit metrics.

| Check item | What needs confirmation | Purpose of the record |
|:---|:---|:---|
| Model and backend | G0/G1 use the same model revision and service version | Keep the comparison conditions consistent |
| GPU and runtime | GPU, driver, CUDA, PyTorch, dtype | Re-collect after an environment change |
| workload and switch | Request file, port, cache policy | Confirm that the shared-prefix requests and policy can be loaded |
| Hit evidence | backend metrics, logs, or a dedicated interface | The hit rate cannot be inferred backward from TTFT or throughput |


```python
# 5.2: Only read the 5.1 configuration and check run conditions; do not start a service.
from pathlib import Path
from tools.inference_project_runtime import locate_repo_root
import importlib.util
import torch

REPO_ROOT = locate_repo_root()  # Runtime infrastructure: anchor the repository-relative paths from 5.1 to the project root.
WORKLOAD_FILE = REPO_ROOT / WORKLOAD
MANIFEST_FILE = REPO_ROOT / MANIFEST_PATH
preflight = {
    'workload_exists': WORKLOAD_FILE.is_file(), 'backend': BACKEND,
    'cuda_available': torch.cuda.is_available(),
    'vllm_on_current_kernel': importlib.util.find_spec('vllm') is not None,
}
print('prefix cache preflight:', preflight)
```

### 5.3 Candidate and comparison contract check

This cell only verifies that the request set declared in 5.1, the two cache policies, and the output paths are comparable; it does not define experiment parameters again.


```python
from pathlib import Path
from tools.backend_runtime import start_vllm as loaded_start_vllm

if '--no-enable-prefix-caching' not in loaded_start_vllm.__code__.co_consts:
    raise RuntimeError(
        '当前 Kernel 仍加载旧版 backend_runtime，无法构造 cache-off 基线；'
        '请重启 Kernel 后从 5.1 重新运行。'
    )
if not WORKLOAD_FILE.is_file():
    raise FileNotFoundError(f'找不到共享前缀 workload：{WORKLOAD_FILE}')
if EXECUTION_ORDER not in {'baseline_then_candidate', 'candidate_then_baseline'}:
    raise ValueError('EXECUTION_ORDER 只能是 baseline_then_candidate 或 candidate_then_baseline')
if {group['name'] for group in GROUPS} != {'g0_cache_off', 'g1_prefix_cache'}:
    raise ValueError('本页必须保留 cache off 与 prefix cache 两个受控组')
if NUM_PROMPTS <= 0 or WARMUP < 0 or REPEATS <= 0:
    raise ValueError('num_prompts、repeats 必须为正数，warmup 不能为负数')
project_config = {
    'model': MODEL_ID, 'backend': BACKEND, 'dtype': DTYPE, 'workload': WORKLOAD,
    'generated_tokens': MAX_TOKENS, 'num_prompts': NUM_PROMPTS,
    'concurrency': CONCURRENCY, 'warmup': WARMUP, 'repeats': REPEATS,
    'execution_order': EXECUTION_ORDER,
    'groups': [item['name'] for item in GROUPS],
}
print(project_config)
```

### 5.4 Run the experiment and save raw JSON

Run G0 and G1 in the order declared in 5.1. Each group completes warmup before measurement; the per-group report and this manifest record only the raw configuration, request results, cache observations, and failure information. The conclusion is generated separately by 5.6 and cannot be written back into these raw files.

| Branch | Execution content | Raw artifact |
| --- | --- | --- |
| G0 | cache off, fixed shared-prefix workload | `69_g0_cache_off_...json` |
| G1 | prefix cache, all other conditions unchanged | `69_g1_prefix_cache_...json` |
| manifest | Summarize the two groups, result paths, and run status for this run | `69_manifest_...json` |

```python
# 5.4: Run G0/G1; record prefix-cache observations while the service is still running, then save the grouped JSON.
from pathlib import Path
import json
import re
import urllib.request
from tools.inference_project_runtime import runtime_snapshot, start_optional_vllm, stop_optional_vllm, run_backend_benchmark
from tools.project_runtime import save_json_record_once


def observe_prefix_cache(base_url, log_handle):
    """Record cache hit evidence from the current vLLM's /metrics and service logs."""
    observation = {
        'hit_rate': None,
        'cache_queries': None,
        'cache_hits': None,
        'cache_capacity_blocks': None,
        'hit_rate_evidence': None,
        'metrics_source': f'{base_url}/metrics',
        'prefix_cache_enabled': None,
        'prefix_cache_metric_series': [],
        'log_path': getattr(log_handle, 'name', None),
    }
    try:
        with urllib.request.urlopen(f'{base_url}/metrics', timeout=10) as response:
            metric_text = response.read().decode('utf-8', errors='replace')
        series = []
        for line in metric_text.splitlines():
            normalized = line.lower()
            if 'prefix' in normalized and 'cache' in normalized and not line.startswith('#'):
                series.append(line)
        observation['prefix_cache_metric_series'] = series
        config_line = next((line for line in series if 'cache_config_info' in line), '')
        enabled = re.search(r'enable_prefix_caching=\"(True|False)\"', config_line)
        if enabled:
            observation['prefix_cache_enabled'] = enabled.group(1) == 'True'
        queries = re.search(r'prefix_cache_queries_total[^}]*}\s+([0-9.]+)', metric_text)
        hits = re.search(r'prefix_cache_hits_total[^}]*}\s+([0-9.]+)', metric_text)
        blocks = re.search(r'num_gpu_blocks=\"([0-9]+)\"', config_line)
        if queries and hits:
            observation['cache_queries'] = float(queries.group(1))
            observation['cache_hits'] = float(hits.group(1))
            if observation['cache_queries'] > 0:
                observation['hit_rate'] = round(observation['cache_hits'] / observation['cache_queries'], 6)
        if blocks:
            observation['cache_capacity_blocks'] = int(blocks.group(1))
        if series:
            observation['hit_rate_evidence'] = 'vllm_metrics_prefix_cache_series'
    except Exception as exc:
        observation['metrics_error'] = str(exc)

    try:
        log_handle.flush()
        log_text = Path(log_handle.name).read_text(encoding='utf-8', errors='replace')
        matches = re.findall(r'Prefix cache hit rate:\s*([0-9.]+)%', log_text)
        if matches:
            observation['hit_rate'] = round(float(matches[-1]) / 100.0, 6)
            observation['hit_rate_evidence'] = 'vllm_server_log_prefix_cache_hit_rate'
    except Exception as exc:
        observation['log_parse_error'] = str(exc)
    return observation


if RUN_REAL_BACKEND:
    final_paths = {group['name']: REPO_ROOT / f"benchmarks/results/69_{group['name']}_{BACKEND}_{RUN_ID}.json" for group in GROUPS}
    raw_paths = {group['name']: REPO_ROOT / f"benchmarks/results/69_{group['name']}_{BACKEND}_raw_{RUN_ID}.json" for group in GROUPS}
    collisions = [path for path in (*final_paths.values(), *raw_paths.values(), MANIFEST_FILE) if path.exists()]
    if collisions:
        raise FileExistsError(f'当前 RUN_LABEL 已有结果，请更换标签：{collisions}')
    reports = []
    for group in GROUPS:
        result_path = final_paths[group['name']]
        raw_result_path = raw_paths[group['name']]
        server = log_path = None
        try:
            server, log_path, port, selected_dtype, _ = start_optional_vllm(
                model_id=MODEL_ID, model_source='auto', dtype=DTYPE,
                served_model_name=MODEL_ID, enable_prefix_caching=group['enabled'],
                max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
                enforce_eager=ENFORCE_EAGER,
                log_path=REPO_ROOT / f"benchmarks/results/69_{group['name']}_{BACKEND}_{RUN_ID}.log",
            )
            base_url = f'http://127.0.0.1:{port}'
            report = run_backend_benchmark(
                project='69', base_url=base_url, model=MODEL_ID,
                label=f"{BACKEND}-{group['name']}", output=str(raw_result_path), workload=str(WORKLOAD_FILE),
                backend=BACKEND, batch=1, max_tokens=MAX_TOKENS, num_prompts=NUM_PROMPTS,
                concurrency=CONCURRENCY, warmup=WARMUP, repeats=REPEATS, dtype=selected_dtype,
                cache_policy=group['cache_policy'], include_requests=True,
            )
            report.update({'schema_version': SCHEMA_VERSION, 'semantic_id': SEMANTIC_ID, 'run_label': RUN_LABEL, 'run_mode': 'real_backend', 'raw_result_path': str(raw_result_path)})
            report['strategy_metrics'] = observe_prefix_cache(base_url, log_path)
            save_json_record_once(result_path, report)
            reports.append({'group': group, 'role': group['role'], 'report_path': str(result_path),
                            'status': report.get('status', 'ok'), 'quality': report.get('quality', {'status': 'not_evaluated'}),
                            'failure': report.get('failure'), 'evidence_level': 'real_backend_paired'})
        except Exception as error:
            failure_record = {'schema_version': SCHEMA_VERSION, 'semantic_id': SEMANTIC_ID, 'project': '69', 'run_label': RUN_LABEL, 'run_mode': 'real_backend', 'status': 'failed', 'group': group, 'failure': {'type': type(error).__name__, 'message': str(error)}}
            if not result_path.exists():
                save_json_record_once(result_path, failure_record)
            reports.append({'group': group, 'role': group['role'], 'report_path': str(result_path),
                            'status': 'failed', 'quality': {'status': 'failed'},
                            'failure': {'failure_reason': str(error), 'retest_path': 'recheck_backend_and_cache_policy'},
                            'evidence_level': 'backend_execution_failure'})
        finally:
            if server is not None:
                stop_optional_vllm(server, log_path)
    manifest = {'schema_version': 'inference-project-manifest/v1', 'semantic_id': SEMANTIC_ID, 'project': '69', 'run_label': RUN_LABEL, 'run_mode': 'real_backend',
        'experiment': 'prefix_cache_reuse', 'config': project_config, 'environment': runtime_snapshot(), 'groups': reports,
        'artifact': {'manifest_path': MANIFEST_PATH, 'group_result_paths': [item['report_path'] for item in reports]},
        'failure': [item for item in reports if item.get('status') != 'ok'] or None,
        'quality': {'status': 'not_evaluated'}, 'evidence_level': 'real_backend_paired',
        'decision': {'decision': 'tune', 'reason': '运行 5.5、5.6 汇总命中、质量和性能证据后再判断'},}
    output = MANIFEST_FILE
    save_json_record_once(output, manifest)
    print(f'对照清单已保存: {output}')
else:
    print('实验未启动：确认 5.1 条件后，将 RUN_REAL_BACKEND 改为 True。')
```

### 5.5 Read raw results and normalize evidence

Read the G0/G1 JSON referenced by the manifest one by one, and confirm that both groups share the model, backend, dtype, workload, generation length, and concurrency. What is checked here is whether requests return completely; "non-empty output" is not described as a model quality evaluation; semantic quality must be provided by an independent evaluation set or task criteria.

| Group | Sole change | Cache mechanism evidence | Request completion and performance | Evidence purpose |
| --- | --- | --- | --- | --- |
| G0 | cache off | Actual switch is off | TTFT / TPOT / throughput / memory; successful and failed requests | A comparable baseline |
| G1 | prefix cache | Actual switch, hit rate, evidence source | Same basis as G0; request completion status | Determine whether reuse brings a net benefit |
| Failure record | unsupported / OOM / failed | Collected fields | failure reason, retest path | Not averaged together with successful runs |

```python
# 5.5 Read the grouped JSON, check the shared configuration, and normalize hit, quality, and performance evidence.
import json
from pathlib import Path
from tools.inference_project_runtime import locate_repo_root

REPO_ROOT = locate_repo_root()
RESULT_CONFIG_FIELDS = ('model', 'backend', 'dtype', 'workload', 'generated_tokens', 'concurrency')


def scalar_metric(metrics, name, statistic='p50'):
    """Read a scalar metric or a nested percentile."""
    value = metrics.get(name)
    if isinstance(value, dict):
        return value.get(statistic)
    return value


def read_prefix_result(result_path):
    """Read a single-group report, flatten latency percentiles, and retain traceable cache observation sources."""
    result_path = Path(result_path)
    if not result_path.is_absolute():
        result_path = REPO_ROOT / result_path
    if not result_path.exists():
        return {'path': str(result_path), 'status': 'missing'}
    raw = json.loads(result_path.read_text(encoding='utf-8'))
    normalized = raw.get('normalized_result') or raw
    config = raw.get('config') or normalized.get('config', {})
    raw_metrics = raw.get('metrics') or normalized.get('metrics', {})
    results = raw.get('results') or []
    expected = raw.get('workload', {}).get('requests')
    successful = raw_metrics.get('successful_requests')
    failed = raw_metrics.get('failed_requests')
    nonempty_outputs = all(bool(item.get('output_text', '')) for item in results if item.get('ok'))
    quality_status = 'passed' if expected == successful and failed == 0 and nonempty_outputs else 'not_evaluated'
    strategy = raw.get('strategy_metrics') or normalized.get('strategy_metrics', {})
    status = raw.get('status') or normalized.get('status')
    if status in {None, 'not_recorded'}:
        status = 'failed' if raw.get('failure') else 'ok'
    return {
        'path': str(result_path),
        'status': status,
        'config': {field: config.get(field) for field in RESULT_CONFIG_FIELDS},
        'metrics': {
            'ttft_p50_ms': scalar_metric(raw_metrics, 'ttft_ms', 'p50'),
            'ttft_p95_ms': scalar_metric(raw_metrics, 'ttft_ms', 'p95'),
            'tpot_p50_ms': scalar_metric(raw_metrics, 'tpot_ms', 'p50'),
            'tpot_p95_ms': scalar_metric(raw_metrics, 'tpot_ms', 'p95'),
            'throughput_tokens_per_s': raw_metrics.get('output_token_throughput_per_s'),
            'e2e_p95_ms': scalar_metric(raw_metrics, 'e2e_ms', 'p95'),
            'successful_requests': successful,
            'failed_requests': failed,
        },
        'cache_metrics': {field: strategy.get(field) for field in (
            'hit_rate', 'cache_queries', 'cache_hits', 'cache_capacity_blocks', 'hit_rate_evidence',
            'metrics_source', 'prefix_cache_enabled', 'prefix_cache_metric_series', 'log_path',
        )},
        'output_completeness': {'status': quality_status, 'expected_requests': expected,
                                'successful_requests': successful, 'nonempty_outputs': nonempty_outputs},
        'failure': raw.get('failure') or normalized.get('failure', {}),
    }


def summarize_prefix_pair(records):
    """Summarize the paired differences of the cache candidate relative to the baseline."""
    indexed = {item.get('group'): item for item in records}
    g0, g1 = indexed.get('g0_cache_off'), indexed.get('g1_prefix_cache')
    if not g0 or not g1:
        return {}
    base, candidate = g0.get('metrics', {}), g1.get('metrics', {})
    def delta(name):
        left, right = base.get(name), candidate.get(name)
        return None if left is None or right is None else round(right - left, 4)
    return {
        'ttft_p50_delta_ms': delta('ttft_p50_ms'),
        'ttft_p95_delta_ms': delta('ttft_p95_ms'),
        'tpot_p50_delta_ms': delta('tpot_p50_ms'),
        'throughput_delta_tokens_per_s': delta('throughput_tokens_per_s'),
        'e2e_p95_delta_ms': delta('e2e_p95_ms'),
    }


def read_prefix_manifest(manifest_path):
    """Read the manifest and grouped results, and check whether G0/G1 are comparable."""
    manifest_path = Path(manifest_path)
    if not manifest_path.is_absolute():
        manifest_path = REPO_ROOT / manifest_path
    if not manifest_path.exists():
        return {'status': 'not_run', 'manifest': str(manifest_path), 'results': []}
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    groups = manifest.get('groups', [])
    results = []
    for group in groups:
        item = read_prefix_result(group.get('report_path', ''))
        item['group'] = group.get('group', {}).get('name')
        item['role'] = group.get('role')
        if item['status'] == 'missing' and group.get('status') == 'failed':
            item.update({'status': 'failed', 'failure': group.get('failure', {})})
        results.append(item)
    readable = [item for item in results if item.get('status') not in {'missing', 'failed'}]
    signatures = {tuple(item['config'].get(field) for field in RESULT_CONFIG_FIELDS) for item in readable}
    return {
        'status': 'ok', 'manifest': str(manifest_path), 'results': results,
        'shared_config_ok': len(readable) == 2 and len(signatures) == 1,
        'paired_summary': summarize_prefix_pair(results),
        'output_completeness': {item.get('group'): item.get('output_completeness') for item in results},
        'failure': manifest.get('failure'),
    }

prefix_evidence = read_prefix_manifest(globals().get('MANIFEST_PATH', 'benchmarks/results/69_manifest_smoke.json'))
print(json.dumps(prefix_evidence, ensure_ascii=False, indent=2))
```

### 5.6 Form the derived decision

First confirm the comparison basis and direct hit evidence, then look at request completion status, output equivalence, repeat stability, TTFT, throughput, and capacity observations. 5.6 only reads existing evidence and generates a derived decision; it does not modify the G0/G1 raw JSON or manifest.

| Observed result | Decision | Next step |
| --- | --- | --- |
| Hit evidence, requests, output equivalence, and repeat stability all pass, and the performance improvement and capacity overhead are acceptable | `accept` | Expand the request distribution and run regression tests |
| Any quality evidence is missing or fails, hit evidence is missing, or performance signals are inconsistent | `tune` | Add correctness evidence or adjust block, capacity, and eviction policies |
| unsupported, OOM, request failure, or end-to-end performance degrades at the same time | `reject` | Keep the failure record, roll back to cache off, or replace the candidate |

**Current registered results**

| Field | Registered content |
| --- | --- |
| Project and label | Section 69 prefix cache; `rtx5070ti_prefix_cache_v4` |
| Run conditions | RTX 5070 Ti Laptop GPU; paired cache-off and prefix-cache requests |
| Raw evidence | [cache-off log](../../benchmarks/results/69_g0_cache_off_vllm_rtx5070ti_prefix_cache_v4.log), [prefix-cache log](../../benchmarks/results/69_g1_prefix_cache_vllm_rtx5070ti_prefix_cache_v4.log) |
| Formal evidence | [Evidence record](../../benchmarks/results/69_evidence_record_rtx5070ti_prefix_cache_v4.json) |
| Manifest and handoff | [Result manifest](../../benchmarks/results/69_manifest_rtx5070ti_prefix_cache_v4.json) is the raw run manifest, and its decision field is a placeholder before the run; the final conclusion is based on the [evidence record](../../benchmarks/results/69_evidence_record_rtx5070ti_prefix_cache_v4.json), and no section 72 adoption handoff was generated |
| Conclusion | `tune`: hits and latency benefit hold, but output equivalence and repeat stability after enabling cache did not pass |

```python
# 5.6 Gives a derived decision based only on the 5.5 evidence; does not modify the raw JSON or manifest written by 5.4.
def decide_prefix_cache_evidence(evidence, registered_quality=None):
    """Check pairing, quality, and cache hit evidence, then judge the performance trade-off for the current workload."""
    if evidence.get('status') != 'ok':
        return {'decision': 'tune', 'reason': '尚未获得可读取的分组结果'}
    if evidence.get('failure'):
        return {'decision': 'reject', 'reason': '存在 backend 失败记录'}
    records = {item.get('group'): item for item in evidence.get('results', [])}
    g0, g1 = records.get('g0_cache_off'), records.get('g1_prefix_cache')
    if not g0 or not g1 or not evidence.get('shared_config_ok'):
        return {'decision': 'tune', 'reason': 'G0/G1 结果或共同配置尚未完整'}
    if any(item.get('output_completeness', {}).get('status') != 'passed' for item in (g0, g1)):
        return {'decision': 'reject', 'reason': 'G0 或 G1 请求未完整返回，不能解释缓存性能'}
    quality = registered_quality or {}
    exact = quality.get('exact_output_equivalence') or {}
    stability = quality.get('repeat_stability') or {}
    if exact.get('status') != 'passed' or exact.get('matched') != exact.get('total'):
        return {'decision': 'tune', 'reason': '输出等价性未通过；性能收益不能替代缓存正确性核对'}
    g0_stability = stability.get('g0_cache_off') or {}
    g1_stability = stability.get('g1_prefix_cache') or {}
    if (not g0_stability or not g1_stability
            or g0_stability.get('stable_prompt_groups') != g0_stability.get('total_prompt_groups')
            or g1_stability.get('stable_prompt_groups') != g1_stability.get('total_prompt_groups')):
        return {'decision': 'tune', 'reason': '重复运行稳定性证据缺失或未通过'}
    g0_cache, g1_cache = g0.get('cache_metrics', {}), g1.get('cache_metrics', {})
    if g0_cache.get('prefix_cache_enabled') is not False or g1_cache.get('prefix_cache_enabled') is not True:
        return {'decision': 'reject', 'reason': 'G0/G1 的实际 prefix-cache 开关未形成关闭/开启对照'}
    if (g1_cache.get('hit_rate') is None or not g1_cache.get('hit_rate_evidence')
            or g1_cache.get('cache_capacity_blocks') is None):
        return {'decision': 'tune', 'reason': '缺少来自 backend 指标或服务日志的直接命中证据'}
    base, candidate = g0.get('metrics', {}), g1.get('metrics', {})
    ttft95_0, ttft95_1 = base.get('ttft_p95_ms'), candidate.get('ttft_p95_ms')
    throughput_0, throughput_1 = base.get('throughput_tokens_per_s'), candidate.get('throughput_tokens_per_s')
    if None in {ttft95_0, ttft95_1, throughput_0, throughput_1}:
        return {'decision': 'tune', 'reason': 'TTFT P95 或输出吞吐字段不完整'}
    if ttft95_1 < ttft95_0 and throughput_1 > throughput_0:
        return {
            'decision': 'accept',
            'reason': '当前共享前缀 workload 中，直接命中证据、请求完整性、TTFT P95 与吞吐对照均通过',
            'scope': '单卡、单并发、固定共享前缀 workload；输出完整性已检查，但未覆盖高并发、驱逐压力或语义质量评测',
        }
    if ttft95_1 > ttft95_0 and throughput_1 < throughput_0:
        return {'decision': 'reject', 'reason': '缓存配置使 TTFT P95 与吞吐同时退化'}
    return {'decision': 'tune', 'reason': '命中存在但性能信号不一致；升级共享前缀长度或并发后复测'}

quality_path = REPO_ROOT / f'benchmarks/results/69_evidence_record_{RUN_LABEL}.json'
registered_record = json.loads(quality_path.read_text(encoding='utf-8')) if quality_path.is_file() else {}
prefix_cache_decision = decide_prefix_cache_evidence(
    globals().get('prefix_evidence', {}), registered_record.get('quality'))
print({'decision': prefix_cache_decision, 'evidence_source': '5.5_and_registered_evidence',
       'quality_record': str(quality_path), 'quality_record_found': quality_path.is_file()})
```

## Related Reading

Continue checking the lifecycle, index implementation, and scheduling coordination; real hit statistics come from backend metrics or logs, not backward inference from latency.
- [Cache Lifecycle](./37_KV_Cache_Lifecycle_and_Capacity_Control.md): active references, eviction, and reclamation.
- [Radix Index](./34_SGLang_RadixAttention.md): shared paths and reusable object boundaries.
- [70. Serving Scheduler Benchmark](./70_Serving_Scheduler_Benchmark.md)
- [Automatic Prefix Caching (vLLM open-source implementation documentation)](https://docs.vllm.ai/en/latest/design/prefix_caching/)
- [Radix Cache (SGLang open-source implementation)](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/radix_cache.py)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention (paper)](https://arxiv.org/abs/2309.06180)


