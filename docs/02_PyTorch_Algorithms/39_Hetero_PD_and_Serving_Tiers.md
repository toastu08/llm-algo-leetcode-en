# 39. Hetero PD and Serving Tiers | 异构 PD 与服务分层
**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `inference optimization`, `serving`, `hetero PD`, `SLO` | **Audience:** inference serving learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/39_Hetero_PD_and_Serving_Tiers.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

When Prefill and Decode are not merely in different logical pools but run on resources with different compute, memory, bandwidth, or backend capability, separation itself is no longer sufficient. The system must also decide where a request should be routed, whether the KV state should be transferred or recomputed, and how to protect the service objective when resources are tight.

This section condenses heterogeneous PD into one checkable decision chain: identify request pressure and the resource profile, choose the state handoff mode, then carry out tiering, fallback, or same-pool handling according to latency and runnability objectives.

**Keywords:** `heterogeneous PD`, `KV handoff`, `routing`, `SLO`, `fallback`
## Prerequisite Reading

**Introduction:** First understand how Chunked Prefill and PD pooling change where a request executes; then compare how compute, memory, and link conditions determine cross-pool handoff, recompute, or staying in the same pool.

- [38. Prefill/Decode Scheduling](./38_Prefill_Decode_Scheduling.md)
- [INF-SERVING-OVERLAP. Serving Overlap and State Handoff](./INF-SERVING-OVERLAP_Serving_Overlap_and_State_Handoff.md)

### Step 1: How request pressure matches heterogeneous resources

Heterogeneous PD starts from matching the request stage with resource capability: Prefill needs burst compute and input bandwidth more, while Decode relies more on sustained KV capacity, stable read bandwidth, and low queueing. Only by writing request pressure and the resource profile into the same ledger can you judge which routing is more suitable.

| Object | Feature to record | Decision it affects |
|---|---|---|
| Prefill-heavy request | prompt length, TTFT target, input-processing pressure | Whether to enter the prefill pool with stronger compute |
| Decode-heavy request | generation length, KV residency, TPOT target | Whether to enter the decode pool with more suitable memory/bandwidth |
| Resource pool | compute capability, available memory, link and backend support | Whether it can take on the corresponding stage |
| Service tier | P95/P99, timeout and quality constraints | Whether queueing, degradation, or fallback is allowed |

![Heterogeneous PD overview: request pressure, resource profile, handoff, and serving actions](../public/02_PyTorch_Algorithms/39_hetero_pd_overview.svg)

### Step 2: Should KV state handoff transfer, recompute, or execute in the same pool

After Prefill completes, Decode needs the existing KV state. When executing across pools, the system can transfer the state, recompute Prefill in the target pool, or stay in the original pool; the state size, link bandwidth, and resource idleness change the cost of the three choices. The routing decision here reads the full transfer time and exposed time, but the overlap timeline and handoff dependencies are defined uniformly by the prerequisite mechanism pages.

| Handoff mode | Suitable condition | Main cost | What must be verified |
|---|---|---|---|
| KV transfer | The link is fast enough that state transfer stays below the recompute budget | Transfer time, communication congestion, compatibility | transfer bytes, handoff ms, P99 |
| Recompute Prefill | The link is slow or the state is hard to share | Extra Prefill computation and TTFT | recompute ms, compute occupancy |
| Stay in the same pool | Cross-pool handoff is costly or resources are not clearly differentiated | Loses the isolation benefit | queue, utilization, tail latency |

![Hetero PD routing and state handoff](../public/02_PyTorch_Algorithms/39_hetero_pd_route.svg)

### Step 3: How serving tiering and fallback protect the SLO

When resource pressure rises, the link degrades, or one pool stays saturated, routing must change with the current risk. Execution compatibility first checks the stage, model revision, health status, and available memory; KV compatibility then checks dtype and layout. When the target pool cannot directly accept the KV but can still run the model, the system can switch to recompute; only when the target pool cannot execute does it keep looking for a fallback pool.

| Trigger signal | Preferred action | Protected objective | What to record |
|---|---|---|---|
| Decode pool memory near the limit | Return to the same pool or limit new admission | Runnability and existing requests | memory pressure, rejection count |
| Handoff exceeds the budget | Choose recompute or same-pool execution | P95/P99 | handoff, recompute, tail latency |
| Queue exceeds the SLO | Route, throttle, or scale out | Wait time and fairness | queue delay, timeout rate |
| Both pools are stable | Keep the current heterogeneous route | Throughput and resource utilization | pool utilization, throughput |
| KV dtype / layout incompatible | Keep the executable target pool and recompute Prefill | Runnability | incompatibility reason, recompute ms |
| Target pool unhealthy or out of memory | Reroute to a compatible fallback pool; reject if there is no candidate | SLO and fault isolation | rejected pool, fallback pool, decision |

### Step 4: Implement resource routing, handoff, and serving actions

The problem area provides request, resource pool, and service pressure inputs, and keeps the skeleton for serving actions and route records. Learners only need to complete four mechanisms: resource classification, handoff cost comparison, capability gates, and failure routing; the tests cover threshold boundaries, fast and slow links, KV incompatibility, primary pool failure, and no available pool.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|---|---|---|---|
| TODO 1 / `classify_resource_need` | Identify the main resource pressure from input and generation length | The long-input, long-generation, and shared classes are mutually exclusive | Three request classes and threshold boundaries |
| TODO 2 / `choose_handoff_mode` | Convert state size and link bandwidth into transfer time | Unify the units before comparing with recompute time | Fast link chooses transfer, slow link chooses recompute |
| TODO 3 / `evaluate_pool_capability` | Separate execution compatibility from KV compatibility | KV incompatibility must not be equated with the pool being unable to execute | Normal, layout-mismatched, and unhealthy pools |
| TODO 4 / `plan_route_with_fallback` | Replan across the primary pool, fallback pools, and rejection | Switch to recompute when the pool can execute but cannot accept the KV | The three paths of KV recompute, pool change, and rejection |

```python
from typing import Dict, List

```


```python
def classify_resource_need(request: Dict[str, int], long_prompt_threshold: int, long_decode_threshold: int) -> str:
    """Return the prefill, decode, or shared resource need based on the prompt and decode length."""
    # TODO 1 (request classification): long prompt goes to prefill, long decode goes to decode, and the rest stay shared.
    # resource_need = ???
    raise NotImplementedError('TODO 1：请完成资源需求分类')


def choose_handoff_mode(link_gbps: float, cache_transfer_mb: float, recompute_ms: float) -> Dict[str, object]:
    """Compare the teaching cost of KV transfer and recompute, and choose the path with the lower cost."""
    if link_gbps <= 0 or cache_transfer_mb < 0 or recompute_ms < 0:
        raise ValueError('链路、状态大小和重算时间必须合法')
    # TODO 2 (state handoff): compute transfer_ms, and choose transfer or recompute.
    # transfer_ms = ???  # Convert cache_transfer_mb to Gb, divide by link_gbps, then convert to ms.
    # mode = ???
    raise NotImplementedError('TODO 2：请完成交接方式选择')


def evaluate_pool_capability(request: Dict[str, object], pool: Dict[str, object]) -> Dict[str, object]:
    """Check whether the resource pool can execute the request, and whether it can directly accept the existing KV state."""
    # TODO 3 (capability gate): judge execution compatibility and KV compatibility separately, and return the failure reasons.
    # capability = ???
    raise NotImplementedError('TODO 3：请完成资源池能力检查')


def plan_route_with_fallback(request: Dict[str, object], primary_pool: Dict[str, object], fallback_pools: List[Dict[str, object]], preferred_handoff: str) -> Dict[str, object]:
    """Try the primary pool first, then look for an executable fallback pool in order, and replan transfer or recompute."""
    # TODO 4 (failure routing): change pools when not executable; switch to recompute when the KV is incompatible but the pool is executable; reject when no pool is available.
    # route = ???
    raise NotImplementedError('TODO 4：请完成失败路由与回退重规划')


def select_serving_action(memory_pressure: float, queue_delay_ms: float, slo_queue_budget_ms: float) -> Dict[str, str]:
    """Choose a routing, fallback, or throttling action between resource pressure and queue waiting."""
    if memory_pressure > 0.9:
        return {'action': 'fallback_to_shared', 'protect': 'residency'}
    if queue_delay_ms > slo_queue_budget_ms:
        return {'action': 'route_or_throttle', 'protect': 'latency'}
    return {'action': 'keep_heterogeneous_route', 'protect': 'throughput'}


def build_route_record(request: Dict[str, object], route: Dict[str, object], action: Dict[str, str]) -> Dict[str, str]:
    """Organize the resource need, actual route, and serving action into a reviewable record."""
    return {
        'resource_need': str(request.get('resource_need', 'shared')),
        'selected_pool': str(route['selected_pool']),
        'execution_mode': str(route['execution_mode']),
        'route_decision': str(route['decision']),
        'service_action': action['action'],
        'protect': action['protect'],
    }

```


```python
# Mechanism tests: check resource classification, handoff, capability gates, failure routing, and serving actions separately.
REQUEST = {'stage': 'decode', 'model_revision': 'rev-a', 'kv_dtype': 'float16', 'kv_layout': 'paged-v1', 'required_memory_gb': 8}
PRIMARY_POOL = {'pool_id': 'decode-a', 'supported_stages': ['decode'], 'model_revision': 'rev-a', 'kv_dtype': 'float16', 'kv_layout': 'paged-v1', 'available_memory_gb': 16, 'healthy': True}

def test_resource_need_classification():
    """Verify the threshold boundaries of the request pressure labels."""
    assert classify_resource_need({'prompt_tokens': 3000, 'decode_tokens': 64}, 2048, 256) == 'prefill'
    assert classify_resource_need({'prompt_tokens': 128, 'decode_tokens': 512}, 2048, 256) == 'decode'
    assert classify_resource_need({'prompt_tokens': 800, 'decode_tokens': 128}, 2048, 256) == 'shared'


def test_handoff_mode_selection():
    """Verify the choice between transfer cost and recompute cost."""
    fast_link = choose_handoff_mode(link_gbps=200, cache_transfer_mb=100, recompute_ms=12)
    assert fast_link == {'mode': 'transfer', 'transfer_ms': 4.0, 'recompute_ms': 12}
    slow_link = choose_handoff_mode(link_gbps=25, cache_transfer_mb=100, recompute_ms=12)
    assert slow_link['mode'] == 'recompute'


def test_pool_capability_matrix():
    """Verify that execution compatibility and KV compatibility are two different gate layers."""
    compatible = evaluate_pool_capability(REQUEST, PRIMARY_POOL)
    assert compatible['can_execute'] is True and compatible['can_accept_kv'] is True

    layout_mismatch = evaluate_pool_capability(REQUEST, {**PRIMARY_POOL, 'kv_layout': 'contiguous'})
    assert layout_mismatch['can_execute'] is True
    assert layout_mismatch['can_accept_kv'] is False
    assert 'kv_layout_mismatch' in layout_mismatch['reasons']

    unhealthy = evaluate_pool_capability(REQUEST, {**PRIMARY_POOL, 'healthy': False})
    assert unhealthy['can_execute'] is False


def test_fallback_replanning():
    """Verify that KV incompatibility triggers recompute, primary pool failure triggers a pool change, and no available pool triggers rejection."""
    recompute = plan_route_with_fallback(REQUEST, {**PRIMARY_POOL, 'kv_layout': 'contiguous'}, [], 'transfer')
    assert recompute['selected_pool'] == 'decode-a'
    assert recompute['execution_mode'] == 'recompute'
    assert recompute['decision'] == 'primary'

    fallback = {**PRIMARY_POOL, 'pool_id': 'decode-b'}
    rerouted = plan_route_with_fallback(REQUEST, {**PRIMARY_POOL, 'healthy': False}, [fallback], 'transfer')
    assert rerouted['selected_pool'] == 'decode-b'
    assert rerouted['decision'] == 'reroute'

    rejected = plan_route_with_fallback(REQUEST, {**PRIMARY_POOL, 'available_memory_gb': 2}, [], 'transfer')
    assert rejected['decision'] == 'reject'
    assert rejected['selected_pool'] == 'none'


def test_serving_action_policy():
    """Verify that memory pressure takes precedence over queue delay in the serving action."""
    memory_action = select_serving_action(memory_pressure=0.92, queue_delay_ms=20, slo_queue_budget_ms=80)
    assert memory_action == {'action': 'fallback_to_shared', 'protect': 'residency'}
    latency_action = select_serving_action(memory_pressure=0.4, queue_delay_ms=120, slo_queue_budget_ms=80)
    assert latency_action == {'action': 'route_or_throttle', 'protect': 'latency'}


def test_route_record_contract():
    """Verify that the route record keeps the target pool, execution mode, and protected objective."""
    route = plan_route_with_fallback(REQUEST, PRIMARY_POOL, [], 'transfer')
    action = select_serving_action(memory_pressure=0.4, queue_delay_ms=120, slo_queue_budget_ms=80)
    record = build_route_record({'resource_need': 'decode'}, route, action)
    assert record == {'resource_need': 'decode', 'selected_pool': 'decode-a', 'execution_mode': 'transfer', 'route_decision': 'primary', 'service_action': 'route_or_throttle', 'protect': 'latency'}


def test_heterogeneous_pd_policy():
    """Aggregate the classification, compatibility, fallback, and serving action tests for heterogeneous PD."""
    try:
        test_resource_need_classification()
        test_handoff_mode_selection()
        test_pool_capability_matrix()
        test_fallback_replanning()
        test_serving_action_policy()
        test_route_record_contract()
        print('✅ 异构 PD 路由机制测试通过：资源分类、handoff、能力门槛、失败路由和服务动作均通过。')
    except NotImplementedError:
        raise
    except (NameError, AttributeError, TypeError, ValueError, AssertionError) as error:
        raise NotImplementedError('请先完成 TODO 代码或检查字段名！') from error


test_heterogeneous_pd_policy()

```

## Reference Code and Analysis

### Code


```python
def classify_resource_need(request: Dict[str, int], long_prompt_threshold: int, long_decode_threshold: int) -> str:
    """Return the prefill, decode, or shared resource need based on the prompt and decode length."""
    # TODO 1: Select the request's main pressure from the two lengths.
    prompt_tokens = request.get('prompt_tokens', 0)
    decode_tokens = request.get('decode_tokens', 0)
    if prompt_tokens > long_prompt_threshold and decode_tokens <= long_decode_threshold:
        return 'prefill'
    if decode_tokens > long_decode_threshold and prompt_tokens <= long_prompt_threshold:
        return 'decode'
    return 'shared'


def choose_handoff_mode(link_gbps: float, cache_transfer_mb: float, recompute_ms: float) -> Dict[str, object]:
    """Compare the teaching cost of KV transfer and recompute, and choose the path with the lower cost."""
    if link_gbps <= 0 or cache_transfer_mb < 0 or recompute_ms < 0:
        raise ValueError('链路、状态大小和重算时间必须合法')
    # TODO 2: Convert MB to Gb, estimate transfer_ms, then compare it with recompute_ms.
    transfer_ms = (cache_transfer_mb * 8) / link_gbps
    mode = 'transfer' if transfer_ms <= recompute_ms else 'recompute'
    return {'mode': mode, 'transfer_ms': round(transfer_ms, 4), 'recompute_ms': recompute_ms}


def evaluate_pool_capability(request: Dict[str, object], pool: Dict[str, object]) -> Dict[str, object]:
    """Check whether the resource pool can execute the request, and whether it can directly accept the existing KV state."""
    # TODO 3: Execution compatibility governs runnability, and KV compatibility then checks dtype and layout.
    reasons: List[str] = []
    stage = str(request.get('stage', 'decode'))
    supported_stages = set(pool.get('supported_stages', []))
    if not bool(pool.get('healthy', False)):
        reasons.append('unhealthy')
    if stage not in supported_stages:
        reasons.append('unsupported_stage')
    if request.get('model_revision') != pool.get('model_revision'):
        reasons.append('model_revision_mismatch')
    if float(pool.get('available_memory_gb', 0.0)) < float(request.get('required_memory_gb', 0.0)):
        reasons.append('insufficient_memory')

    can_execute = not reasons
    kv_reasons: List[str] = []
    if request.get('kv_dtype') != pool.get('kv_dtype'):
        kv_reasons.append('kv_dtype_mismatch')
    if request.get('kv_layout') != pool.get('kv_layout'):
        kv_reasons.append('kv_layout_mismatch')
    can_accept_kv = can_execute and not kv_reasons
    return {
        'pool_id': str(pool.get('pool_id', 'unknown')),
        'can_execute': can_execute,
        'can_accept_kv': can_accept_kv,
        'reasons': reasons + kv_reasons,
    }


def plan_route_with_fallback(request: Dict[str, object], primary_pool: Dict[str, object], fallback_pools: List[Dict[str, object]], preferred_handoff: str) -> Dict[str, object]:
    """Try the primary pool first, then look for an executable fallback pool in order, and replan transfer or recompute."""
    # TODO 4: Change pools when capability fails; only when the KV is incompatible, keep the target pool and switch to recompute.
    if preferred_handoff not in {'transfer', 'recompute'}:
        raise ValueError('preferred_handoff 必须是 transfer 或 recompute')
    candidates = [primary_pool, *fallback_pools]
    rejected_reasons: Dict[str, List[str]] = {}
    for index, pool in enumerate(candidates):
        capability = evaluate_pool_capability(request, pool)
        pool_id = capability['pool_id']
        if not capability['can_execute']:
            rejected_reasons[pool_id] = list(capability['reasons'])
            continue
        execution_mode = preferred_handoff
        if preferred_handoff == 'transfer' and not capability['can_accept_kv']:
            execution_mode = 'recompute'
        return {
            'selected_pool': pool_id,
            'execution_mode': execution_mode,
            'decision': 'primary' if index == 0 else 'reroute',
            'reasons': list(capability['reasons']),
            'rejected_pools': rejected_reasons,
        }
    return {
        'selected_pool': 'none',
        'execution_mode': 'none',
        'decision': 'reject',
        'reasons': ['no_executable_pool'],
        'rejected_pools': rejected_reasons,
    }


def select_serving_action(memory_pressure: float, queue_delay_ms: float, slo_queue_budget_ms: float) -> Dict[str, str]:
    """Choose a routing, fallback, or throttling action between resource pressure and queue waiting."""
    # Skeleton policy: memory pressure takes precedence over queue waiting; keep the heterogeneous route when both are normal.
    if memory_pressure > 0.9:
        return {'action': 'fallback_to_shared', 'protect': 'residency'}
    if queue_delay_ms > slo_queue_budget_ms:
        return {'action': 'route_or_throttle', 'protect': 'latency'}
    return {'action': 'keep_heterogeneous_route', 'protect': 'throughput'}


def build_route_record(request: Dict[str, object], route: Dict[str, object], action: Dict[str, str]) -> Dict[str, str]:
    """Organize the resource need, actual route, and serving action into a reviewable record."""
    return {
        'resource_need': str(request.get('resource_need', 'shared')),
        'selected_pool': str(route['selected_pool']),
        'execution_mode': str(route['execution_mode']),
        'route_decision': str(route['decision']),
        'service_action': action['action'],
        'protect': action['protect'],
    }

```

### Analysis

#### TODO 1: Classify resource pressure

- **Mechanism:** Long input with short generation uses prefilling resources first, short input with long generation uses decoding resources first, and the remaining requests take the shared path.
- **Invariant:** The three classes are mutually exclusive and cover all valid requests.
- **Test evidence:** The tests cover the three request classes and the threshold boundaries.

#### TODO 2: Choose the state handoff mode

- **Mechanism:** Convert the state size and link bandwidth into transfer time, then compare it with the recompute time.
- **Invariant:** The handoff path is kept only when the transfer is faster and the state is compatible.
- **Test evidence:** A fast link and a slow link trigger transfer and recompute respectively.

#### TODO 3: Check resource pool capability

- **Mechanism:** The execution capability check covers the stage, model revision, health status, and memory; the state acceptance capability further checks the KV data type and layout.
- **Invariant:** Being unable to directly accept the KV does not mean being unable to execute; the request can still enter the target pool through recompute.
- **Test evidence:** The tests distinguish a normal pool, a layout mismatch, and an unhealthy pool.

#### TODO 4: Implement failure routing and fallback replanning

- **Mechanism:** When the primary pool cannot directly accept the state, switch to recompute; when the primary pool cannot execute, try the fallback pools in order.
- **Invariant:** Never route to an unhealthy resource pool; when there is no executable candidate, rejection is mandatory.
- **Test evidence:** The tests cover primary pool success, KV recompute, pool change, and total failure.
### Real GPU / backend verification exit

Step 4 in this section verifies resource classification, handoff admission, capability gates, and failure fallback. The synthetic KV movement and matrix recompute are only a cost lower bound; they cannot express the real network, worker queues, state serialization, and backend synchronization, so they do not count as GPU evidence.

A real comparison needs two kinds of resource pools and an observable state handoff; after fixing the model, request list, and routing policy, compare the homogeneous shared pool with heterogeneous PD on TTFT, TPOT, throughput, queue wait, handoff/exposed time, failures, and fallback paths. This evidence is carried by [70 Serving Scheduler Benchmark](./70_Serving_Scheduler_Benchmark.md) and [81 Distributed Inference Project](./81_Distributed_Inference_Project.md).
## Related Reading

After completing the resource profile, state handoff, and serving action judgments, you can continue reading about real PD implementations, multi-instance Serving, and communication verification.

- [DistServe original paper: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670)
- [SGLang PD Disaggregation documentation](https://docs.sglang.ai/advanced_features/pd_disaggregation.html)
- [vLLM official repository](https://github.com/vllm-project/vllm)
- [70. Serving Scheduler Benchmark](./70_Serving_Scheduler_Benchmark.md)
- [79–81 Distributed Inference Projects](./79_Distributed_Parallel_Benchmark.md)