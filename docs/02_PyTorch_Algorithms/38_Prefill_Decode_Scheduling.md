# 38. Prefill Decode Scheduling | Prefill/Decode 调度
**Difficulty:** Medium | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `inference optimization`, `Serving`, `Chunked Prefill`, `PD Disaggregation` | **Audience:** readers who understand request phases and the single-iteration budget

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/38_Prefill_Decode_Scheduling.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Three requests are generating token by token when a long input arrives. Even if idle sequence slots remain, processing the whole new input at once can make the existing requests wait longer. Chunking the input provides opportunities to reschedule, but how large each chunk is and whether decode gets a slot first still change waiting and throughput.

First observe how prefill and decode within the same instance split one iteration's budget, then compare three arrangements: decode first, prefill first, and reserved decode slots. Only when contention after chunking still cannot meet the target should you further evaluate prefill/decode separation with independent resources, and the KV handoff cost it adds.

**Keywords:** `chunked prefill`, `continuous batching`, `phase budget`, `PD disaggregation`

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) and runs the Step 4 problems and tests.
- **Real GPU measurement:** Before running Step 5, prepare a separate environment and fixed input as described in 5.1.

## Prerequisite Reading

First confirm which inputs have already hit the cache, how requests join the batch, and how much work one iteration can execute, then allocate the two phases' shares.

- [Part 02 · 24 Prefix Cache Matching and Reuse](./24_Prefix_Cache_Matching_and_Reuse.md): determine the input suffix that still needs computing.
- [Part 02 · INF-ITERATION-BUDGET Serving Iteration Cost and Batch Capacity Bound](./INF-ITERATION-BUDGET_Serving_Iteration_Cost_and_Batch_Bounds.md): distinguish capacity from single-iteration workload.
- [Part 02 · INF-CONTINUOUS-BATCHING Continuous Batching](./INF-CONTINUOUS-BATCHING_Continuous_Batching.md): understand how batch members are released and refilled.

## Step 1: Why a long input interrupts existing decode

Prefill processes input that has not been computed yet, and decode continues generating from the historical KV. A long input occupies more compute and reads/writes at once, which may delay the next decode of existing requests. Continuous batching decides which requests become members, and the phase budget further decides how much each of these members can advance in the current iteration.

The single-iteration token budget counts the number of processing positions fed into the model, not the number of output tokens the client has already received. Ordinary decode occupies at most one position per request; prefill may occupy several. Their sum must satisfy the total budget, but equal position counts do not mean equal elapsed time: history length and the actual kernels executed still change the cost.

| Request shape | What pressure it may add | Corresponding observation |
| --- | --- | --- |
| Long input, short generation | Concentrated input compute and batch occupancy | First-token latency, prefill waiting, output gap of existing streams |
| Short input, long generation | KV residency and continuous decode | Average time of subsequent tokens, cache size, and completion latency |
| Both input and generation long | The two pressures stacked | Total request time and the tail of the latency distribution |

![Prefill and decode share execution iterations](../public/02_PyTorch_Algorithms/38_prefill_decode_timeline.svg)

## Step 2: How input chunking leaves opportunities for decode

Chunked Prefill cuts the uncached input suffix into ordered chunks. Each completed chunk creates a new choice boundary: continue processing the input, or advance decode first; chunking does not change whether the prefix hits. The single-iteration plan is constrained by both the chunk cap and the remaining total budget, and when necessary the current chunk is smaller than the pre-split cap.

For example, with a total budget of 4, two decode requests, and two remaining inputs of 5 and 2 with a chunk cap of 2: decode first can advance the two decodes first and then process 2 input positions; prefill first can use all 4 positions for input; reserving one decode slot before processing input yields an allocation of 1 decode and 3 input positions. All three use the same total, but members and waiting differ; a fixed reservation does not guarantee long-term fairness either.

| Arrangement | What happens first in the iteration | Possible cost |
| --- | --- | --- |
| Decode first | Schedule existing decode as much as possible, then give the input the remaining quota | New requests may get their first token later |
| Prefill first | Process input chunks in order, then schedule decode | The output gap of existing streams may grow longer |
| Reserved decode | Keep the specified decode positions first, then process input, and finally top up decode | Too small a reservation protects too little; too large a reservation squeezes the input share |

![Input suffix chunking and iteration choice boundaries](../public/02_PyTorch_Algorithms/38_chunked_prefill_schedule.svg)

## Step 3: When two-phase separation is worth evaluating

Chunking adds iteration choice opportunities and also adds submission and scheduling counts. If decode waiting under the target workload is still too high after chunking, first check chunk size, concurrency, and compute or bandwidth contention; only when the target remains unmet should you consider allocating separate execution resources to prefill and decode. A phase quota within a single instance and a serving separation between two resource roles are not the same kind of scheme.

Two-phase separation requires handing the already-computed KV to the decode side, adding movement, synchronization, and capacity management. Only when the reduced contention exceeds these costs can serving behavior improve; resource pools, state handoff, and failure fallback are further verified in [Part 02 · 39 Heterogeneous PD and Serving Tiers](./39_Hetero_PD_and_Serving_Tiers.md).

| Observation after chunking | Next decision | Evidence required |
| --- | --- | --- |
| Decode waiting improves and throughput is acceptable | Keep the single-instance chunking arrangement | First token, output gap, and throughput under the same workload |
| Decode waiting is still high | Compare quota, concurrency, and resource-separation candidates | Iteration workload, resource timeline, and single-instance baseline |
| The separation candidate reduces contention but handoff is expensive | Compare total cost, and return to a single instance if necessary | KV movement and request-level end-to-end results |

<a id="mechanism-practice"></a>

## Step 4: Implement input chunking and single-iteration phase quotas

First generate ordered input chunks, then allocate positions to the decode requests and input suffixes within one iteration. The input validation and budget deduction skeleton is already provided; complete the chunking result, the phase order, and the first-round decode quota. A request may appear in only one phase, and a decode request executes at most once in the current iteration.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `build_chunked_prefill_plan` | Split the uncached input in order | No loss, no reordering, the tail chunk may be shorter than the cap | Empty input, order, tail chunk, and invalid chunk size |
| TODO 2 / `plan_iteration_budget` | Choose the phase order and the initial decode quota | The same request does not execute twice across phases, and total work does not exceed the budget | Three policies, remainder conservation, duplicate IDs, and empty workload |


```python
from typing import Dict, List

```


```python
def build_chunked_prefill_plan(suffix_tokens: List[int], chunk_size: int) -> List[List[int]]:
    """Split the uncached suffix into ordered chunks; the tail chunk may be smaller than chunk_size."""
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError('chunk_size 必须为正数')
    suffix = list(suffix_tokens)
    # TODO 1: chunks keep the input order, with at most chunk_size tokens per chunk.
    # chunks = ???
    raise NotImplementedError('请完成 TODO 1：chunks')
    return chunks


def plan_iteration_budget(prefill_suffixes: Dict[str, int], decode_request_ids: List[str], max_num_batched_tokens: int, max_prefill_chunk_tokens: int, policy: str = 'balanced', decode_reserve_tokens: int = 1) -> Dict[str, object]:
    """Allocate Decode tokens and Prefill chunks within the single-iteration token budget."""
    if any(type(value) is not int or value <= 0 for value in (max_num_batched_tokens, max_prefill_chunk_tokens)):
        raise ValueError('token 预算与 Prefill chunk 上限必须为正数')
    if type(decode_reserve_tokens) is not int or decode_reserve_tokens < 0:
        raise ValueError('decode_reserve_tokens 不能为负数')
    if policy not in {'decode_first', 'prefill_first', 'balanced'}:
        raise ValueError(f'不支持的阶段策略: {policy}')
    if any(type(tokens) is not int or tokens < 0 for tokens in prefill_suffixes.values()):
        raise ValueError('Prefill suffix 长度不能为负数')
    if any(not isinstance(request_id, str) or not request_id for request_id in list(prefill_suffixes) + decode_request_ids):
        raise ValueError('请求 ID 必须是非空字符串')
    if len(set(decode_request_ids)) != len(decode_request_ids):
        raise ValueError('Decode 请求 ID 不能重复')

    if set(prefill_suffixes).intersection(decode_request_ids):
        raise ValueError('同一请求不能在本轮同时处于预填充与解码阶段')

    remaining = max_num_batched_tokens
    scheduled_decode: List[str] = []
    prefill_chunks: List[Dict[str, object]] = []

    def schedule_decode(limit: int | None = None) -> None:
        nonlocal remaining
        pending = [request_id for request_id in decode_request_ids if request_id not in scheduled_decode]
        take = min(len(pending), remaining) if limit is None else min(len(pending), remaining, limit)
        scheduled_decode.extend(pending[:take])
        remaining -= take

    def schedule_prefill() -> None:
        nonlocal remaining
        for request_id, suffix_tokens in prefill_suffixes.items():
            if remaining == 0:
                break
            chunk_tokens = min(suffix_tokens, max_prefill_chunk_tokens, remaining)
            if chunk_tokens > 0:
                prefill_chunks.append({'request_id': request_id, 'tokens': chunk_tokens})
                remaining -= chunk_tokens

    # TODO 2: phase_order stores the phase execution order for each policy; balanced needs two decode opportunities.
    # first_decode_limit is the quota for the first decode; None means using all remaining budget.
    # phase_order = ???
    # first_decode_limit = ???
    raise NotImplementedError('请完成 TODO 2：phase_order 与 first_decode_limit')
    for phase in phase_order:
        if phase == 'decode':
            schedule_decode(limit=first_decode_limit)
            first_decode_limit = None
        else:
            schedule_prefill()

    used_tokens = max_num_batched_tokens - remaining
    return {
        'policy': policy,
        'max_num_batched_tokens': max_num_batched_tokens,
        'decode_request_ids': scheduled_decode,
        'prefill_chunks': prefill_chunks,
        'used_tokens': used_tokens,
        'remaining_tokens': remaining,
    }
```

## Test

Check the chunk order, the three policies, and request uniqueness; verify workload conservation item by item under multiple budgets.


```python
# Mechanism tests: check input chunking and the single-iteration token budget separately.
def test_chunked_prefill_plan():
    """Verify suffix order, the tail chunk, and an invalid chunk_size."""
    assert build_chunked_prefill_plan([9, 10, 11, 12, 13], chunk_size=2) == [[9, 10], [11, 12], [13]]
    try:
        build_chunked_prefill_plan([1], chunk_size=0)
    except ValueError:
        pass
    else:
        raise AssertionError('非正 chunk_size 必须拒绝')


def test_iteration_budget_policies():
    """Verify member differences across the three phase policies and token budget conservation."""
    suffixes = {'p1': 5, 'p2': 2}
    decode_ids = ['d1', 'd2']

    balanced = plan_iteration_budget(suffixes, decode_ids, 4, 2, policy='balanced', decode_reserve_tokens=1)
    assert balanced['decode_request_ids'] == ['d1']
    assert balanced['prefill_chunks'] == [{'request_id': 'p1', 'tokens': 2}, {'request_id': 'p2', 'tokens': 1}]

    decode_first = plan_iteration_budget(suffixes, decode_ids, 3, 2, policy='decode_first')
    assert decode_first['decode_request_ids'] == ['d1', 'd2']
    assert decode_first['prefill_chunks'] == [{'request_id': 'p1', 'tokens': 1}]

    prefill_first = plan_iteration_budget(suffixes, decode_ids, 3, 2, policy='prefill_first')
    assert prefill_first['decode_request_ids'] == []
    assert prefill_first['prefill_chunks'] == [{'request_id': 'p1', 'tokens': 2}, {'request_id': 'p2', 'tokens': 1}]

    for plan in (balanced, decode_first, prefill_first):
        assert plan['used_tokens'] <= plan['max_num_batched_tokens']
        assert plan['used_tokens'] + plan['remaining_tokens'] == plan['max_num_batched_tokens']


def test_iteration_budget_contract():
    """Verify that invalid policies, non-positive budgets, and negative suffixes are rejected."""
    invalid_cases = [
        ({'p': 1}, [], 0, 1, 'balanced'),
        ({'p': 1}, [], 2, 1, 'unknown'),
        ({'p': -1}, [], 2, 1, 'balanced'),
    ]
    for suffixes, decode_ids, budget, chunk, policy in invalid_cases:
        try:
            plan_iteration_budget(suffixes, decode_ids, budget, chunk, policy=policy)
        except ValueError:
            pass
        else:
            raise AssertionError('非法阶段预算输入必须拒绝')


def test_empty_and_cross_phase_requests():
    """An empty workload keeps the budget, and one request cannot execute twice or across phases."""
    assert build_chunked_prefill_plan([], 2) == []
    empty = plan_iteration_budget({}, [], 4, 2)
    assert empty['used_tokens'] == 0 and empty['remaining_tokens'] == 4
    zero_reserve = plan_iteration_budget({'p': 3}, ['d'], 2, 2, decode_reserve_tokens=0)
    assert zero_reserve['decode_request_ids'] == [] and zero_reserve['used_tokens'] == 2
    for suffixes, decode_ids in [({'same': 1}, ['same']), ({}, ['d', 'd'])]:
        try:
            plan_iteration_budget(suffixes, decode_ids, 4, 2)
        except ValueError:
            pass
        else:
            raise AssertionError('重复或跨阶段请求应拒绝')


def test_all_policy_conservation():
    """Under multiple budgets and reservations, the actual members satisfy the budget and phase caps."""
    suffixes = {'p1': 5, 'p2': 2, 'empty': 0}
    decode_ids = ['d1', 'd2', 'd3']
    for budget in (1, 2, 4, 8):
        for reserve in (0, 1, 6):
            for policy in ('decode_first', 'prefill_first', 'balanced'):
                plan = plan_iteration_budget(suffixes, decode_ids, budget, 2, policy, reserve)
                chunks = plan['prefill_chunks']
                assert sum(row['tokens'] for row in chunks) + len(plan['decode_request_ids']) == plan['used_tokens']
                assert plan['used_tokens'] + plan['remaining_tokens'] == budget
                assert 0 <= plan['used_tokens'] <= budget
                assert len(plan['decode_request_ids']) == len(set(plan['decode_request_ids']))
                assert all(0 < row['tokens'] <= min(2, suffixes[row['request_id']]) for row in chunks)
    assert suffixes == {'p1': 5, 'p2': 2, 'empty': 0} and decode_ids == ['d1', 'd2', 'd3']


def test_prefill_decode_scheduling():
    """Run all mechanism assertions; real errors keep their original type and are not disguised as unfinished problems."""
    test_chunked_prefill_plan()
    test_iteration_budget_policies()
    test_iteration_budget_contract()
    test_empty_and_cross_phase_requests()
    test_all_policy_conservation()
    print('PASS: 分块顺序、阶段策略、请求唯一性与多档预算守恒测试通过。')


test_prefill_decode_scheduling()

```

---

🛑 **STOP HERE**

Complete the problem and run the tests first, then view the reference code and analysis.

## Reference Code and Analysis

### Code


```python
def build_chunked_prefill_plan(suffix_tokens: List[int], chunk_size: int) -> List[List[int]]:
    """Split the uncached suffix into ordered chunks; the tail chunk may be smaller than chunk_size."""
    # TODO 1: Generate the chunked prefill plan
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError('chunk_size 必须为正数')
    suffix = list(suffix_tokens)
    return [suffix[start:start + chunk_size] for start in range(0, len(suffix), chunk_size)]


def plan_iteration_budget(prefill_suffixes: Dict[str, int], decode_request_ids: List[str], max_num_batched_tokens: int, max_prefill_chunk_tokens: int, policy: str = 'balanced', decode_reserve_tokens: int = 1) -> Dict[str, object]:
    """Allocate Decode tokens and Prefill chunks within the single-iteration token budget."""
    # TODO 2: Allocate the budget by phase priority and keep used_tokens within the single-iteration cap
    if any(type(value) is not int or value <= 0 for value in (max_num_batched_tokens, max_prefill_chunk_tokens)):
        raise ValueError('token 预算与 Prefill chunk 上限必须为正数')
    if type(decode_reserve_tokens) is not int or decode_reserve_tokens < 0:
        raise ValueError('decode_reserve_tokens 不能为负数')
    if policy not in {'decode_first', 'prefill_first', 'balanced'}:
        raise ValueError(f'不支持的阶段策略: {policy}')
    if any(type(tokens) is not int or tokens < 0 for tokens in prefill_suffixes.values()):
        raise ValueError('Prefill suffix 长度不能为负数')
    if any(not isinstance(request_id, str) or not request_id for request_id in list(prefill_suffixes) + decode_request_ids):
        raise ValueError('请求 ID 必须是非空字符串')
    if len(set(decode_request_ids)) != len(decode_request_ids):
        raise ValueError('Decode 请求 ID 不能重复')

    if set(prefill_suffixes).intersection(decode_request_ids):
        raise ValueError('同一请求不能在本轮同时处于预填充与解码阶段')

    remaining = max_num_batched_tokens
    scheduled_decode: List[str] = []
    prefill_chunks: List[Dict[str, object]] = []

    def schedule_decode(limit: int | None = None) -> None:
        nonlocal remaining
        pending = [request_id for request_id in decode_request_ids if request_id not in scheduled_decode]
        take = min(len(pending), remaining) if limit is None else min(len(pending), remaining, limit)
        scheduled_decode.extend(pending[:take])
        remaining -= take

    def schedule_prefill() -> None:
        nonlocal remaining
        for request_id, suffix_tokens in prefill_suffixes.items():
            if remaining == 0:
                break
            chunk_tokens = min(suffix_tokens, max_prefill_chunk_tokens, remaining)
            if chunk_tokens > 0:
                prefill_chunks.append({'request_id': request_id, 'tokens': chunk_tokens})
                remaining -= chunk_tokens

    phase_order = {
        'decode_first': ('decode', 'prefill'),
        'prefill_first': ('prefill', 'decode'),
        'balanced': ('decode', 'prefill', 'decode'),
    }[policy]
    first_decode_limit = decode_reserve_tokens if policy == 'balanced' else None
    for phase in phase_order:
        if phase == 'decode':
            schedule_decode(limit=first_decode_limit)
            first_decode_limit = None
        else:
            schedule_prefill()

    used_tokens = max_num_batched_tokens - remaining
    return {
        'policy': policy,
        'max_num_batched_tokens': max_num_batched_tokens,
        'decode_request_ids': scheduled_decode,
        'prefill_chunks': prefill_chunks,
        'used_tokens': used_tokens,
        'remaining_tokens': remaining,
    }
```

### Analysis

#### TODO 1: Generate ordered chunks

- Advance the slice start by the chunk size and read contiguous input each time; when the tail chunk is shorter than the cap, keep its actual length, and an empty input returns an empty plan.
- The order and tail-chunk tests check that tokens are neither lost nor duplicated, and a non-positive chunk size is rejected before slicing.

#### TODO 2: Allocate phase quotas

- Decode first schedules decode first, and prefill first does the reverse; the reserved policy first gives the specified number of decode quotas, then processes input, and finally tops up decode with the remainder. The second decode pass cannot select members that have already executed.
- The multi-budget test accumulates prefill positions and decode member counts item by item and checks the total budget, the remaining quota, and the per-chunk cap; duplicate IDs and cross-phase counterexamples prevent the same request from executing twice.

## Step 5: Real backend experiment — whole prefill versus chunked prefill

The CPU problem confirms input chunking and the single-iteration token budget; the real backend first establishes active decode streams, then injects a long prefill and a short probe request, comparing the effect of whole prefill and chunked prefill on decode stalls and probe first-token latency. PD pooling is not simulated in the single-GPU experiment.

| Learning question | Confirmed on CPU | To confirm on the real backend |
|---|---|---|
| How input enters the single-iteration budget | Ordered chunking and token conservation | Whether the backend splits prefill by a fixed token cap |
| What chunking protects | Chunk boundaries provide rescheduling opportunities | Whether the maximum output gap of the active decode streams shrinks |
| Whether new requests can enter in time | The phase budget decides the current iteration's members | Whether the TTFT of a short probe arriving after a long prefill decreases |
| Whether chunking has a cost | More frequent scheduling adds overhead | Whether request throughput drops noticeably |

### 5.1 Environment and paired run procedure

This experiment uses `INF-VLLM-011-CU128`. On the first run, install the environment following the [inference serving environment Quickstart](../topic_discussion/inference_optimization/quickstart.md#inf-vllm-quickstart), then start the whole-prefill and chunked-prefill services in turn following [external service preparation in the experiment asset table](../topic_discussion/inference_optimization/experiment_assets.md#外部服务准备). Keep the same `PAIR_LABEL` across the two runs and change only `SERVICE_VARIANT`; the notebook does not start two services at the same time.

| Configuration item | Whole-prefill baseline | Chunked-prefill candidate |
|---|---|---|
| Model and maximum length | `Qwen/Qwen3-0.6B`, 4096 | Same |
| Chunking switch | Off | On |
| Single-iteration token cap | The backend schedules with the whole input | 512 |
| Arrival sequence | 4 active decode requests → 1 2048-token long input → 1 short probe | Same arrival times and output caps |


```python
# 5.1 Run only one service variant at a time; the two runs share PAIR_LABEL.
RUN_MODE = "dry_run"  # Default dry_run: only register the plan; switch to real_backend once the service is ready.
PAIR_LABEL = "default"  # Default default: change to a unique label for a formal paired experiment.
SERVICE_VARIANT = "whole_prefill"  # Default whole_prefill: change to chunked_prefill after completion.

ENVIRONMENT_PROFILE = "INF-VLLM-011-CU128"  # Service environment registered in the Quickstart.
BACKEND_BASE_URL = "http://127.0.0.1:8000"  # Address of the currently started service.
MODEL_ID = "Qwen/Qwen3-0.6B"  # Both service variants use the same model.
MODEL_REVISION = "main"  # 5.2 resolves the actual commit from the local cache.
ACTIVE_DECODE_REQUESTS = 4  # Default 4: first establish four continuous decode streams.
ACTIVE_DECODE_PROMPT_TOKENS = 128  # Default 128: input length of active decode requests.
ACTIVE_DECODE_MAX_NEW_TOKENS = 256  # Default 256: force a sufficiently long decode window.
LONG_PREFILL_PROMPT_TOKENS = 2048  # Default 2048: create prefill interference.
LONG_PREFILL_MAX_NEW_TOKENS = 16  # Default 16: keep the long request's decode phase from dominating the result.
SHORT_PROBE_PROMPT_TOKENS = 128  # Default 128: input length of the probe request.
SHORT_PROBE_MAX_NEW_TOKENS = 32  # Default 32: obtain a stable first token and completion time.
LONG_PREFILL_ARRIVAL_DELAY_S = 0.20  # Default 0.20: wait for active requests to enter decode before injecting the long input.
SHORT_PROBE_ARRIVAL_DELAY_S = 0.22  # Default 0.22: let the probe enter right after the long input.
REQUEST_COUNT = ACTIVE_DECODE_REQUESTS + 2  # Four decode streams, one long input, and one short probe.
CONCURRENCY = REQUEST_COUNT  # All roles can reach the backend as scheduled.
WARMUP_STEPS = 1  # Number of warmup steps before each service variant.
CHUNK_TOKEN_BUDGET = 512  # --max-num-batched-tokens of the candidate service.
RESULT_DIR_RELATIVE = "benchmarks/results/inf_chunked_prefill"

```

### 5.2 Execute the current service variant and save stage results

The current run measures only one service variant. After it completes, stop the service, switch the backend configuration as described in the Quickstart, then change `SERVICE_VARIANT` and rerun this section; the model, request order, and `PAIR_LABEL` stay unchanged.


```python
# 5.2 Build fixed-token-length requests, execute the current service variant, and save the stage JSON.
import json

import torch
from transformers import AutoTokenizer
from tools.inference_project_runtime import locate_repo_root
from tools.notebook_runtime import package_version, resolve_model_commit
from tools.serving_mechanism_runtime import percentile, run_arrival_schedule

if RUN_MODE not in {"dry_run", "real_backend"}:
    raise ValueError("RUN_MODE 必须是 dry_run 或 real_backend；服务实验不能使用 real_gpu")
if SERVICE_VARIANT not in {"whole_prefill", "chunked_prefill"}:
    raise ValueError("SERVICE_VARIANT 必须是 whole_prefill 或 chunked_prefill")
root = locate_repo_root()
result_dir = root / RESULT_DIR_RELATIVE
stage_path = result_dir / f"chunked_prefill_{PAIR_LABEL}_{SERVICE_VARIANT}.json"
pair_path = result_dir / f"chunked_prefill_{PAIR_LABEL}_pair.json"
declared_backend = {
    "whole_prefill": {"enable_chunked_prefill": False, "max_num_batched_tokens": None},
    "chunked_prefill": {"enable_chunked_prefill": True, "max_num_batched_tokens": CHUNK_TOKEN_BUDGET},
}[SERVICE_VARIANT]
stage = {
    "schema_version": "inference-chunked-prefill-stage/v2",
    "semantic_id": "INF-CHUNKED-PREFILL",
    "environment_profile": ENVIRONMENT_PROFILE,
    "run_mode": RUN_MODE, "pair_label": PAIR_LABEL, "service_variant": SERVICE_VARIANT,
    "framework": {"torch": torch.__version__, "vllm": package_version("vllm")},
    "backend_config": declared_backend,
    "workload": {
        "id": "inf-chunked-prefill-interference-v2", "model_id": MODEL_ID,
        "requested_revision": MODEL_REVISION, "resolved_commit": None,
        "active_decode_requests": ACTIVE_DECODE_REQUESTS,
        "active_decode_prompt_tokens": ACTIVE_DECODE_PROMPT_TOKENS,
        "active_decode_max_new_tokens": ACTIVE_DECODE_MAX_NEW_TOKENS,
        "long_prefill_prompt_tokens": LONG_PREFILL_PROMPT_TOKENS,
        "long_prefill_max_new_tokens": LONG_PREFILL_MAX_NEW_TOKENS,
        "short_probe_prompt_tokens": SHORT_PROBE_PROMPT_TOKENS,
        "short_probe_max_new_tokens": SHORT_PROBE_MAX_NEW_TOKENS,
        "long_prefill_arrival_delay_s": LONG_PREFILL_ARRIVAL_DELAY_S,
        "short_probe_arrival_delay_s": SHORT_PROBE_ARRIVAL_DELAY_S,
        "request_count": REQUEST_COUNT, "concurrency": CONCURRENCY,
    },
    "report": None, "mechanism_metrics": None,
    "failure": None, "evidence_level": "dry_run",
}

if RUN_MODE == "real_backend":
    try:
        commit, source = resolve_model_commit(MODEL_ID, MODEL_REVISION, local_files_only=True)
        stage["workload"]["resolved_commit"] = commit
        stage["workload"]["revision_source"] = source
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=commit, local_files_only=True)
        seed_text = "分块预填充通过限制单轮输入工作量，为等待中的解码请求保留调度机会。"
        def fixed_token_prompt(target_tokens, instruction):
            suffix_ids = tokenizer("\n" + instruction, add_special_tokens=False)["input_ids"]
            if len(suffix_ids) >= target_tokens:
                raise ValueError("目标 token 数必须大于指令后缀长度")
            body_budget = target_tokens - len(suffix_ids)
            body_ids = tokenizer(seed_text * (target_tokens // 8 + 16), add_special_tokens=False)["input_ids"][:body_budget]
            return tokenizer.decode(body_ids + suffix_ids, skip_special_tokens=True)
        prompts = [
            {
                "prompt": fixed_token_prompt(ACTIVE_DECODE_PROMPT_TOKENS, f"活跃解码 {index}：持续列出机制要点。"),
                "max_tokens": ACTIVE_DECODE_MAX_NEW_TOKENS, "arrival_delay_s": 0.0,
                "request_role": "active_decode", "ignore_eos": True,
            }
            for index in range(ACTIVE_DECODE_REQUESTS)
        ]
        prompts.extend([
            {
                "prompt": fixed_token_prompt(LONG_PREFILL_PROMPT_TOKENS, "请总结长输入中的核心机制。"),
                "max_tokens": LONG_PREFILL_MAX_NEW_TOKENS,
                "arrival_delay_s": LONG_PREFILL_ARRIVAL_DELAY_S, "request_role": "long_prefill",
            },
            {
                "prompt": fixed_token_prompt(SHORT_PROBE_PROMPT_TOKENS, "短探针：给出一句结论。"),
                "max_tokens": SHORT_PROBE_MAX_NEW_TOKENS,
                "arrival_delay_s": SHORT_PROBE_ARRIVAL_DELAY_S, "request_role": "short_probe",
            },
        ])
        stage["workload"]["client_content_token_counts"] = [
            len(tokenizer(item["prompt"], add_special_tokens=False)["input_ids"]) for item in prompts
        ]
        report = run_arrival_schedule(
            base_url=BACKEND_BASE_URL, model=MODEL_ID, prompts=prompts,
            schedule="rolling_admission", concurrency=CONCURRENCY, max_tokens=ACTIVE_DECODE_MAX_NEW_TOKENS,
            warmup=WARMUP_STEPS, timeout_s=300.0,
        )
        successful = [item for item in report["requests"] if item.get("ok")]
        active_rows = [item for item in successful if item.get("request_role") == "active_decode"]
        long_rows = [item for item in successful if item.get("request_role") == "long_prefill"]
        probe_rows = [item for item in successful if item.get("request_role") == "short_probe"]
        if len(active_rows) != ACTIVE_DECODE_REQUESTS or len(long_rows) != 1 or len(probe_rows) != 1:
            raise RuntimeError("请求角色未全部成功，不能形成分块预填充机制证据")
        active_gap_p95 = [item["stream_gap_ms"]["p95"] for item in active_rows if item["stream_gap_ms"]["p95"] is not None]
        active_gap_max = [item["stream_gap_ms"]["max"] for item in active_rows if item["stream_gap_ms"]["max"] is not None]
        if len(active_gap_p95) != ACTIVE_DECODE_REQUESTS or len(active_gap_max) != ACTIVE_DECODE_REQUESTS:
            raise RuntimeError("活跃解码流缺少连续 token 间隔，不能判断预填充阻塞")
        stage["report"] = report
        stage["mechanism_metrics"] = {
            "short_probe_ttft_ms": probe_rows[0]["ttft_ms"],
            "long_prefill_ttft_ms": long_rows[0]["ttft_ms"],
            "active_decode_stream_gap_p95_ms": percentile(active_gap_p95, 95),
            "active_decode_stream_gap_max_ms": max(active_gap_max),
        }
        stage["evidence_level"] = "real_backend_mechanism_stage"
    except Exception as exc:
        stage.update({
            "failure": {"type": type(exc).__name__, "message": str(exc)},
            "evidence_level": "failed_real_backend_attempt",
        })

result_dir.mkdir(parents=True, exist_ok=True)
stage_path.write_text(json.dumps(stage, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(stage, ensure_ascii=False, indent=2))

```

### 5.3 Summarize the two service variants

Only when both stage results under the same `PAIR_LABEL` succeed do we compare short-probe TTFT, active decode stream output gaps, throughput, and failure counts.


```python
# 5.3 Read the two stage JSONs and form a paired conclusion; after a kernel restart it does not depend on the in-memory state of 5.2.
import json
from tools.inference_project_runtime import locate_repo_root

result_dir = locate_repo_root() / RESULT_DIR_RELATIVE
pair_path = result_dir / f"chunked_prefill_{PAIR_LABEL}_pair.json"
stage_paths = {name: result_dir / f"chunked_prefill_{PAIR_LABEL}_{name}.json" for name in ("whole_prefill", "chunked_prefill")}
missing = [name for name, path in stage_paths.items() if not path.exists()]
pair = {
    "schema_version": "inference-chunked-prefill-pair/v3",
    "semantic_id": "INF-CHUNKED-PREFILL", "pair_label": PAIR_LABEL,
    "baseline": None, "candidate": None, "comparison": None, "decision_checks": None,
    "failure": None, "evidence_level": "incomplete_pair", "decision": "run_missing_variant",
}
if missing:
    pair["failure"] = {"type": "MissingVariant", "message": f"仍需运行：{missing}"}
else:
    pair["baseline"] = json.loads(stage_paths["whole_prefill"].read_text(encoding="utf-8"))
    pair["candidate"] = json.loads(stage_paths["chunked_prefill"].read_text(encoding="utf-8"))
    failures = [item["failure"] for item in (pair["baseline"], pair["candidate"]) if item["failure"]]
    identity_fields = (
        "id", "model_id", "resolved_commit", "active_decode_requests",
        "active_decode_prompt_tokens", "active_decode_max_new_tokens",
        "long_prefill_prompt_tokens", "long_prefill_max_new_tokens",
        "short_probe_prompt_tokens", "short_probe_max_new_tokens",
        "long_prefill_arrival_delay_s", "short_probe_arrival_delay_s",
        "request_count", "concurrency", "client_content_token_counts",
    )
    mismatches = [field for field in identity_fields if pair["baseline"]["workload"].get(field) != pair["candidate"]["workload"].get(field)]
    variants_valid = (
        pair["baseline"].get("service_variant") == "whole_prefill"
        and pair["candidate"].get("service_variant") == "chunked_prefill"
        and pair["baseline"]["backend_config"].get("enable_chunked_prefill") is False
        and pair["candidate"]["backend_config"].get("enable_chunked_prefill") is True
        and pair["candidate"]["backend_config"].get("max_num_batched_tokens") == CHUNK_TOKEN_BUDGET
    )
    if mismatches or not variants_valid:
        pair.update({"failure": {"type": "PairMismatch", "fields": mismatches, "variants_valid": variants_valid}, "decision": "reject_until_fixed"})
    elif failures:
        pair.update({"failure": {"type": "StageFailure", "details": failures}, "decision": "reject_until_fixed"})
    else:
        base_metrics = pair["baseline"]["report"]["metrics"]
        cand_metrics = pair["candidate"]["report"]["metrics"]
        base_mechanism = pair["baseline"]["mechanism_metrics"]
        cand_mechanism = pair["candidate"]["mechanism_metrics"]
        short_probe_ttft_ratio = cand_mechanism["short_probe_ttft_ms"] / max(base_mechanism["short_probe_ttft_ms"], 1e-12)
        active_gap_p95_ratio = cand_mechanism["active_decode_stream_gap_p95_ms"] / max(base_mechanism["active_decode_stream_gap_p95_ms"], 1e-12)
        active_gap_max_ratio = cand_mechanism["active_decode_stream_gap_max_ms"] / max(base_mechanism["active_decode_stream_gap_max_ms"], 1e-12)
        throughput_ratio = cand_metrics["request_throughput_per_s"] / max(base_metrics["request_throughput_per_s"], 1e-12)
        tpot_p95_ratio = cand_metrics["tpot_ms"]["p95"] / max(base_metrics["tpot_ms"]["p95"], 1e-12)
        all_succeeded = base_metrics["failed_requests"] == cand_metrics["failed_requests"] == 0
        pair["comparison"] = {
            "short_probe_ttft_ratio": short_probe_ttft_ratio,
            "active_decode_stream_gap_p95_ratio": active_gap_p95_ratio,
            "active_decode_stream_gap_max_ratio": active_gap_max_ratio,
            "request_throughput_ratio": throughput_ratio,
            "tpot_p95_ratio": tpot_p95_ratio,
            "all_requests_succeeded": all_succeeded,
        }
        pair["evidence_level"] = "real_backend_mechanism_benchmark"
        protects_decode_tail = active_gap_max_ratio <= 0.75 and active_gap_p95_ratio <= 1.10
        stable_throughput = throughput_ratio >= 0.90
        protects_probe = short_probe_ttft_ratio < 0.95
        pair["decision_checks"] = {
            "active_stream_gap_max_ratio_lte_0_75": active_gap_max_ratio <= 0.75,
            "active_stream_gap_p95_ratio_lte_1_10": active_gap_p95_ratio <= 1.10,
            "request_throughput_ratio_gte_0_90": stable_throughput,
            "short_probe_ttft_ratio_lt_0_95": protects_probe,
            "all_requests_succeeded": all_succeeded,
        }
        if all_succeeded and protects_decode_tail and stable_throughput:
            pair["decision"] = "accept_chunked_prefill" if protects_probe else "accept_decode_protection_with_probe_tradeoff"
        else:
            pair["decision"] = "tune"
pair_path.write_text(json.dumps(pair, ensure_ascii=False, indent=2), encoding="utf-8")
pair

```

### 5.4 Explain short-request protection and the system cost

A pure-prefill workload once produced a negative case in which the candidate brought no benefit; after adding the arrival order of active decode, long prefill, and short probe, both the forward and reverse paired rounds showed a decrease in the client-observed streaming output gap and in the short-probe first-token latency. The streaming gap here includes service scheduling, streaming transport, and client read time; it is not equivalent to the per-token execution time of a GPU kernel. The magnitude of the throughput and time-per-output-token improvement varies with run state, so only the stable direction is attributed to chunked prefill, and the single-round speedup ratio is not extrapolated into a serving capacity conclusion.

| Pair and run order | Streaming gap P95 / max: baseline → candidate | Short-probe first-token latency: baseline → candidate | Throughput ratio | Time per output token P95 ratio | Decision |
|---|---:|---:|---:|---:|---|
| v2: whole → chunked | 14.47 / 89.93 → 8.46 / 22.51 ms | 125.40 → 98.21 ms | 1.473 | 0.672 | Accept |
| v3: chunked → whole | 9.04 / 62.62 → 8.35 / 11.66 ms | 100.04 → 41.35 ms | 1.076 | 0.915 | Accept |

## Related Reading

After understanding input chunking and phase quotas within a single instance, evaluate two-phase separation by resource contention and KV handoff cost, and then move on to a real serving scheduling comparison.

- [DistServe original paper: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving](https://arxiv.org/abs/2401.09670)
- [vLLM official repository](https://github.com/vllm-project/vllm)
- [SGLang PD Disaggregation documentation](https://docs.sglang.ai/advanced_features/pd_disaggregation.html)
- [Part 02 · 39. Hetero PD and Serving Tiers](./39_Hetero_PD_and_Serving_Tiers.md)
- [Part 02 · 70. Serving Scheduler Benchmark](./70_Serving_Scheduler_Benchmark.md)