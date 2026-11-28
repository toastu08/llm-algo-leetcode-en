# INF-CONTINUOUS-BATCHING. Continuous Batching | 连续批处理

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `inference optimization`, `continuous batching`, `iteration scheduling` | **Audience:** readers who understand requests and the single-iteration budget

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/INF-CONTINUOUS-BATCHING_Continuous_Batching.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Four requests start generating together, and the shortest one finishes first. If the next group can be submitted only after the whole batch completes, the freed concurrency slot sits idle; if a finished request can be replaced as soon as it ends, new requests can start earlier, but they also compete for computation and cache with requests that have not finished.

Continuous batching reorganizes members at iteration boundaries. Observing termination, release, admission, and advancement along one boundary explains "why a free slot still cannot be filled", and why raising throughput does not guarantee that every request finishes sooner.

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Use [`BASE-CPU`](../guide.md#base-cpu) to run the Step 4 problems and tests.
- **GPU measurement:** Before running Step 5, prepare the isolated environment and fixed input according to 5.1 in it.

## Prerequisite Reading

Only after understanding the single-iteration workload, request ordering, and reclaimable capacity can you judge whether a new request can join the next iteration.

- [Part 02 · INF-ITERATION-BUDGET: Serving Iteration Cost and Batch Capacity Bounds](./INF-ITERATION-BUDGET_Serving_Iteration_Cost_and_Batch_Bounds.md): single-iteration cost and the five capacity bounds.
- [Part 02 · 36: Decode Scheduling](./36_Decode_Scheduling.md): request-level priority order.
- [Part 02 · 37: KV Cache Lifecycle and Capacity Control](./37_KV_Cache_Lifecycle_and_Capacity_Control.md): the available capacity state required for admission.
## Step 1: Why a batch must be reorganized at iteration boundaries

Ordinary autoregressive decoding usually generates one token per active request per round. Because requests finish at different times, a fixed batch gradually develops idle concurrency slots; continuous batching releases terminal members at iteration boundaries and admits new requests from the waiting queue. Request ordering, batch reorganization, and KV capacity provide priority, execution members, and resource constraints respectively, and together they determine the actual batch of the next round.

| Scheduling object | Information provided | Effect on this round's batch |
|:---|:---|:---|
| Request-level scheduling | Priority order of candidate requests | Determines the inspection order of the waiting queue |
| Continuous batching | Active members, free slots, iteration boundary | Determines the actual execution members of this round |
| KV capacity control | Available cache blocks and request state volume | Determines whether a candidate meets the admission conditions |

![The iteration loop of continuous batching](../public/02_PyTorch_Algorithms/inf_continuous_batching_overview.svg)

## Step 2: How free slots, KV, and single-iteration workload jointly limit admission

A free sequence slot only means that one more request can be managed. A new request also needs KV capacity, and this round's workload must fit into the remaining token budget: ordinary decoding advances at most one token, while prefill processes one block of input. This ledger reserves the declared number of KV blocks for a new request in one go and does not deduct the storage of already admitted members again; appending physical blocks as generation grows requires updating the capacity model separately.

A strict queue order is used here: when the input block planned for the queue head does not fit, the head and the subsequent requests are kept, the block is not shrunk, and the shorter requests behind it are not selected by skipping the head. This head-of-line blocking is the cost of a specific selection rule and is not required by all continuous batching; shrinking the prefill block to the remaining budget continues to be discussed under phase quotas.

| State at the boundary | Admission or exit condition | Effect on the ledger |
| --- | --- | --- |
| Still active | Not terminated and this round's workload is executable | Keeps the slot and the original KV reservation, and occupies this round's token budget |
| Terminated | Completed, cancelled, timed out, or failed | Removed from the active set, and the KV blocks reserved by this problem are returned |
| Waiting | All three of slot, KV, and this round's tokens are sufficient | Added as an active member and the corresponding budgets are deducted |
| Blocked | The first insufficient condition is met in the order slot, KV, tokens | Does not change the waiting order and keeps the first blocking reason |

![Slot usage difference between Static Batch and Continuous Batch](../public/02_PyTorch_Algorithms/inf_continuous_batching_slots.svg)

## Step 3: How refilling changes throughput and waiting

Timely refilling reduces the waiting of already-idle concurrency slots but does not increase device compute. After new requests join, each round may also take longer to execute, making the subsequent tokens of existing requests arrive later. When comparing, read the output per second, the first-token latency, and the tail-request waiting together; P95/P99 indicate the latency position within which the corresponding proportion of requests fall, and cannot be replaced by the average value alone.

Slot utilization is the proportion of time requests occupy concurrency slots, not the busy rate of GPU compute units. Client-side rolling submission also only determines when a request is sent into the service, and the service still has its own queue and batching rules internally; therefore client waiting, server queueing, and actual computation must be interpreted separately. Being unable to obtain an execution opportunity for a long time is called starvation, and whether it occurs requires records across consecutive rounds rather than a single member snapshot.

| Selection rule | What waiting may be reduced | What cost must still be observed |
| --- | --- | --- |
| Refill on completion | The time an existing free slot waits for the whole batch to finish | The latency of existing requests after interference by new members |
| Short-request priority | The wait of short tasks placed behind long tasks | Whether long tasks can go for a long time without being selected |
| Priority raised with waiting | The wait of low-priority requests of the same class | Whether the rule still keeps other phases behind for a long time |
| Strict capacity admission | The risk of insufficient state during execution | Head-of-line blocking and idle slots; other workspaces may still cause insufficient GPU memory |

<a id="mechanism-practice"></a>

## Step 4: Implement batch reorganization at one iteration boundary

This problem reproduces one iteration boundary with active requests, a waiting queue, and three kinds of budgets. The request dictionary, queue traversal, ledger updates, and return structure are already given; you will complete the phase workload, the terminal-state check, the admission blocking reason, and state advancement. The tests cover Prefill / Decode, terminal reclamation, the three resource gates, and phase transition respectively.

| TODO / function | Mechanism completed by the learner | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `iteration_token_demand` | Compute this round's token demand | Prefill does not exceed the remaining amount or the chunk; Decode advances at most 1 token | Long and short Prefill, Decode, and an unknown phase |
| TODO 2 · `release_terminal_requests` | Identify the requests to release at the iteration boundary | Terminal requests are moved out of active and their KV blocks are released | A mix of active and completed requests |
| TODO 3 · `form_iteration_batch` | Form this round's batch under the resource gates | Return the first blocking reason in the order slot → KV → Token; do not skip the queue head | The three blocking classes, successful admission, and head retention |
| TODO 4 · `advance_iteration` | Advance the remaining workload of requests | After Prefill reaches zero, switch to Decode; after Decode reaches zero, switch to completed | The two phase transitions, negative workload, and the single-step decode bound |

```python
from copy import deepcopy
```


```python
TERMINAL_STATES = {'completed', 'cancelled', 'timed_out', 'failed'}


def _validate_request_state(request):
    """Check the minimal request identity, phase, and non-negative integer ledger without modifying the input."""
    if not isinstance(request.get('id'), str) or not request['id']:
        raise ValueError('请求 id 必须为非空字符串')
    if request.get('phase') not in {'prefill', 'decode'}:
        raise ValueError('未知请求阶段')
    if request.get('status') not in TERMINAL_STATES | {'active', 'waiting'}:
        raise ValueError('未知请求状态')
    for key in ('remaining_prefill_tokens', 'remaining_decode_tokens', 'kv_blocks'):
        if type(request.get(key)) is not int or request[key] < 0:
            raise ValueError(f'{key} 必须为非负整数')


def iteration_token_demand(request, prefill_chunk_size):
    """Return the number of tokens the request needs to process in the current iteration."""
    _validate_request_state(request)
    if type(prefill_chunk_size) is not int or prefill_chunk_size <= 0:
        raise ValueError('prefill_chunk_size 必须为正整数')
    # TODO 1 (phase workload): compute this round's demand for Prefill and Decode respectively.
    raise NotImplementedError("请完成 TODO 1：prefill_demand 与 decode_demand")
    # prefill_demand = ???  # No more than the remaining Prefill tokens and the chunk limit.
    # decode_demand = ???  # 1 while Decode work remains, otherwise 0.
    if request['phase'] == 'prefill':
        return prefill_demand
    if request['phase'] == 'decode':
        return decode_demand
    raise ValueError('未知请求阶段')


def release_terminal_requests(active_requests):
    """Return the still-active requests, the terminal requests, and the released KV blocks."""
    active, terminal = [], []
    ids = [request['id'] for request in active_requests]
    if len(ids) != len(set(ids)):
        raise ValueError('活跃集合不能重复释放同一请求')
    for request in active_requests:
        _validate_request_state(request)
        # TODO 2 (boundary release): determine whether the current request has entered a terminal state.
        raise NotImplementedError("请完成 TODO 2：is_terminal")
        # is_terminal = ???  # True only for completed/cancelled/timed_out/failed.
        target = terminal if is_terminal else active
        target.append(deepcopy(request))
    released_blocks = sum(item['kv_blocks'] for item in terminal)
    return active, terminal, released_blocks


def form_iteration_batch(active_requests, waiting_requests, max_batch_size, free_kv_blocks, max_num_batched_tokens, prefill_chunk_size):
    """Form this round's batch under the slot, KV, and token budgets."""
    budgets = [max_batch_size, free_kv_blocks, max_num_batched_tokens]
    if any(type(value) is not int or value < 0 for value in budgets):
        raise ValueError('槽位、KV 与词元预算必须为非负整数')
    if type(prefill_chunk_size) is not int or prefill_chunk_size <= 0:
        raise ValueError('prefill_chunk_size 必须为正整数')
    for request in list(active_requests) + list(waiting_requests):
        _validate_request_state(request)
    ids = [request['id'] for request in list(active_requests) + list(waiting_requests)]
    if len(ids) != len(set(ids)):
        raise ValueError('活跃与等待集合中的请求 id 不能重复')
    if any(request['status'] in TERMINAL_STATES for request in waiting_requests):
        raise ValueError('等待队列不能包含终止请求')
    active, terminal, released = release_terminal_requests(active_requests)
    available_blocks = free_kv_blocks + released
    free_slots = max_batch_size - len(active)
    batch = []
    for request in active:
        item = deepcopy(request)
        item['scheduled_tokens'] = iteration_token_demand(item, prefill_chunk_size)
        batch.append(item)
    free_tokens = max_num_batched_tokens - sum(item['scheduled_tokens'] for item in batch)
    if free_slots < 0 or free_tokens < 0:
        raise ValueError('active 请求已经超过本轮预算')

    waiting, blocked = deepcopy(waiting_requests), []
    admitted_count = 0
    while admitted_count < len(waiting):
        request = waiting[admitted_count]
        demand = iteration_token_demand(request, prefill_chunk_size)
        # TODO 3 (admission gates): determine the first blocking reason in the order slot, KV, token.
        raise NotImplementedError("请完成 TODO 3：block_reason")
        # block_reason = ???  # None when admission is possible, otherwise slot/kv_blocks/token_budget.
        if block_reason is not None:
            blocked.append({'id': request['id'], 'reason': block_reason})
            break
        item = deepcopy(request)
        item['scheduled_tokens'] = demand
        item['status'] = 'active'
        batch.append(item)
        free_slots -= 1
        available_blocks -= item['kv_blocks']
        free_tokens -= demand
        admitted_count += 1
    return {
        'batch': batch, 'waiting': waiting[admitted_count:], 'terminal': terminal,
        'blocked': blocked, 'released_kv_blocks': released, 'free_slots': free_slots,
        'free_kv_blocks': available_blocks, 'free_token_budget': free_tokens,
    }


def advance_iteration(batch):
    """Advance the Prefill/Decode state according to the scheduled tokens."""
    updated = []
    ids = [request['id'] for request in batch]
    if len(ids) != len(set(ids)):
        raise ValueError('一个请求不能在同一轮重复推进')
    for request in deepcopy(batch):
        _validate_request_state(request)
        if request['status'] in TERMINAL_STATES:
            raise ValueError('终止请求不能继续执行')
        amount = request['scheduled_tokens']
        if type(amount) is not int or amount < 0 or (request['phase'] == 'decode' and amount > 1):
            raise ValueError('执行量必须为非负整数，解码每轮最多推进一个 token')
        # TODO 4 (state advancement): subtract this round's tokens from the remaining workload of the corresponding phase.
        raise NotImplementedError("请完成 TODO 4：remaining_tokens")
        # remaining_tokens = ???  # Remaining tokens after this phase executes; it cannot be negative.
        if remaining_tokens < 0:
            raise ValueError('scheduled_tokens 不能超过阶段剩余工作量')
        if request['phase'] == 'prefill':
            request['remaining_prefill_tokens'] = remaining_tokens
            if remaining_tokens == 0:
                request['phase'] = 'decode'
        elif request['phase'] == 'decode':
            request['remaining_decode_tokens'] = remaining_tokens
            if remaining_tokens == 0:
                request['status'] = 'completed'
        else:
            raise ValueError('未知请求阶段')
        updated.append(request)
    return updated

```

## Test

The tests verify the phase workload, terminal release, the three resource gates, the head-of-line blocking reason, and one round of state advancement respectively.

```python
def _request(request_id, phase, prefill, decode, blocks, status='active'):
    """Build a minimal request state for reuse by the mechanism tests."""
    return {'id': request_id, 'phase': phase, 'remaining_prefill_tokens': prefill, 'remaining_decode_tokens': decode, 'kv_blocks': blocks, 'status': status}

def test_phase_token_demand():
    """Prefill is limited by the chunk, and Decode advances at most one token per round."""
    assert iteration_token_demand(_request('p', 'prefill', 10, 4, 2), 4) == 4
    assert iteration_token_demand(_request('p', 'prefill', 2, 4, 2), 4) == 2
    assert iteration_token_demand(_request('d', 'decode', 0, 3, 2), 4) == 1

def test_terminal_release():
    """A terminal request should leave active and release its KV block."""
    active = [_request('a', 'decode', 0, 2, 3), _request('b', 'decode', 0, 0, 4, 'completed')]
    kept, terminal, released = release_terminal_requests(active)
    assert [x['id'] for x in kept] == ['a'] and [x['id'] for x in terminal] == ['b']
    assert released == 4

def test_batch_gates_and_block_reason():
    """When the queue-head request fails a resource gate, the queue should be kept and the reason reported."""
    active = [_request('a', 'decode', 0, 2, 2)]
    waiting = [_request('p', 'prefill', 6, 3, 2), _request('d', 'decode', 0, 3, 1)]
    report = form_iteration_batch(active, waiting, 3, 4, 4, 4)
    assert [x['id'] for x in report['batch']] == ['a']
    assert report['blocked'][0] == {'id': 'p', 'reason': 'token_budget'}
    assert [x['id'] for x in report['waiting']] == ['p', 'd']
    assert report['free_token_budget'] == 3

def test_iteration_state_advance():
    """After execution, Prefill→Decode and Decode→completed should advance correctly."""
    prefill = _request('p', 'prefill', 3, 2, 2); prefill['scheduled_tokens'] = 3
    decode = _request('d', 'decode', 0, 1, 2); decode['scheduled_tokens'] = 1
    updated = advance_iteration([prefill, decode])
    assert updated[0]['phase'] == 'decode' and updated[0]['remaining_prefill_tokens'] == 0
    assert updated[1]['status'] == 'completed' and updated[1]['remaining_decode_tokens'] == 0

def _expect_value_error(call):
    """Check that an illegal ledger or advancement amount fails explicitly."""
    try:
        call()
    except ValueError:
        return
    raise AssertionError('应拒绝非法状态')


def test_all_gates_and_input_preservation():
    """Trigger each of the three gates in turn, and check successful admission and unchanged input."""
    waiting = [_request('p', 'prefill', 3, 1, 2)]
    before = deepcopy(waiting)
    for slots, blocks, tokens, reason in [(0, 4, 4, 'slot'), (1, 1, 4, 'kv_blocks'), (1, 4, 1, 'token_budget')]:
        report = form_iteration_batch([], waiting, slots, blocks, tokens, 3)
        assert report['batch'] == [] and report['waiting'] == waiting
        assert report['blocked'] == [{'id': 'p', 'reason': reason}]
    admitted = form_iteration_batch([], waiting, 1, 2, 3, 3)
    assert admitted['free_kv_blocks'] == 0 and admitted['free_token_budget'] == 0
    assert admitted['batch'][0]['scheduled_tokens'] == 3
    assert waiting == before
    admitted['batch'][0]['remaining_prefill_tokens'] = 99
    assert waiting == before


def test_invalid_work_and_duplicate_ids():
    """Negative numbers cannot produce extra budget, and the same request cannot be admitted or advanced twice."""
    negative = _request('p', 'prefill', -1, 1, 1)
    _expect_value_error(lambda: iteration_token_demand(negative, 2))
    request = _request('d', 'decode', 0, 3, 1)
    _expect_value_error(lambda: form_iteration_batch([request], [request], 2, 2, 2, 2))
    _expect_value_error(lambda: form_iteration_batch([], [], 1, -1, 2, 2))
    _expect_value_error(lambda: advance_iteration([{**request, 'scheduled_tokens': -1}]))
    _expect_value_error(lambda: advance_iteration([{**request, 'scheduled_tokens': 2}]))
    _expect_value_error(lambda: advance_iteration([{**request, 'phase': 'unknown', 'scheduled_tokens': 1}]))
    _expect_value_error(lambda: release_terminal_requests([request, request]))


def test_multiple_boundaries_preserve_capacity():
    """Release, refill, and phase switches across rounds preserve the total reserved capacity without reclaiming twice."""
    active = [_request('d', 'decode', 0, 1, 2)]
    waiting = [_request('p', 'prefill', 3, 1, 3)]
    free_blocks = 1
    for _ in range(5):
        report = form_iteration_batch(active, waiting, 1, free_blocks, 3, 2)
        assert report['free_kv_blocks'] + sum(row['kv_blocks'] for row in report['batch']) == 3
        active = advance_iteration(report['batch'])
        waiting = report['waiting']
        free_blocks = report['free_kv_blocks']
    assert not active and not waiting and free_blocks == 3


test_phase_token_demand()
test_terminal_release()
test_batch_gates_and_block_reason()
test_iteration_state_advance()
test_all_gates_and_input_preservation()
test_invalid_work_and_duplicate_ids()
test_multiple_boundaries_preserve_capacity()
print('✅ Continuous Batching 机制测试通过')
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
TERMINAL_STATES = {'completed', 'cancelled', 'timed_out', 'failed'}


def _validate_request_state(request):
    """Check the minimal request identity, phase, and non-negative integer ledger without modifying the input."""
    if not isinstance(request.get('id'), str) or not request['id']:
        raise ValueError('请求 id 必须为非空字符串')
    if request.get('phase') not in {'prefill', 'decode'}:
        raise ValueError('未知请求阶段')
    if request.get('status') not in TERMINAL_STATES | {'active', 'waiting'}:
        raise ValueError('未知请求状态')
    for key in ('remaining_prefill_tokens', 'remaining_decode_tokens', 'kv_blocks'):
        if type(request.get(key)) is not int or request[key] < 0:
            raise ValueError(f'{key} 必须为非负整数')


# TODO 1: Compute this round's token demand.
def iteration_token_demand(request, prefill_chunk_size):
    """Return the number of tokens the request needs to process in the current iteration."""
    _validate_request_state(request)
    if type(prefill_chunk_size) is not int or prefill_chunk_size <= 0:
        raise ValueError('prefill_chunk_size 必须为正整数')
    prefill_demand = min(max(request['remaining_prefill_tokens'], 0), prefill_chunk_size)
    decode_demand = 1 if request['remaining_decode_tokens'] > 0 else 0
    if request['phase'] == 'prefill':
        return prefill_demand
    if request['phase'] == 'decode':
        return decode_demand
    raise ValueError('未知请求阶段')


# TODO 2: Identify the requests to release at the iteration boundary.
def release_terminal_requests(active_requests):
    """Return the still-active requests, the terminal requests, and the released KV blocks."""
    active, terminal = [], []
    ids = [request['id'] for request in active_requests]
    if len(ids) != len(set(ids)):
        raise ValueError('活跃集合不能重复释放同一请求')
    for request in active_requests:
        _validate_request_state(request)
        is_terminal = request['status'] in TERMINAL_STATES
        target = terminal if is_terminal else active
        target.append(deepcopy(request))
    released_blocks = sum(item['kv_blocks'] for item in terminal)
    return active, terminal, released_blocks


# TODO 3: Form this round's batch under the resource gates.
def form_iteration_batch(active_requests, waiting_requests, max_batch_size, free_kv_blocks, max_num_batched_tokens, prefill_chunk_size):
    """Form this round's batch under the slot, KV, and token budgets."""
    budgets = [max_batch_size, free_kv_blocks, max_num_batched_tokens]
    if any(type(value) is not int or value < 0 for value in budgets):
        raise ValueError('槽位、KV 与词元预算必须为非负整数')
    if type(prefill_chunk_size) is not int or prefill_chunk_size <= 0:
        raise ValueError('prefill_chunk_size 必须为正整数')
    for request in list(active_requests) + list(waiting_requests):
        _validate_request_state(request)
    ids = [request['id'] for request in list(active_requests) + list(waiting_requests)]
    if len(ids) != len(set(ids)):
        raise ValueError('活跃与等待集合中的请求 id 不能重复')
    if any(request['status'] in TERMINAL_STATES for request in waiting_requests):
        raise ValueError('等待队列不能包含终止请求')
    active, terminal, released = release_terminal_requests(active_requests)
    available_blocks = free_kv_blocks + released
    free_slots = max_batch_size - len(active)
    batch = []
    for request in active:
        item = deepcopy(request)
        item['scheduled_tokens'] = iteration_token_demand(item, prefill_chunk_size)
        batch.append(item)
    free_tokens = max_num_batched_tokens - sum(item['scheduled_tokens'] for item in batch)
    if free_slots < 0 or free_tokens < 0:
        raise ValueError('active 请求已经超过本轮预算')
    waiting, blocked = deepcopy(waiting_requests), []
    admitted_count = 0
    while admitted_count < len(waiting):
        request = waiting[admitted_count]
        demand = iteration_token_demand(request, prefill_chunk_size)
        block_reason = (
            'slot' if free_slots <= 0 else
            'kv_blocks' if request['kv_blocks'] > available_blocks else
            'token_budget' if demand > free_tokens else None
        )
        if block_reason is not None:
            blocked.append({'id': request['id'], 'reason': block_reason})
            break
        item = deepcopy(request)
        item['scheduled_tokens'] = demand
        item['status'] = 'active'
        batch.append(item)
        free_slots -= 1
        available_blocks -= item['kv_blocks']
        free_tokens -= demand
        admitted_count += 1
    return {
        'batch': batch, 'waiting': waiting[admitted_count:], 'terminal': terminal,
        'blocked': blocked, 'released_kv_blocks': released, 'free_slots': free_slots,
        'free_kv_blocks': available_blocks, 'free_token_budget': free_tokens,
    }


# TODO 4: Advance the remaining workload of requests.
def advance_iteration(batch):
    """Advance the Prefill/Decode state according to the scheduled tokens."""
    updated = []
    ids = [request['id'] for request in batch]
    if len(ids) != len(set(ids)):
        raise ValueError('一个请求不能在同一轮重复推进')
    for request in deepcopy(batch):
        _validate_request_state(request)
        if request['status'] in TERMINAL_STATES:
            raise ValueError('终止请求不能继续执行')
        amount = request['scheduled_tokens']
        if type(amount) is not int or amount < 0 or (request['phase'] == 'decode' and amount > 1):
            raise ValueError('执行量必须为非负整数，解码每轮最多推进一个 token')
        key = 'remaining_prefill_tokens' if request['phase'] == 'prefill' else 'remaining_decode_tokens'
        remaining_tokens = request[key] - amount
        if remaining_tokens < 0:
            raise ValueError('scheduled_tokens 不能超过阶段剩余工作量')
        if request['phase'] == 'prefill':
            request['remaining_prefill_tokens'] = remaining_tokens
            if remaining_tokens == 0:
                request['phase'] = 'decode'
        elif request['phase'] == 'decode':
            request['remaining_decode_tokens'] = remaining_tokens
            if remaining_tokens == 0:
                request['status'] = 'completed'
        else:
            raise ValueError('未知请求阶段')
        updated.append(request)
    return updated

```

### Analysis

#### TODO 1: Compute the phase workload

- Prefill takes the smaller of the remaining input and the chunk limit; when the remaining decode amount is greater than zero, only one token is scheduled. Reject a negative ledger first; an erroneous input must not be clipped to zero and then executed.
- The long and short input plus decode samples check the demand, and the illegal-workload test checks that the remaining budget is not increased out of thin air.

#### TODO 2: Release terminal requests

- Only completed, cancelled, timed-out, and failed members are moved into the terminal set, and their reserved block counts are summed and returned; other members are kept and independent copies are returned.
- The mixed-member and cross-round tests check the release count and the total capacity. The next round uses the updated active set and must not pass in members already released in the previous round.

#### TODO 3: Determine the admission gates

- Report the first blocking reason of the queue head in the order slot, KV, token; once all are satisfied, deduct the three budgets and preserve the original order of the members that were not admitted.
- Trigger the three classes of insufficiency, successful admission, and duplicate IDs separately; at the same time check that the input is not modified and that later members do not bypass the queue head.

#### TODO 4: Advance the request state

- Deduct the execution amount from the current phase; after the input reaches zero, switch to decode, and after the output reaches zero, mark the request completed. Here input processing and output advancement are split into two steps, and the phase transition is not treated as the first-token event of a full model call.
- The phase test, the cross-round capacity test, and the negative / multi-token decode counterexamples check the progress, the termination, and that the budget is not increased repeatedly.

## Step 5: Real backend experiment — batch barrier and rolling refill

The CPU problem verifies release, admission, and state advancement at iteration boundaries; the real backend fixes the same service, request list, and concurrency slots, changes only the client admission method, and compares waiting for the whole batch to finish with refilling a free slot immediately. This comparison verifies the admission boundary; it does not replace the internal vLLM scheduler.

| Learning question | Confirmed on CPU | To confirm on the real backend |
|---|---|---|
| When requests exit and are refilled | Terminal requests release slots and KV capacity | Whether rolling refill reduces idle slot time |
| Where waiting happens | Admission state and iteration state are separated | Whether the wait from logical readiness to actual submission drops |
| Whether the throughput gain is free | State machine and budget conservation | Whether the throughput improvement comes with worse tail latency |

### 5.1 Environment and fixed experiment conditions

This experiment uses `INF-VLLM-011-CU128`. For the first run, first complete the [inference serving environment Quickstart](../topic_discussion/inference_optimization/quickstart.md#inf-vllm-quickstart), start a fixed vLLM service, and confirm that `/v1/models` is reachable; the notebook does not install dependencies and does not start or stop the service. This page does not replace the internal vLLM scheduler; instead, it simulates a static batch barrier and completion-triggered refill separately on the same service, observing the difference caused by the request submission boundary.

| Configuration item | Fixed value | Purpose |
|---|---|---|
| Model and service | `Qwen/Qwen3-0.6B`, vLLM 0.11 | Keep the execution backend consistent |
| Request list | 12 fixed 128-token inputs, four forced output-length tiers | Create reproducible completion-time differences within a batch |
| Concurrency | 4 | Both submission modes use the same slot limit |
| Compared variable | Batch barrier / rolling refill | Change only the refill timing after completion |


```python
# 5.1 Keep only the run switches and result label that the learner needs to modify.
RUN_MODE = "dry_run"  # Default dry_run: only register the plan; set to real_backend once the service is ready.
RUN_LABEL = "default"  # Default value default: for a formal re-measurement, use a unique label to avoid overwriting historical results.
RUN_ORDER = "barrier_then_rolling"  # Default barrier_then_rolling: set to rolling_then_barrier when re-measuring with the order swapped.

ENVIRONMENT_PROFILE = "INF-VLLM-011-CU128"  # Isolated service environment registered in Quickstart.
BACKEND_BASE_URL = "http://127.0.0.1:8000"  # Address of the already-started OpenAI-compatible service.
MODEL_ID = "Qwen/Qwen3-0.6B"  # Both experiment groups use the same served model.
MODEL_REVISION = "main"  # 5.2 resolves the actual commit from the local cache first.
PROMPT_TOKENS = 128  # Default 128: both admission modes fix the same input length.
CONCURRENCY = 4  # Maximum number of concurrent requests shared by the two submission modes.
WARMUP_STEPS = 1  # Number of warmup requests before each submission mode starts.
TIMEOUT_SECONDS = 180.0  # Upper bound of a single-request timeout.
OUTPUT_RELATIVE_PATH = f"benchmarks/results/inf_continuous_batching/continuous_batching_{RUN_LABEL}.json"

```

### 5.2 Run the paired experiment on the fixed request list

Both request groups use the same input token count, forced output length, order, and concurrency. The batch barrier must wait for all four current requests to finish before submitting the next group; rolling refill submits the next request immediately after any request finishes. All requests are considered logically ready at the start of the experiment, and the time difference from the experiment start to the actual submission is defined as the client admission wait; it is not equal to the server-internal queueing time.


```python
# 5.2 Execute the two arrival modes and save request-level evidence.
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer
from tools.inference_project_runtime import locate_repo_root
from tools.notebook_runtime import package_version, resolve_model_commit
from tools.serving_mechanism_runtime import percentile, run_arrival_schedule

if RUN_MODE not in {"dry_run", "real_backend"}:
    raise ValueError("RUN_MODE 必须是 dry_run 或 real_backend；服务实验不能使用 real_gpu")
if RUN_ORDER not in {"barrier_then_rolling", "rolling_then_barrier"}:
    raise ValueError("RUN_ORDER 必须是 barrier_then_rolling 或 rolling_then_barrier")
root = locate_repo_root()
output_path = root / OUTPUT_RELATIVE_PATH
length_pattern = (16, 64, 32, 96)
expected_output_tokens = [length_pattern[index % len(length_pattern)] for index in range(12)]
record = {
    "schema_version": "inference-continuous-batching/v2",
    "semantic_id": "INF-CONTINUOUS-BATCHING",
    "environment_profile": ENVIRONMENT_PROFILE,
    "run_mode": RUN_MODE,
    "run_label": RUN_LABEL,
    "framework": {"torch": torch.__version__, "vllm": package_version("vllm")},
    "workload": {
        "id": "inf-continuous-batching-arrival-v2",
        "model_id": MODEL_ID,
        "requested_revision": MODEL_REVISION,
        "resolved_commit": None,
        "request_count": len(expected_output_tokens),
        "prompt_tokens": PROMPT_TOKENS,
        "expected_output_tokens": expected_output_tokens,
        "concurrency": CONCURRENCY,
        "run_order": RUN_ORDER,
    },
    "baseline": None, "candidate": None, "comparison": None,
    "failure": None, "evidence_level": "dry_run", "decision": "not_measured",
}

if RUN_MODE == "real_backend":
    try:
        commit, source = resolve_model_commit(MODEL_ID, MODEL_REVISION, local_files_only=True)
        record["workload"]["resolved_commit"] = commit
        record["workload"]["revision_source"] = source
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=commit, local_files_only=True)
        def fixed_token_prompt(index, target_tokens):
            suffix = f"\n请求编号 {index}：解释连续批处理的状态变化。"
            suffix_ids = tokenizer(suffix, add_special_tokens=False)["input_ids"]
            if len(suffix_ids) >= target_tokens:
                raise ValueError("PROMPT_TOKENS 必须大于请求后缀长度")
            seed = f"样本 {index} 的调度槽位、请求状态与完成边界。"
            body_ids = tokenizer(seed * (target_tokens // 4 + 16), add_special_tokens=False)["input_ids"]
            body_ids = body_ids[:target_tokens - len(suffix_ids)]
            return tokenizer.decode(body_ids + suffix_ids, skip_special_tokens=True)
        requests = [
            {
                "prompt": fixed_token_prompt(index, PROMPT_TOKENS),
                "max_tokens": output_tokens,
                "request_role": "scheduled_request",
                "ignore_eos": True,
            }
            for index, output_tokens in enumerate(expected_output_tokens)
        ]
        record["workload"]["client_content_token_counts"] = [
            len(tokenizer(item["prompt"], add_special_tokens=False)["input_ids"]) for item in requests
        ]
        cases = {"baseline": "barrier_waves", "candidate": "rolling_admission"}
        order = ["baseline", "candidate"]
        if RUN_ORDER == "rolling_then_barrier":
            order.reverse()
        for role in order:
            record[role] = run_arrival_schedule(
                base_url=BACKEND_BASE_URL, model=MODEL_ID, prompts=requests,
                schedule=cases[role], concurrency=CONCURRENCY, max_tokens=max(expected_output_tokens),
                warmup=WARMUP_STEPS, timeout_s=TIMEOUT_SECONDS,
            )
        for report in (record["baseline"], record["candidate"]):
            successful = [item for item in report["requests"] if item.get("ok")]
            ordered = sorted(successful, key=lambda item: item["request_id"])
            workload_ttft = [item["submitted_ms"] + item["ttft_ms"] for item in successful]
            workload_e2e = [item["completed_ms"] for item in successful]
            admission_wait = [item["submitted_ms"] for item in successful]
            makespan_ms = max(workload_e2e, default=0.0)
            occupied_slot_ms = sum(item["completed_ms"] - item["submitted_ms"] for item in successful)
            available_slot_ms = CONCURRENCY * makespan_ms
            events = []
            for item in successful:
                item["logical_ready_ms"] = 0.0
                item["admission_wait_ms"] = item["submitted_ms"]
                events.extend([
                    (item["submitted_ms"], 1, item["request_id"]),
                    (item["completed_ms"], -1, item["request_id"]),
                ])
            active, timeline = 0, []
            for timestamp_ms, delta, request_id in sorted(events, key=lambda event: (event[0], event[1])):
                active += delta
                timeline.append({"timestamp_ms": timestamp_ms, "active_requests": active, "request_id": request_id})
            report["slot_timeline"] = timeline
            report["metrics"]["workload_ttft_ms"] = {
                "p95": percentile(workload_ttft, 95), "p99": percentile(workload_ttft, 99),
            }
            report["metrics"]["workload_e2e_ms"] = {
                "p95": percentile(workload_e2e, 95), "p99": percentile(workload_e2e, 99),
            }
            report["metrics"]["admission_wait_ms"] = {
                "p95": percentile(admission_wait, 95), "p99": percentile(admission_wait, 99),
            }
            report["metrics"]["slot_accounting"] = {
                "occupied_slot_ms": occupied_slot_ms,
                "available_slot_ms": available_slot_ms,
                "idle_slot_ms": max(0.0, available_slot_ms - occupied_slot_ms),
                "slot_utilization": occupied_slot_ms / max(available_slot_ms, 1e-12),
            }
            observed = [item["output_tokens"] for item in ordered]
            report["metrics"]["observed_output_tokens"] = observed
            report["metrics"]["output_lengths_exact"] = observed == expected_output_tokens
        baseline_metrics = record["baseline"]["metrics"]
        candidate_metrics = record["candidate"]["metrics"]
        throughput_ratio = candidate_metrics["request_throughput_per_s"] / max(baseline_metrics["request_throughput_per_s"], 1e-12)
        workload_ttft_p99_ratio = candidate_metrics["workload_ttft_ms"]["p99"] / max(baseline_metrics["workload_ttft_ms"]["p99"], 1e-12)
        workload_e2e_p99_ratio = candidate_metrics["workload_e2e_ms"]["p99"] / max(baseline_metrics["workload_e2e_ms"]["p99"], 1e-12)
        admission_wait_p99_ratio = candidate_metrics["admission_wait_ms"]["p99"] / max(baseline_metrics["admission_wait_ms"]["p99"], 1e-12)
        slot_utilization_gain = candidate_metrics["slot_accounting"]["slot_utilization"] - baseline_metrics["slot_accounting"]["slot_utilization"]
        idle_slot_ratio = candidate_metrics["slot_accounting"]["idle_slot_ms"] / max(baseline_metrics["slot_accounting"]["idle_slot_ms"], 1e-12)
        output_lengths_exact = baseline_metrics["output_lengths_exact"] and candidate_metrics["output_lengths_exact"]
        all_succeeded = baseline_metrics["failed_requests"] == candidate_metrics["failed_requests"] == 0
        record["comparison"] = {
            "request_throughput_ratio": throughput_ratio,
            "workload_ttft_p99_ratio": workload_ttft_p99_ratio,
            "workload_e2e_p99_ratio": workload_e2e_p99_ratio,
            "admission_wait_p99_ratio": admission_wait_p99_ratio,
            "slot_utilization_gain": slot_utilization_gain,
            "idle_slot_ratio": idle_slot_ratio,
            "output_lengths_exact": output_lengths_exact,
            "all_requests_succeeded": all_succeeded,
        }
        record["evidence_level"] = "real_backend_mechanism_benchmark"
        record["decision"] = "accept_rolling_admission" if all_succeeded and output_lengths_exact and throughput_ratio > 1.03 and workload_e2e_p99_ratio <= 1.05 and admission_wait_p99_ratio < 0.95 and slot_utilization_gain >= 0.05 and idle_slot_ratio < 0.90 else "tune"
    except Exception as exc:
        record.update({
            "failure": {"type": type(exc).__name__, "message": str(exc)},
            "evidence_level": "failed_real_backend_attempt",
            "decision": "reject_until_fixed",
        })

output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(record, ensure_ascii=False, indent=2))

```

### 5.3 Read the paired experiment results

The result must contain the request-level records and summary metrics of both submission modes at the same time; completing only the service preflight cannot form continuous batching evidence.


```python
# 5.3 Only read the JSON saved by 5.2; after a kernel restart, do not depend on the in-memory state of 5.2.
import json
from tools.inference_project_runtime import locate_repo_root

output_path = locate_repo_root() / OUTPUT_RELATIVE_PATH
saved = json.loads(output_path.read_text(encoding="utf-8"))
if saved["run_mode"] != "real_backend":
    summary = {"status": "dry_run", "next_action": "启动服务后将 RUN_MODE 改为 real_backend"}
elif saved["failure"] is not None:
    raise RuntimeError(saved["failure"])
else:
    summary = {
        "baseline": saved["baseline"]["metrics"],
        "candidate": saved["candidate"]["metrics"],
        "comparison": saved["comparison"],
        "decision": saved["decision"],
    }
summary

```

### 5.4 Interpret throughput and tail latency

v2 fixes 128-token inputs and forces a 16/32/64/96-token output matrix. Both the forward and reverse rounds fully generate 12 requests; rolling refill raises slot utilization by 18.1–23.9 percentage points, reduces idle slot time by 59.2%–68.4%, reduces admission-wait P99 by 44.2%–52.8%, and raises request throughput by 34.6%–40.4%. Both rounds accept rolling refill; the TPOT change direction is inconsistent, so this cannot be used to claim that the decoding kernel became faster.

| Re-measurement and run order | Slot utilization: barrier → rolling | Idle slot time ratio | Admission wait P99 ratio | Throughput ratio | Workload E2E P99 ratio | Decision |
|---|---:|---:|---:|---:|---:|---|
| v2 forward: barrier → rolling | 0.584 → 0.823 | 0.316 | 0.558 | 1.346 | 0.735 | Accept |
| v2 reverse: rolling → barrier | 0.576 → 0.757 | 0.408 | 0.472 | 1.404 | 0.699 | Accept |

## Related Reading

Once member refilling is determined, continue by examining how the phase budget is allocated, and place the local choice back into a real serving benchmark.

- [Orca: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)
- [vLLM Scheduling](https://docs.vllm.ai/en/latest/design/)
- [70: Serving Scheduler Benchmark](./70_Serving_Scheduler_Benchmark.md)