# 36. Decode Scheduling | 解码调度
**Difficulty:** Hard | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `inference optimization`, `decoding`, `Scheduling` | **Audience:** readers who understand requests and KV Cache

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/36_Decode_Scheduling.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Two requests that are already generating have not finished when another request with a long input arrives. The scheduler must decide who advances first, and also check whether the remaining KV Cache can hold the new request; favoring one of the requests usually means the others wait one more round.

First separate "which stage the request has been processed to" and "whether capacity has already been obtained", then compare three selection rules: fixed priority, wait aging, and deadline. Wait aging (aging) raises the effective priority as cumulative waiting grows; preemption pauses an already admitted request and gives the capacity to a more urgent request. Following the event sequence, you can explain how the service order changes and which progress must be retained after a pause.

**Keywords:** `decode scheduling`, `admission`, `aging`, `fairness`, `preemption`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) and runs the request-state and scheduling tests.
- **Real serving comparison:** [Serving Scheduler Benchmark](./70_Serving_Scheduler_Benchmark.md) provides a separate backend experiment and environment entry.

## Prerequisite Reading

Before entering this section, first be able to distinguish a request's prefill, decode, and finished states, then observe how the scheduler chooses the next request based on state.

- [21. Decoding Strategies](./21_Decoding_Strategies.md)

---

## Step 1: How multiple requests compete for execution opportunities

When multiple requests wait at the same time, their stage, cache hit, and business priority affect who is selected next. Fixed priority uses the level given by the business; wait aging converts cumulative waiting steps into a level increment; the deadline policy first compares how many scheduling steps remain after the estimated completion. One selection changes one request's progress and also increases the waiting of the others.

Being ranked earlier still does not necessarily mean the request can execute: admission reserves KV capacity for a request; when capacity is insufficient, it must keep waiting, or pause a request that can yield enough capacity. Here time is simplified into scheduling steps: input processing takes one step, and each subsequent step generates one token; the number of steps cannot be converted directly into real millisecond latency.

| Observation | Role in selection | Information that must be retained |
| --- | --- | --- |
| Stage and cache hit | Distinguishes input processing from per-token generation, and reusable input state | Current stage and hit flag |
| Business level and cumulative waiting | Determines the priority order among requests of the same kind | Original level and cumulative waiting steps |
| Capacity and preemptibility | Determines whether admission is possible or capacity can be yielded | Block demand, admission state, and whether the request can be paused |
| Completion deadline and generation progress | Compares urgency and determines whether the request is finished | Deadline step, generated length, and generation limit |

![Decode scheduling concept diagram: request states enter the scheduler and advance in a loop](../public/02_PyTorch_Algorithms/36_decode_scheduling_board.svg)

## Step 2: How the processing stage and admission state change

The processing stage answers "is it still reading input, or already generating token by token"; the admission state answers "is it waiting, has it obtained capacity, is it paused, or is it finished". The two are different dimensions: a new waiting request is already marked as being in the prefill stage, and a preempted request also keeps its original processing stage.

Pausing releases the number of reserved blocks in the capacity ledger; resuming requests the same capacity again, and the generation progress stays unchanged. A real backend must also restore the KV contents or recompute the discarded part; the time for these transfers and recomputations must be measured from serving traces and cannot be derived from the capacity ledger.

| Event | Admission state change | Processing stage and capacity change |
| --- | --- | --- |
| New request enqueued | Enters the waiting state | Starts in the prefill stage, capacity not yet occupied |
| First admitted for execution | waiting → running | Reserves capacity and enters decode after input processing |
| Step-by-step generation | Stays running | Each selection adds one generated token |
| Resume after preemption | running → preempted → running | Returns and then requests capacity; the stage and generation progress are not reset |
| Reaches the generation limit | running → finished | Releases capacity and no longer participates in selection |

## Step 3: How the ordering rules change the request order

The fixed and aging policies compare the stage first, then the cache hit, and only then the effective business priority, the current total length, and the request ID. A larger effective priority executes earlier; this differs from the "smaller value goes first" convention that a real backend may use, so the direction must be confirmed when reading a configuration. The deadline policy comes before these fields and first compares "deadline step minus the current clock and the estimated remaining steps".

Aging can only change the priority within the same stage and the same hit category; it cannot guarantee that all requests are eventually selected. For example, continuously arriving prefill requests can still keep decode requests down. When capacity is insufficient, this simulator only tries to pause one preemptible request with lower effective priority that can yield enough blocks; it does not merge the capacity of multiple victims.

![Decode scheduling sort key: fields compared from left to right](../public/02_PyTorch_Algorithms/36_decode_sort_key.svg)

<a id="mechanism-practice"></a>

## Step 4: Implement request state and the scheduling loop

Complete request registration, ordering, capacity admission, and single-step advancement. Preemption and resumption preserve the processing stage and generation progress; unselected requests accumulate waiting, and finished requests return their capacity.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `enqueue` | Construct the request state and add it to the queue | The initial stage, capacity demand, and deadline step are valid | Input state and duplicate ID |
| TODO 2 / `_schedule_key` | Compare the fixed, aging, and deadline policies | The field order is explicit and ties are ordered stably | Priority direction and the scope of aging |
| TODO 3 / `_ensure_capacity` | Perform admission or select a preemption target | The victim can be paused, has a lower level, and frees enough capacity | Capacity conservation and non-preemptible protection |
| TODO 4 / `step` | Advance, pause, resume, and complete | Resumption does not reset progress, and completion returns capacity | Events, waiting accumulation, and deadline records |


```python
from dataclasses import dataclass
from typing import Dict, List, Literal

```


```python
Phase = Literal['prefill', 'decode']
RequestStatus = Literal['waiting', 'running', 'preempted', 'finished']


@dataclass
class RequestState:
    """Record the minimal state of one request during prefill/decode scheduling."""
    request_id: int
    prompt_len: int
    max_new_tokens: int
    generated_len: int = 0
    phase: Phase = 'prefill'
    priority: int = 0
    cache_hit: bool = False
    wait_steps: int = 0
    required_blocks: int = 1
    admitted: bool = False
    deadline_step: int | None = None
    preemptible: bool = True
    status: RequestStatus = 'waiting'
    preemptions: int = 0

    @property
    def total_len(self) -> int:
        return self.prompt_len + self.generated_len

    @property
    def done(self) -> bool:
        return self.generated_len >= self.max_new_tokens


class DecodeSchedulerSim:
    """Observe how multiple requests advance between prefill and decode through an event sequence."""

    def __init__(self, policy: str = 'fixed_priority', free_kv_blocks: int = 1_000_000, aging_interval: int = 4):
        if policy not in {'fixed_priority', 'aging', 'deadline'}:
            raise ValueError('policy 必须是 fixed_priority、aging 或 deadline')
        if free_kv_blocks < 0 or aging_interval <= 0:
            raise ValueError('容量不能为负，aging_interval 必须为正数')
        self.policy = policy
        self.free_kv_blocks = free_kv_blocks
        self.aging_interval = aging_interval
        self.clock = 0
        self.queue: List[RequestState] = []
        self.timeline: List[Dict[str, int | str]] = []

    def enqueue(self, request_id: int, prompt_len: int, max_new_tokens: int = 2, priority: int = 0, cache_hit: bool = False, required_blocks: int = 1, deadline_step: int | None = None, preemptible: bool = True) -> None:
        """Validate and register a request; the request starts in the prefill stage."""
        if request_id in {item.request_id for item in self.queue}:
            raise ValueError(f'重复的 request_id: {request_id}')
        if prompt_len <= 0 or max_new_tokens <= 0 or required_blocks <= 0:
            raise ValueError('prompt_len、max_new_tokens 和 required_blocks 必须为正数')
        if deadline_step is not None and deadline_step <= self.clock:
            raise ValueError('deadline_step 必须晚于当前调度时钟')
        # ==========================================
        # TODO 1: Construct the request state and add it to the scheduling queue
        # Hint: preserve priority, capacity, deadline, and preemptible; the status starts as waiting.
        # request: the RequestState to add to the queue, holding the request's minimal scheduling state
        # ==========================================
        raise NotImplementedError("请完成 TODO 1：request")
        # request = ???
        self.queue.append(request)

    def _effective_priority(self, req: RequestState) -> int:
        """Return the effective business priority shared by fixed/aging."""
        return req.priority + (req.wait_steps // self.aging_interval if self.policy == 'aging' else 0)

    def _remaining_steps(self, req: RequestState) -> int:
        return (1 if req.phase == 'prefill' else 0) + max(req.max_new_tokens - req.generated_len, 0)

    def _schedule_key(self, req: RequestState) -> tuple[int, int, int, int, int, int]:
        """Return the sort key composed of deadline, stage, cache, effective priority, and stable fields."""
        # TODO 2 (ordering policy): deadline mode uses the completion slack; other modes do not enable deadline ordering.
        raise NotImplementedError("请完成 TODO 2：deadline_slack")
        # deadline_slack = ???
        phase_rank = 0 if req.phase == 'prefill' else 1
        cache_rank = 0 if req.cache_hit else 1
        return (deadline_slack, phase_rank, cache_rank, -self._effective_priority(req), req.total_len, req.request_id)

    def _ensure_capacity(self, challenger: RequestState) -> int | None:
        """Admit the challenger; if necessary, preempt an admitted request with lower priority that can be paused."""
        # TODO 3 (admission and preemption): return the preempted request_id; return None when no preemption is needed.
        # Constraint: preemption is allowed only when the challenger is more urgent, and the victim's phase and generated_len must not be reset.
        raise NotImplementedError

    def step(self) -> Dict[str, int | str] | None:
        """Select and advance one active request while recording the event and waiting steps."""
        candidates = [req for req in self.queue if not req.done]
        if not candidates:
            return None

        # ==========================================
        # TODO 4: Select a request by the sort key, and complete admission, preemption, or resumption through _ensure_capacity.
        # chosen: the RequestState that actually gets one scheduling step this round
        # ==========================================
        raise NotImplementedError("请完成 TODO 4：chosen 与 preempted_request_id")
        # chosen = ???
        # preempted_request_id = ???

        for req in candidates:
            if req is not chosen:
                req.wait_steps += 1

        if chosen.phase == 'prefill':
            if not chosen.admitted:
                self.free_kv_blocks -= chosen.required_blocks
                chosen.admitted = True
            chosen.status = 'running'
            chosen.phase = 'decode'
            action = 'prefill_to_decode'
        else:
            chosen.generated_len += 1
            action = 'finish' if chosen.done else 'decode_one_step'
            if chosen.done and chosen.admitted:
                self.free_kv_blocks += chosen.required_blocks
                chosen.admitted = False
                chosen.status = 'finished'

        event = {
            'request_id': chosen.request_id,
            'phase': 'prefill' if action == 'prefill_to_decode' else 'decode',
            'action': action,
            'prompt_len': chosen.prompt_len,
            'generated_len': chosen.generated_len,
            'max_new_tokens': chosen.max_new_tokens,
            'wait_steps': chosen.wait_steps,
            'free_kv_blocks': self.free_kv_blocks,
            'preempted_request_id': preempted_request_id,
            'deadline_missed': chosen.deadline_step is not None and self.clock + 1 + self._remaining_steps(chosen) > chosen.deadline_step,
        }
        self.timeline.append(event)
        self.clock += 1
        return event

    def run(self, max_steps: int = 100) -> List[Dict[str, int | str]]:
        """Keep advancing requests until all are finished or the step limit is reached."""
        if max_steps < 0:
            raise ValueError('max_steps 不能为负数')
        steps = 0
        while steps < max_steps:
            event = self.step()
            if event is None:
                break
            # Each successful event consumes one scheduling step; this is the guard count for max_steps, not the scheduling policy.
            steps = steps + 1
        return self.timeline

```

## Test

Check the state, ordering, capacity, and resumed progress respectively.


```python
# Mechanism tests: verify request state, ordering, fairness, capacity admission, and input guards respectively.
def test_enqueue_contract():
    """Verify that a new request is enqueued in the prefill state and that the input contract fields are preserved."""
    sim = DecodeSchedulerSim()
    sim.enqueue(request_id=1, prompt_len=2, max_new_tokens=2, priority=2, cache_hit=True)
    req = sim.queue[0]
    assert req.phase == 'prefill' and req.generated_len == 0
    assert req.prompt_len == 2 and req.max_new_tokens == 2
    assert req.required_blocks == 1 and not req.admitted


def test_schedule_key_decision_order():
    """Verify the established order of stage, cache hit, business priority, and stable fields."""
    sim = DecodeSchedulerSim()
    sim.enqueue(1, 4, 1, priority=0, cache_hit=False)
    sim.enqueue(2, 4, 1, priority=9, cache_hit=True)
    sim.queue[1].phase = 'decode'
    # phase comes before cache and priority, so the prefill request is selected first.
    assert sim._schedule_key(sim.queue[0]) < sim._schedule_key(sim.queue[1])

    sim = DecodeSchedulerSim()
    sim.enqueue(1, 4, 1, priority=1, cache_hit=False)
    sim.enqueue(2, 4, 1, priority=1, cache_hit=True)
    assert sim._schedule_key(sim.queue[1]) < sim._schedule_key(sim.queue[0])

    sim = DecodeSchedulerSim()
    sim.enqueue(1, 4, 1, priority=1, cache_hit=True)
    sim.enqueue(2, 4, 1, priority=3, cache_hit=True)
    assert sim._schedule_key(sim.queue[1]) < sim._schedule_key(sim.queue[0])
    assert sim.step()['request_id'] == 2


def test_wait_steps_is_observation_not_priority():
    """Verify that waiting steps only record fairness and must not change the current sort key."""
    sim = DecodeSchedulerSim()
    sim.enqueue(1, 4, 1, priority=1, cache_hit=True)
    sim.enqueue(2, 4, 1, priority=1, cache_hit=True)
    first, second = sim.queue
    key_before = sim._schedule_key(first)
    first.wait_steps = 50
    second.wait_steps = 0
    assert sim._schedule_key(first) == key_before
    assert sim._schedule_key(first) < sim._schedule_key(second)


def test_aging_changes_effective_priority():
    """Verify that aging raises the effective priority of a waiting request only when it is explicitly enabled."""
    sim = DecodeSchedulerSim(policy='aging', aging_interval=2)
    sim.enqueue(1, 4, 1, priority=1, cache_hit=True)
    sim.enqueue(2, 4, 1, priority=3, cache_hit=True)
    sim.queue[0].wait_steps = 6
    assert sim._effective_priority(sim.queue[0]) == 4
    assert sim._schedule_key(sim.queue[0]) < sim._schedule_key(sim.queue[1])


def test_capacity_admission_and_release():
    """Verify that a request is not admitted while capacity is insufficient and that a finished request releases its KV block."""
    sim = DecodeSchedulerSim(free_kv_blocks=2)
    sim.enqueue(1, 4, 1, priority=9, required_blocks=3)
    sim.enqueue(2, 4, 1, priority=1, required_blocks=2)
    assert sim.step()['request_id'] == 2
    assert sim.free_kv_blocks == 0
    assert sim.step()['action'] == 'finish'
    assert sim.free_kv_blocks == 2


def test_preemption_and_resume_preserve_progress():
    """Verify that a high-priority request can preempt, and that the victim preserves its stage and generation progress when resumed."""
    sim = DecodeSchedulerSim(free_kv_blocks=2)
    sim.enqueue(1, 4, 2, priority=1, required_blocks=2, preemptible=True)
    assert sim.step()['request_id'] == 1
    victim = sim.queue[0]
    assert victim.phase == 'decode' and victim.admitted
    sim.enqueue(2, 2, 1, priority=9, required_blocks=2)
    event = sim.step()
    assert event['request_id'] == 2 and event['preempted_request_id'] == 1
    assert victim.status == 'preempted' and victim.phase == 'decode' and victim.generated_len == 0
    sim.run(max_steps=10)
    assert victim.done and victim.preemptions == 1


def test_non_preemptible_and_deadline_policy():
    """Verify that a non-preemptible request is protected, and that the deadline slack enters ordering and the violation record."""
    sim = DecodeSchedulerSim(free_kv_blocks=2)
    sim.enqueue(1, 4, 2, priority=1, required_blocks=2, preemptible=False)
    sim.step()
    sim.enqueue(2, 2, 1, priority=9, required_blocks=2)
    event = sim.step()
    assert event['request_id'] == 1 and event['preempted_request_id'] is None

    deadline_sim = DecodeSchedulerSim(policy='deadline')
    deadline_sim.enqueue(1, 4, 4, priority=9, deadline_step=20)
    deadline_sim.enqueue(2, 2, 1, priority=0, deadline_step=1)
    event = deadline_sim.step()
    assert event['request_id'] == 2 and event['deadline_missed'] is True


def test_state_progression_and_completion():
    """Verify prefill to decode, exit on completion, and waiting accumulation."""
    sim = DecodeSchedulerSim()
    sim.enqueue(1, 2, 2, priority=2, cache_hit=True)
    sim.enqueue(2, 3, 3, priority=1, cache_hit=False)
    events = sim.run(max_steps=20)
    assert len(events) == 7
    assert any(event['action'] == 'finish' for event in events)
    assert all(req.done for req in sim.queue)
    assert any(event['wait_steps'] > 0 for event in events)


def test_input_guards_and_step_limit():
    """Verify the guards against invalid requests and the scheduling step limit."""
    sim = DecodeSchedulerSim()
    for kwargs in ({'request_id': 1, 'prompt_len': 0}, {'request_id': 1, 'prompt_len': 1, 'max_new_tokens': 0}, {'request_id': 1, 'prompt_len': 1, 'required_blocks': 0}):
        try:
            sim.enqueue(**kwargs)
        except ValueError:
            continue
        raise AssertionError('非法请求参数应被拒绝')
    sim.enqueue(1, 1, 3)
    assert len(sim.run(max_steps=2)) == 2
    try:
        sim.run(max_steps=-1)
    except ValueError:
        pass
    else:
        raise AssertionError('负数 max_steps 应被拒绝')


def test_aging_respects_phase_precedence():
    """Verify that aging does not cross the stage ordering and that a larger business level has higher priority."""
    sim = DecodeSchedulerSim(policy='aging', aging_interval=1)
    sim.enqueue(1, 4, priority=0)
    sim.enqueue(2, 4, priority=10)
    assert sim._schedule_key(sim.queue[1]) < sim._schedule_key(sim.queue[0])
    sim.queue[1].phase = 'decode'
    sim.queue[1].wait_steps = 1000
    assert sim._schedule_key(sim.queue[0]) < sim._schedule_key(sim.queue[1])


def test_decode_scheduler():
    test_enqueue_contract()
    test_schedule_key_decision_order()
    test_wait_steps_is_observation_not_priority()
    test_aging_changes_effective_priority()
    test_aging_respects_phase_precedence()
    test_capacity_admission_and_release()
    test_preemption_and_resume_preserve_progress()
    test_non_preemptible_and_deadline_policy()
    test_state_progression_and_completion()
    test_input_guards_and_step_limit()
    print('✅ DecodeSchedulerSim 机制测试通过：排序、公平性、准入、抢占、恢复和 deadline 均通过。')


test_decode_scheduler()
```

---

🛑 **STOP HERE**

Complete the problems and run the tests first, then view the reference code and analysis.

## Reference Code and Analysis

### Code

```python
# TODO: Below is the reference implementation for the problem area.

Phase = Literal['prefill', 'decode']
RequestStatus = Literal['waiting', 'running', 'preempted', 'finished']


@dataclass
class RequestState:
    """Record the minimal state of one request during prefill/decode scheduling."""
    request_id: int
    prompt_len: int
    max_new_tokens: int
    generated_len: int = 0
    phase: Phase = 'prefill'
    priority: int = 0
    cache_hit: bool = False
    wait_steps: int = 0
    required_blocks: int = 1
    admitted: bool = False
    deadline_step: int | None = None
    preemptible: bool = True
    status: RequestStatus = 'waiting'
    preemptions: int = 0

    @property
    def total_len(self) -> int:
        return self.prompt_len + self.generated_len

    @property
    def done(self) -> bool:
        return self.generated_len >= self.max_new_tokens


class DecodeSchedulerSim:
    """Observe how multiple requests advance between prefill and decode through an event sequence."""

    def __init__(self, policy: str = 'fixed_priority', free_kv_blocks: int = 1_000_000, aging_interval: int = 4):
        if policy not in {'fixed_priority', 'aging', 'deadline'}:
            raise ValueError('policy 必须是 fixed_priority、aging 或 deadline')
        if free_kv_blocks < 0 or aging_interval <= 0:
            raise ValueError('容量不能为负，aging_interval 必须为正数')
        self.policy = policy
        self.free_kv_blocks = free_kv_blocks
        self.aging_interval = aging_interval
        self.clock = 0
        self.queue: List[RequestState] = []
        self.timeline: List[Dict[str, int | str]] = []

    def enqueue(self, request_id: int, prompt_len: int, max_new_tokens: int = 2, priority: int = 0, cache_hit: bool = False, required_blocks: int = 1, deadline_step: int | None = None, preemptible: bool = True) -> None:
        """Validate and register a request; the request starts in the prefill stage."""
        if request_id in {item.request_id for item in self.queue}:
            raise ValueError(f'重复的 request_id: {request_id}')
        if prompt_len <= 0 or max_new_tokens <= 0 or required_blocks <= 0:
            raise ValueError('prompt_len、max_new_tokens 和 required_blocks 必须为正数')
        if deadline_step is not None and deadline_step <= self.clock:
            raise ValueError('deadline_step 必须晚于当前调度时钟')
        # ==========================================
        # TODO 1: Construct the request state and add it to the scheduling queue
        # Hint: RequestState is in the prefill stage by default; pass the input length and generation limit separately
        # ==========================================
        request = RequestState(
            request_id=request_id,
            prompt_len=prompt_len,
            max_new_tokens=max_new_tokens,
            priority=priority,
            cache_hit=cache_hit,
            required_blocks=required_blocks,
            deadline_step=deadline_step,
            preemptible=preemptible,
        )
        self.queue.append(request)

    def _effective_priority(self, req: RequestState) -> int:
        """Return the effective priority used by the fixed or aging policy."""
        # ==========================================
        # TODO 2: Compute the effective priority of the fixed-priority or aging policy
        # ==========================================
        effective_priority = req.priority
        if self.policy == 'aging':
            effective_priority += req.wait_steps // self.aging_interval
        return effective_priority

    def _remaining_steps(self, req: RequestState) -> int:
        return (1 if req.phase == 'prefill' else 0) + max(req.max_new_tokens - req.generated_len, 0)

    def _schedule_key(self, req: RequestState) -> tuple[int, int, int, int, int, int]:
        """Return the sort key composed of deadline, stage, cache, effective priority, and stable fields."""
        # TODO 2: deadline mode compares the completion slack first.
        deadline_slack = 1_000_000_000
        if self.policy == 'deadline' and req.deadline_step is not None:
            deadline_slack = req.deadline_step - self.clock - self._remaining_steps(req)
        phase_rank = 0 if req.phase == 'prefill' else 1
        cache_rank = 0 if req.cache_hit else 1
        return (deadline_slack, phase_rank, cache_rank, -self._effective_priority(req), req.total_len, req.request_id)

    def _ensure_capacity(self, challenger: RequestState) -> int | None:
        """Admit the challenger, and if necessary preempt a request with lower priority that can be paused."""
        # TODO 3: An admitted request continues directly; when free capacity is insufficient, find a victim that can be safely preempted.
        if challenger.admitted:
            challenger.status = 'running'
            return None
        if challenger.required_blocks <= self.free_kv_blocks:
            self.free_kv_blocks -= challenger.required_blocks
            challenger.admitted = True
            challenger.status = 'running'
            return None
        victims = [req for req in self.queue if req.admitted and not req.done and req.preemptible and self._effective_priority(req) < self._effective_priority(challenger)]
        victims.sort(key=lambda req: (self._effective_priority(req), -req.required_blocks, req.request_id))
        victim = next((req for req in victims if self.free_kv_blocks + req.required_blocks >= challenger.required_blocks), None)
        if victim is None:
            return None
        victim.admitted = False
        victim.status = 'preempted'
        victim.preemptions += 1
        self.free_kv_blocks += victim.required_blocks
        self.free_kv_blocks -= challenger.required_blocks
        challenger.admitted = True
        challenger.status = 'running'
        return victim.request_id

    def step(self) -> Dict[str, int | str] | None:
        """Select and advance one active request while recording the event and waiting steps."""
        candidates = [req for req in self.queue if not req.done]
        if not candidates:
            return None

        # ==========================================
        # TODO 4: Attempt admission by the sort key; when capacity is insufficient, allow _ensure_capacity to perform a safe preemption.
        # ==========================================
        chosen = None
        preempted_request_id = None
        for candidate in sorted(candidates, key=self._schedule_key):
            preempted_request_id = self._ensure_capacity(candidate)
            if candidate.admitted:
                chosen = candidate
                break
        if chosen is None:
            return None
        for req in candidates:
            if req is not chosen:
                req.wait_steps += 1
        if chosen.phase == 'prefill':
            chosen.phase = 'decode'
            action = 'prefill_to_decode'
        else:
            chosen.generated_len += 1
            action = 'finish' if chosen.done else 'decode_one_step'
            if chosen.done and chosen.admitted:
                self.free_kv_blocks += chosen.required_blocks
                chosen.admitted = False
                chosen.status = 'finished'

        event = {
            'request_id': chosen.request_id,
            'phase': 'prefill' if action == 'prefill_to_decode' else 'decode',
            'action': action,
            'prompt_len': chosen.prompt_len,
            'generated_len': chosen.generated_len,
            'max_new_tokens': chosen.max_new_tokens,
            'wait_steps': chosen.wait_steps,
            'free_kv_blocks': self.free_kv_blocks,
            'preempted_request_id': preempted_request_id,
            'deadline_missed': chosen.deadline_step is not None and self.clock + 1 + self._remaining_steps(chosen) > chosen.deadline_step,
        }
        self.timeline.append(event)
        self.clock += 1
        return event

    def run(self, max_steps: int = 100) -> List[Dict[str, int | str]]:
        """Keep advancing requests until all are finished or the step limit is reached."""
        if max_steps < 0:
            raise ValueError('max_steps 不能为负数')
        steps = 0
        while steps < max_steps:
            event = self.step()
            if event is None:
                break
            # Each successful event consumes one scheduling step; this is the guard count for max_steps, not the scheduling policy.
            steps = steps + 1
        return self.timeline

```

### Analysis

#### TODO 1: Construct the request state

- Preserve the input length, generation limit, business level, capacity demand, and deadline; the initial state is waiting for admission, with nothing generated yet, in the prefill stage.
- The duplicate-ID and invalid-input tests prevent the same request from being registered twice or a negative capacity from entering the ledger.

#### TODO 2: Compute the sort key

- The deadline policy computes the estimated completion slack first; the other policies keep the stage and hit category in front, and only the aging policy adds cumulative waiting to the effective priority.
- The ordering tests change the level, waiting, and stage respectively, confirming that a larger level has higher priority but aging cannot cross the stage priority order.

#### TODO 3: Perform capacity admission and preemption

- When the request is not yet admitted, check the available capacity first; if it is insufficient, select a victim that can be paused, has a lower level, and can release enough blocks.
- After returning and reserving capacity, preserve the victim's stage and generated length; the resumption test checks that this progress is not reset.

#### TODO 4: Select and advance a request

- Attempt admission by the sort key; the selected request advances one step and the others accumulate waiting; capacity is released after the generation limit is reached.
- The event tests check completion, preemption, resumption, and deadline records; the deadline is based on abstract scheduling steps, not real serving latency.

### Real GPU verification exit

Step 4 of this section compares the request selection results of FCFS, business priority, aging, SLO, and capacity admission. A random-matrix microbenchmark cannot reflect queue waiting, starvation, preemption, or tail latency, so it is not used as GPU evidence.

A real scheduling experiment should fix the model, arrival trace, input/output lengths, and KV budget on the same Serving backend, replace only the request selection policy, and record queue wait, TTFT, TPOT, P95/P99, starvation, and rejected requests. That comparison is handled by [70 Serving Scheduler Benchmark](./70_Serving_Scheduler_Benchmark.md).

## Related Reading

After completing the simulation of request states, selection rules, and advancement order, you can continue with papers and real benchmark projects on inference serving scheduling.

- [Orca original paper: A Distributed Serving System for Transformer-Based Generative Models](https://www.usenix.org/conference/osdi22/presentation/yu)
- [vLLM official repository](https://github.com/vllm-project/vllm)
- [37. KV Cache Lifecycle and Capacity Control](./37_KV_Cache_Lifecycle_and_Capacity_Control.md)
- [38. Prefill/Decode Scheduling](./38_Prefill_Decode_Scheduling.md)
- [70. Serving Scheduler Benchmark](./70_Serving_Scheduler_Benchmark.md)
