# INF-REQUEST-LIFECYCLE. Inference Request Lifecycle | 推理请求生命周期与核心指标

**Difficulty:** Medium | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `inference optimization`, `request lifecycle`, `serving metrics` | **Audience:** beginners with Python basics who are preparing to analyze request latency

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/INF-REQUEST-LIFECYCLE_Inference_Request_Lifecycle.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

After a prompt is submitted, a request may first wait, then prepare its input, produce the first token, and continue emitting output until it finishes. It may also be cancelled before the first output, or time out after part of the content has already been returned. Looking only at how long it finally took cannot distinguish these processes.

Recording arrival, admission, output, and termination one by one yields a request event record. This section first explains states, metrics, and statistical samples along a normal request and a cancelled request, then adds another request to observe how resource contention changes the original request's wait.

**Keywords:** request state, prefill, decode, time to first token, time per output token, concurrent requests

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercise:** use [BASE-CPU](../guide.md#base-cpu) to run [Step 4's problem and tests](#mechanism-practice).
## Prerequisite Reading

First use performance evidence and experiment design to establish why the workload, time boundaries, and failure records must be fixed.

- [Part 00 · 20: Performance Evidence and Experiment Design](../00_Prerequisites/20_Performance_Evidence_and_Experiment_Design.md)

## Step 1: Track a request from arrival to termination

An event is a change that occurs at a certain moment, and a state is the phase a request is in between two events. Request A arrives at 0 ms and enters the queue, where it stays until it is admitted at 2 ms, that is, until it is allowed to occupy the execution and cache resources it needs; no output during the wait does not mean the model has started computing. After admission the input is prepared; the input is ready at 3 ms, after which the request enters the prefill observation interval.

A token is the basic unit the model processes when handling input and generating output; it is not equivalent to one Chinese character or one word. Prefill processes input tokens and builds the key-value cache (KV Cache) that subsequent generation reads; decode continues to read and append these historical states. A emits its first output at 7 ms, after which each output increases the token count, until the completion event turns it into the completed state. If the request is cancelled while the input is being prepared, it terminates directly, and the stage where the cancellation occurred is retained, explaining why there is no first token.

The observation model below schedules input preparation after admission and ends the prefill observation interval with the first-token event; all events use the same clock. This interval may include waits and returns beyond device computation. The tokenization, scheduling, and model-execution boundaries of a real engine must be identified separately. No tokens are appended after termination, and every transition must conform to the events allowed by the current state.

| Current state | Legal events | Next state | State constraint |
| --- | --- | --- | --- |
| Not arrived | Arrive | Queued | Appears only once per trace |
| Queued | Admit | Input preparation | The model cannot execute before admission |
| Input preparation | Input ready | Prefill | The request can enter the model only after input preparation completes |
| Prefill | First token | Decode | The first token marks the observation-phase switch |
| Decode | Output token | Decode | Output keeps increasing and the request remains in the decode observation phase |
| Decode | Complete | Completed | Normal completion occurs in the decode observation phase |
| Arrived and not terminated | Cancel, timeout, or fail | Corresponding terminal state | Record the stage where it occurred; no events are appended after termination |

![State progression and abnormal termination of a teaching request](../public/02_PyTorch_Algorithms/inf_request_lifecycle.svg)

## Step 2: Compute wait and generation metrics from event times

In the following event records, one output event corresponds to one token; a real streaming content block may contain multiple tokens, and the two kinds of records must be distinguished. Continuing with request A: it arrives at 0 ms, is admitted at 2 ms, has its input ready at 3 ms, emits its first output at 7 ms, outputs one more token each at 9 ms and 11 ms, and completes normally at 12 ms. The queueing duration is 2 ms, input preparation is 1 ms, and the prefill observation interval is 4 ms; adding the three segments gives a time to first token (TTFT) of 7 ms. If the observation interval also includes scheduling, transfer, or buffering, backend events are needed to further separate device computation.

There are two gaps between the three tokens, both 2 ms, so the mean time per output token (TPOT) is 2 ms, and the span from the first to the last token is 4 ms. The request completes only at 12 ms, so the end-to-end latency (E2E) is 12 ms, not the 11 ms of the last token. The 5 ms observation interval from the first token to termination also contains the 1 ms tail after the last output, which cannot all be interpreted as subsequent token computation.

Now consider request B: it also arrives at 0 ms and is admitted at 2 ms, but it is cancelled at 5 ms, before any input-ready or first-token event has occurred. Arrival to termination still yields an E2E of 5 ms, and the queueing time of 2 ms can also be obtained; the full input-preparation duration, TTFT, and TPOT, however, lack the required boundaries. Such a partially terminated trace retains the metrics already available and leaves the missing items empty; if a missing TTFT were filled with 0 ms, requests that never received an answer would instead be counted as the fastest requests.

| Metric | Event boundary or relation | Handling when the boundary is incomplete |
| --- | --- | --- |
| Queueing time | Arrival → admission | Empty when not admitted |
| Input preparation time | Admission → input ready | Empty when input is not ready |
| Prefill observation interval | Input ready → first token | Empty when there is no first token |
| TTFT | Arrival → first token | Empty when there is no first token |
| TPOT | Mean gap between adjacent output-token timestamps | Empty when there are fewer than two output tokens |
| First token to termination | First token → completion or abnormal termination | Includes the ending tail; empty when there is no first token |
| Token span | First token → last token | Empty when there is no output, zero with a single token |
| End-to-end latency | Arrival → completion or abnormal termination | Computable after termination; the terminal state is retained |
## Step 3: Compare single-request and multi-request waits and statistical samples

When A runs alone, the first token returns at 7 ms, the following ones at 9 and 11 ms, and it completes at 12 ms. Now construct another round: keeping A's input and output token counts unchanged, request C arrives at 8 ms and competes for resources. Suppose A's subsequent outputs are delayed to 12 and 14 ms, and it completes at 15 ms. A's TTFT is still 7 ms, TPOT rises from 2 ms to 3.5 ms, and E2E rises from 12 ms to 15 ms. Concurrency is the number of requests that have arrived and not yet finished at the same moment; the execution batch is the set of requests actually selected for processing in this round. One serving iteration executes the selected work and updates state, while unselected requests may still be waiting. Within the same model instance, requests share weights and execution resources while retaining their own historical state; explaining the delay given in the example also requires the batch membership and execution-interval records.

Returning to A's standalone record, queueing, input preparation, prefill observation interval, and first token to termination are 2, 1, 4, and 5 ms respectively, totaling 12 ms. The longest interval accounts for about 41.7% and still includes the ending tail; stage shares describe how time is distributed, and the actual bottleneck still requires looking at the computation and waits inside the intervals.

Aggregating A's original normal trace and B's cancelled trace, the normal completion rate is 1/2; TTFT has only one valid sample, A's 7 ms, so the mean is still 7 ms. Filling B's missing TTFT with zero would produce an incorrect 3.5 ms. Requests that produced a first token and timed out later can also enter the "produced first token" TTFT statistics, but their timeout state must be retained; this differs from the convention of counting only normally completed requests. Summaries should report state counts, metric means, and sample counts separately; putting independent traces together for statistics is not the same as having simulated contention between requests.

| Observation target | Which requests or boundaries are used | Interpretation for A and B |
| --- | --- | --- |
| Terminal state and normal completion rate | All terminated requests | A completed, B cancelled; normal completion rate is 1/2 |
| TTFT | Requests that produced a first token, retaining the terminal state | A is 7 ms; mean 7 ms, sample count 1 |
| TPOT | Requests that produced at least two tokens | A is 2 ms; B has no usable gap |
| E2E | Requests with both arrival and termination recorded | A's 12 ms and B's 5 ms are retained separately; an earlier cancellation does not mean faster generation |
| Stage share | Normally completed requests with complete stage boundaries | A's largest share is about 41.7%, described as dispersed time; B retains the cancellation stage |

![Time metrics of request A and statistical-sample containment](../public/02_PyTorch_Algorithms/inf_request_metrics.svg)
<a id="mechanism-practice"></a>

## Step 4: Implement event replay, metric computation, and workload aggregation

This problem uses time-ordered request events to reproduce state transitions and metric computation. The event table, terminal states, input validation, and report structure are given; you will complete legal transitions, TPOT samples, stage shares, and statistical denominators. The tests cover a complete trace, a partial trace, abnormal termination, illegal transitions, and workload aggregation. Stage classification uses the given 45% teaching threshold and returns `mixed` when it is not reached; this is only a descriptive rule in the exercise, not a general bottleneck threshold. The report field `decode_time` keeps a compatibility name and denotes the observation duration from the first token to termination, including the ending tail; it is not GPU decode computation time.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Advance the legal request state<br>`replay_request_events` | Choose the legal next state from the current state and event | Time monotonicity and termination constraints are guaranteed by the existing validation | Legal lifecycle, illegal transitions, and terminal events |
| TODO 2: Compute adjacent token gaps<br>`compute_request_metrics` | Average the adjacent output gaps | Stay missing when there are fewer than two tokens | TTFT, TPOT, stage times, and a request that produced no first token |
| TODO 3: Describe a request by stage shares<br>`classify_request_outcome` | Compare the largest stage share with the teaching threshold | Return the dispersed-time label below the threshold; abnormal requests retain the termination stage | Dominant stage, dispersed time, and abnormal requests |
| TODO 4: Fix the workload statistical denominators<br>`summarize_workload` | Select the completion-rate and TTFT samples separately | Completion rate uses all terminated requests; TTFT uses requests that produced a first token | Completion rate, mean TTFT, sample count, and an empty denominator |

```python
from statistics import mean

```


```python
TERMINAL_EVENTS = {'complete': 'completed', 'cancel': 'cancelled', 'timeout': 'timed_out', 'fail': 'failed'}
TRANSITIONS = {
    'not_arrived': {'arrive': 'queued'},
    'queued': {'admit': 'preprocessing'},
    'preprocessing': {'input_ready': 'prefill'},
    'prefill': {'first_token': 'decode'},
    'decode': {'token': 'decode', 'complete': 'completed'},
}
TERMINAL_STATES = {'completed', 'cancelled', 'timed_out', 'failed'}


def replay_request_events(events):
    """Replay events and return the request state, key timestamps, and output-token times."""
    if not events:
        raise ValueError('events 不能为空')

    state = 'not_arrived'
    previous_time = None
    timestamps = {}
    token_times = []
    failure_stage = None

    for item in events:
        event = item['event']
        timestamp = float(item['timestamp'])
        if previous_time is not None and timestamp < previous_time:
            raise ValueError('事件时间必须单调')
        if state in TERMINAL_STATES:
            raise ValueError('终止状态后不能继续追加事件')

        if event in {'cancel', 'timeout', 'fail'}:
            if state == 'not_arrived':
                raise ValueError('请求到达前不能终止')
            failure_stage = state
            state = TERMINAL_EVENTS[event]
            timestamps['terminal'] = timestamp
        else:
            # ==========================================
            # TODO 1: Advance the legal request state
            # ==========================================
            # next_state = ???  # The unique next state after the current state receives the current event; illegal combinations stay None.
            raise NotImplementedError('TODO 1: 请推进合法请求状态')
            if next_state is None:
                raise ValueError(f'状态 {state} 不接受事件 {event}')
            state = next_state
            timestamp_key = {
                'arrive': 'arrival', 'admit': 'admitted',
                'input_ready': 'input_ready', 'first_token': 'first_token',
                'complete': 'terminal',
            }.get(event)
            if timestamp_key is not None:
                timestamps[timestamp_key] = timestamp
            if event in {'first_token', 'token'}:
                token_times.append(timestamp)
        previous_time = timestamp

    if state not in TERMINAL_STATES:
        raise ValueError('轨迹缺少终止事件')
    return {
        'status': state,
        'failure_stage': failure_stage,
        'timestamps': timestamps,
        'token_times': token_times,
    }


def compute_request_metrics(report):
    """Compute the latency metrics the current trace already has from the state report."""
    timestamps = report['timestamps']
    token_times = report['token_times']

    def duration(start, end):
        return timestamps[end] - timestamps[start] if start in timestamps and end in timestamps else None

    # ==========================================
    # TODO 2: Compute adjacent token gaps
    # ==========================================
    # token_gaps = ???  # List of time differences between adjacent output tokens; the unit matches the input timestamps.
    # tpot = ???  # Mean gap; stay None when there are no valid gaps.
    raise NotImplementedError('TODO 2: 请计算相邻词元间隔')
    return {
        'queue_wait': duration('arrival', 'admitted'),
        'preprocessing': duration('admitted', 'input_ready'),
        'prefill': duration('input_ready', 'first_token'),
        'ttft': duration('arrival', 'first_token'),
        'tpot': tpot,
        'decode_time': duration('first_token', 'terminal'),
        'token_span': token_times[-1] - token_times[0] if token_times else None,
        'e2e': duration('arrival', 'terminal'),
        'streamed_tokens': len(token_times),
    }


def classify_request_outcome(report, metrics, dominance_threshold=0.45):
    """Return the abnormal termination stage, or the stage shares and bottleneck label of a completed request."""
    if report['status'] != 'completed':
        return {
            'outcome': report['status'],
            'stage': report['failure_stage'],
            'dominant_share': None,
        }
    if not (0.0 < dominance_threshold <= 1.0):
        raise ValueError('dominance_threshold 必须位于 (0, 1]')
    phase_durations = {
        'queue': metrics['queue_wait'],
        'preprocessing': metrics['preprocessing'],
        'prefill': metrics['prefill'],
        'decode': metrics['decode_time'],
    }
    available = {name: value for name, value in phase_durations.items() if value is not None}
    # ==========================================
    # TODO 3: Attribute the request by stage share
    # ==========================================
    # explained_ms = ???  # Total duration of the explainable stages; must be positive.
    # phase_shares = ???  # Mapping from stage name to share; the shares should sum to 1.
    # dominant_stage = ???  # Name of the stage with the largest share.
    # dominant_share = ???  # Share of the dominant stage, used for comparison with the threshold.
    raise NotImplementedError('TODO 3: 请按阶段占比归因请求')
    return {
        'outcome': 'completed',
        'stage': dominant_stage if dominant_share >= dominance_threshold else 'mixed',
        'dominant_share': dominant_share,
    }


def summarize_workload(request_results):
    """Aggregate a list of ``(report, metrics)`` and return the statistical denominators explicitly."""
    total_requests = len(request_results)
    # ==========================================
    # TODO 4: Fix the workload statistical denominators
    # ==========================================
    # completed_count = ???  # Number of normally completed requests.
    # ttft_values = ???  # All non-empty TTFT values; missing values must not be replaced with 0.
    raise NotImplementedError('TODO 4: 请固定工作负载统计分母')
    return {
        'total_requests': total_requests,
        'completed_requests': completed_count,
        'success_rate': completed_count / total_requests if total_requests else None,
        'ttft_sample_count': len(ttft_values),
        'mean_ttft': mean(ttft_values) if ttft_values else None,
    }

```

## Tests

The tests cover normal completion, abnormal termination, illegal transitions, metric boundaries, stage description, and statistical denominators.

```python
def _completed_events():
    """Construct a complete request trace whose stage durations are close and has no clear dominant bottleneck."""
    return [
        {'event': 'arrive', 'timestamp': 0.0},
        {'event': 'admit', 'timestamp': 2.0},
        {'event': 'input_ready', 'timestamp': 3.0},
        {'event': 'first_token', 'timestamp': 7.0},
        {'event': 'token', 'timestamp': 9.0},
        {'event': 'token', 'timestamp': 11.0},
        {'event': 'complete', 'timestamp': 12.0},
    ]


def test_completed_trace_and_metrics():
    """A complete trace should restore the state, the metrics, and the additive relation of the TTFT stages."""
    report = replay_request_events(_completed_events())
    metrics = compute_request_metrics(report)
    assert report['status'] == 'completed'
    assert report['token_times'] == [7.0, 9.0, 11.0]
    assert metrics == {
        'queue_wait': 2.0, 'preprocessing': 1.0, 'prefill': 4.0,
        'ttft': 7.0, 'tpot': 2.0, 'decode_time': 5.0,
        'token_span': 4.0, 'e2e': 12.0, 'streamed_tokens': 3,
    }
    assert metrics['ttft'] == metrics['queue_wait'] + metrics['preprocessing'] + metrics['prefill']
    assert metrics['e2e'] == metrics['ttft'] + metrics['decode_time']


def test_stage_share_attribution():
    """When the largest stage share is below the threshold, it should be labeled as a mixed bottleneck."""
    report = replay_request_events(_completed_events())
    outcome = classify_request_outcome(report, compute_request_metrics(report))
    assert outcome['outcome'] == 'completed'
    assert outcome['stage'] == 'mixed'
    assert abs(outcome['dominant_share'] - 5.0 / 12.0) < 1e-9

    prefill_heavy = _completed_events()
    prefill_heavy[3] = {'event': 'first_token', 'timestamp': 9.0}
    prefill_heavy[4] = {'event': 'token', 'timestamp': 10.0}
    prefill_heavy[5] = {'event': 'token', 'timestamp': 11.0}
    heavy_report = replay_request_events(prefill_heavy)
    heavy_outcome = classify_request_outcome(heavy_report, compute_request_metrics(heavy_report))
    assert heavy_outcome['stage'] == 'prefill'


def test_partial_trace_preserves_missing_metrics():
    """When cancelled before the first token, TTFT stays empty but E2E is still computable."""
    events = _completed_events()[:2] + [{'event': 'cancel', 'timestamp': 5.0}]
    report = replay_request_events(events)
    metrics = compute_request_metrics(report)
    outcome = classify_request_outcome(report, metrics)
    assert metrics['queue_wait'] == 2.0
    assert metrics['ttft'] is None and metrics['e2e'] == 5.0
    assert outcome == {'outcome': 'cancelled', 'stage': 'preprocessing', 'dominant_share': None}


def test_failed_decode_keeps_streamed_tokens():
    """A timeout during decode should still retain the tokens already output and the failure stage."""
    events = _completed_events()[:5] + [{'event': 'timeout', 'timestamp': 10.0}]
    report = replay_request_events(events)
    metrics = compute_request_metrics(report)
    outcome = classify_request_outcome(report, metrics)
    assert metrics['streamed_tokens'] == 2
    assert outcome['outcome'] == 'timed_out' and outcome['stage'] == 'decode'


def test_workload_denominators():
    """The success rate and mean TTFT must report their own statistical denominators."""
    completed_report = replay_request_events(_completed_events())
    cancelled_report = replay_request_events(
        _completed_events()[:2] + [{'event': 'cancel', 'timestamp': 5.0}]
    )
    results = [
        (completed_report, compute_request_metrics(completed_report)),
        (cancelled_report, compute_request_metrics(cancelled_report)),
    ]
    summary = summarize_workload(results)
    assert summary['total_requests'] == 2
    assert summary['completed_requests'] == 1
    assert summary['success_rate'] == 0.5
    assert summary['ttft_sample_count'] == 1 and summary['mean_ttft'] == 7.0


def test_invalid_transitions():
    """Illegal starting points, out-of-order times, and events after termination should all be rejected."""
    cases = [
        [{'event': 'admit', 'timestamp': 0.0}],
        [{'event': 'cancel', 'timestamp': 0.0}],
        [{'event': 'arrive', 'timestamp': 1.0}, {'event': 'admit', 'timestamp': 0.5}],
        _completed_events() + [{'event': 'token', 'timestamp': 13.0}],
    ]
    for events in cases:
        try:
            replay_request_events(events)
            raise AssertionError('非法事件序列应被拒绝')
        except ValueError:
            pass


test_completed_trace_and_metrics()
test_stage_share_attribution()
test_partial_trace_preserves_missing_metrics()
test_failed_decode_keeps_streamed_tokens()
test_workload_denominators()
test_invalid_transitions()
print('✅ 请求生命周期机制测试通过')

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code and pass the tests yourself first.<br>
> If you get stuck, look further down at the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
TERMINAL_EVENTS = {'complete': 'completed', 'cancel': 'cancelled', 'timeout': 'timed_out', 'fail': 'failed'}
TRANSITIONS = {
    'not_arrived': {'arrive': 'queued'},
    'queued': {'admit': 'preprocessing'},
    'preprocessing': {'input_ready': 'prefill'},
    'prefill': {'first_token': 'decode'},
    'decode': {'token': 'decode', 'complete': 'completed'},
}
TERMINAL_STATES = {'completed', 'cancelled', 'timed_out', 'failed'}


def replay_request_events(events):
    """Replay events and return the request state, key timestamps, and output-token times."""
    if not events:
        raise ValueError('events 不能为空')
    state = 'not_arrived'
    previous_time = None
    timestamps = {}
    token_times = []
    failure_stage = None
    for item in events:
        event = item['event']
        timestamp = float(item['timestamp'])
        if previous_time is not None and timestamp < previous_time:
            raise ValueError('事件时间必须单调')
        if state in TERMINAL_STATES:
            raise ValueError('终止状态后不能继续追加事件')
        if event in {'cancel', 'timeout', 'fail'}:
            if state == 'not_arrived':
                raise ValueError('请求到达前不能终止')
            failure_stage = state
            state = TERMINAL_EVENTS[event]
            timestamps['terminal'] = timestamp
        else:
            # TODO 1: Advance the legal request state
            next_state = TRANSITIONS.get(state, {}).get(event)
            if next_state is None:
                raise ValueError(f'状态 {state} 不接受事件 {event}')
            state = next_state
            timestamp_key = {
                'arrive': 'arrival', 'admit': 'admitted',
                'input_ready': 'input_ready', 'first_token': 'first_token',
                'complete': 'terminal',
            }.get(event)
            if timestamp_key is not None:
                timestamps[timestamp_key] = timestamp
            if event in {'first_token', 'token'}:
                token_times.append(timestamp)
        previous_time = timestamp
    if state not in TERMINAL_STATES:
        raise ValueError('轨迹缺少终止事件')
    return {
        'status': state,
        'failure_stage': failure_stage,
        'timestamps': timestamps,
        'token_times': token_times,
    }


def compute_request_metrics(report):
    """Compute the latency metrics the current trace already has from the state report."""
    timestamps = report['timestamps']
    token_times = report['token_times']

    def duration(start, end):
        return timestamps[end] - timestamps[start] if start in timestamps and end in timestamps else None

    # TODO 2: Compute adjacent token gaps
    token_gaps = [current - previous for previous, current in zip(token_times, token_times[1:])]
    tpot = mean(token_gaps) if token_gaps else None
    return {
        'queue_wait': duration('arrival', 'admitted'),
        'preprocessing': duration('admitted', 'input_ready'),
        'prefill': duration('input_ready', 'first_token'),
        'ttft': duration('arrival', 'first_token'),
        'tpot': tpot,
        'decode_time': duration('first_token', 'terminal'),
        'token_span': token_times[-1] - token_times[0] if token_times else None,
        'e2e': duration('arrival', 'terminal'),
        'streamed_tokens': len(token_times),
    }


def classify_request_outcome(report, metrics, dominance_threshold=0.45):
    """Return the abnormal termination stage, or the stage shares and bottleneck label of a completed request."""
    if report['status'] != 'completed':
        return {
            'outcome': report['status'],
            'stage': report['failure_stage'],
            'dominant_share': None,
        }
    if not (0.0 < dominance_threshold <= 1.0):
        raise ValueError('dominance_threshold 必须位于 (0, 1]')
    phase_durations = {
        'queue': metrics['queue_wait'],
        'preprocessing': metrics['preprocessing'],
        'prefill': metrics['prefill'],
        'decode': metrics['decode_time'],
    }
    available = {name: value for name, value in phase_durations.items() if value is not None}
    # TODO 3: Attribute the request by stage share
    explained_ms = sum(available.values())
    if explained_ms <= 0:
        raise ValueError('可解释阶段时长必须为正')
    phase_shares = {name: value / explained_ms for name, value in available.items()}
    dominant_stage = max(phase_shares, key=phase_shares.get)
    dominant_share = phase_shares[dominant_stage]
    return {
        'outcome': 'completed',
        'stage': dominant_stage if dominant_share >= dominance_threshold else 'mixed',
        'dominant_share': dominant_share,
    }


def summarize_workload(request_results):
    """Aggregate a list of ``(report, metrics)`` and return the statistical denominators explicitly."""
    total_requests = len(request_results)
    # TODO 4: Fix the workload statistical denominators
    completed_count = sum(report['status'] == 'completed' for report, _ in request_results)
    ttft_values = [metrics['ttft'] for _, metrics in request_results if metrics['ttft'] is not None]
    return {
        'total_requests': total_requests,
        'completed_requests': completed_count,
        'success_rate': completed_count / total_requests if total_requests else None,
        'ttft_sample_count': len(ttft_values),
        'mean_ttft': mean(ttft_values) if ttft_values else None,
    }

```

### Analysis

#### TODO 1: Advance the legal request state

- The next state is determined jointly by the current state and the event; "output token" only allows the decode state to continue advancing, and no events are accepted after termination.
- Look up the next state in the transition table and reject the event when it is not found; the time-monotonicity and termination checks reuse the skeleton. The normal-trace test verifies the completed state, while `test_invalid_transitions` uses an illegal starting point, out-of-order times, and an event appended after termination to check the rejection path.

#### TODO 2: Compute adjacent token gaps

- Three output tokens have only two adjacent gaps; with fewer than two tokens, TPOT stays missing and must not be replaced by zero.
- Subtract adjacent timestamps and take the mean. In `test_completed_trace_and_metrics`, 7, 9, and 11 ms give 2 ms; `test_partial_trace_preserves_missing_metrics` verifies that TTFT is empty when cancelled before the first token while E2E is still 5 ms.

#### TODO 3: Describe a request by stage share

- A normally completed request computes shares from the available stage durations; the stage is returned only when the largest share reaches the threshold, otherwise `mixed` is returned. Abnormal termination directly retains the stage where it occurred.
- Use the sum of the segment durations as the denominator of the shares, then compare the maximum with the threshold. In `test_stage_share_attribution`, the original trace's 5/12 does not reach 45%, and the prefill share after delaying the first output is 6/12, validating the two labels; the label describes the time distribution and does not directly prove the actual bottleneck.

#### TODO 4: Fix the workload statistical denominators

- The completion rate uses all terminated requests as the denominator, while the mean TTFT uses only records that produced a first token; the two sample sets are different.
- Count normally completed requests and non-missing TTFT values separately, and return the TTFT sample count. `test_workload_denominators` puts a normal and a cancelled request together and verifies that the completion rate is 1/2 while the mean TTFT is still 7 ms with a sample count of 1.
## Related Reading

After understanding a single event record, you can look at real collection and multi-request execution separately:

- [Part 02 · 66: Single-GPU Inference Measurement Baseline](./66_Inference_Performance_Comparison.md): verify time boundaries and per-iteration statistics in real client records.
- [Continuous Batching](./INF-CONTINUOUS-BATCHING_Continuous_Batching.md): observe how multiple requests enter and leave the batch between iterations.
- [vLLM Metrics](https://docs.vllm.ai/en/latest/design/metrics.html): serving metric definitions and recording locations.
- [SGLang Benchmark and Profiling](https://docs.sglang.ai/developer_guide/benchmark_and_profiling.html): backend benchmark and profiling entry points.