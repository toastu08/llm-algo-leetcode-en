# 66. Inference Performance Comparison | 单卡推理测量基线

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `inference optimization`, `request measurement`, `baseline verification` | **Audience:** advanced readers who know request metrics

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/66_Inference_Performance_Comparison.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

The fact that the same set of prompts can return text does not mean that a comparable inference baseline has been obtained: the model version may not be fixed, the streaming response may be buffered, and the number of successful requests may disagree with the raw records. Only by connecting the inputs, the measurement boundaries, and the output checks can you judge whether a result can be cited.

This section starts from a fixed model and request set, checks the actual execution volume along the per-request records, and then checks whether the per-round summaries are credible. The CPU exercises use a simplified report to practice these judgments; the optional GPU experiment collects the corresponding evidence on a real vLLM service and obtains a measurement baseline that later comparisons can use. Non-empty output shows that the request did return content; whether the answer is correct still requires an independent task evaluation.

**Keywords:** streaming request, first-content latency, finish state, statistics window, baseline completeness

<a id="runtime-environment"></a>

## Runtime Environment

- **CPU exercise:** use [BASE-CPU](../guide.md#base-cpu) and complete the baseline checks in Step 4.
- **Real service:** Step 5 uses [INF-VLLM-011-CU128](../topic_discussion/inference_optimization/quickstart.md#inf-vllm-quickstart) and runs in the order 5.1–5.6; for the model, requests, and states, see the [experiment asset table](../topic_discussion/inference_optimization/experiment_assets.md#baseline-66).

## Prerequisite Reading

First be able to distinguish request events, metric boundaries, and experiment conditions before starting to verify real measurements; there is no need to complete the cache or attention optimization experiments in advance.

- [INF-REQUEST-LIFECYCLE: Request Lifecycle and Metrics](./INF-REQUEST-LIFECYCLE_Inference_Request_Lifecycle.md)
- [Part00·20: Performance Evidence and Experiment Design](../00_Prerequisites/20_Performance_Evidence_and_Experiment_Design.md)

## Step 1: Fix the request set and measurement baseline

Suppose that under the same model name, two runs use a shorter and a longer prompt respectively. Even if the second run has higher throughput, you still cannot judge whether the execution became faster, because the amount of input processing, the output length, and the stopping position may have already changed. The baseline therefore fixes the actual versions of the model and tokenizer, the request content and order, the generation rules, the precision, and the service configuration. This run uses single concurrency: the next request is sent only after the previous request finishes; the impact of high load from batching, queueing, and shared capacity must be observed separately with a service experiment using a fixed arrival pattern.

Formal measurement starts after the service is ready and warmed up; each round saves per-request records, and these records are then used to check the actual completed volume, the time boundaries, and the summary statistics. Model preparation and service startup time are recorded separately, to avoid mixing the first preparation overhead into the steady-state request latency.

| Check target | Fixed inputs and operations | Output and purpose |
| --- | --- | --- |
| Model identity | Fix the weights, tokenizer, and precision; record the version actually resolved | Judge whether the result comes from the same model condition |
| Request workload | Fix the prompts, order, generation cap, concurrency, and repeat count | Confirm that the planned work was actually completed |
| Measurement boundary | Distinguish first content, last content, and stream end | Explain which visible event the latency corresponds to |
| Baseline verification | Compare against raw requests, summaries, stop, and resource records | Judge whether it can be cited, needs supplementary collection, or is an invalid run |

![Fixed inputs, measurement, and verification form a single-GPU inference baseline](../public/02_PyTorch_Algorithms/66_inference_benchmark_flow.svg)

## Step 2: Distinguish content return from request end

What a streaming client observes directly is content blocks and the stream end; one content block may carry multiple tokens, so the number of content blocks cannot be treated as the number of output tokens. Suppose a constructed request is sent at 0 ms, the first content block arrives at 20 ms, the last content block arrives at 70 ms, and the stream ends at 80 ms. The first-content latency is 20 ms, the content span is 50 ms, the end-to-end time is 80 ms, and the last 10 ms belongs to the ending and transmission tail after the content.

If the backend accurately reports that four tokens were generated, dividing the content span by the three subsequent tokens gives a content-span average-interval proxy of about 16.7 ms; if instead the stream end minus the first content is divided by the three subsequent tokens, the result is 20 ms, with the tail counted in additionally. The former is estimated from the visible content span, and the latter is the average duration including the ending tail; the two are named and saved separately, and neither is the GPU per-token compute time. With only one output token, neither is defined as a subsequent-token interval.

Request metrics are computed on their own time bases, while throughput uses the whole-round window. For example, if one round successfully outputs 120 tokens in total and 3 seconds elapse from the start of sending to the end of all requests, the output throughput is 40 tokens/s. Averaging the generation rate of each request, or deleting the wait time between requests, would change this denominator; failed requests should also remain in the count for this round.

| Observation | Client boundary or statistical method | Verification requirement |
| --- | --- | --- |
| First-content latency | From sending the request to the first non-empty content | A content block may contain multiple tokens, so it is not directly called token-level TTFT; keep it missing when there is no content |
| Content-interval proxy | First-to-last content span divided by the output token count minus one | Use the exact token count; not applicable for a single token |
| Average duration including the ending tail | First content to stream end span divided by the output token count minus one | Kept separate from the content-interval proxy; not applicable for a single token |
| Request end-to-end time | From sending the request to the end of stream reading | Saved separately from the last content time |
| Output throughput | Total successful output tokens in this round divided by the complete measurement window | The denominator covers the whole request batch; check per round |
| Stop and length | Natural stop or reaching the generation cap | Cap stops are recorded separately and are not automatically treated as a complete answer |

## Step 3: Decide whether a baseline can be cited

Verification first distinguishes "the existing records prove that execution was wrong" from "the records are insufficient to judge". For example, if the raw records contain only 29 entries while the summary claims 30 completed, this is a known inconsistency that requires fixing the execution or the statistics; if all 30 records exist but the token counts are estimated only from text length, then exact counts must be collected additionally. Known failures take priority for rejection; only when something is missing should evidence be collected first; only when all checks pass is the state recorded as citable, `ready`. Citation still requires matching the model, the workload, and the measurement protocol; complete records do not mean that optimization gains or answer quality have passed.

Repeated measurement must also check whether the plan was actually executed. If the plan calls for 30 entries per round and 3 repeats, then 3 groups of 30 records each should be kept; if only two rounds were completed, the plan was not completed even if each round is internally consistent. Round completeness and the per-round request count must be checked separately.

Statistics and resource metrics must be interpreted according to their own observation scopes. A per-round P95 describes the tail of each round; the average of the three round P95 values is not the P95 after merging the 90 records; total device memory includes the desktop and other processes, and it cannot be renamed as memory exclusively held by the service process. When saving these records, keep the statistical method and the sampling object together.

| State | Trigger condition | Whether citable and next action |
| --- | --- | --- |
| `reject` | A run, output, identity-matching, or statistical-consistency check fails | Not citable; re-measure with a new label after fixing |
| `tune` | There is no known hard failure, but raw records, timing, version, or resource evidence is missing | Collect the evidence first; do not treat a missing field as a pass |
| `ready` | Identity matches, requests are valid, planned rounds and statistics can be checked, and the resource scope is explicit | Can serve as a reference for comparison under the same conditions |

## Step 4: Implement baseline identity, request, and statistics verification

The problem provides an identity dictionary, client request records, and per-round summaries. Field reading, sample filtering, missing records, and the result structure are already given; complete the identity matching, time and stop constraints, statistical consistency, and state priority. The tests include missing fields, a single token, the length cap, failed requests, and summary mismatches.

| Task and purpose | Known conditions | Completion standard | Test verification |
| --- | --- | --- | --- |
| TODO 1: Check the citable identity | Expected and observed identity, extracted missing and mismatched items | Pass only when the identity is complete and everything matches | Version mismatch, missing tokenizer identity |
| TODO 2: Check request validity | The four read times, token count, and stop reason | Times ordered, length valid, stop consistent with the cap | Reverse order, single token, length cap, and empty output |
| TODO 3: Check the per-round statistics | Actual sample counts, total tokens, and the complete window | Request and token statistics agree, and throughput uses the same window | Wrong denominator, missing samples, wrong token total |
| TODO 4: Form the baseline state | Collected hard failures and missing evidence | Hard failures are rejected first, missing items need supplementary collection, and only complete evidence is citable | Simultaneous failure and missing, complete and incomplete evidence |

```python
import math
```


```python
def check_baseline_identity(expected, observed):
    """Check whether the model, tokenizer, workload, and timing protocol are complete and consistent."""
    keys = ("model_id", "model_revision", "tokenizer_revision", "workload_sha256",
            "profile_id", "dtype", "timing_protocol")
    missing = [key for key in keys if not expected.get(key) or not observed.get(key)]
    mismatches = [key for key in keys if expected.get(key) and observed.get(key)
                  and expected[key] != observed[key]]
    # TODO 1: Only after the identity is complete and matches may the result be cited.
    # identity_ok = ???  # Whether the identity satisfies both completeness and consistency; a boolean.
    raise NotImplementedError("请完成 TODO 1")
    return {"ok": identity_ok, "missing": missing, "mismatches": mismatches}


def check_baseline_request(row, max_tokens):
    """Distinguish missing evidence, reversed time order, empty output, and stop-condition errors."""
    if row.get("ok") is not True:
        return {"ok": False, "missing": [], "failures": ["request_failed"]}
    fields = ("submit_offset_ms", "first_content_offset_ms", "last_content_offset_ms",
              "completion_offset_ms", "output_tokens", "finish_reason",
              "estimated_output_tokens", "stream_done_received")
    missing = [key for key in fields if row.get(key) is None]
    failures = [] if str(row.get("output_text", "")).strip() else ["empty_output"]
    if missing:
        return {"ok": False, "missing": missing, "failures": failures}
    times = [row[key] for key in fields[:4]]
    finite_times = all(isinstance(value, (int, float)) and not isinstance(value, bool)
                       and math.isfinite(value) for value in times)
    if not finite_times:
        return {"ok": False, "missing": [], "failures": failures + ["nonfinite_time"]}
    submitted, first, last, completed = times
    tokens = row["output_tokens"]
    exact_count = row["estimated_output_tokens"] is False
    integer_count = isinstance(tokens, int) and not isinstance(tokens, bool)
    reason = row["finish_reason"]
    # TODO 2: Check the time order, the length range, and the stop condition.
    # time_order_ok = ???  # Whether the four client times are arranged in the order they occurred; a boolean.
    # token_count_ok = ???  # Whether the output token count is an integer within the allowed range; a boolean.
    # stop_ok = ???  # Whether a natural stop or reaching the declared length cap holds; a boolean.
    raise NotImplementedError("请完成 TODO 2")
    failures.extend(name for name, passed in (
        ("time_order", time_order_ok), ("token_count", token_count_ok),
        ("stop_reason", stop_ok), ("incomplete_stream", row["stream_done_received"] is True),
    ) if not passed)
    if not exact_count:
        missing.append("exact_output_tokens")
    return {"ok": not failures and not missing, "missing": missing, "failures": failures}


def check_baseline_totals(rows, metrics, expected_requests):
    """Use this round's raw samples to check the counts, the token total, and the complete-window throughput."""
    successful = [row for row in rows if row.get("ok") is True]
    failed_count = len(rows) - len(successful)
    output_counts = [row.get("output_tokens") for row in successful]
    count_values_valid = all(isinstance(value, int) and not isinstance(value, bool)
                             and value >= 0 for value in output_counts)
    total_tokens = sum(output_counts) if count_values_valid else None
    required = ("successful_requests", "failed_requests", "output_tokens",
                "output_token_throughput_per_s", "duration_s")
    missing = [key for key in required if metrics.get(key) is None]
    duration = metrics.get("duration_s")
    throughput = metrics.get("output_token_throughput_per_s")
    finite_window = isinstance(duration, (int, float)) and math.isfinite(duration) and duration > 0
    finite_rate = isinstance(throughput, (int, float)) and math.isfinite(throughput) and throughput >= 0
    expected_rate = total_tokens / duration if finite_window and total_tokens is not None else None
    completions = [row.get("completion_offset_ms") for row in rows]
    finite_completions = [value for value in completions
                          if isinstance(value, (int, float)) and math.isfinite(value)]
    window_covers_records = (finite_window and
                             duration * 1000 + 1.0 >= max(finite_completions, default=0.0))
    relative_tolerance, absolute_tolerance = 5e-4, 0.001
    # TODO 3: Check the request counts, the token total, and the throughput separately.
    # counts_ok = ???  # Whether the actual request count and the success and failure counts agree with this round's declaration; a boolean.
    # tokens_ok = ???  # Whether the actual total successful output tokens agree with the summary; a boolean.
    # throughput_ok = ???  # Whether the window covers the requests and the declared throughput meets the given rounding tolerance; a boolean.
    raise NotImplementedError("请完成 TODO 3")
    failures = []
    if len(rows) != expected_requests or (
        all(metrics.get(key) is not None for key in ("successful_requests", "failed_requests"))
        and not counts_ok
    ):
        failures.append("sample_counts")
    if metrics.get("output_tokens") is not None and not tokens_ok:
        failures.append("token_total")
    if duration is not None and throughput is not None and not throughput_ok:
        failures.append("throughput_window")
    return {"ok": not failures and not missing, "missing": missing, "failures": failures,
            "observed_requests": len(rows), "observed_output_tokens": total_tokens}


def decide_baseline_readiness(evidence):
    """Determine the citable baseline state from hard failures, missing items, and complete evidence."""
    failures = list(evidence.get("failures", []))
    missing = list(evidence.get("missing", []))
    # TODO 4: Hard failures take priority over missing evidence.
    # must_reject = ???  # Whether the current evidence contains a hard failure that must be rejected first; a boolean.
    # can_reference = ???  # Whether the current evidence has ruled out hard failures and filled in the missing items; a boolean.
    raise NotImplementedError("请完成 TODO 4")
    status = "reject" if must_reject else ("ready" if can_reference else "tune")
    return {"status": status, "failures": failures, "missing": missing,
            "scope": "fixed_workload_baseline_not_task_quality",
            "next_action": "按身份和协议匹配引用" if can_reference else "修复失败或补采缺失证据"}
```


```python
def _request(**changes):
    """Build a complete request record that uses the same client clock."""
    row = {
        'ok': True, 'submit_offset_ms': 0.0, 'first_content_offset_ms': 20.0,
        'last_content_offset_ms': 70.0, 'completion_offset_ms': 80.0,
        'output_tokens': 4, 'output_text': 'a short reply',
        'estimated_output_tokens': False, 'finish_reason': 'stop',
        'stream_done_received': True,
    }
    return {**row, **changes}


def test_identity_requires_complete_match():
    """TODO 1: A complete match passes; a version mismatch or a missing identity cannot be cited."""
    expected = {
        'model_id': 'model', 'model_revision': 'r1', 'tokenizer_revision': 'r1',
        'workload_sha256': 'h1', 'profile_id': 'profile', 'dtype': 'bf16',
        'timing_protocol': 'client-stream',
    }
    assert check_baseline_identity(expected, dict(expected))['ok']
    mismatch = check_baseline_identity(expected, {**expected, 'model_revision': 'r2'})
    assert not mismatch['ok'] and 'model_revision' in mismatch['mismatches']
    missing = check_baseline_identity(expected, {**expected, 'tokenizer_revision': None})
    assert not missing['ok'] and 'tokenizer_revision' in missing['missing']


def test_request_order_length_and_stop():
    """TODO 2: Distinguish a valid single token, the length cap, a wrong stop, and reversed time order."""
    assert check_baseline_request(_request(), 64)['ok']
    assert check_baseline_request(_request(output_tokens=1, last_content_offset_ms=20.0), 64)['ok']
    assert check_baseline_request(_request(output_tokens=64, finish_reason='length'), 64)['ok']
    assert not check_baseline_request(_request(output_tokens=4, finish_reason='length'), 64)['ok']
    assert not check_baseline_request(_request(last_content_offset_ms=10.0), 64)['ok']
    assert not check_baseline_request(_request(output_tokens=65), 64)['ok']
    assert not check_baseline_request(_request(output_text=''), 64)['ok']
    assert 'exact_output_tokens' in check_baseline_request(_request(estimated_output_tokens=True), 64)['missing']
    assert 'request_failed' in check_baseline_request({'ok': False}, 64)['failures']
    assert 'nonfinite_time' in check_baseline_request(_request(completion_offset_ms=float('nan')), 64)['failures']


def test_totals_use_all_samples_and_the_same_window():
    """TODO 3: Successful output is the numerator, the complete round window is the denominator, and failures still count as requests."""
    rows = [_request(), {'ok': False}]
    metrics = {
        'successful_requests': 1, 'failed_requests': 1, 'output_tokens': 4,
        'output_token_throughput_per_s': 2.0, 'duration_s': 2.0,
    }
    assert check_baseline_totals(rows, metrics, 2)['ok']
    assert not check_baseline_totals(rows, {**metrics, 'failed_requests': 0}, 2)['ok']
    assert not check_baseline_totals(rows, {**metrics, 'output_tokens': 5}, 2)['ok']
    assert not check_baseline_totals(rows, {**metrics, 'duration_s': 1.0}, 2)['ok']
    assert not check_baseline_totals(rows[:1], metrics, 2)['ok']
    assert not check_baseline_totals(rows, {**metrics, 'duration_s': 0.0}, 2)['ok']


def test_readiness_failure_precedes_missing():
    """TODO 4: Complete evidence can be cited, missing items need supplementary collection, and a failure must be rejected even when missing items accompany it."""
    assert decide_baseline_readiness({'failures': [], 'missing': []})['status'] == 'ready'
    assert decide_baseline_readiness({'failures': [], 'missing': ['peak']})['status'] == 'tune'
    assert decide_baseline_readiness({'failures': ['runtime'], 'missing': ['peak']})['status'] == 'reject'


test_identity_requires_complete_match()
test_request_order_length_and_stop()
test_totals_use_all_samples_and_the_same_window()
test_readiness_failure_precedes_missing()
print('PASSED: 身份、请求、逐轮统计与基线状态核验通过。')
```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code and pass the tests yourself first.<br>
> If you are running in Colab and get stuck without an idea, you can scroll down to see the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
def check_baseline_identity(expected, observed):
    """Check whether the model, tokenizer, workload, and timing protocol are complete and consistent."""
    keys = ("model_id", "model_revision", "tokenizer_revision", "workload_sha256",
            "profile_id", "dtype", "timing_protocol")
    missing = [key for key in keys if not expected.get(key) or not observed.get(key)]
    mismatches = [key for key in keys if expected.get(key) and observed.get(key)
                  and expected[key] != observed[key]]
    # TODO 1: Only after the identity is complete and matches may the result be cited.
    identity_ok = not missing and not mismatches
    return {"ok": identity_ok, "missing": missing, "mismatches": mismatches}


def check_baseline_request(row, max_tokens):
    """Distinguish missing evidence, reversed time order, empty output, and stop-condition errors."""
    if row.get("ok") is not True:
        return {"ok": False, "missing": [], "failures": ["request_failed"]}
    fields = ("submit_offset_ms", "first_content_offset_ms", "last_content_offset_ms",
              "completion_offset_ms", "output_tokens", "finish_reason",
              "estimated_output_tokens", "stream_done_received")
    missing = [key for key in fields if row.get(key) is None]
    failures = [] if str(row.get("output_text", "")).strip() else ["empty_output"]
    if missing:
        return {"ok": False, "missing": missing, "failures": failures}
    times = [row[key] for key in fields[:4]]
    finite_times = all(isinstance(value, (int, float)) and not isinstance(value, bool)
                       and math.isfinite(value) for value in times)
    if not finite_times:
        return {"ok": False, "missing": [], "failures": failures + ["nonfinite_time"]}
    submitted, first, last, completed = times
    tokens = row["output_tokens"]
    exact_count = row["estimated_output_tokens"] is False
    integer_count = isinstance(tokens, int) and not isinstance(tokens, bool)
    reason = row["finish_reason"]
    # TODO 2: Check the time order, the length range, and the stop condition.
    time_order_ok = 0 <= submitted <= first <= last <= completed
    token_count_ok = integer_count and 1 <= tokens <= max_tokens
    stop_ok = reason == "stop" or (reason == "length" and tokens == max_tokens)
    failures.extend(name for name, passed in (
        ("time_order", time_order_ok), ("token_count", token_count_ok),
        ("stop_reason", stop_ok), ("incomplete_stream", row["stream_done_received"] is True),
    ) if not passed)
    if not exact_count:
        missing.append("exact_output_tokens")
    return {"ok": not failures and not missing, "missing": missing, "failures": failures}


def check_baseline_totals(rows, metrics, expected_requests):
    """Use this round's raw samples to check the counts, the token total, and the complete-window throughput."""
    successful = [row for row in rows if row.get("ok") is True]
    failed_count = len(rows) - len(successful)
    output_counts = [row.get("output_tokens") for row in successful]
    count_values_valid = all(isinstance(value, int) and not isinstance(value, bool)
                             and value >= 0 for value in output_counts)
    total_tokens = sum(output_counts) if count_values_valid else None
    required = ("successful_requests", "failed_requests", "output_tokens",
                "output_token_throughput_per_s", "duration_s")
    missing = [key for key in required if metrics.get(key) is None]
    duration = metrics.get("duration_s")
    throughput = metrics.get("output_token_throughput_per_s")
    finite_window = isinstance(duration, (int, float)) and math.isfinite(duration) and duration > 0
    finite_rate = isinstance(throughput, (int, float)) and math.isfinite(throughput) and throughput >= 0
    expected_rate = total_tokens / duration if finite_window and total_tokens is not None else None
    completions = [row.get("completion_offset_ms") for row in rows]
    finite_completions = [value for value in completions
                          if isinstance(value, (int, float)) and math.isfinite(value)]
    window_covers_records = (finite_window and
                             duration * 1000 + 1.0 >= max(finite_completions, default=0.0))
    relative_tolerance, absolute_tolerance = 5e-4, 0.001
    # TODO 3: Check the request counts, the token total, and the throughput separately.
    counts_ok = (len(rows) == expected_requests
                 and metrics.get("successful_requests") == len(successful)
                 and metrics.get("failed_requests") == failed_count)
    tokens_ok = total_tokens is not None and metrics.get("output_tokens") == total_tokens
    throughput_ok = (finite_rate and window_covers_records and expected_rate is not None
                     and math.isclose(throughput, expected_rate,
                                      rel_tol=relative_tolerance, abs_tol=absolute_tolerance))
    failures = []
    if len(rows) != expected_requests or (
        all(metrics.get(key) is not None for key in ("successful_requests", "failed_requests"))
        and not counts_ok
    ):
        failures.append("sample_counts")
    if metrics.get("output_tokens") is not None and not tokens_ok:
        failures.append("token_total")
    if duration is not None and throughput is not None and not throughput_ok:
        failures.append("throughput_window")
    return {"ok": not failures and not missing, "missing": missing, "failures": failures,
            "observed_requests": len(rows), "observed_output_tokens": total_tokens}


def decide_baseline_readiness(evidence):
    """Determine the citable baseline state from hard failures, missing items, and complete evidence."""
    failures = list(evidence.get("failures", []))
    missing = list(evidence.get("missing", []))
    # TODO 4: Hard failures take priority over missing evidence.
    must_reject = bool(failures)
    can_reference = not failures and not missing
    status = "reject" if must_reject else ("ready" if can_reference else "tune")
    return {"status": status, "failures": failures, "missing": missing,
            "scope": "fixed_workload_baseline_not_task_quality",
            "next_action": "按身份和协议匹配引用" if can_reference else "修复失败或补采缺失证据"}
```

### Analysis

The four judgments correspond respectively to the source of the baseline, the request records, the statistical completeness, and the final citable state; first confirm that the raw facts are valid, then decide whether the result can be used.

#### TODO 1: Check the citable identity

Treat both missing and mismatched items as blocking conditions, so that comparing only the fields that exist does not let a missing version pass. The problem already provides the two problem lists, and what remains is the conjunction; the tests remove the tokenizer identity and change the model version respectively, confirming that neither case can pass.

#### TODO 2: Check request validity

Sending, first content, last content, and stream end use the same clock and must be arranged in order. A length-cap stop holds only when the output token count reaches the cap; an estimated token count is kept as missing evidence. A single token and a cap stop are legal boundaries, while empty output, reversed time order, and invalid length are blocked by the corresponding counterexamples.

#### TODO 3: Check the per-round statistics

Check the total request count, the success and failure counts, and the total output tokens at the same time, then check throughput against the complete window; the rounding tolerance only absorbs differences in record precision. The tests keep failed requests and change the window, the counts, and the token total respectively, distinguishing missing samples from a wrong denominator.

#### TODO 4: Form the baseline state

The baseline can be cited only when both hard failures and missing items are empty; when a hard failure occurs, rejection takes priority, and it must not be downgraded to mere supplementary collection by missing items that exist at the same time. The tests cover the three states and the coexistence of failure and missing items; the scope of `ready` remains limited to baseline completeness.
## Step 5 (Optional): Collect and verify a real single-GPU baseline

Fix a small model, the same request set, and single concurrency, and collect client streaming records through vLLM. The run process and the statistical verification are kept separate; the first model preparation and service startup are not counted in the formal request measurement.
| CPU project judgment | Facts supplemented by the real service | Output assets |
| --- | --- | --- |
| Identity match, request validity, per-round statistics, and citable state | The real model version, per-request time and stop, exact token counts, repeat rounds, and total device memory | Raw report, measurement report with the fixed contract, registration receipt; only `ready` produces a qualified citation |
### 5.1 Select the run stage and label

Use [INF-VLLM-011-CU128](../topic_discussion/inference_optimization/quickstart.md#inf-vllm-quickstart) for a single 12 GB NVIDIA GPU. The fixed model is Qwen2.5-0.5B-Instruct; each round has 30 requests with single concurrency and at most 64 output tokens, with 5 warmups and 3 repeats.

After each change of stage or label, execute in the order 5.1–5.6.

| Stage | Action performed | Write behavior |
| --- | --- | --- |
| `prepare` | Read the fixed contract and the input identity | Do not start the service, download the model, or write results |
| `measure` | Complete the Profile preflight, start the service, and collect the fixed workload | Raw report, measurement report, and logs under the new label |
| `read` | Read the specified label only and check the evidence | Write no files; interpret historical protocols read-only |
| `close` | Read the saved evidence and register the check conclusion | Idempotently write the registration receipt; write a qualified citation when it passes |

```python
RUN_LABEL = 'replace_with_unique_label'  # Use a unique label for a new measurement; reading and registration use an existing label.
RUN_STAGE = 'prepare'  # prepare / measure / read / close; only measure uses the GPU.
```

### 5.2 Load the contract and check the environment and inputs

A new measurement loads the [versioned contract](../../benchmarks/contracts/inference_baseline_v3.json) from the registry and checks the fixed parameters and the workload hash. `read` and `close` use the contract snapshot saved at measurement time and do not switch parameters when the default contract is upgraded; historical reports without a bound snapshot are interpreted read-only.

Only `measure` performs the full Profile preflight; the preflight neither downloads the model nor starts the service, and reading and registration do not use the GPU.

```python
import importlib
import json
import subprocess
import sys
from pathlib import Path
from tools.project_runtime import resolve_project_root
from tools import inference_baseline_runtime

if RUN_STAGE not in {'prepare', 'measure', 'read', 'close'}:
    raise ValueError('未知运行阶段')
baseline_runtime = importlib.reload(inference_baseline_runtime)
PROJECT_ROOT = resolve_project_root()
plan = baseline_runtime.load_baseline_plan(PROJECT_ROOT, RUN_LABEL, RUN_STAGE)
preflight = {'ready': False, 'status': 'not_requested', 'python': sys.executable}
if RUN_STAGE == 'measure':
    checked = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / 'tools/environment_preflight.py'),
         '--profile', plan['contract']['profile_id']],
        cwd=PROJECT_ROOT, capture_output=True, text=True, check=False,
    )
    if checked.returncode != 0:
        raise RuntimeError(f"Profile 预检未通过：{checked.stdout}\n{checked.stderr}")
    preflight = json.loads(checked.stdout)
    if preflight.get('ready') is not True:
        raise RuntimeError(f"Profile 尚未就绪：{preflight}")
print(json.dumps({'stage': RUN_STAGE, 'preflight': preflight,
                  'contract': plan['contract']}, ensure_ascii=False, indent=2))
```

### 5.3 Confirm the fixed workload and the citable scope

Check the model, workload, precision, concurrency, cache settings, and measurement protocol of this run, and view the contract source and content SHA256. The actual versions of the model and tokenizer are saved with the collection records and are used to compare against the expected conditions here.

```python
contract = plan['contract']
if RUN_STAGE == 'measure':
    occupied = [plan[key] for key in (
        'raw_path', 'result_path', 'log_path', 'registration_path', 'reference_path'
    ) if (PROJECT_ROOT / plan[key]).exists()]
    if occupied:
        raise FileExistsError(f"标签已有资产，请换新标签：{occupied}")
print(json.dumps({
    'contract_source': plan['contract_source'],
    'contract_sha256': (plan['experiment_contract'] or {}).get('sha256'),
    'model': contract.get('model_id'), 'workload_sha256': contract.get('workload_sha256'),
    'requests_per_repeat': contract.get('num_prompts'), 'repeats': contract.get('repeats'),
    'timing_protocol': contract.get('timing_protocol'), 'result_path': plan['result_path'],
    'reference_scope': 'matching_identity_and_measurement_protocol_only',
}, ensure_ascii=False, indent=2))
```

### 5.4 Execute the fixed requests and save the raw records

After model resolution and service preparation are complete, each round warms up first and then measures the fixed requests. The first and last content times, the stream end, the stop reason, and the token count are saved separately; on failure, keep the error information and clean up the service.

The legacy `tpot_ms` field of the shared collector uses the first-content-to-stream-end interval, including the ending tail; the legacy `ttft_ms` may also fall back to the end time when there is no content. They are kept as in the raw report and are not used in the new definitions shown on this page. Section 5.5 recomputes the first-content latency, the content-interval proxy, the E2E, and the ending tail from the independent timestamps; when a required event is missing it stays missing, and the interval proxy is not computed when there is only one output token.

![Service preparation, formal collection, and failure cleanup](../public/02_PyTorch_Algorithms/66_gpu_backend_experiment_flow.svg)


```python
if RUN_STAGE == 'measure':
    baseline_runtime.collect_baseline(plan, preflight)
    print(f"测量已保存：{plan['result_path']}")
else:
    print(f"{RUN_STAGE}：跳过服务启动与测量。")
```

### 5.5 Read and check the per-round evidence

Read the saved report and, for each round, inspect the request count, the times, the stop reasons, the exact token counts, and the statistical verification results, while also checking the contract, the raw report hash, and the memory sampling scope. Requests that reach the length cap are listed separately, so that normal stops can be distinguished from outputs truncated by the budget.

This page shows the following recomputed fields rather than the legacy TTFT/TPOT values in the shared raw summary. The content-interval proxy requires an exact token count greater than one; samples of valid requests must first pass the time-order, count, and stop-rule checks. When a historical report lacks timestamps, it is interpreted read-only, with no fields filled in and no mixing into the new-definition statistics.

| Display name | Dedicated report field | Time boundary |
| --- | --- | --- |
| First-content latency | `ttft_content_ms` | First content minus send time |
| Content-interval proxy | `content_tpot_proxy_ms` | First-to-last content span divided by the output token count minus one; not applicable for a single token |
| Request end-to-end time | `request_e2e_ms` | Stream end minus send time |
| Ending tail | `stream_tail_ms` | Stream end minus last content time |


```python
baseline_runtime = importlib.reload(inference_baseline_runtime)
if RUN_STAGE == 'prepare':
    baseline_evidence = {
        'failures': [], 'missing': ['measurement_not_requested'],
        'decision': {'status': 'tune'}, 'runs': [],
    }
else:
    baseline_evidence = baseline_runtime.read_baseline_evidence(plan)
print(json.dumps({
    'decision': baseline_evidence['decision'],
    'historical_protocol': baseline_evidence.get('historical_protocol', False),
    'result_path': baseline_evidence.get('result_path'),
    'identity': baseline_evidence.get('identity'),
    'resource': baseline_evidence.get('resource'),
    'historical_summary': baseline_evidence.get('historical_summary'),
    'runs': [{key: value for key, value in run.items() if key != 'observations'}
             for run in baseline_evidence['runs']],
}, ensure_ascii=False, indent=2))
```

### 5.6 Determine the citable state and register

Read the state together with its failure and missing items according to the rules of Step 3. `close` saves the registration receipt and generates a baseline citation with applicability conditions only when the state is `ready`; repeated execution reuses the same content, and it stops when content with the same name conflicts. Other stages do not write the final registration.

**Current registration result**

| Field | Registration content |
| --- | --- |
| Project and label | 66 single-GPU baseline; historical `rtx5070ti_vllm_g0_v4` |
| Run conditions | RTX 5070 Ti Laptop GPU; Qwen2.5-0.5B-Instruct; vLLM; 30 fixed requests per round |
| Raw evidence | [Backend log](../../benchmarks/results/66_backend_rtx5070ti_vllm_g0_v4.log) |
| Formal evidence | [Historical G0 result](../../benchmarks/results/66_g0_vllm_rtx5070ti_vllm_g0_v4.json) |
| Manifest and handoff | The historical report generated no citation under the new protocol; later use must match the model and the measurement definition |
| Conclusion | The original protocol is registered as `ready`, with 30/30 requests successful; independent first and last content times are missing, and the new protocol has not been measured yet. The read-only check shows `tune`, which means supplementary collection is needed; the historical conclusion is not rewritten |

```python
if RUN_STAGE == 'close':
    registration_receipt = baseline_runtime.close_baseline(plan, baseline_evidence)
else:
    registration_receipt = {
        'status': 'not_registered', 'stage': RUN_STAGE,
        'decision': baseline_evidence['decision'],
    }
print(json.dumps(registration_receipt, ensure_ascii=False, indent=2))
```

## Related Reading

When explaining a generation, caching, or execution phenomenon in the baseline, choose the corresponding mechanism; specialized comparisons use a matching baseline identity and protocol.

- [Part02·21 Decoding and Stopping](./21_Decoding_Strategies.md): generation length and stop rules.
- [Part02·22 Paged Attention](./22_vLLM_PagedAttention.md): state capacity and block allocation.
- [Part02·68 Speculative Decoding Benchmark](./68_Speculative_Decoding_Benchmark.md): specialized comparison under fixed generation rules.
- [Inference Optimization: Benchmarks and Decisions](../topic_discussion/inference_optimization/07_benchmark_and_decision.md): single-item attribution, cold/hot states, and combined re-measurement.
- [vLLM Metrics](https://docs.vllm.ai/en/latest/design/metrics.html): distinguishing server-side metrics from client-side observations.