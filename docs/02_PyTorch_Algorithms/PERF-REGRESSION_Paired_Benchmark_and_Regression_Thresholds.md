# PERF-REGRESSION. Paired Benchmark and Regression Thresholds | 配对基准与性能回归阈值

**Difficulty:** Medium | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `performance analysis` `paired benchmark` `regression threshold` | **Audience:** performance testing learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PERF-REGRESSION_Paired_Benchmark_and_Regression_Thresholds.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

One run being faster may come from changes in order, temperature, or background load. Pairing the baseline and the candidate of the same round preserves round-to-round differences; failures and missing records must also be counted separately in the results.

Estimate the range of variation from the per-round latency ratios, then use a pre-set regression boundary to separate pass, reject, and re-measurement needed.

**Keywords:** paired trial, latency ratio, bootstrap resampling, median, performance regression

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** use [BASE-CPU](../guide.md#base-cpu), and run the [problems and tests in Step 4](#mechanism-practice).
- **GPU measurement:** read [Step 5](#gpu-experiment); the environment and fixed workload are described in 5.1 there.
## Prerequisite Reading

First learn how to fix the workload, the timing scope, and repeated runs, then move on to paired statistics.

- [Part 00 · 20 Performance Evidence and Experiment Design](../00_Prerequisites/20_Performance_Evidence_and_Experiment_Design.md)
- [Performance Analysis · 02 Reproducible Baseline](../topic_discussion/performance_analysis/02_reproducible_baseline.md)
## Step 1: Which runs can be paired

A trial pair uses the same input, model weights, environment, and timing scope, and changes only the scheme under comparison. The execution order alternates across rounds to reduce the bias caused by a fixed order, but it cannot guarantee the removal of temperature drift or background interference. The pair ID connects the same round; it does not make the baseline and candidate always run in the same order.

When either side of the baseline and candidate is missing, failed, or has an invalid timing, that round cannot enter the successful ratio distribution, but it must still be counted in the trial record. If neither side left a record, the union of IDs alone cannot reveal that it was ever planned; therefore the planned round count must also be kept and checked against the completed round count.

| Information | Pairing requirement | What to do when it is not met |
| --- | --- | --- |
| Trial ID | Unique on each side, connecting the same round | Duplicate IDs are rejected; a one-sided missing record is registered separately |
| Workload signature | Encodes fixed conditions such as input, shape, model, and environment; this summary corresponds to only one signature | Merging is rejected if the signature of any valid run differs |
| Latency | Both sides are finite positive numbers in the same unit | Invalid timings are rejected, and no ratio is produced |
| Execution status | Times can be compared only when both sides succeed | Failures keep their IDs; the candidate cannot be adopted from the remaining successful samples alone |
| Planned and completed rounds | The planned amount is stored independently and cannot be inferred backwards from the number of successes | Missing records must be fixed or re-measured; the current strict rule does not allow a failed run to pass |

![Paired runs and missing or failed records](../public/02_PyTorch_Algorithms/perf_regression_paired_runs.svg)
## Step 2: How to obtain the median ratio interval from per-pair latencies

Suppose there are $N$ successful pairs, and the baseline and candidate latencies of the $i$-th pair are $b_i,c_i$ respectively, both positive and in the same time unit. First compute the per-pair ratio $r_i$, then its median $\hat r$ and the slower fraction $s$:

$$
r_i=\frac{c_i}{b_i},\qquad
\hat r=\operatorname{median}(r_1,\ldots,r_N),\qquad
s=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}[r_i>1].
$$

$\mathbf{1}[\cdot]$ takes 1 when the condition holds and 0 otherwise; $r_i>1$ means the candidate is slower in that round. What is computed here is the "median of per-pair ratios", not the "ratio of the two groups' median latencies"; the two generally differ.

To estimate the uncertainty of the median ratio, draw $N$ numbers with replacement from the $N$ paired ratios each time and compute one resampled median. Repeat $K$ times to form $\hat r_1^*,\ldots,\hat r_K^*$, then take their 5% and 95% quantiles to obtain the 90% percentile bootstrap interval $[L,U]$:

$$
L=Q_{0.05}(\hat r_1^*,\ldots,\hat r_K^*),\qquad
U=Q_{0.95}(\hat r_1^*,\ldots,\hat r_K^*).
$$

$Q_p$ denotes the quantile function, and the code takes the value at the closest position after sorting. This method treats pairs as observations that can be resampled independently; persistent drift and round-to-round correlation weaken the interpretation of the interval, and a fixed seed only makes the computation reproducible without removing these biases. Increasing the number of resamples also cannot replace adding real pairs.

| Statistic | Question it answers | Evidence it cannot replace |
| --- | --- | --- |
| Median ratio | Whether a typical pair is faster or slower than the baseline | Does not express the uncertainty of the difference |
| 90% bootstrap interval | The estimated range of the median ratio under the current sample | Not an interval containing 90% of single latencies, and not a joint guarantee for all workloads |
| Slower fraction | How many successful pairs got slower | Does not express the magnitude of the slowdown and does not include failed runs |
## Step 3: How the interval relative to the allowed regression boundary determines the result

Let the relative latency increase allowed in advance be $\delta\ge0$; for example, $\delta=0.05$ means a 5% slowdown is allowed. The corresponding ratio boundary $\tau$ is:

$$
\tau=1+\delta.
$$

First check correctness and execution failures, then check missing records and the number of valid pairs, and finally compare the median ratio interval $[L,U]$ with $\tau$. The current teaching rule has zero tolerance for execution failures, and missing records must be filled in; multiple workloads are judged separately, an overall reject follows any reject, and otherwise an overall re-measurement continues if any remaining item needs one. Even when $U\le\tau$, the candidate may be slightly slower; passing the regression check must not be written as proven speedup.

| Condition, judged in order | Result | Next step |
| --- | --- | --- |
| Correctness not passed or an execution failure exists | `reject` | Fix or roll back, and keep the failure record |
| Missing pairs exist or the valid count is insufficient | `tune` | Fill in the runs and recompute the statistics |
| $L>\tau$ | `reject` | The whole interval exceeds the allowed slowdown, so roll back the candidate |
| $U\le\tau$ | `accept` | Passes the current regression check, then check quality and delivery goals |
| Other positions, including $L=\tau<U$ | `tune` | The interval does not clearly fall on one side of the boundary; re-measure under fixed conditions |

![Sequential judgment of a performance regression](../public/02_PyTorch_Algorithms/perf_regression_decision_gate.svg)
<a id="mechanism-practice"></a>

## Step 4: Implement pairing checks, resampling, and regression decisions

Given the run records of the baseline and the candidate, first check unique IDs and workload signatures, then complete the pairing branches, the ratio resampling, and the decision conditions. The skeleton handles field validation and the failure list; failure and missing counts must be passed to the decision function, and not only the interval of the successful samples. When there are no successful pairs the interval cannot be estimated, so report that statistics are impossible directly instead of treating empty data as no regression.

| TODO / function | Mechanism the learner implements | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Build paired runs<br>`pair_benchmark_runs` | Distinguish success, missing, and failure | IDs are unique; valid records share the same signature; all seen rounds are kept | Out-of-order pairing, missing on both sides, execution failure, duplicate IDs, signature conflict |
| TODO 2: Summarize the ratio distribution<br>`summarize_paired_ratios` | Compute the per-pair ratios and resample medians with replacement | Latencies are finite and positive; fixed seed; each draw uses the original sample size | Known ratios, a single sample, fixed-seed reproducibility, invalid timings |
| TODO 3: Decide the performance regression<br>`decide_performance_regression` | Judge in the order quality, failure, completeness, and interval | Failures reject first; insufficiency and crossing continue re-measurement; equality at the boundary is allowed | The three decisions, failure priority, minimum sample size, and threshold equality |

```python
from math import isfinite
from random import Random
from statistics import median
from typing import Dict, List, Sequence
```


```python
def _finite_latency(value):
    """Require real timings to be finite positive numbers and do not treat booleans as times."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise ValueError("延迟必须为有限正数")
    return float(value)


def _index_runs(runs):
    indexed = {}
    for run in runs:
        trial_id = run["trial_id"]
        if not isinstance(trial_id, int) or isinstance(trial_id, bool) or trial_id < 0:
            raise ValueError("试验编号必须为非负整数")
        if trial_id in indexed:
            raise ValueError("同侧试验编号重复")
        if not isinstance(run.get("workload_signature"), str) or not run["workload_signature"].strip():
            raise ValueError("工作负载签名不能为空")
        if "failure" not in run:
            raise ValueError("必须明确登记执行状态")
        if not run["failure"]:
            _finite_latency(run["latency_ms"])
        indexed[trial_id] = run
    return indexed


def pair_benchmark_runs(baseline_runs, candidate_runs):
    """Pair the runs of the same workload while preserving missing records and execution failures."""
    baseline, candidate = _index_runs(baseline_runs), _index_runs(candidate_runs)
    signatures = {run["workload_signature"] for run in list(baseline.values()) + list(candidate.values())}
    if len(signatures) > 1:
        raise ValueError("本次汇总必须使用同一工作负载签名")
    pairs = []
    excluded = {"missing_baseline": [], "missing_candidate": [], "failed": []}
    failed_runs = [{"side": side, "trial_id": trial_id, "failure": run["failure"]}
                   for side, runs in (("baseline", baseline), ("candidate", candidate))
                   for trial_id, run in sorted(runs.items()) if run["failure"]]
    for trial_id in sorted(set(baseline) | set(candidate)):
        # TODO 1: Build paired runs
        # missing_baseline = ???
        # missing_candidate = ???
        # failed_pair = ???
        raise NotImplementedError("TODO 1：请建立配对运行")
        if missing_baseline:
            excluded["missing_baseline"].append(trial_id)
            continue
        if missing_candidate:
            excluded["missing_candidate"].append(trial_id)
            continue
        if failed_pair:
            excluded["failed"].append(trial_id)
            continue
        pairs.append({"trial_id": trial_id,
                      "baseline_ms": float(baseline[trial_id]["latency_ms"]),
                      "candidate_ms": float(candidate[trial_id]["latency_ms"])})
    return {"pairs": pairs, "excluded": excluded, "failed_runs": failed_runs,
            "observed_trials": len(set(baseline) | set(candidate))}


def _quantile(values, probability):
    """Take the closest discrete position of the sorted sample, matching the convention used by the GPU statistics."""
    ordered = sorted(values)
    index = int(round((len(ordered) - 1) * probability))
    return float(ordered[index])


def summarize_paired_ratios(pairs, bootstrap_samples=1000, seed=42):
    """Independently resample the per-pair ratios and return the 90% percentile interval of the median."""
    if not pairs or not isinstance(bootstrap_samples, int) or isinstance(bootstrap_samples, bool) or bootstrap_samples <= 0:
        raise ValueError("需要成功配对与正整数重采样次数")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("随机种子必须为整数")
    for pair in pairs:
        _finite_latency(pair["baseline_ms"])
        _finite_latency(pair["candidate_ms"])
    rng = Random(seed)
    # TODO 2: Summarize the ratio distribution
    # ratios = ???
    # bootstrap_medians = ???
    # ci_low = ???
    # ci_high = ???
    raise NotImplementedError("TODO 2：请汇总配对比例")
    return {"pair_count": len(ratios), "median_ratio": float(median(ratios)),
            "slower_fraction": sum(ratio > 1.0 for ratio in ratios) / len(ratios),
            "ci_low": ci_low, "ci_high": ci_high}


def decide_performance_regression(summary, quality_passed, regression_threshold, minimum_pairs,
                                  failed_pairs=0, missing_pairs=0):
    """Judge quality, failures, pair completeness, sample size, and the allowed regression boundary in order."""
    if type(quality_passed) is not bool:
        raise ValueError("质量状态必须为布尔值")
    if isinstance(regression_threshold, bool) or not isinstance(regression_threshold, (int, float)) or not isfinite(regression_threshold) or regression_threshold < 0:
        raise ValueError("允许回归量必须有限且非负")
    for value in (minimum_pairs, failed_pairs, missing_pairs, summary["pair_count"]):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError("样本和失败计数必须为非负整数")
    if minimum_pairs == 0:
        raise ValueError("最少配对数必须为正")
    low, high = summary["ci_low"], summary["ci_high"]
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0
           for value in (low, high)) or low > high:
        raise ValueError("区间必须有限、为正且按低到高排列")
    boundary = 1.0 + regression_threshold
    # TODO 3: Decide the performance regression
    # quality_failed = ???
    # insufficient_pairs = ???
    # confirmed_regression = ???
    # confirmed_safe = ???
    raise NotImplementedError("TODO 3：请作出回归判断")
    if quality_failed:
        decision, reason = "reject", "execution_failed" if failed_pairs else "quality_guard_failed"
    elif insufficient_pairs:
        decision, reason = "tune", "incomplete_pairs" if missing_pairs else "insufficient_pairs"
    elif confirmed_regression:
        decision, reason = "reject", "latency_regression"
    elif confirmed_safe:
        decision, reason = "accept", "no_confirmed_regression"
    else:
        decision, reason = "tune", "interval_crosses_threshold"
    return {"decision": decision, "reason": reason, "regression_boundary": boundary}
```

## Tests

```python
def _runs(latencies, signature="shape-a", failed_trial=None):
    return [{"trial_id": trial_id, "workload_signature": signature, "latency_ms": latency,
             "failure": "oom" if trial_id == failed_trial else None}
            for trial_id, latency in enumerate(latencies)]


def _expect_regression_error(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("非法数据未被拒绝")


def test_pairing_and_exclusions():
    baseline = _runs([10, 11, 9])
    candidate = _runs([10.5, 12], failed_trial=1)
    report = pair_benchmark_runs(list(reversed(baseline)), candidate)
    assert [p["trial_id"] for p in report["pairs"]] == [0]
    assert report["excluded"] == {"missing_baseline": [], "missing_candidate": [2], "failed": [1]}
    assert report["observed_trials"] == 3
    assert report["failed_runs"] == [{"side": "candidate", "trial_id": 1, "failure": "oom"}]
    reverse = pair_benchmark_runs(candidate, baseline)
    assert reverse["excluded"]["missing_baseline"] == [2]
    assert pair_benchmark_runs([], [])["observed_trials"] == 0


def test_duplicate_and_signature_checks():
    runs = _runs([10])
    _expect_regression_error(pair_benchmark_runs, runs + runs, runs)
    _expect_regression_error(pair_benchmark_runs, runs, _runs([10], signature="other"))
    for invalid in (True, 0.5, -1):
        _expect_regression_error(pair_benchmark_runs, [{**runs[0], "trial_id": invalid}], runs)
    _expect_regression_error(pair_benchmark_runs, [{**runs[0], "workload_signature": ""}], runs)


def test_known_ratios_and_reproducibility():
    pairs = [{"baseline_ms": 10, "candidate_ms": value} for value in (9, 10, 11)]
    first = summarize_paired_ratios(pairs, 200, 7)
    assert first == summarize_paired_ratios(pairs, 200, 7)
    assert first["pair_count"] == 3 and first["median_ratio"] == 1
    assert first["slower_fraction"] == 1 / 3
    assert first["ci_low"] == 0.9 and first["ci_high"] == 1.1
    single = summarize_paired_ratios([{"baseline_ms": 10, "candidate_ms": 9}], 50)
    assert single["ci_low"] == single["ci_high"] == single["median_ratio"] == 0.9
    # The median of per-pair ratios cannot be replaced by the ratio of the two group medians.
    different = [{"baseline_ms": b, "candidate_ms": c} for b, c in ((1, 100), (10, 1), (100, 10))]
    assert summarize_paired_ratios(different, 50)["median_ratio"] == 0.1
    assert median(p["candidate_ms"] for p in different) / median(p["baseline_ms"] for p in different) == 1.0


def test_invalid_statistical_inputs():
    for invalid in (0, -1, True, float("nan"), float("inf")):
        for key in ("baseline_ms", "candidate_ms"):
            pair = {"baseline_ms": 10, "candidate_ms": 10, key: invalid}
            _expect_regression_error(summarize_paired_ratios, [pair])
    _expect_regression_error(summarize_paired_ratios, [])
    for invalid in (0, -1, True, 1.5):
        _expect_regression_error(summarize_paired_ratios, [{"baseline_ms": 1, "candidate_ms": 1}], invalid)


def test_decision_regions_and_equalities():
    for low, high, expected in ((0.98, 1.03, "accept"), (1.08, 1.12, "reject"),
                                (1.01, 1.08, "tune"), (1.0, 1.05, "accept"),
                                (1.05, 1.06, "tune"), (1.05, 1.05, "accept")):
        summary = {"pair_count": 20, "ci_low": low, "ci_high": high}
        assert decide_performance_regression(summary, True, 0.05, 20)["decision"] == expected


def test_quality_failure_and_missing_priority():
    summary = {"pair_count": 20, "ci_low": 0.9, "ci_high": 0.95}
    assert decide_performance_regression(summary, False, 0.05, 30)["reason"] == "quality_guard_failed"
    assert decide_performance_regression(summary, True, 0.05, 10, failed_pairs=1)["reason"] == "execution_failed"
    assert decide_performance_regression(summary, True, 0.05, 10, missing_pairs=1)["decision"] == "tune"
    assert decide_performance_regression(summary, True, 0.05, 21)["reason"] == "insufficient_pairs"


def test_failure_counts_reach_decision():
    report = pair_benchmark_runs(_runs([10] * 21), _runs([9] * 21, failed_trial=20))
    summary = summarize_paired_ratios(report["pairs"], 100)
    # The 20 faster successful samples cannot hide the execution failure of the 21st round.
    decision = decide_performance_regression(summary, True, 0.05, 20,
        failed_pairs=len(report["failed_runs"]),
        missing_pairs=len(report["excluded"]["missing_baseline"]) + len(report["excluded"]["missing_candidate"]))
    assert decision["decision"] == "reject"


def test_invalid_decision_inputs():
    summary = {"pair_count": 20, "ci_low": 0.98, "ci_high": 1.03}
    for invalid in (float("nan"), float("inf"), -0.1, True):
        _expect_regression_error(decide_performance_regression, summary, True, invalid, 10)
    for change in ({"pair_count": 1.5}, {"ci_low": float("nan")}, {"ci_high": 0.9}):
        _expect_regression_error(decide_performance_regression, {**summary, **change}, True, 0.05, 10)
    _expect_regression_error(decide_performance_regression, summary, True, 0.05, 0)


def run_perf_regression_tests():
    """Check the eight groups of pairing, statistics, and decision behavior."""
    for test in (test_pairing_and_exclusions, test_duplicate_and_signature_checks,
                 test_known_ratios_and_reproducibility, test_invalid_statistical_inputs,
                 test_decision_regions_and_equalities, test_quality_failure_and_missing_priority,
                 test_failure_counts_reach_decision, test_invalid_decision_inputs):
        test()
    print("✅ 配对完整性、自助区间与回归判断测试通过")


run_perf_regression_tests()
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
def _finite_latency(value):
    """Require real timings to be finite positive numbers and do not treat booleans as times."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise ValueError("延迟必须为有限正数")
    return float(value)


def _index_runs(runs):
    indexed = {}
    for run in runs:
        trial_id = run["trial_id"]
        if not isinstance(trial_id, int) or isinstance(trial_id, bool) or trial_id < 0:
            raise ValueError("试验编号必须为非负整数")
        if trial_id in indexed:
            raise ValueError("同侧试验编号重复")
        if not isinstance(run.get("workload_signature"), str) or not run["workload_signature"].strip():
            raise ValueError("工作负载签名不能为空")
        if "failure" not in run:
            raise ValueError("必须明确登记执行状态")
        if not run["failure"]:
            _finite_latency(run["latency_ms"])
        indexed[trial_id] = run
    return indexed


def pair_benchmark_runs(baseline_runs, candidate_runs):
    """Pair the runs of the same workload while preserving missing records and execution failures."""
    baseline, candidate = _index_runs(baseline_runs), _index_runs(candidate_runs)
    signatures = {run["workload_signature"] for run in list(baseline.values()) + list(candidate.values())}
    if len(signatures) > 1:
        raise ValueError("本次汇总必须使用同一工作负载签名")
    pairs = []
    excluded = {"missing_baseline": [], "missing_candidate": [], "failed": []}
    failed_runs = [{"side": side, "trial_id": trial_id, "failure": run["failure"]}
                   for side, runs in (("baseline", baseline), ("candidate", candidate))
                   for trial_id, run in sorted(runs.items()) if run["failure"]]
    for trial_id in sorted(set(baseline) | set(candidate)):
        # TODO 1: Build paired runs
        missing_baseline = trial_id not in baseline
        missing_candidate = trial_id not in candidate
        failed_pair = (not missing_baseline and not missing_candidate
                       and bool(baseline[trial_id]["failure"] or candidate[trial_id]["failure"]))
        if missing_baseline:
            excluded["missing_baseline"].append(trial_id)
            continue
        if missing_candidate:
            excluded["missing_candidate"].append(trial_id)
            continue
        if failed_pair:
            excluded["failed"].append(trial_id)
            continue
        pairs.append({"trial_id": trial_id,
                      "baseline_ms": float(baseline[trial_id]["latency_ms"]),
                      "candidate_ms": float(candidate[trial_id]["latency_ms"])})
    return {"pairs": pairs, "excluded": excluded, "failed_runs": failed_runs,
            "observed_trials": len(set(baseline) | set(candidate))}


def _quantile(values, probability):
    """Take the closest discrete position of the sorted sample, matching the convention used by the GPU statistics."""
    ordered = sorted(values)
    index = int(round((len(ordered) - 1) * probability))
    return float(ordered[index])


def summarize_paired_ratios(pairs, bootstrap_samples=1000, seed=42):
    """Independently resample the per-pair ratios and return the 90% percentile interval of the median."""
    if not pairs or not isinstance(bootstrap_samples, int) or isinstance(bootstrap_samples, bool) or bootstrap_samples <= 0:
        raise ValueError("需要成功配对与正整数重采样次数")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("随机种子必须为整数")
    for pair in pairs:
        _finite_latency(pair["baseline_ms"])
        _finite_latency(pair["candidate_ms"])
    rng = Random(seed)
    # TODO 2: Summarize the ratio distribution
    ratios = [float(pair["candidate_ms"]) / float(pair["baseline_ms"]) for pair in pairs]
    if any(not isfinite(ratio) or ratio <= 0 for ratio in ratios):
        raise ValueError("比例超出有效数值范围")
    bootstrap_medians = [median(rng.choices(ratios, k=len(ratios))) for _ in range(bootstrap_samples)]
    ci_low = _quantile(bootstrap_medians, 0.05)
    ci_high = _quantile(bootstrap_medians, 0.95)
    return {"pair_count": len(ratios), "median_ratio": float(median(ratios)),
            "slower_fraction": sum(ratio > 1.0 for ratio in ratios) / len(ratios),
            "ci_low": ci_low, "ci_high": ci_high}


def decide_performance_regression(summary, quality_passed, regression_threshold, minimum_pairs,
                                  failed_pairs=0, missing_pairs=0):
    """Judge quality, failures, pair completeness, sample size, and the allowed regression boundary in order."""
    if type(quality_passed) is not bool:
        raise ValueError("质量状态必须为布尔值")
    if isinstance(regression_threshold, bool) or not isinstance(regression_threshold, (int, float)) or not isfinite(regression_threshold) or regression_threshold < 0:
        raise ValueError("允许回归量必须有限且非负")
    for value in (minimum_pairs, failed_pairs, missing_pairs, summary["pair_count"]):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError("样本和失败计数必须为非负整数")
    if minimum_pairs == 0:
        raise ValueError("最少配对数必须为正")
    low, high = summary["ci_low"], summary["ci_high"]
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0
           for value in (low, high)) or low > high:
        raise ValueError("区间必须有限、为正且按低到高排列")
    boundary = 1.0 + regression_threshold
    # TODO 3: Decide the performance regression
    quality_failed = not quality_passed or failed_pairs > 0
    insufficient_pairs = missing_pairs > 0 or summary["pair_count"] < minimum_pairs
    confirmed_regression = low > boundary
    confirmed_safe = high <= boundary
    if quality_failed:
        decision, reason = "reject", "execution_failed" if failed_pairs else "quality_guard_failed"
    elif insufficient_pairs:
        decision, reason = "tune", "incomplete_pairs" if missing_pairs else "insufficient_pairs"
    elif confirmed_regression:
        decision, reason = "reject", "latency_regression"
    elif confirmed_safe:
        decision, reason = "accept", "no_confirmed_regression"
    else:
        decision, reason = "tune", "interval_crosses_threshold"
    return {"decision": decision, "reason": reason, "regression_boundary": boundary}
```

### Analysis

#### TODO 1: Build paired runs

- IDs first pass the uniqueness check and are then routed by whether both sides exist and whether they succeeded; a dictionary must not overwrite duplicate records, and a failed round must not be treated as nonexistent.
- The answer keeps the missing list, the failure details, and the number of seen rounds; the out-of-order and both-sides-missing tests check the pairing relationship, and the duplicate-ID and signature-conflict tests prevent mixed comparisons.

#### TODO 2: Summarize the ratio distribution

- Compute the per-pair ratios first, then resample the ratios with replacement; each draw takes the same number of samples as the original pair count and yields a median rather than a resampled mean.
- The answer fixes the random seed and takes the 5% and 95% quantiles of the resampled medians; the known-ratio, single-sample, and reproducibility tests verify the algorithm, and the invalid-timing test prevents invalid ratios from propagating.

#### TODO 3: Decide the performance regression

- Quality and failures take priority over statistical gains; missing records or an insufficient success count continue re-measurement, and when the interval upper bound equals the allowed boundary the regression check can pass.
- The answer combines the conditions in order; the integration case uses 20 faster successful pairs and 1 failure to check that "successful samples cannot hide a failure", and the equality test distinguishes passing from crossing the boundary.
<a id="gpu-experiment"></a>

## Step 5: GPU mechanism experiment — paired re-measurement of eager and compiled execution

The CPU exercise verifies the pairing and statistical rules; the GPU experiment alternately runs eager execution and `torch.compile` on the same tiny multilayer perceptron with the same weights and input. The first execution is timed separately to avoid mixing the compilation preparation cost into the steady-state ratios.

| Learning question | Confirmed on CPU | To confirm on GPU and how it is used later |
| --- | --- | --- |
| Whether the compiled scheme passes the allowed regression check on each workload | Successful pairing, failure and missing records, the median ratio interval, and the decision order | The first call of each workload, the steady-state paired latency, and first-output consistency; passing does not mean speedup and cannot be extrapolated to full-model or serving gains |

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

This experiment uses `PERF-CUDA-MECHANISM`; for the first run, create and preflight the environment according to the [topic Quickstart](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart), and see the [experiment asset table](../topic_discussion/performance_analysis/experiment_assets.md) for the result registration.

| Configuration layer | Fixed setting in this section | Modification rule |
| --- | --- | --- |
| Runtime environment | A single CUDA GPU; `PERF-CUDA-MECHANISM` | Stop when the profile preflight does not pass |
| Model and input | A TinyMLP randomly initialized on the local machine with fixed seed 42; three token tiers of 1, 32, and 256; no external download | Compare eager and compiled execution under the same weights and input; use a new label after changing the model, workload, or compilation options |
| Pairing protocol | For each tier, record the first call first, then run 10 warmups per path and 30 pairs of re-measurement in alternating order | The first execution uses a synchronized wall clock and the steady state uses CUDA event time; the two cannot be merged directly |
| Correctness | The first output of each tier satisfies `allclose(atol=1e-3, rtol=1e-3)` | This is not a per-pair output check; different inputs and full-model quality are not verified |
| Statistical method | 2000 bootstrap resamples of the paired ratios and a 90% percentile interval; the seed is 42 + the token count | Each workload is estimated separately, with no simultaneous confidence guarantee across workloads |
| Decision gate | Correctness passes, no execution failures, the planned pairs are completed, at least 20 pairs, and a 5% slowdown is allowed | Any rejected workload rejects the whole; when something still needs re-measurement and nothing is rejected, the whole continues re-measurement |
| Result asset | `benchmarks/results/perf_regression/<workload_id>_<run_label>.json` | The same label is not overwritten; 5.3 can read it independently |

```python
RUN_MODE = "dry_run"  # Default is dry_run; change to real_gpu to run the real paired re-measurement.
RUN_LABEL = "default"  # Default is default; a formal re-measurement uses a unique label.
ENVIRONMENT_PROFILE = "PERF-CUDA-MECHANISM"  # Environment identifier that must pass the preflight.
SEMANTIC_ID = "PERF-REGRESSION"  # Stable identifier of the mechanism page.
WORKLOAD_ID = "perf-paired-regression"  # Stable workload identifier.
WORKLOAD_VERSION = "v4"  # v4 adds multi-token workloads, first-call cost, and per-workload decisions.
TOKEN_COUNTS = [1, 32, 256]  # Default token workload matrix; covers both the low-load noise region and higher compute loads.
HIDDEN_SIZE = 2048  # Default hidden dimension; lower it when memory is insufficient.
WARMUP_STEPS = 10  # Number of warmup runs per path.
PAIRED_TRIALS = 30  # Default number of paired trials.
REGRESSION_THRESHOLD = 0.05  # Default allows a 5% latency regression.
MINIMUM_PAIRS = 20  # Minimum number of valid pairs required before making an accept/reject decision.
BOOTSTRAP_SAMPLES = 2000  # Number of bootstrap resamples; increasing it makes the interval more stable but lengthens the statistics time.
SEED = 42  # Random seed for the fixed input and the bootstrap resampling.
RESULT_RELATIVE_DIR = "benchmarks/results/perf_regression"  # Repository-relative directory for the result JSON.
```

### 5.2 Execute the paired re-measurement and save JSON

The default `dry_run` checks the configuration; after the preflight passes, change to `real_gpu` to run the paired measurement. If it fails midway, the completed pairs and the failing phase are saved, and that workload is judged `reject`.

```python
from pathlib import Path
import json
import sys
from random import Random
from statistics import median
from time import perf_counter
import subprocess
from math import isfinite


def _gpu_quantile(values, probability):
    ordered = sorted(values)
    index = int(round((len(ordered) - 1) * probability))
    return float(ordered[index])


def _gpu_summarize_paired_ratios(pairs, bootstrap_samples, seed):
    """Independently summarize real timings with the same resampling convention as the CPU exercise."""
    if not pairs or not isinstance(bootstrap_samples, int) or isinstance(bootstrap_samples, bool) or bootstrap_samples <= 0:
        raise ValueError("需要成功配对与正整数重采样次数")
    if any(isinstance(pair[key], bool) or not isinstance(pair[key], (int, float))
           or not isfinite(pair[key]) or pair[key] <= 0
           for pair in pairs for key in ("baseline_ms", "candidate_ms")):
        raise ValueError("每侧延迟必须为有限正数")
    ratios = [float(pair["candidate_ms"]) / float(pair["baseline_ms"]) for pair in pairs]
    if not ratios or any(not isfinite(ratio) or ratio <= 0 for ratio in ratios):
        raise ValueError("配对延迟必须为正且不能为空")
    rng = Random(seed)
    bootstrap_medians = [median(rng.choices(ratios, k=len(ratios))) for _ in range(bootstrap_samples)]
    return {
        "pair_count": len(ratios),
        "median_ratio": float(median(ratios)),
        "slower_fraction": sum(ratio > 1.0 for ratio in ratios) / len(ratios),
        "ci_low": _gpu_quantile(bootstrap_medians, 0.05),
        "ci_high": _gpu_quantile(bootstrap_medians, 0.95),
    }


def _gpu_decide_regression(summary, quality_passed, threshold, minimum_pairs):
    boundary = 1.0 + threshold
    if not quality_passed:
        decision, reason = "reject", "quality_guard_failed"
    elif summary["pair_count"] < minimum_pairs:
        decision, reason = "tune", "insufficient_pairs"
    elif summary["ci_low"] > boundary:
        decision, reason = "reject", "latency_regression"
    elif summary["ci_high"] <= boundary:
        decision, reason = "accept", "no_confirmed_regression"
    else:
        decision, reason = "tune", "interval_crosses_threshold"
    return {"decision": decision, "reason": reason, "regression_boundary": boundary}

if RUN_MODE not in {"dry_run", "real_gpu"}:
    raise ValueError("RUN_MODE 只能为 dry_run 或 real_gpu")
for name, value in {"HIDDEN_SIZE": HIDDEN_SIZE, "WARMUP_STEPS": WARMUP_STEPS,
                    "PAIRED_TRIALS": PAIRED_TRIALS, "MINIMUM_PAIRS": MINIMUM_PAIRS,
                    "BOOTSTRAP_SAMPLES": BOOTSTRAP_SAMPLES}.items():
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} 必须为正整数")
if not TOKEN_COUNTS or any(not isinstance(value, int) or isinstance(value, bool) or value <= 0
                           for value in TOKEN_COUNTS) or len(set(TOKEN_COUNTS)) != len(TOKEN_COUNTS):
    raise ValueError("Token 负载必须为不重复的正整数")
if isinstance(REGRESSION_THRESHOLD, bool) or not isinstance(REGRESSION_THRESHOLD, (int, float)) or not isfinite(REGRESSION_THRESHOLD) or REGRESSION_THRESHOLD < 0:
    raise ValueError("允许回归量必须有限且非负")

if RUN_MODE == "real_gpu":
    import torch
    from tools.project_runtime import resolve_project_root, save_json_record_once

    if not RUN_LABEL or RUN_LABEL == "default" or Path(RUN_LABEL).name != RUN_LABEL:
        raise ValueError("正式运行需要不含目录分隔符的唯一 RUN_LABEL")
    project_root = resolve_project_root()
    result_dir = project_root / RESULT_RELATIVE_DIR
    result_path = result_dir / f"{WORKLOAD_ID}_{RUN_LABEL}.json"
    if result_path.exists():
        raise FileExistsError("同标签结果已存在：读取已有结果，或更换 RUN_LABEL")
    subprocess.run([sys.executable, str(project_root / "tools/environment_preflight.py"),
                    "--profile", ENVIRONMENT_PROFILE], check=True)
    if not torch.cuda.is_available():
        raise RuntimeError("PERF-REGRESSION 真实实验需要 CUDA GPU")

    class TinyMLP(torch.nn.Module):
        def __init__(self, hidden_size):
            super().__init__()
            self.up = torch.nn.Linear(hidden_size, hidden_size * 2, bias=False)
            self.down = torch.nn.Linear(hidden_size * 2, hidden_size, bias=False)

        def forward(self, inputs):
            return self.down(torch.nn.functional.silu(self.up(inputs)))

    def measure_steady(function, inputs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.no_grad():
            output = function(inputs)
        end.record()
        end.synchronize()
        return float(start.elapsed_time(end)), output

    def measure_first_execution(function, inputs):
        torch.cuda.synchronize()
        started_at = perf_counter()
        with torch.no_grad():
            output = function(inputs)
        torch.cuda.synchronize()
        return (perf_counter() - started_at) * 1000.0, output

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    device = torch.device("cuda")
    eager = TinyMLP(HIDDEN_SIZE).to(device).eval()
    load_results = []
    for token_count in TOKEN_COUNTS:
        inputs = torch.randn(token_count, HIDDEN_SIZE, device=device)
        pairs = []
        load_failure = None
        quality_passed = False
        first_execution = None
        phase = "first_execution"
        attempted_trial_id = None
        try:
            candidate = torch.compile(eager, dynamic=False)
            eager_first_ms, eager_first_output = measure_first_execution(eager, inputs)
            candidate_first_ms, candidate_first_output = measure_first_execution(candidate, inputs)
            first_execution = {
                "eager_ms": eager_first_ms,
                "compile_ms": candidate_first_ms,
                "compile_to_eager_ratio": candidate_first_ms / eager_first_ms,
            }
            quality_passed = bool(torch.allclose(eager_first_output, candidate_first_output, atol=1e-3, rtol=1e-3))
            phase = "warmup"
            for _ in range(WARMUP_STEPS):
                measure_steady(eager, inputs)
                measure_steady(candidate, inputs)
            phase = "steady_pairs"
            for trial_id in range(PAIRED_TRIALS):
                attempted_trial_id = trial_id
                first, second = (eager, candidate) if trial_id % 2 == 0 else (candidate, eager)
                first_ms, _ = measure_steady(first, inputs)
                second_ms, _ = measure_steady(second, inputs)
                eager_ms, candidate_ms = (first_ms, second_ms) if trial_id % 2 == 0 else (second_ms, first_ms)
                pairs.append({"trial_id": trial_id, "baseline_ms": eager_ms, "candidate_ms": candidate_ms})
        except Exception as error:
            load_failure = {"type": type(error).__name__, "message": str(error),
                            "phase": phase, "trial_id": attempted_trial_id}
        summary = _gpu_summarize_paired_ratios(pairs, BOOTSTRAP_SAMPLES, SEED + token_count) if pairs else None
        if load_failure:
            load_decision = {"decision": "reject", "reason": "candidate_execution_failed"}
        elif len(pairs) != PAIRED_TRIALS:
            load_decision = {"decision": "tune", "reason": "incomplete_pairs"}
        else:
            load_decision = _gpu_decide_regression(summary, quality_passed, REGRESSION_THRESHOLD, MINIMUM_PAIRS)
        load_results.append({
            "token_count": token_count,
            "first_execution": first_execution,
            "quality": {"outputs_allclose": quality_passed},
            "summary": summary,
            "paired_runs": pairs,
            "planned_pairs": PAIRED_TRIALS,
            "completed_pairs": len(pairs),
            "failure": load_failure,
            "decision": load_decision,
        })

    result_dir.mkdir(parents=True, exist_ok=True)
    decisions = [item["decision"]["decision"] for item in load_results]
    if any(decision == "reject" for decision in decisions):
        overall_decision = {"decision": "reject", "reason": "one_or_more_loads_rejected"}
    elif any(decision == "tune" for decision in decisions):
        overall_decision = {"decision": "tune", "reason": "one_or_more_loads_inconclusive"}
    else:
        overall_decision = {"decision": "accept", "reason": "no_confirmed_regression_across_loads"}
    failures = [{"token_count": item["token_count"], **item["failure"]} for item in load_results if item["failure"]]
    record = {
        "schema_version": "performance-regression-mechanism/v4",
        "profile_id": ENVIRONMENT_PROFILE,
        "semantic_id": SEMANTIC_ID,
        "run_label": RUN_LABEL,
        "framework": {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda},
        "hardware": {"device": torch.cuda.get_device_name(0), "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory},
        "workload": {
            "id": WORKLOAD_ID,
            "version": WORKLOAD_VERSION,
            "token_counts": TOKEN_COUNTS,
            "hidden_size": HIDDEN_SIZE,
            "warmup_steps": WARMUP_STEPS,
            "paired_trials": PAIRED_TRIALS,
            "minimum_pairs": MINIMUM_PAIRS,
            "regression_threshold": REGRESSION_THRESHOLD,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
            "seed": SEED,
        },
        "metrics": {"load_matrix": load_results},
        "failure": failures or None,
        "evidence_level": "local_mechanism_benchmark",
        "decision": overall_decision,
    }
    save_json_record_once(result_path, record)
else:
    print("⏭️ RUN_MODE=dry_run；未执行 GPU 配对复测。")
```

### 5.3 Read the results

Read the result with an existing `RUN_LABEL` and inspect the workload version, the per-workload decisions, and the paired records.

```python
from pathlib import Path
import json
from tools.project_runtime import resolve_project_root

result_path = resolve_project_root() / RESULT_RELATIVE_DIR / f"{WORKLOAD_ID}_{RUN_LABEL}.json"
if not result_path.is_file():
    if RUN_MODE == "real_gpu":
        raise FileNotFoundError(f"未找到结果：{result_path}")
    regression_record = {"status": "not_run", "result_path": str(result_path)}
    print(regression_record)
else:
    regression_record = json.loads(result_path.read_text(encoding="utf-8"))
    print(json.dumps({key: regression_record.get(key) for key in (
        "schema_version", "run_label", "framework", "hardware", "workload",
        "failure", "evidence_level", "decision",
    )}, ensure_ascii=False, indent=2))
    for load in regression_record.get("metrics", {}).get("load_matrix", []):
        print("Token 负载：", load["token_count"])
        print(json.dumps({key: load.get(key) for key in (
            "first_execution", "quality", "summary", "planned_pairs", "completed_pairs", "failure", "decision",
        )}, ensure_ascii=False, indent=2))
        print("轮次 | 基线 ms | 候选 ms | 候选/基线")
        for pair in load.get("paired_runs", []):
            print(pair["trial_id"], pair["baseline_ms"], pair["candidate_ms"],
                  pair["candidate_ms"] / pair["baseline_ms"])
```

### 5.4 Interpret the paired results

The current registration is [rtx5070ti_regression_v3](../../benchmarks/results/perf_regression/perf-paired-regression_rtx5070ti_regression_v3.json), with workload version v4. In the RTX 5070 Ti measurement, all three tiers pass the output-consistency check and have no execution failures. The compiled candidate achieves no steady-state speedup under any workload; as the token count increases, the latency gap gradually narrows from a clear regression.

| Observation | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Correctness and execution | `failure`, `quality.outputs_allclose` | The first output of all three tiers is `allclose=true`; 30 pairs each, with no failures | The current difference can enter the performance judgment and is not explained by a correctness failure |
| First-call cost | `first_execution.eager_ms`, `compile_ms`, and the ratio | 1 Token: 7.27 / 404.44 ms; 32 Token: 0.46 / 29.00 ms; 256 Token: 1.11 / 245.67 ms | The first call of the candidate includes compilation preparation and is affected by shape and cache, so it is not mixed into the steady-state distribution |
| Steady-state regression | `summary.median_ratio` and the 90% Bootstrap interval | 1 Token: 1.089, interval [1.082, 1.100]; 32 Token: 1.055, [1.050, 1.063]; 256 Token: 1.017, [1.014, 1.020] | 1 Token confirms a regression above 5%; 32 Token crosses the gate; 256 Token does not cross the gate but is still slightly slower |
| Applicable boundary | The per-workload decisions of the three tiers and the overall decision | `reject / tune / accept`; the overall decision is `reject` | `accept` only means that exceeding the regression threshold was not confirmed; none of the three tiers proves a compilation speedup, so the `accept` of 256 Token cannot be described as a performance gain |
## Related Reading

When applying the pairing method to training and serving comparisons, continue to check the respective workloads and quality constraints.

- [Performance Analysis · Regression, Noise, and Thresholds](../topic_discussion/performance_analysis/06_benchmark_design_and_regression_validation.md)
- [Part 02 · 66 Inference Performance Comparison](./66_Inference_Performance_Comparison.md): Apply the comparison method under serving workloads.
- [Part 02 · 73 Training Performance Analysis](./73_Training_Performance_Analysis.md): Apply timing and quality constraints to the training path.