# PERF-COMPOSITION. Strategy Interaction and Bottleneck Shift | 策略相互作用与瓶颈转移

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `strategy composition` `dependency conflicts` `marginal benefit` | **Audience:** performance optimization learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PERF-COMPOSITION_Strategy_Interaction_and_Bottleneck_Shift.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

CPU prefetching and asynchronous H2D copies can each reduce waiting; when enabled together, they may also contend for bandwidth and buffer space. Compare the baseline, the two single items, and the combined plan to confirm whether the combination is better than the single item that has passed the quality check.

Check the composition conditions along the candidate dependencies, then measure the single items and the combination under the same workload, and decide whether to keep the combination or roll back.

**Keywords:** candidate dependencies, composition comparison, marginal benefit, eligible fallback, re-attribution

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercise:** use [BASE-CPU](../guide.md#base-cpu) to run [the Step 4 problem and tests](#mechanism-practice).
- **GPU experiment:** read [Step 5](#gpu-experiment); the environment and fixed workload are in 5.1.
## Prerequisite Reading

First look at how a single optimization reduces resources or waiting, then at the dependencies and competition when they are combined.

- [Part 02 · PERF-CANDIDATE](./PERF-CANDIDATE_Constraint_to_Candidate_and_Cost_Transfer.md): understand the effect of a single item, the reduction, and the added cost.
- [Part 02 · PERF-REGRESSION](./PERF-REGRESSION_Paired_Benchmark_and_Regression_Thresholds.md): understand paired re-measurement and performance regression thresholds.
- [Part 02 · PERF-TRACE](./PERF-TRACE_Trace_Dependencies_and_Critical_Path.md): relocate the critical path after composition.
## Step 1: Which dependencies and conflicts change the composition result

The ordering of candidates comes from actual artifacts and execution dependencies. For example, a format conversion must complete before a downstream compute kernel can consume the corresponding layout; when two configurations impose incompatible requirements on the same layout, they cannot be combined directly. Shared resources, by contrast, may only introduce contention and need measurement; they cannot all be listed as conflicts that forbid coexistence.

| Relation | How to identify | How to handle |
| --- | --- | --- |
| Prerequisite dependency | Downstream needs a format, state, or capability produced upstream | The dependency runs first; a missing or circular dependency is rejected |
| Explicit incompatibility | Two configurations require mutually exclusive states of the same object | If either side declares incompatibility, reject the combination |
| Resource competition | Simultaneous use of bandwidth, compute resources, or temporary space | Keep the legal combination and measure contention and peak |
| Order sensitivity | The order changes the final layout, precision, or execution path | Write the order into the experiment configuration; compare the reverse order only when there is a real semantic difference |

![Pre-composition checks and re-measurement against the same baseline](../public/02_PyTorch_Algorithms/perf_composition_flow.svg)
## Step 2: How to compute the added benefit of the combination relative to the best single item

Let the baseline latency under the same workload be $T_0$, the single-item latencies be $T_A,T_B$, and the measured combined latency be $T_{AB}$. A single item used for rollback must first pass the correctness, quality, and resource checks; among them, choose the one faster than the baseline and record its lowest latency as $T_*$. The reduction ratio of the combination relative to the baseline $g_0$ and the marginal reduction ratio relative to the best eligible single item $g_*$ are:

$$
g_0=\frac{T_0-T_{AB}}{T_0},\qquad
g_*=\frac{T_*-T_{AB}}{T_*}.
$$

The two ratios have different denominators and cannot be mixed; nor can the reduction ratios of the two single items be added directly. If there is no eligible single item faster than the baseline, use the baseline as the rollback reference and compare the benefit of the combination against the baseline. `measured_margins` in the code computes only the numerical relation among the input single items; the decision function is responsible for screening the eligible fallback.

| Comparison | Question answered | What must be kept |
| --- | --- | --- |
| Baseline and each single item | Whether the change can take effect independently and meet the conditions | Single-item correctness and quality status, time, and resources |
| Best eligible single item and the combination | Whether the added complexity of the combination buys an added benefit | Raw samples under the same load, marginal ratios, and thresholds |
| Baseline and the combination | Whether the whole is better than the starting point | The complete time and failures, not just a local stage |
| Combination and rollback reference | Which plan can be restored after a failure | The eligible single item and its configuration; the baseline when there is none |
## Step 3: How to re-judge the next step after the combination takes effect

A rising stage time share may merely mean that other stages became shorter, and does not mean that this stage itself became slower. Even if a stage is the longest, resource contention, concurrent dependencies, and queuing still change its impact on completion time; confirming a new bottleneck requires a timeline or a controlled change, not merely a comparison of two service times.

The constructed serial-stage example below shows two points: after computation becomes shorter, data movement may become the longest stage; after data movement is further reduced, the share of fixed waiting rises again. This is only a clue for the next round of measurement. The CPU exercise decides rollback based on the provided eligibility status and measured latency, and does not automatically infer the bottleneck.

| Comparison result | Current action | Next verification |
| --- | --- | --- |
| The combination passes the conditions, is better than the eligible reference, and the added benefit reaches the threshold | Keep the combination and save the rollback plan | Use a dependency timeline to check where the benefit comes from |
| The combination is better than the baseline but the added benefit is insufficient | Use the eligible single item; restore the baseline if there is none | Check extra scheduling, contention, and maintenance cost |
| The combination fails the quality or resource conditions | Roll back to the eligible and faster single item, otherwise the baseline | Cannot roll back to a plan that is merely fastest but ineligible |
| The combination equals the reference or is slower than the baseline | Do not add the composition complexity | Re-verify whether the candidate still takes effect |

![How the longest stage and its share change after a stage becomes shorter](../public/02_PyTorch_Algorithms/perf_composition_bottleneck_shift.svg)
<a id="mechanism-practice"></a>

## Step 4: Implement dependency checking, composition margin, and eligible fallback

The problem receives candidate specifications, an order, measured metrics where lower is better, and the check status of each single item. First validate the order, then compute the composition margin, and finally select the fallback reference from the single items that pass the checks and are faster than the baseline. Use the baseline when there is no eligible single item; when the combination equals the reference, do not keep the combination even if the minimum marginal threshold is zero.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Validate the composition order<br>`validate_order` | Check prerequisite dependencies, bidirectional conflicts, and duplicates | Candidates and references are defined; a one-sided declared conflict is also effective | Legal order, inversion, cycles, duplicates, and the two conflict orders |
| TODO 2: Compute the measured margin<br>`measured_margins` | Select the lowest single-item value and compute the reduction ratios under the two denominators | Measurements are finite and positive; the result comes from the measured combination value | A non-additive example, a tie for best, and illegal measurements |
| TODO 3: Choose to keep or roll back<br>`decide_composition` | Screen the eligible reference and compare quality and added benefit | The fallback item must be eligible and faster; use the baseline when there is no eligible item | An ineligible fastest item, combination failure, equal benefit, and the three actions |

```python
import math
from collections.abc import Sequence
```


```python
def validate_order(order: Sequence[str], specs: dict[str, dict[str, set[str]]]) -> list[str]:
    """Check explicit dependencies and mutual-exclusion declarations; do not treat ordinary resource competition as forbidden coexistence."""
    if isinstance(order, (str, bytes)):
        raise ValueError("组合顺序必须为候选序列")
    for name, spec in specs.items():
        for field in ("requires", "conflicts"):
            refs = spec.get(field, set())
            if not isinstance(refs, (set, list, tuple)) or any(not isinstance(ref, str) for ref in refs):
                raise ValueError("依赖和冲突必须为候选名称集合")
            if set(refs) - set(specs) or name in refs:
                raise ValueError("存在未知引用或自身依赖／冲突")
    # TODO 1: Validate the composition order
    # seen = ???
    # validated = ???
    raise NotImplementedError("TODO 1：请验证组合顺序")
    for name in order:
        if name not in specs or name in seen:
            raise ValueError("候选未知或重复")
        # requires = ???
        # conflicts = ???
        # reverse_conflicts = ???
        if not requires <= seen:
            raise ValueError(f"候选 {name} 的依赖尚未满足")
        if conflicts & seen or reverse_conflicts:
            raise ValueError(f"候选 {name} 与已有候选冲突")
        seen.add(name)
        validated.append(name)
    return validated


def measured_margins(baseline: float, singles: dict[str, float], combined: float) -> dict[str, object]:
    """Compute the measured margin of the same lower-is-better metric; does not judge single-item quality."""
    if not singles or any(not isinstance(name, str) or not name for name in singles):
        raise ValueError("至少提供一个具名单项")
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) or v <= 0 for v in (baseline, combined, *singles.values())):
        raise ValueError("测量值必须有限为正")
    # TODO 2: Compute the measured margin
    # best_single_name = ???
    # best_single_value = ???
    # gain_vs_baseline = ???
    # gain_vs_best_single = ???
    raise NotImplementedError("TODO 2：请计算实测边际")
    return {"best_single": best_single_name, "gain_vs_baseline": gain_vs_baseline,
            "gain_vs_best_single": gain_vs_best_single}


def decide_composition(baseline, singles, combined, guardrails_passed, minimum_marginal_gain, *,
                       single_guardrails: dict[str, bool]):
    """Select the fallback only from eligible and faster single items; use the baseline when the set is empty."""
    measured_margins(baseline, singles, combined)
    if type(guardrails_passed) is not bool:
        raise ValueError("组合检查状态必须为布尔值")
    if set(single_guardrails) != set(singles) or any(type(v) is not bool for v in single_guardrails.values()):
        raise ValueError("每个单项必须明确提供检查状态")
    if isinstance(minimum_marginal_gain, bool) or not isinstance(minimum_marginal_gain, (int, float)) or not math.isfinite(minimum_marginal_gain) or not 0 <= minimum_marginal_gain < 1:
        raise ValueError("最低边际下降比例必须在 [0,1) 内")
    # TODO 3: Choose to keep or roll back
    # eligible = ???
    # best_single = ???
    # reference_value = ???
    # reference_name = ???
    # gain_vs_baseline = ???
    # gain_vs_reference = ???
    # combination_passed = ???
    # worthwhile = ???
    raise NotImplementedError("TODO 3：请选择合格回退")
    if combination_passed and worthwhile:
        decision = "keep_combination"
    else:
        decision = "keep_single" if best_single else "rollback_baseline"
    return {"best_single": best_single, "reference": reference_name,
            "gain_vs_baseline": gain_vs_baseline, "gain_vs_reference": gain_vs_reference,
            "decision": decision, "rollback_to": reference_name}
```

## Tests

The tests check composition dependencies, the two benefit denominators, and that ineligible single items cannot become rollback targets.

```python
def _specs():
    return {"format": {"requires": set(), "conflicts": set()},
            "kernel": {"requires": {"format"}, "conflicts": {"eager_only"}},
            "eager_only": {"requires": set(), "conflicts": set()}}


def _expect_composition_error(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError("非法组合未被拒绝")


def test_order_and_asymmetric_conflicts():
    assert validate_order(["format", "kernel"], _specs()) == ["format", "kernel"]
    for order in (["kernel", "format"], ["format", "kernel", "eager_only"],
                  ["eager_only", "format", "kernel"], ["format", "format"], ["unknown"]):
        _expect_composition_error(validate_order, order, _specs())


def test_missing_references_and_cycles():
    _expect_composition_error(validate_order, ["a"], {"a": {"requires": {"missing"}}})
    _expect_composition_error(validate_order, ["a"], {"a": {"requires": {"a"}}})
    _expect_composition_error(validate_order, ["a", "b"],
                              {"a": {"requires": {"b"}}, "b": {"requires": {"a"}}})
    _expect_composition_error(validate_order, "format", _specs())


def test_measured_margins_and_ties():
    margins = measured_margins(100, {"a": 80, "b": 85}, 76)
    assert margins["best_single"] == "a"
    assert math.isclose(margins["gain_vs_baseline"], 0.24)
    assert math.isclose(margins["gain_vs_best_single"], 0.05)
    assert measured_margins(100, {"b": 80, "a": 80}, 76)["best_single"] == "a"


def test_nonfinite_measurements():
    for bad in (0, -1, True, float("nan"), float("inf")):
        _expect_composition_error(measured_margins, bad, {"a": 80}, 72)
        _expect_composition_error(measured_margins, 100, {"a": bad}, 72)
        _expect_composition_error(measured_margins, 100, {"a": 80}, bad)
    _expect_composition_error(measured_margins, 100, {}, 72)


def test_three_decisions():
    singles, guards = {"a": 80, "b": 85}, {"a": True, "b": True}
    assert decide_composition(100, singles, 72, True, .05, single_guardrails=guards)["decision"] == "keep_combination"
    assert decide_composition(100, singles, 79, True, .05, single_guardrails=guards)["decision"] == "keep_single"
    failed = decide_composition(100, singles, 72, False, .05, single_guardrails=guards)
    assert failed["decision"] == "keep_single" and failed["rollback_to"] == "a"
    assert decide_composition(100, {"a": 105}, 110, False, .05,
                              single_guardrails={"a": True})["decision"] == "rollback_baseline"


def test_ineligible_fastest_single():
    singles, guards = {"fast_bad": 50, "safe": 80}, {"fast_bad": False, "safe": True}
    report = decide_composition(100, singles, 70, False, .03, single_guardrails=guards)
    assert report["rollback_to"] == "safe" and report["decision"] == "keep_single"
    none = decide_composition(100, singles, 70, False, .03,
                              single_guardrails={"fast_bad": False, "safe": False})
    assert none["best_single"] is None and none["rollback_to"] == "baseline"
    assert none["decision"] == "rollback_baseline"
    recovered = decide_composition(100, singles, 70, True, .03,
                                   single_guardrails={"fast_bad": False, "safe": False})
    assert recovered["decision"] == "keep_combination" and recovered["reference"] == "baseline"


def test_marginal_equalities():
    args = dict(single_guardrails={"a": True})
    assert decide_composition(100, {"a": 80}, 76, True, .05, **args)["decision"] == "keep_combination"
    assert decide_composition(100, {"a": 80}, 80, True, 0, **args)["decision"] == "keep_single"
    assert decide_composition(100, {"a": 80}, 100, True, 0, **args)["decision"] == "keep_single"


def test_guardrail_and_threshold_inputs():
    for bad in (-.1, 1, True, float("nan"), float("inf")):
        _expect_composition_error(decide_composition, 100, {"a": 80}, 72, True, bad,
                                  single_guardrails={"a": True})
    for guards in ({}, {"a": 1}, {"a": True, "b": True}):
        _expect_composition_error(decide_composition, 100, {"a": 80}, 72, True, .03,
                                  single_guardrails=guards)


for test in (test_order_and_asymmetric_conflicts, test_missing_references_and_cycles,
             test_measured_margins_and_ties, test_nonfinite_measurements, test_three_decisions,
             test_ineligible_fastest_single, test_marginal_equalities, test_guardrail_and_threshold_inputs):
    test()
print("✅ 组合依赖、实测边际与合格回退测试通过")
```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code and pass the tests yourself first.<br>
> If you get stuck without any ideas, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Analysis

### Code


```python
def validate_order(order: Sequence[str], specs: dict[str, dict[str, set[str]]]) -> list[str]:
    """Check explicit dependencies and mutual-exclusion declarations; do not treat ordinary resource competition as forbidden coexistence."""
    if isinstance(order, (str, bytes)):
        raise ValueError("组合顺序必须为候选序列")
    for name, spec in specs.items():
        for field in ("requires", "conflicts"):
            refs = spec.get(field, set())
            if not isinstance(refs, (set, list, tuple)) or any(not isinstance(ref, str) for ref in refs):
                raise ValueError("依赖和冲突必须为候选名称集合")
            if set(refs) - set(specs) or name in refs:
                raise ValueError("存在未知引用或自身依赖／冲突")
    # TODO 1: Validate the composition order
    seen, validated = set(), []
    for name in order:
        if name not in specs or name in seen:
            raise ValueError("候选未知或重复")
        requires = set(specs[name].get("requires", set()))
        conflicts = set(specs[name].get("conflicts", set()))
        reverse_conflicts = {prior for prior in seen if name in specs[prior].get("conflicts", set())}
        if not requires <= seen:
            raise ValueError(f"候选 {name} 的依赖尚未满足")
        if conflicts & seen or reverse_conflicts:
            raise ValueError(f"候选 {name} 与已有候选冲突")
        seen.add(name)
        validated.append(name)
    return validated


def measured_margins(baseline: float, singles: dict[str, float], combined: float) -> dict[str, object]:
    """Compute the measured margin of the same lower-is-better metric; does not judge single-item quality."""
    if not singles or any(not isinstance(name, str) or not name for name in singles):
        raise ValueError("至少提供一个具名单项")
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) or v <= 0 for v in (baseline, combined, *singles.values())):
        raise ValueError("测量值必须有限为正")
    # TODO 2: Compute the measured margin
    best_single_name = min(singles, key=lambda name: (singles[name], name))
    best_single_value = singles[best_single_name]
    gain_vs_baseline = (baseline - combined) / baseline
    gain_vs_best_single = (best_single_value - combined) / best_single_value
    return {"best_single": best_single_name, "gain_vs_baseline": gain_vs_baseline,
            "gain_vs_best_single": gain_vs_best_single}


def decide_composition(baseline, singles, combined, guardrails_passed, minimum_marginal_gain, *,
                       single_guardrails: dict[str, bool]):
    """Select the fallback only from eligible and faster single items; use the baseline when the set is empty."""
    measured_margins(baseline, singles, combined)
    if type(guardrails_passed) is not bool:
        raise ValueError("组合检查状态必须为布尔值")
    if set(single_guardrails) != set(singles) or any(type(v) is not bool for v in single_guardrails.values()):
        raise ValueError("每个单项必须明确提供检查状态")
    if isinstance(minimum_marginal_gain, bool) or not isinstance(minimum_marginal_gain, (int, float)) or not math.isfinite(minimum_marginal_gain) or not 0 <= minimum_marginal_gain < 1:
        raise ValueError("最低边际下降比例必须在 [0,1) 内")
    # TODO 3: Choose to keep or roll back
    eligible = {name: value for name, value in singles.items()
                if single_guardrails[name] and value < baseline}
    best_single = min(eligible, key=lambda name: (eligible[name], name)) if eligible else None
    reference_value = eligible[best_single] if best_single else baseline
    reference_name = best_single if best_single else "baseline"
    gain_vs_baseline = (baseline - combined) / baseline
    gain_vs_reference = (reference_value - combined) / reference_value
    combination_passed = guardrails_passed and gain_vs_baseline > 0
    worthwhile = gain_vs_reference > 0 and gain_vs_reference >= minimum_marginal_gain
    if combination_passed and worthwhile:
        decision = "keep_combination"
    else:
        decision = "keep_single" if best_single else "rollback_baseline"
    return {"best_single": best_single, "reference": reference_name,
            "gain_vs_baseline": gain_vs_baseline, "gain_vs_reference": gain_vs_reference,
            "decision": decision, "rollback_to": reference_name}
```

### Analysis

#### TODO 1: Validate the composition order

- Before a candidate is added, its dependencies must already have appeared; a mutual-exclusion relation declared by either side must be checked, and one cannot rely on both configurations registering it redundantly.
- The reference implementation keeps the order and accumulates the selected items; the tests cover dependency inversion, cycles, unknown references, and the two orders of a one-sided conflict.

#### TODO 2: Compute the measured margin

- The benefit over the baseline and the margin over the best single item use different denominators; the combination result cannot be obtained by adding the single-item benefits.
- The reference implementation selects the lowest single item by measured value and, on a tie, makes a stable choice by name; the known-value tests check the two ratios, and the non-finite-value tests block invalid input.

#### TODO 3: Choose to keep or roll back

- The fastest single item may be ineligible; screen the check status and the baseline benefit first, then choose the fallback reference; the empty set uses the baseline.
- The reference implementation requires the combination to have a strictly positive benefit and to reach the threshold; the tests use an ineligible but fastest single item to check safe rollback, and verify that equality with the threshold may keep the combination while equality with the reference does not add composition complexity.
<a id="gpu-experiment"></a>

## Step 5: GPU mechanism experiment — compare the added benefit of single items and the combination

Measure the FP32 serial baseline, BF16 serial, FP32 double buffering, and BF16 double buffering in the same run, and compute the time reduction of the combination relative to the baseline and to the eligible reference separately. The same random seed and shapes guarantee same-source data; after low-precision conversion the values are not bit-identical to FP32.

| Learning question | Already confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Is the combination worth keeping, and which plan to restore on failure? | Order and conflicts, measured margin, and eligible fallback | Times of the four paths under the same load, independent forward similarity, and stage service amounts; does not directly confirm a new bottleneck or the element-wise correctness of the double-buffering pipeline |

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

This experiment uses `PERF-CUDA-MECHANISM`; for the first run, create and preflight the environment according to the [topic Quickstart](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart), and register the results in the [experiment asset table](../topic_discussion/performance_optimization/experiment_assets.md). The data is synthetic and local, with no external model or data download.

| Configuration layer | Fixed setting in this section | Modification rule |
| --- | --- | --- |
| Workload | SwiGLU MLP, hidden size 2048, intermediate size 5504, 8 batches each time, 32/256 tokens | Uses the same construction method as the candidate page; the combination is compared within this four-path matrix, not by concatenating two measurements |
| Execution protocol | 12 rotating warmup rounds, 24 rounds rotating the four paths | The reverse combination order is not currently compared, and there is no backward pass; the timing path does not explicitly disable autograd |
| Composition gate | Independent forward cosine similarity at least 0.999; latency reduction relative to the eligible reference at least 3%; P95 ratio no more than 1.05 | The reduction ratio is not a speedup; the combination must be strictly faster than the reference |
| Rollback reference | A single item whose similarity passes, whose P95 does not exceed the baseline limit, and whose median is lower | Called eligible only within these checked conditions; cannot replace complete task quality and resource admission; use the baseline when there is no eligible item |
| Numerical scope | The shared runtime compares output cosine similarity on the independent forward path, and stores the pipeline cumulative checksum separately | Element-wise verification of double buffering has not been performed directly; do not expand similarity into complete-path correctness |
| Resources and re-attribution | Peak when the whole candidate group resides together; independent H2D/compute service times | The shared peak is not used for independent capacity comparison; the longest service time does not mean a confirmed bottleneck |
| Result version | The timing workload remains v2; the newly saved schema v2 registers the eligible fallback check | Historical schema v1 records remain as they are; the new decision branch has not yet been executed on GPU, and uses CPU tests and historical samples for review |

```python
RUN_MODE = "dry_run"  # Default is dry_run; set to real_gpu to run the real composition matrix.
RUN_LABEL = "default"  # New experiments use a unique label; when reading historical results, fill in an existing label.
PROFILE_ID = "PERF-CUDA-MECHANISM"  # Default performance mechanism environment.
SEMANTIC_ID = "PERF-COMPOSITION"  # Stable mechanism ID.
WORKLOAD_ID = "perf-decoder-mlp-composition-matrix"  # Stable workload ID.
WORKLOAD_VERSION = "v2"  # v2 uses a rotating order per round to reduce the order bias of the four paths.
GPU_CONFIG = {
    "hidden_size": 2048,          # Default 2048; kept consistent with the candidate page.
    "intermediate_size": 5504,   # Default 5504; kept consistent with the candidate page.
    "token_counts": [32, 256],   # Default two token loads; compare the marginal benefit per load.
    "pipeline_batches": 8,       # Default 8; provides a stable overlap window.
    "warmup_steps": 12,          # Default 12; the four paths rotate for warmup and are not counted in statistics.
    "repeat_steps": 24,          # Default 24; rotate the path order each round and compute the median and P95.
    "minimum_marginal_gain": 0.03, # Default 3%; the minimum marginal benefit of the combination relative to the best single item.
    "minimum_cosine": 0.999,     # Default 0.999; the combination output quality gate.
    "maximum_p95_ratio": 1.05,   # Default 1.05; the combination P95 may regress by at most 5% relative to the best single item.
    "seed": 42,                  # Default 42; fixed weights and inputs.
}
RESULTS_RELATIVE_DIR = "benchmarks/results/perf_composition"
```

### 5.2 Execute and save JSON

After the preflight passes, execute the four-path matrix. Before saving, check each single item in turn for similarity, tail latency, and baseline benefit, then choose the rollback reference; the default `dry_run` does not import the GPU runtime and does not overwrite existing results. The shared timing implementation remains unchanged.

```python
from pathlib import Path
import json
import math
import platform
import subprocess
import sys

if RUN_MODE not in {"dry_run", "real_gpu"}:
    raise ValueError("RUN_MODE 只能为 dry_run 或 real_gpu")
for key in ("hidden_size", "intermediate_size", "pipeline_batches", "warmup_steps", "repeat_steps"):
    value = GPU_CONFIG[key]
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{key} 必须为正整数")
tokens = GPU_CONFIG["token_counts"]
if not tokens or any(not isinstance(v, int) or isinstance(v, bool) or v <= 0 for v in tokens) or len(set(tokens)) != len(tokens):
    raise ValueError("Token 负载必须为不重复的正整数")
for key in ("minimum_marginal_gain", "minimum_cosine", "maximum_p95_ratio"):
    value = GPU_CONFIG[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{key} 必须为有限数值")
if not 0 <= GPU_CONFIG["minimum_marginal_gain"] < 1 or not -1 <= GPU_CONFIG["minimum_cosine"] <= 1 or GPU_CONFIG["maximum_p95_ratio"] <= 0:
    raise ValueError("组合判断门槛范围非法")

if RUN_MODE == "real_gpu":
    import torch
    from tools.performance_optimization_runtime import run_candidate_composition_matrix
    from tools.project_runtime import resolve_project_root, save_json_record_once

    if not RUN_LABEL or RUN_LABEL == "default" or Path(RUN_LABEL).name != RUN_LABEL:
        raise ValueError("正式运行需要不含目录分隔符的唯一 RUN_LABEL")
    project_root = resolve_project_root()
    RESULTS_DIR = project_root / RESULTS_RELATIVE_DIR
    result_path = RESULTS_DIR / f"{SEMANTIC_ID.lower()}_{RUN_LABEL}.json"
    if result_path.exists():
        raise FileExistsError("同标签结果已存在：读取已有结果，或更换 RUN_LABEL")
    subprocess.run([sys.executable, str(project_root / "tools/environment_preflight.py"),
                    "--profile", PROFILE_ID], check=True)
    matrix = run_candidate_composition_matrix(
        hidden_size=GPU_CONFIG["hidden_size"], intermediate_size=GPU_CONFIG["intermediate_size"],
        token_counts=GPU_CONFIG["token_counts"], pipeline_batches=GPU_CONFIG["pipeline_batches"],
        warmup_steps=GPU_CONFIG["warmup_steps"], repeat_steps=GPU_CONFIG["repeat_steps"],
        seed=GPU_CONFIG["seed"],
        variants=["baseline_fp32_serial", "bf16_serial", "fp32_overlap", "bf16_overlap"],
    )
    if matrix.get("protocol", {}).get("measurement_order") != "rotating_order_within_each_round":
        raise RuntimeError("当前内核仍缓存旧版性能运行时；请重启内核后从 5.1 开始重新运行。")
    loads = {name: {item["token_count"]: item for item in data["loads"]} for name, data in matrix["variants"].items()}
    comparisons = []
    for token_count in GPU_CONFIG["token_counts"]:
        base = loads["baseline_fp32_serial"][token_count]
        singles = {name: loads[name][token_count] for name in ("bf16_serial", "fp32_overlap")}
        combo = loads["bf16_overlap"][token_count]
        base_value = base["latency"]["median_ms"]
        combo_value = combo["latency"]["median_ms"]
        single_checks = {
            name: {
                "quality_passed": item["cosine_vs_fp32"] >= GPU_CONFIG["minimum_cosine"],
                "tail_passed": item["latency"]["p95_ms"] / base["latency"]["p95_ms"] <= GPU_CONFIG["maximum_p95_ratio"],
                "faster_than_baseline": item["latency"]["median_ms"] < base_value,
            } for name, item in singles.items()
        }
        eligible = {name: item for name, item in singles.items() if all(single_checks[name].values())}
        best_single = min(eligible, key=lambda name: (eligible[name]["latency"]["median_ms"], name)) if eligible else None
        reference = eligible[best_single] if best_single else base
        reference_name = best_single if best_single else "baseline_fp32_serial"
        best_value = reference["latency"]["median_ms"]
        gain_vs_baseline = (base_value - combo_value) / base_value
        gain_vs_reference = (best_value - combo_value) / best_value
        gain_vs_best_single = gain_vs_reference if best_single else None
        quality_passed = combo["cosine_vs_fp32"] >= GPU_CONFIG["minimum_cosine"]
        combo_p95_ratio = combo["latency"]["p95_ms"] / reference["latency"]["p95_ms"]
        tail_passed = combo_p95_ratio <= GPU_CONFIG["maximum_p95_ratio"]
        if (quality_passed and tail_passed and gain_vs_baseline > 0
                and gain_vs_reference > 0 and gain_vs_reference >= GPU_CONFIG["minimum_marginal_gain"]):
            decision = "keep_combination"
        else:
            decision = "keep_single" if best_single else "rollback_baseline"
        rollback_to = reference_name
        services = combo["service_times"]
        dominant_service = "compute" if services["compute_median_ms"] >= services["h2d_median_ms"] else "h2d"
        comparisons.append({
            "token_count": token_count, "best_single": best_single,
            "single_checks": single_checks, "reference_name": reference_name,
            "gain_vs_reference": gain_vs_reference,
            "gain_vs_baseline": gain_vs_baseline, "gain_vs_best_single": gain_vs_best_single,
            "combination_p95_ratio_vs_best_single": combo_p95_ratio if best_single else None,
            "combination_p95_ratio_vs_reference": combo_p95_ratio, "tail_passed": tail_passed,
            "combination_cosine_vs_fp32": combo["cosine_vs_fp32"],
            "combination_service_times": services, "dominant_service_time": dominant_service,
            "decision": decision, "rollback_to": rollback_to,
        })
    record = {
        "schema_version": "performance-composition-mechanism/v2", "profile_id": PROFILE_ID,
        "semantic_id": SEMANTIC_ID, "run_label": RUN_LABEL,
        "framework": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda},
        "hardware": {"device": torch.cuda.get_device_name(0), "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory},
        "workload": {"id": WORKLOAD_ID, "version": WORKLOAD_VERSION, **GPU_CONFIG},
        "matrix": matrix, "comparisons": comparisons, "failure": None,
        "decision_version": "guarded_fallback/v2",
        "evidence_level": "local_mechanism_benchmark", "decision": "review_per_load",
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json_record_once(result_path, record)
    print(json.dumps({"result_path": str(result_path), "comparisons": comparisons}, ensure_ascii=False, indent=2))
else:
    print({"run_mode": RUN_MODE, "profile_id": PROFILE_ID, "semantic_id": SEMANTIC_ID, "config": GPU_CONFIG})
```

### 5.3 Read the results

Fill in an existing `RUN_LABEL` and read independently. First check the protocol, decision version, and quality scope, then verify the reference plan, reduction ratios, and rollback target per load; when a historical file lacks the per-single-item check fields, do not interpret the absence as having passed, and use the raw matrix for review.

```python
from pathlib import Path
import json
from tools.project_runtime import resolve_project_root

result_path = resolve_project_root() / RESULTS_RELATIVE_DIR / f"{SEMANTIC_ID.lower()}_{RUN_LABEL}.json"
if not result_path.is_file():
    if RUN_MODE == "real_gpu":
        raise FileNotFoundError(f"未找到结果：{result_path}")
    composition_record = {"status": "not_run", "result_path": str(result_path)}
    print(composition_record)
else:
    composition_record = json.loads(result_path.read_text(encoding="utf-8"))
    print(json.dumps({key: composition_record.get(key) for key in (
        "schema_version", "run_label", "framework", "hardware", "workload", "decision_version",
        "failure", "evidence_level", "decision", "comparisons",
    )}, ensure_ascii=False, indent=2))
    print("协议：", composition_record.get("matrix", {}).get("protocol"))
    for name, variant in composition_record.get("matrix", {}).get("variants", {}).items():
        for load in variant["loads"]:
            print("路径／Token：", name, load["token_count"])
            print({key: load.get(key) for key in ("first_cuda_ms", "first_wall_ms",
                "service_times", "model_bytes", "buffer_bytes", "matrix_peak_allocated_bytes",
                "cosine_vs_fp32", "checksum")})
            print("轮次 | 时间 ms")
            for trial, value in enumerate(load["latency"]["samples_ms"], 1):
                print(trial, value)
```

### 5.4 Interpret the results and make a decision

The current registration is [rtx5070ti_composition_rotating_v2](../../benchmarks/results/perf_composition/perf-composition_rtx5070ti_composition_rotating_v2.json), with workload v2 and result schema v1. Four paths rotate over 24 rounds; BF16 serial is the faster single item at both loads, and its similarity and tail latency relative to the baseline also pass this page's rollback conditions; the combination further reduces time at both loads.

After re-checking this historical data with the new eligible fallback rule, its keep-combination conclusion does not change. Independent forward similarity still does not equal element-wise correctness of double buffering; a single matrix also cannot confirm stability across models. After composition the compute service amount is longer than the data-movement service amount, which can only serve as a clue for re-analysis; a bottleneck shift has not been proven at present.

| Observation | Field to read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run and numerical scope | `failure`, protocol, and combination similarity | No failures, 24 rounds, independent forward similarity passes | Keep the local performance result; complete-pipeline numerics still need supplementary verification |
| Eligible reference | Single-item median, similarity, and P95 | BF16 serial at both loads, with the check conditions passing | Can currently be kept as a local rollback target; cannot choose merely the numerically fastest |
| Added benefit | `gain_vs_best_single` and same-round samples | Latency at 32/256 tokens drops by another ~5.6%/12.2%, faster in 24/24 rounds at both loads | This is a latency reduction ratio, not a throughput improvement percentage |
| Tail latency | Combination/reference P95 ratio | About 0.73/0.89 | Below 1.05 at both loads, meeting the existing tail-latency condition |
| Re-attribution | `dominant_service_time` | Marked as a longer compute service time at both loads | A new bottleneck is not confirmed; continue checking the timeline, dependencies, and controlled changes |
| Historical action | `decision`, `rollback_to` | `keep_combination` at both loads, rolling back to BF16 serial | Keep the current local combination conclusion, complete full-path correctness, then hand it to the project for re-measurement |
## Related Reading

When applying composition measurement to end-to-end optimization, focus on the rollback plan and the final decision.

- [Performance Optimization · 07 End-to-End Performance Engineering and Decisions](../topic_discussion/performance_optimization/07_end_to_end_performance_engineering.md)
