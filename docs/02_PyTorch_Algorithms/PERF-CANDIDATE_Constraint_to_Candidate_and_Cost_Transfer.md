# PERF-CANDIDATE. Constraint to Candidate and Cost Transfer | 从资源约束到候选改动与新增代价

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `resource constraints` `candidate screening` `cost transfer` | **Audience:** performance optimization learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PERF-CANDIDATE_Constraint_to_Candidate_and_Cost_Transfer.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Low-bit weights reduce resident bytes, but runtime dequantization may add time, and quantization error must also be checked separately. When judging a candidate, consider at the same time what object it changes, what it reduces, what it adds, and whether quality still meets the standard.

Select the changes to measure from the resource constraints, and record the benefit, the added cost, and the quality change separately.

**Keywords:** primary constraint, resource change, added cost, quality gate, candidate screening

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercise:** use [BASE-CPU](../guide.md#base-cpu) to run [the Step 4 problem and tests](#mechanism-practice).
- **GPU experiment:** read [Step 5](#gpu-experiment); the environment and fixed workload are in 5.1.
## Prerequisite Reading

After covering the basics of workload and device resources, enter this section to judge specific changes.

- [Part 01 · 02 Parameter Count and FLOPs](../01_Hardware_Math_and_Systems/02_LLM_Params_and_FLOPs.md): establish the compute workload ledger.
- [Part 01 · 03 GPU Architecture and Memory](../01_Hardware_Math_and_Systems/03_GPU_Architecture_and_Memory.md): distinguish compute, bandwidth, and capacity constraints.
- [Part 02 · PERF-ROOFLINE](./PERF-ROOFLINE_Arithmetic_Intensity_and_Resource_Ceiling.md): obtain resource upper-bound evidence.
## Step 1: How a candidate change maps to a constrained resource

Before choosing candidates, first fix the workload and target stage, and confirm which resource or wait may limit completion time. Reducing the amount of computation, reducing actual data movement, lowering the peak, and changing dependencies are different changes, and each needs observable evidence.

Under the same FLOPs, a more efficient compute kernel may still be faster, and this should be judged by checking execution time and the execution path; it cannot be excluded just because the operation count is unchanged. The CPU screening model below judges only the provided resource reduction, and does not replace this kind of computational-efficiency experiment; the GPU comparison, in turn, compares the time, object bytes, and numerical deviation of specific candidates.

| Constrained object | What can change | Evidence to check |
| --- | --- | --- |
| Compute | Operation count, shape, precision, or execution path | Compute reference under the same precision, the actual kernel, and time |
| Data movement | Actual bytes, reuse, or reads and writes of intermediate results | Traffic and bandwidth at the corresponding storage level, not just the minimum-byte model |
| Peak capacity | Object size or lifetime at the same peak moment | Object residency and runtime peak, not just parameter size |
| Critical path | Serial dependencies, synchronization, and unhidden waiting | Predecessor relations, overall completion time, and resource contention |

![From a resource problem to a measurable candidate change](../public/02_PyTorch_Algorithms/perf_candidate_contract.svg)
## Step 2: How to record the reduction and the added cost separately

For a comparable resource quantity $x$, let the baseline and candidate values be $x_b,x_c$, and the change be $\Delta x$. A negative value means a reduction, and a positive value means an increase; during screening, compute the target reduction $R$ and the added cost $A_x$ separately:

$$
\Delta x=x_c-x_b,\qquad
R=-\Delta x_{\mathrm{target}},\qquad
A_x=\max(0,\Delta x).
$$

$\mathrm{target}$ denotes the resource axis corresponding to the current constraint. The input may be an estimate to be verified or may come from controlled measurement, and the source must be stated; passing the estimate only means the change is worth measuring. The quality axis is by convention a loss change where larger is worse, for example an increase in error; an accuracy difference where larger is better cannot be placed directly in the same direction.

A peak change must compare the overall peak within the same observation scope. When the weights become smaller but a newly added temporary buffer becomes larger, the peak may instead increase; the figure below uses constructed values to show this, and the blocks are drawn at the same MiB ratio; this is not a BF16 measurement from this page.

| Change axis | Unit and direction | Comparison condition |
| --- | --- | --- |
| Compute amount | FLOPs; a negative value means less computation | The same task and counting convention; does not mean compute time necessarily drops |
| Data movement amount | Byte; a negative value means less transfer | The same storage level and accounting scope |
| Peak capacity | Byte; a negative value means the overall peak drops | Model + input buffer bytes cannot replace an independent peak |
| Exposed time | ms; a negative value means less waiting | Comes from dependency analysis; a net time difference does not automatically equal an exposed-time difference |
| Quality loss | A pre-agreed loss unit; a positive value means degradation | Metric direction, data, and allowed degradation are fixed |

![Smaller weights may still increase the overall peak](../public/02_PyTorch_Algorithms/perf_candidate_cost_vector.svg)
## Step 3: How to screen candidates by target, quality, and budget

Let the allowed quality loss be $q_{\max}$, the minimum target reduction be $R_{\min}$, and the added resource budget for each category be $a_x$. The quality change $\Delta q$ and the resource increase are compared separately; a benefit in one item cannot offset another item exceeding its limit:

$$
\Delta q\le q_{\max},\qquad
R\ge R_{\min},\qquad
A_x\le a_x\ \text{checked separately on each resource axis}.
$$

$R_{\min}$ takes the unit of the target axis, and $a_x$ uses the original unit of the corresponding axis. The added peak budget here is only how many bytes are allowed to increase, not an absolute device capacity limit; without the baseline peak and absolute capacity, it cannot be used to judge whether OOM will occur. Actual measurement must also check correctness, backend compatibility, and safety conditions.

| State | Current screening condition | Action |
| --- | --- | --- |
| `reject` | The target does not decrease, or the quality loss exceeds the limit | Fix or disable this candidate; improvements in other resources do not offset it |
| `tune` | The target decreases, but by too little or the added cost exceeds the budget | Adjust granularity, scope, or implementation and re-evaluate |
| `measure` | The target reduction is sufficient and both quality and added cost meet the conditions | Check the real execution conditions and run the comparison; this is not yet an adoption conclusion |
<a id="mechanism-practice"></a>

## Step 4: Implement resource-change validation and candidate screening

The input is five change quantities and the budgets; first check the fields and values, then find the negation of the target axis as the reduction, and finally judge quality, reduction magnitude, and added cost separately. The skeleton handles validity checking and status output; the problem does not use a composite weighted score, nor does it fill unknown cost with zero.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Check the change axes<br>`normalize_effects` | Identify unknown and missing fields, and convert them to finite numbers | All five axes are present; boolean values, NaN, and infinity are not accepted | A complete vector, a missing axis, an unknown axis, and illegal types |
| TODO 2: Read the target reduction<br>`primary_reduction` | Explicitly map the target axis and flip the sign | A reduction is positive and is not inferred from the candidate name | The four constraint types, zero change, and the wrong direction |
| TODO 3: Judge the budgets item by item<br>`decide_candidate` | Combine the quality, target direction, and added-cost conditions | A quality overrun is rejected first; a budget boundary may be equal | The three states, exact compliance, overruns on four axes, and illegal budgets |

```python
import math

RESOURCE_AXES = ("compute_flops", "memory_bytes", "peak_bytes", "exposed_ms", "quality_loss")
CONSTRAINT_AXIS = {"compute": "compute_flops", "bandwidth": "memory_bytes",
                   "capacity": "peak_bytes", "critical_path": "exposed_ms"}
```


```python
def normalize_effects(effects: dict[str, float]) -> dict[str, float]:
    """Require a complete set of finite resource changes; do not hide unknown cost behind a default zero."""
    # TODO 1: Check the change axes
    # unknown_axes = ???
    # missing_axes = ???
    raise NotImplementedError("TODO 1：请检查变化轴")
    if unknown_axes or missing_axes:
        raise ValueError(f"变化轴不匹配：unknown={sorted(unknown_axes)}, missing={sorted(missing_axes)}")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in effects.values()):
        raise TypeError("变化量必须为数值，不能使用布尔值")
    normalized = {axis: float(effects[axis]) for axis in RESOURCE_AXES}
    if any(not math.isfinite(value) for value in normalized.values()):
        raise ValueError("变化量必须有限")
    return normalized


def primary_reduction(constraint: str, effects: dict[str, float]) -> float:
    """Return the target-axis reduction; a negative value means that resource actually increased."""
    if constraint not in CONSTRAINT_AXIS:
        raise ValueError("未知资源约束")
    # TODO 2: Read the target reduction
    # target_axis = ???
    # reduction = ???
    raise NotImplementedError("TODO 2：请读取目标减少量")
    return reduction


def decide_candidate(constraint: str, effects: dict[str, float], budgets: dict[str, float]) -> dict[str, object]:
    """Screen by quality, target direction, and per-axis budgets; measure does not mean adopted."""
    normalized = normalize_effects(effects)
    reduction = primary_reduction(constraint, normalized)
    required = {"min_primary_reduction", "max_quality_loss", "max_added_compute",
                "max_added_memory", "max_added_peak", "max_added_exposed_ms"}
    if set(budgets) != required:
        raise ValueError("预算字段必须完整且没有未知项")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
           for v in budgets.values()):
        raise ValueError("预算必须为有限非负数")
    # TODO 3: Judge the budgets item by item
    # quality_passed = ???
    # added_costs_passed = ???
    # primary_missed = ???
    raise NotImplementedError("TODO 3：请逐项判断预算")
    if primary_missed or not quality_passed:
        decision = "reject"
    elif reduction < budgets["min_primary_reduction"] or not added_costs_passed:
        decision = "tune"
    else:
        decision = "measure"
    return {"decision": decision, "primary_reduction": reduction,
            "quality_passed": quality_passed, "added_costs_passed": added_costs_passed}
```

## Tests

```python
def _budgets():
    return {"min_primary_reduction": 10.0, "max_quality_loss": 0.02,
            "max_added_compute": 20.0, "max_added_memory": 5.0,
            "max_added_peak": 5.0, "max_added_exposed_ms": 1.0}


def _effects():
    return {"compute_flops": 5, "memory_bytes": -30, "peak_bytes": -20,
            "exposed_ms": 0.2, "quality_loss": 0.01}


def _expect_candidate_error(function, *args):
    try:
        function(*args)
    except (ValueError, TypeError):
        return
    raise AssertionError("非法候选数据未被拒绝")


def test_complete_effect_axes():
    effects = _effects()
    assert normalize_effects(effects)["memory_bytes"] == -30.0
    _expect_candidate_error(normalize_effects, {**effects, "score": 1})
    _expect_candidate_error(normalize_effects, {k: v for k, v in effects.items() if k != "quality_loss"})


def test_effect_numeric_validation():
    for bad in (True, "0", None, float("nan"), float("inf"), -float("inf")):
        _expect_candidate_error(normalize_effects, {**_effects(), "peak_bytes": bad})


def test_each_constraint_axis():
    for constraint, axis in CONSTRAINT_AXIS.items():
        assert primary_reduction(constraint, {**_effects(), axis: -12}) == 12
        assert primary_reduction(constraint, {**_effects(), axis: 0}) == 0
        assert primary_reduction(constraint, {**_effects(), axis: 3}) == -3
    _expect_candidate_error(primary_reduction, "unknown", _effects())


def test_measure_tune_and_reject():
    effects = _effects()
    assert decide_candidate("bandwidth", effects, _budgets())["decision"] == "measure"
    assert decide_candidate("bandwidth", {**effects, "memory_bytes": -5}, _budgets())["decision"] == "tune"
    assert decide_candidate("bandwidth", {**effects, "memory_bytes": 0}, _budgets())["decision"] == "reject"
    assert decide_candidate("bandwidth", {**effects, "quality_loss": 0.05}, _budgets())["decision"] == "reject"


def test_budget_equalities():
    effects = {"compute_flops": 20, "memory_bytes": -10, "peak_bytes": 5,
               "exposed_ms": 1, "quality_loss": 0.02}
    report = decide_candidate("bandwidth", effects, _budgets())
    assert report["decision"] == "measure"
    assert report["quality_passed"] and report["added_costs_passed"]


def test_each_added_cost_budget():
    for axis, budget_key in (("compute_flops", "max_added_compute"), ("memory_bytes", "max_added_memory"),
                              ("peak_bytes", "max_added_peak"), ("exposed_ms", "max_added_exposed_ms")):
        # The target uses a different resource axis, ensuring the failure comes from the added cost rather than the target direction.
        constraint = "capacity" if axis == "memory_bytes" else "bandwidth"
        effects = {**_effects(), axis: _budgets()[budget_key] + 1}
        report = decide_candidate(constraint, effects, _budgets())
        assert report["decision"] == "tune" and not report["added_costs_passed"]


def test_invalid_budgets():
    for bad in (-1, True, float("nan"), float("inf")):
        _expect_candidate_error(decide_candidate, "bandwidth", _effects(),
                                {**_budgets(), "max_added_peak": bad})
    _expect_candidate_error(decide_candidate, "bandwidth", _effects(),
                            {k: v for k, v in _budgets().items() if k != "max_quality_loss"})


def test_quality_priority_and_improvements():
    effects = {**_effects(), "quality_loss": 0.03, "compute_flops": 100}
    assert decide_candidate("bandwidth", effects, _budgets())["decision"] == "reject"
    effects = {key: -30 for key in RESOURCE_AXES}
    assert decide_candidate("bandwidth", effects, _budgets())["added_costs_passed"]


for test in (test_complete_effect_axes, test_effect_numeric_validation, test_each_constraint_axis,
             test_measure_tune_and_reject, test_budget_equalities, test_each_added_cost_budget,
             test_invalid_budgets, test_quality_priority_and_improvements):
    test()
print("✅ 资源变化、预算边界与候选筛选测试通过")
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
def normalize_effects(effects: dict[str, float]) -> dict[str, float]:
    """Require a complete set of finite resource changes; do not hide unknown cost behind a default zero."""
    # TODO 1: Check the change axes
    unknown_axes = set(effects) - set(RESOURCE_AXES)
    missing_axes = set(RESOURCE_AXES) - set(effects)
    if unknown_axes or missing_axes:
        raise ValueError(f"变化轴不匹配：unknown={sorted(unknown_axes)}, missing={sorted(missing_axes)}")
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in effects.values()):
        raise TypeError("变化量必须为数值，不能使用布尔值")
    normalized = {axis: float(effects[axis]) for axis in RESOURCE_AXES}
    if any(not math.isfinite(value) for value in normalized.values()):
        raise ValueError("变化量必须有限")
    return normalized


def primary_reduction(constraint: str, effects: dict[str, float]) -> float:
    """Return the target-axis reduction; a negative value means that resource actually increased."""
    if constraint not in CONSTRAINT_AXIS:
        raise ValueError("未知资源约束")
    # TODO 2: Read the target reduction
    target_axis = CONSTRAINT_AXIS[constraint]
    reduction = -normalize_effects(effects)[target_axis]
    return reduction


def decide_candidate(constraint: str, effects: dict[str, float], budgets: dict[str, float]) -> dict[str, object]:
    """Screen by quality, target direction, and per-axis budgets; measure does not mean adopted."""
    normalized = normalize_effects(effects)
    reduction = primary_reduction(constraint, normalized)
    required = {"min_primary_reduction", "max_quality_loss", "max_added_compute",
                "max_added_memory", "max_added_peak", "max_added_exposed_ms"}
    if set(budgets) != required:
        raise ValueError("预算字段必须完整且没有未知项")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0
           for v in budgets.values()):
        raise ValueError("预算必须为有限非负数")
    # TODO 3: Judge the budgets item by item
    quality_passed = normalized["quality_loss"] <= budgets["max_quality_loss"]
    added_costs_passed = (
        max(0.0, normalized["compute_flops"]) <= budgets["max_added_compute"]
        and max(0.0, normalized["memory_bytes"]) <= budgets["max_added_memory"]
        and max(0.0, normalized["peak_bytes"]) <= budgets["max_added_peak"]
        and max(0.0, normalized["exposed_ms"]) <= budgets["max_added_exposed_ms"]
    )
    primary_missed = reduction <= 0
    if primary_missed or not quality_passed:
        decision = "reject"
    elif reduction < budgets["min_primary_reduction"] or not added_costs_passed:
        decision = "tune"
    else:
        decision = "measure"
    return {"decision": decision, "primary_reduction": reduction,
            "quality_passed": quality_passed, "added_costs_passed": added_costs_passed}
```

### Analysis

#### TODO 1: Check the change axes

- All five axes must be provided explicitly; an unknown cost cannot be disguised as zero by omitting a field, and non-finite values cannot enter the comparison.
- The reference implementation compares the field sets, checks the types, and converts to floats; the tests remove a field, add a composite score, and inject illegal values respectively.

#### TODO 2: Read the target reduction

- The change is candidate minus baseline, so the reduction takes the negated target change; a negative reduction means that resource increased.
- The reference implementation explicitly selects the axis corresponding to the constraint; the four constraint tests check the sign one by one, to avoid using the wrong resource or inferring the effect from the candidate name.

#### TODO 3: Judge the budgets item by item

- Reject when quality fails or the target does not decrease; keep tuning when the direction is right but the magnitude is insufficient or the extra cost exceeds the limit.
- The reference implementation checks the added budget only against positive resource increases; the tests cover overruns on each resource, exact equality with the threshold, and the priority of quality failure, ensuring that different benefits do not offset each other.
<a id="gpu-experiment"></a>

## Step 5: GPU mechanism experiment — compare the effect and cost of two single-item candidates

On the same SwiGLU MLP forward pipeline, compare the FP32 serial baseline, BF16 serial, and FP32 double buffering. The model and inputs come from synthetic data with a fixed seed; BF16 changes storage and execution precision, and the overlap path changes stream dependencies. Each candidate is compared with the baseline under the same workload, and it is not assumed that these two kinds of change necessarily hit the primary bottleneck.

| Learning question | Already confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Which quantities does the candidate actually change, and does it meet the current gates? | Change direction, per-axis budgets, and pre-measurement screening | Forward pipeline time, model/input buffer bytes, and independent forward numerical similarity; do not equate them directly with complete model quality, an independent peak, or exposed waiting |

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

This experiment uses `PERF-CUDA-MECHANISM`; for the first run, create and preflight the environment according to the [topic Quickstart](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart), and register the results in the [experiment asset table](../topic_discussion/performance_optimization/experiment_assets.md).

| Configuration layer | Fixed setting in this section | Modification rule |
| --- | --- | --- |
| Workload | Local random SwiGLU MLP; hidden size 2048, intermediate size 5504; 8 batches each time; 32/256 tokens | No external download and no backward pass; the timing path does not explicitly disable autograd, so it is not a complete inference-service benchmark |
| Single-item comparison | FP32 serial, BF16 serial, FP32 double buffering | BF16 is a low-precision conversion of the same weights and inputs, not bit-identical; combinations are compared separately |
| Measurement | 12 rotating warmup rounds, 24 rounds rotating the order of the three paths per round | Keep the per-round time; the first execution records wall-clock and event timings separately |
| Capacity | Parameter bytes, the bytes of two input buffers, and the peak when the whole candidate group resides together | `active_bytes_reduction` counts only parameters + input buffers; the shared-matrix peak cannot be compared with an independent candidate peak |
| Numerics | Cosine similarity of the independent forward concatenated output relative to FP32 | Not an element-wise verification of the double-buffering path; the cumulative checksum is recorded separately and is not yet used as its correctness gate |
| Decision | Cosine similarity at least 0.999; median speedup at least 1.03; P95 ratio no more than 1.05 | 1.03× corresponds to about a 2.91% time reduction, not to be written as a 3% reduction; judged per load |
| Result asset | `benchmarks/results/perf_candidate/perf-candidate_<run_label>.json` | New label, no overwrite; 5.3 can read historical results directly |

```python
RUN_MODE = "dry_run"  # Default is dry_run; set to real_gpu to run the real candidate matrix.
RUN_LABEL = "default"  # New experiments use a unique label; when reading historical results, fill in an existing label.
PROFILE_ID = "PERF-CUDA-MECHANISM"  # Default performance mechanism environment.
SEMANTIC_ID = "PERF-CANDIDATE"  # Stable mechanism ID.
WORKLOAD_ID = "perf-decoder-mlp-candidate-matrix"  # Stable workload ID.
WORKLOAD_VERSION = "v2"  # v2 uses a rotating order per round to reduce the order bias of path measurement.
GPU_CONFIG = {
    "hidden_size": 2048,          # Default 2048; SwiGLU input and output dimension.
    "intermediate_size": 5504,   # Default 5504; SwiGLU intermediate dimension.
    "token_counts": [32, 256],   # Default two token loads; candidates must be judged per load.
    "pipeline_batches": 8,       # Default 8; number of consecutive batches in the double-buffering path.
    "warmup_steps": 12,          # Default 12; the three paths rotate for warmup and are not counted in statistics.
    "repeat_steps": 24,          # Default 24; rotate the path order each round and compute the median and P95.
    "minimum_speedup": 1.03,     # Default 1.03; the minimum median speedup required to adopt a candidate.
    "minimum_cosine": 0.999,     # Default 0.999; BF16 output quality gate.
    "maximum_p95_ratio": 1.05,   # Default 1.05; a candidate P95 may regress by at most 5%.
    "seed": 42,                  # Default 42; fixed weights and inputs.
}
RESULTS_RELATIVE_DIR = "benchmarks/results/perf_candidate"
```

### 5.2 Execute and save JSON

Preflight first, then run the shared runtime. The default `dry_run` does not import the GPU workload; results are saved per load with time, stage service amounts, and object bytes. The shared runtime does not change the measurement protocol this round; interpret the scope of the independent forward check according to 5.1.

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
for key in ("minimum_speedup", "minimum_cosine", "maximum_p95_ratio"):
    value = GPU_CONFIG[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{key} 必须为有限数值")
if GPU_CONFIG["minimum_speedup"] < 1 or not -1 <= GPU_CONFIG["minimum_cosine"] <= 1 or GPU_CONFIG["maximum_p95_ratio"] <= 0:
    raise ValueError("候选门槛范围非法")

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
        variants=["baseline_fp32_serial", "bf16_serial", "fp32_overlap"],
    )
    if matrix.get("protocol", {}).get("measurement_order") != "rotating_order_within_each_round":
        raise RuntimeError("当前内核仍缓存旧版性能运行时；请重启内核后从 5.1 开始重新运行。")
    loads = {name: {item["token_count"]: item for item in data["loads"]} for name, data in matrix["variants"].items()}
    comparisons = []
    for candidate in ("bf16_serial", "fp32_overlap"):
        for token_count in GPU_CONFIG["token_counts"]:
            base, current = loads["baseline_fp32_serial"][token_count], loads[candidate][token_count]
            speedup = base["latency"]["median_ms"] / current["latency"]["median_ms"]
            p95_ratio = current["latency"]["p95_ms"] / base["latency"]["p95_ms"]
            quality_passed = current["cosine_vs_fp32"] >= GPU_CONFIG["minimum_cosine"]
            tail_passed = p95_ratio <= GPU_CONFIG["maximum_p95_ratio"]
            direction_passed = (current["model_bytes"] < base["model_bytes"] if candidate == "bf16_serial" else current["latency"]["median_ms"] < base["latency"]["median_ms"])
            if not quality_passed or not direction_passed:
                decision = "reject"
            elif speedup >= GPU_CONFIG["minimum_speedup"] and tail_passed:
                decision = "accept_for_load"
            else:
                decision = "tune"
            comparisons.append({
                "candidate": candidate, "token_count": token_count, "speedup": speedup,
                "p95_ratio": p95_ratio,
                "model_bytes_reduction": 1.0 - current["model_bytes"] / base["model_bytes"],
                "active_bytes_reduction": 1.0 - (current["model_bytes"] + current["buffer_bytes"]) / (base["model_bytes"] + base["buffer_bytes"]),
                "matrix_peak_allocated_bytes": current["matrix_peak_allocated_bytes"],
                "cosine_vs_fp32": current["cosine_vs_fp32"],
                "direction_passed": direction_passed, "quality_passed": quality_passed, "tail_passed": tail_passed,
                "decision": decision,
            })
    record = {
        "schema_version": "performance-candidate-mechanism/v1", "profile_id": PROFILE_ID,
        "semantic_id": SEMANTIC_ID, "run_label": RUN_LABEL,
        "framework": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda},
        "hardware": {"device": torch.cuda.get_device_name(0), "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory},
        "workload": {"id": WORKLOAD_ID, "version": WORKLOAD_VERSION, **GPU_CONFIG},
        "matrix": matrix, "comparisons": comparisons, "failure": None,
        "evidence_level": "local_mechanism_benchmark",
        "decision": "review_per_load",
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    save_json_record_once(result_path, record)
    print(json.dumps({"result_path": str(result_path), "comparisons": comparisons}, ensure_ascii=False, indent=2))
else:
    print({"run_mode": RUN_MODE, "profile_id": PROFILE_ID, "semantic_id": SEMANTIC_ID, "config": GPU_CONFIG})
```

### 5.3 Read the results

Fill in an existing `RUN_LABEL` and read independently; there is no need to execute 5.2 or enable `real_gpu`. First check the measurement order, failures, and numerical gates, then display object bytes, stage timings, and all paired samples per load; the whole-matrix peak cannot be treated as the peak of a single candidate.

```python
from pathlib import Path
import json
from tools.project_runtime import resolve_project_root

result_path = resolve_project_root() / RESULTS_RELATIVE_DIR / f"{SEMANTIC_ID.lower()}_{RUN_LABEL}.json"
if not result_path.is_file():
    if RUN_MODE == "real_gpu":
        raise FileNotFoundError(f"未找到结果：{result_path}")
    candidate_record = {"status": "not_run", "result_path": str(result_path)}
    print(candidate_record)
else:
    candidate_record = json.loads(result_path.read_text(encoding="utf-8"))
    print(json.dumps({key: candidate_record.get(key) for key in (
        "schema_version", "run_label", "framework", "hardware", "workload",
        "failure", "evidence_level", "decision", "comparisons",
    )}, ensure_ascii=False, indent=2))
    print("协议：", candidate_record.get("matrix", {}).get("protocol"))
    for name, variant in candidate_record.get("matrix", {}).get("variants", {}).items():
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

The current registration is [rtx5070ti_candidate_rotating_v2](../../benchmarks/results/perf_candidate/perf-candidate_rtx5070ti_candidate_rotating_v2.json). Three paths rotate within 24 rounds; BF16 meets the existing local gates at both loads, while FP32 overlap reaches 1.03× only at 256 tokens. A single experiment with fixed inputs cannot prove stability across models or across runs.

The existing cosine similarity comes from the independent forward check; the overlap pipeline was not directly checked element by element. The adoption status keeps its original meaning; full-path correctness and the independent peak of a single candidate still need supplementary verification before proceeding to composition and real-model re-measurement.

| Observation | Field to read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Execution and sampling | `failure`, `matrix.protocol` | No failures, 24 rounds in rotating order | Supports a local comparison under the current shape and runtime |
| Numerical check | `cosine_vs_fp32` | BF16 is at least 0.999 at both loads | Passes the independent-forward similarity gate; not complete quality or element-wise pipeline agreement |
| Object bytes | `model_bytes_reduction`, `active_bytes_reduction` | BF16 reduces both parameters and parameters + input buffers by 50% | Does not mean the independent peak drops by 50%; the matrix peak is the joint residency of multiple candidates |
| BF16 time | `speedup`, `p95_ratio` | About 2.65×/2.88× at 32/256 tokens; P95 ratio about 0.49/0.33 | Keep the raw `accept_for_load` at both loads and continue re-measuring under the same conditions |
| FP32 overlap | `speedup`, `p95_ratio` | About 1.02× at 32 tokens and about 1.03× at 256 tokens; P95 does not regress | `tune` at the small load; raw pass at the larger load; a net speedup does not equal a directly measured drop in exposed waiting |
| Pre-composition check | Effect and scope of the two single items | BF16 is currently the faster single item; the overlap benefit depends on the load | Keep both baselines first, then compare the marginal benefit of the combination against the best single item |
## Related Reading

After proposing candidates with the resource constraint table, continue learning how to turn it into a paired measurement.

- [Performance Optimization · 02 Resource Constraints and Candidate Cost](../topic_discussion/performance_optimization/02_observability_and_profiling.md)
- [PERF-REGRESSION: Paired Benchmark and Regression Thresholds](./PERF-REGRESSION_Paired_Benchmark_and_Regression_Thresholds.md)
