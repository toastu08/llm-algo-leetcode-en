# PERF-ROOFLINE. Arithmetic Intensity and Resource Ceiling | 算术强度与资源上界

**Difficulty:** Medium | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `performance analysis` `Roofline` `arithmetic intensity` | **Audience:** learners who analyze operator performance

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PERF-ROOFLINE_Arithmetic_Intensity_and_Resource_Ceiling.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

When a matrix multiplication computes a lot and moves little, it may be limited by compute capacity; when it moves a lot with little reuse, it may be limited by bandwidth. Roofline places these two resource ceilings on the same chart.

First estimate the compute volume and the minimum moved volume from the matrix shape, then place the device reference and the measurement on the same chart to explain the gap.

**Keywords:** arithmetic intensity, minimum moved volume, machine balance point, empirical throughput, Roofline

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercise:** use [BASE-CPU](../guide.md#base-cpu) to run [the Step 4 problem and tests](#mechanism-practice).
- **GPU measurement:** read [Step 5](#gpu-experiment); the environment and fixed workload are in 5.1.
## Prerequisite Reading

First master parameter count, FLOPs, and basic performance analysis, then use matrix multiplication to build a Roofline model.

- [Part 01 · 02 Parameter Count and FLOPs](../01_Hardware_Math_and_Systems/02_LLM_Params_and_FLOPs.md)
- [Part 01 · 13 Profiling and Bottleneck Analysis](../01_Hardware_Math_and_Systems/13_Profiling_and_Bottleneck_Analysis.md)
## Step 1: How the matrix shape determines the compute volume and the minimum moved volume

For the matrix multiplication $C=AB$, let the shape of $A$ be $m\times k$, $B$ be $k\times n$, and the output $C$ be $m\times n$. The positive integers $m,n,k$ denote the matrix dimensions, and $d$ denotes the number of bytes occupied by each element; each multiplication and each addition counts as one floating-point operation. Estimate the compute volume $F$ with about $k$ multiply-adds per output element, and assume that the two inputs are each read once and the output is written once, to obtain the minimum moved volume $Q_{\min}$ and the model arithmetic intensity $I_{\mathrm{model}}$:

$$
F\approx 2mnk,\qquad
Q_{\min}=d(mk+kn+mn),\qquad
I_{\mathrm{model}}=\frac{F}{Q_{\min}}.
$$

$F$ is in FLOPs, $Q_{\min}$ is in Byte, and the intensity is in FLOPs/Byte. This model assumes that the inputs come from the storage tier being analyzed, that the output must be written back, and that the old output is not read additionally. Real device-memory traffic may increase due to repeated reads, or decrease because consecutive runs hit the cache; therefore the model intensity cannot be treated directly as the actual intensity measured by hardware counters.

| Quantity | Computation assumption | Impact on the judgment |
| --- | --- | --- |
| Operation count | A dense matrix multiplication is about $2mnk$, excluding other operators | Must be recomputed after fusion, sparsity, or additional element-wise operations |
| Minimum moved volume | The two inputs and the output use the same element byte count and are each moved once | Tiled reuse affects the real traffic; bandwidth from different storage tiers cannot be mixed |
| Model arithmetic intensity | The FLOPs of the same operation divided by the above byte count | Used to propose resource hypotheses; it does not directly measure cache behavior |

![From the workload model to the resource judgment](../public/02_PyTorch_Algorithms/perf_roofline_overview.svg)
## Step 2: How compute throughput and bandwidth jointly limit the execution time

Let $P$ be the compute throughput ceiling of the chosen precision path, in FLOPs/s; $B$ the bandwidth of the storage tier being analyzed, in Byte/s; $Q$ the number of bytes moved in the same tier, and $I=F/Q$ the corresponding arithmetic intensity. Even if compute and movement fully overlap, the execution time $T$ cannot be less than the larger of the two required times, so the throughput ceiling $R$ and the machine balance point $I_*$ are:

$$
T\ge\max\left(\frac{F}{P},\frac{Q}{B}\right),\qquad
R(I)=\min(P,IB),\qquad I_*=\frac{P}{B}.
$$

$I_*$ is also in FLOPs/Byte. The actual sustainable capability depends on the data type, precision strategy, shape, and cache conditions; when one matrix multiplication and a copy measurement replace $P,B$, what you obtain is an empirical reference curve, no longer a strict hardware ceiling. When the minimum-movement model is used, the regime judgment also depends on its reuse assumption.

| Intensity position | Model limiting term | What to check first |
| --- | --- | --- |
| $I<I_*$ | $IB$, the bandwidth-side slope | Whether the actual movement, reuse, and fusion change the elapsed time |
| $I>I_*$ | $P$, the compute-side plateau | The computation path, parallelism, and compute kernel efficiency |
| $I=I_*$ | The two terms are equal | Both resources reach the boundary at once; the code convention assigns the compute-side label |
## Step 3: How to troubleshoot when the measured point deviates from the roofline

Let the measured time be $T_{\mathrm{meas}}$, the measured throughput $P_{\mathrm{meas}}=F/T_{\mathrm{meas}}$, and the ratio relative to the roofline be $\eta$. The computation must use the compute volume and time of the same workload:

$$
\eta=\frac{P_{\mathrm{meas}}}{R(I)}.
$$

When the ideal ceiling is used, a ratio clearly greater than 1 signals that the operation count, timing, or resource assumption needs review; when the empirical reference is used, the ratio may exceed 1, possibly because the shape fits better, the cache hits, or sampling fluctuates. A ratio below 1 also cannot locate the bottleneck from the gap alone, since startup, synchronization, queueing, and execution efficiency may all add time. The figure below uses idealized log-log coordinates to illustrate the two regimes and does not represent measurements from this machine.

| Observation | Judgment it can support | Next verification |
| --- | --- | --- |
| Low intensity and close to the slope | Movement may be limiting the current operator | Whether the time drops after reducing movement or increasing reuse |
| High intensity but far below the plateau | A large gap remains against the compute-side model | Check the timing scope, the compute kernel, and startup waits |
| Above the empirical reference | This run's throughput is higher than the reference workload | Re-measure the reference and the candidate, and check the shape, precision, and cache |
| Local throughput improvement | The execution of the current operator has changed | Use the execution timeline to judge whether the end-to-end critical path shrinks |

![Arithmetic intensity and the two resource regimes](../public/02_PyTorch_Algorithms/perf_roofline_regimes.svg)
<a id="mechanism-practice"></a>

## Step 4: Compute the matrix workload, the resource regime, and the relative throughput

Given the matrix dimensions, element byte count, compute throughput, and bandwidth, build the workload model, take the smaller of the two resource limits, and then compute the relative ratio of the measured throughput. The skeleton handles input validation; you will complete three computations. The input resource values may be either ideal ceilings or empirical references; the report keeps ratios greater than 1 and flags them for review rather than truncating them to 1.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Compute the matrix workload<br>`matmul_workload` | Compute the FLOPs, the minimum moved volume, and the arithmetic intensity | Dimensions and element byte count are positive integers; booleans are not accepted | Rectangular, square, and different byte counts; zero, negative, and non-integer rejection |
| TODO 2: Choose the resource limiting term<br>`roofline_bound` | Compare the compute throughput with the intensity times the bandwidth | Inputs are finite and positive; at the balance point where the two terms are equal, use the compute-side label | Bandwidth side, compute side, balance point, and non-finite values |
| TODO 3: Compute the relative throughput<br>`roofline_report` | Compute the ratio of the measured throughput to the resource reference | Zero throughput is allowed; values greater than 1 are not truncated but return a review flag | Zero, normal, and above-reference throughput; negative and non-finite values rejected |

```python
from math import isfinite
from typing import Dict
```


```python
def matmul_workload(m: int, n: int, k: int, dtype_bytes: int) -> Dict[str, float]:
    """Compute the compute volume and the single-read/write model of a dense matrix multiplication."""
    if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0
           for value in (m, n, k, dtype_bytes)):
        raise ValueError("矩阵维度与元素字节数必须为正整数")
    # TODO 1: compute the matrix workload
    # flops = ???
    # minimum_bytes = ???
    raise NotImplementedError("TODO 1：请计算矩阵工作量")
    return {"flops": flops, "minimum_bytes": minimum_bytes,
            "arithmetic_intensity": flops / minimum_bytes}


def roofline_bound(arithmetic_intensity: float, peak_flops: float,
                   bandwidth_bytes_per_s: float) -> Dict[str, object]:
    """Compute the resource limiting term in unified units; the balance point is assigned to the compute side by convention."""
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not isfinite(value) or value <= 0
           for value in (arithmetic_intensity, peak_flops, bandwidth_bytes_per_s)):
        raise ValueError("强度、计算吞吐与带宽必须为有限正数")
    bandwidth_bound = arithmetic_intensity * bandwidth_bytes_per_s
    if not isfinite(bandwidth_bound):
        raise ValueError("强度乘带宽超出有限数值范围")
    # TODO 2: choose the resource limiting term
    # bound_flops = ???
    # regime = ???
    raise NotImplementedError("TODO 2：请选择资源限制项")
    return {"machine_balance": peak_flops / bandwidth_bytes_per_s,
            "bandwidth_bound_flops": bandwidth_bound,
            "bound_flops": bound_flops, "regime": regime}


def roofline_report(workload: Dict[str, float], machine: Dict[str, object],
                    measured_flops: float) -> Dict[str, object]:
    """Preserve the real relative ratio, and flag a check of the measurement conditions when it exceeds the reference."""
    values = (workload["arithmetic_intensity"], machine["bound_flops"], measured_flops)
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not isfinite(value) for value in values):
        raise ValueError("强度、资源参考与实测吞吐必须有限")
    if values[0] <= 0 or values[1] <= 0 or measured_flops < 0:
        raise ValueError("强度与资源参考为正，实测吞吐不能为负")
    if machine["regime"] not in {"bandwidth_bound", "compute_bound"}:
        raise ValueError("未知资源区间")
    # TODO 3: compute the relative throughput
    # efficiency = ???
    raise NotImplementedError("TODO 3：请计算相对吞吐")
    return {"arithmetic_intensity": workload["arithmetic_intensity"],
            "regime": machine["regime"], "bound_flops": machine["bound_flops"],
            "measured_flops": measured_flops, "roofline_efficiency": efficiency,
            "measurement_review_required": efficiency > 1.0}
```

## Tests

```python
def _expect_roofline_value_error(function, *args):
    """Illegal inputs must be rejected explicitly and must not produce a seemingly valid ratio."""
    try:
        function(*args)
    except ValueError:
        return
    raise AssertionError("非法输入未被拒绝")


def test_matmul_workload():
    report = matmul_workload(2, 3, 4, 2)
    assert report["flops"] == 48
    assert report["minimum_bytes"] == 52
    assert abs(report["arithmetic_intensity"] - 48 / 52) < 1e-12
    square = matmul_workload(8, 8, 8, 4)
    assert square["flops"] == 1024 and square["minimum_bytes"] == 768


def test_dtype_scaling():
    narrow = matmul_workload(8, 8, 8, 2)
    wide = matmul_workload(8, 8, 8, 4)
    assert narrow["flops"] == wide["flops"]
    assert narrow["minimum_bytes"] * 2 == wide["minimum_bytes"]
    assert narrow["arithmetic_intensity"] == 2 * wide["arithmetic_intensity"]


def test_invalid_workload_inputs():
    for index in range(4):
        for invalid in (0, -1, 1.5, True, float("nan"), float("inf")):
            args = [2, 3, 4, 2]
            args[index] = invalid
            _expect_roofline_value_error(matmul_workload, *args)


def test_resource_regimes():
    bandwidth = roofline_bound(2.0, 1000.0, 100.0)
    compute = roofline_bound(20.0, 1000.0, 100.0)
    assert bandwidth["machine_balance"] == 10
    assert bandwidth["bound_flops"] == 200 and bandwidth["regime"] == "bandwidth_bound"
    assert compute["bound_flops"] == 1000 and compute["regime"] == "compute_bound"


def test_balance_point():
    balanced = roofline_bound(10.0, 1000.0, 100.0)
    assert balanced["bandwidth_bound_flops"] == balanced["bound_flops"] == 1000
    assert balanced["regime"] == "compute_bound"


def test_invalid_resource_inputs():
    for index in range(3):
        for invalid in (0, -1, True, float("nan"), float("inf")):
            args = [2.0, 1000.0, 100.0]
            args[index] = invalid
            _expect_roofline_value_error(roofline_bound, *args)
    _expect_roofline_value_error(roofline_bound, 1e308, 1000.0, 1e308)


def test_relative_throughput():
    workload = {"arithmetic_intensity": 2.0}
    machine = roofline_bound(2.0, 1000.0, 100.0)
    for measured, expected in ((0.0, 0.0), (100.0, 0.5), (200.0, 1.0), (202.0, 1.01)):
        report = roofline_report(workload, machine, measured)
        assert abs(report["roofline_efficiency"] - expected) < 1e-12
        assert report["measurement_review_required"] == (expected > 1)
        assert report["regime"] == machine["regime"]


def test_invalid_report_inputs():
    workload = {"arithmetic_intensity": 2.0}
    machine = roofline_bound(2.0, 1000.0, 100.0)
    for invalid in (-1, True, float("nan"), float("inf")):
        _expect_roofline_value_error(roofline_report, workload, machine, invalid)
    _expect_roofline_value_error(roofline_report, {"arithmetic_intensity": 0}, machine, 1)
    _expect_roofline_value_error(roofline_report, workload, {**machine, "bound_flops": 0}, 1)
    _expect_roofline_value_error(roofline_report, workload, {**machine, "regime": "unknown"}, 1)


def run_roofline_tests():
    """Check the eight groups of behavior for the workload, the resource boundary, and the relative throughput."""
    for test in (test_matmul_workload, test_dtype_scaling, test_invalid_workload_inputs,
                 test_resource_regimes, test_balance_point, test_invalid_resource_inputs,
                 test_relative_throughput, test_invalid_report_inputs):
        test()
    print("✅ 工作量、资源分界与相对吞吐测试通过")


run_roofline_tests()
```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please try to complete the code and pass the tests on your own first.<br>
> If you run into difficulties, look down at the reference code and the analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
def matmul_workload(m: int, n: int, k: int, dtype_bytes: int) -> Dict[str, float]:
    """Compute the compute volume and the single-read/write model of a dense matrix multiplication."""
    if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0
           for value in (m, n, k, dtype_bytes)):
        raise ValueError("矩阵维度与元素字节数必须为正整数")
    # TODO 1: compute the matrix workload
    flops = float(2 * m * n * k)
    minimum_bytes = float((m * k + k * n + m * n) * dtype_bytes)
    return {"flops": flops, "minimum_bytes": minimum_bytes,
            "arithmetic_intensity": flops / minimum_bytes}


def roofline_bound(arithmetic_intensity: float, peak_flops: float,
                   bandwidth_bytes_per_s: float) -> Dict[str, object]:
    """Compute the resource limiting term in unified units; the balance point is assigned to the compute side by convention."""
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not isfinite(value) or value <= 0
           for value in (arithmetic_intensity, peak_flops, bandwidth_bytes_per_s)):
        raise ValueError("强度、计算吞吐与带宽必须为有限正数")
    bandwidth_bound = arithmetic_intensity * bandwidth_bytes_per_s
    if not isfinite(bandwidth_bound):
        raise ValueError("强度乘带宽超出有限数值范围")
    # TODO 2: choose the resource limiting term
    bound_flops = min(peak_flops, bandwidth_bound)
    regime = "bandwidth_bound" if bandwidth_bound < peak_flops else "compute_bound"
    return {"machine_balance": peak_flops / bandwidth_bytes_per_s,
            "bandwidth_bound_flops": bandwidth_bound,
            "bound_flops": bound_flops, "regime": regime}


def roofline_report(workload: Dict[str, float], machine: Dict[str, object],
                    measured_flops: float) -> Dict[str, object]:
    """Preserve the real relative ratio, and flag a check of the measurement conditions when it exceeds the reference."""
    values = (workload["arithmetic_intensity"], machine["bound_flops"], measured_flops)
    if any(isinstance(value, bool) or not isinstance(value, (int, float))
           or not isfinite(value) for value in values):
        raise ValueError("强度、资源参考与实测吞吐必须有限")
    if values[0] <= 0 or values[1] <= 0 or measured_flops < 0:
        raise ValueError("强度与资源参考为正，实测吞吐不能为负")
    if machine["regime"] not in {"bandwidth_bound", "compute_bound"}:
        raise ValueError("未知资源区间")
    # TODO 3: compute the relative throughput
    efficiency = measured_flops / machine["bound_flops"]
    return {"arithmetic_intensity": workload["arithmetic_intensity"],
            "regime": machine["regime"], "bound_flops": machine["bound_flops"],
            "measured_flops": measured_flops, "roofline_efficiency": efficiency,
            "measurement_review_required": efficiency > 1.0}
```

### Analysis

#### TODO 1: Compute the matrix workload

- Each output needs about $k$ multiply-adds, so the compute volume is about $2mnk$; the byte model adds the two inputs and one output and does not mistake the operation count for the moved volume.
- The reference implementation computes the two separately and then divides them to obtain the intensity; the rectangular and square tests check the shape relation, and the element-byte test requires the compute volume to stay unchanged while the moved volume changes proportionally.

#### TODO 2: Choose the resource limiting term

- The compute throughput and the intensity times the bandwidth jointly limit the result, so the smaller one is taken; equality is only a labeling convention and does not mean the bandwidth limit disappears.
- The reference implementation keeps the balance point and both limiting terms; the two-regime and balance-point tests check the comparison direction, and the invalid-input test rejects non-finite values and product overflow.

#### TODO 3: Compute the relative throughput

- The relative ratio directly divides the measured throughput by the resource reference; a value greater than 1 cannot be truncated to hide an empirical reference that is too low or measurement conditions that are inconsistent.
- The reference implementation returns both the ratio and a review flag; the tests cover zero throughput, equality with the reference, exceeding the reference, and invalid values, preventing invalid data from entering the judgment.
<a id="gpu-experiment"></a>

## Step 5: GPU mechanism experiment — measure this machine's bandwidth and compute reference

The CPU exercise computes the workload and the resource regime; the GPU experiment uses an on-device copy and two matrix multiplications of different sizes to measure the empirical bandwidth, the reference compute throughput, and the throughput of the evaluated operator. The copy byte count is computed as one read plus one write, not just the source tensor size.

| Learning question | Confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Which resource regime the model intensity falls into relative to this machine's reference | The compute volume, the single-read/write byte model, the balance point, and the relative ratio | The bandwidth, compute reference, and candidate throughput in the same environment; the current experiment does not record the hardware's actual traffic or verify the end-to-end benefit |

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

This experiment uses `PERF-CUDA-MECHANISM`; for the first run, create and preflight the environment according to the [topic Quickstart](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart), and register the results in the [experiment asset table](../topic_discussion/performance_analysis/experiment_assets.md).

| Configuration layer | Fixed setting in this section | Modification rule |
| --- | --- | --- |
| Runtime environment | A single CUDA GPU; `PERF-CUDA-MECHANISM`; reference device memory 8 GiB | Stop when the Profile preflight does not pass |
| Data source | On-device random FP32 tensors, no external download; the random seed is not fixed | Re-measurement does not guarantee element-wise identical inputs |
| Bandwidth reference | A 256 MiB source tensor and a target tensor of the same size, copied on the device | The traffic model is 512 MiB for read + write combined; it is not a hardware counter reading |
| Compute reference | A 4096 square matrix multiplication; `float32_matmul_precision=high` | This is FP32 storage plus the specified precision strategy; do not claim from it that full FP32 multiplication precision is used throughout |
| Evaluated operator | A 2048 square matrix multiplication, sampled separately from the reference | Use a new label after changing the shape, element type, or precision strategy |
| Measurement | 10 warmup runs, 20 formal measurements per category; median of CUDA event times | Sampling is currently grouped by copy, reference, and candidate rather than an alternating pairing; numerical error checks are not included |
| Result asset | `benchmarks/results/perf_roofline/<workload_id>_<run_label>.json` | Prevent overwrites; 5.3 can independently read historical results |

```python
RUN_MODE = "dry_run"  # Default dry_run; switch to real_gpu to establish this machine's empirical Roofline.
RUN_LABEL = "default"  # Default default; formal re-measurement uses a unique label and keeps historical results.
ENVIRONMENT_PROFILE = "PERF-CUDA-MECHANISM"  # Environment configuration ID that must pass before running.
SEMANTIC_ID = "PERF-ROOFLINE"  # Stable identifier of the mechanism page.
WORKLOAD_ID = "perf-empirical-roofline"  # Stable identifier of the empirical compute and bandwidth ceiling.
WORKLOAD_VERSION = "v2"  # v2 fixes the FP32 matmul precision strategy and unifies the result identity.
MATMUL_PRECISION = "high"  # Default high; after a change, the empirical compute ceiling cannot be compared directly with old results.
COPY_ELEMENTS = 64 * 1024 * 1024  # FP32 element count; the default copy is about 256 MiB.
PEAK_MATMUL_SIZE = 4096  # Side length of the square matrix that establishes the empirical compute ceiling; lower it and use a new label when memory is insufficient.
CANDIDATE_MATMUL_SIZE = 2048  # Side length of the square matrix for the evaluated matrix multiplication; it must be sampled separately from the ceiling measurement.
WARMUP_STEPS = 10  # Number of warmup runs that do not enter the formal results.
REPEAT_STEPS = 20  # Number of formal repetitions for the copy and each matrix multiplication.
RESULT_RELATIVE_DIR = "benchmarks/results/perf_roofline"  # Repository-relative directory of the result JSON.
```

### 5.2 Execute and save JSON

First validate the configuration and environment, then measure the copy, the reference matrix multiplication, and the evaluated matrix multiplication in groups. Stop when a record with the same label already exists; the default `dry_run` imports no CUDA framework and allocates no device tensors.

```python
from pathlib import Path
import json
import math
import statistics
import sys
import subprocess


def _gpu_matmul_workload(size, dtype_bytes=4):
    """Compute the square-matrix model with the same formula so the GPU experiment can run independently."""
    flops = float(2 * size ** 3)
    minimum_bytes = float(3 * size ** 2 * dtype_bytes)
    return {"flops": flops, "minimum_bytes": minimum_bytes,
            "arithmetic_intensity": flops / minimum_bytes}


def _gpu_roofline_report(workload, peak_flops, bandwidth_bytes_per_s, measured_flops):
    """Generate the ratio with the empirical reference, allowing the candidate to exceed the reference."""
    intensity = workload["arithmetic_intensity"]
    bandwidth_bound = intensity * bandwidth_bytes_per_s
    bound_flops = min(peak_flops, bandwidth_bound)
    regime = "bandwidth_bound" if bandwidth_bound < peak_flops else "compute_bound"
    return {
        "arithmetic_intensity": intensity,
        "machine_balance": peak_flops / bandwidth_bytes_per_s,
        "regime": regime,
        "bound_flops": bound_flops,
        "measured_flops": measured_flops,
        "roofline_efficiency": measured_flops / bound_flops,
    }

if RUN_MODE not in {"dry_run", "real_gpu"}:
    raise ValueError("RUN_MODE 只能为 dry_run 或 real_gpu")
for name, value in {"COPY_ELEMENTS": COPY_ELEMENTS, "PEAK_MATMUL_SIZE": PEAK_MATMUL_SIZE,
                    "CANDIDATE_MATMUL_SIZE": CANDIDATE_MATMUL_SIZE,
                    "WARMUP_STEPS": WARMUP_STEPS, "REPEAT_STEPS": REPEAT_STEPS}.items():
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} 必须为正整数")
if MATMUL_PRECISION not in {"highest", "high", "medium"}:
    raise ValueError("未知矩阵乘法精度策略")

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
        raise RuntimeError("PERF-ROOFLINE 真实实验需要 CUDA GPU")

    device = torch.device("cuda")
    torch.set_float32_matmul_precision(MATMUL_PRECISION)
    copy_source = torch.randn(COPY_ELEMENTS, device=device, dtype=torch.float32)
    copy_target = torch.empty_like(copy_source)
    peak_left = torch.randn(PEAK_MATMUL_SIZE, PEAK_MATMUL_SIZE, device=device, dtype=torch.float32)
    peak_right = torch.randn_like(peak_left)
    candidate_left = torch.randn(CANDIDATE_MATMUL_SIZE, CANDIDATE_MATMUL_SIZE, device=device, dtype=torch.float32)
    candidate_right = torch.randn_like(candidate_left)

    def elapsed_ms(operation):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        operation()
        end.record()
        end.synchronize()
        return float(start.elapsed_time(end))

    copy_op = lambda: copy_target.copy_(copy_source)
    peak_matmul_op = lambda: torch.mm(peak_left, peak_right)
    candidate_matmul_op = lambda: torch.mm(candidate_left, candidate_right)
    for _ in range(WARMUP_STEPS):
        elapsed_ms(copy_op)
        elapsed_ms(peak_matmul_op)
        elapsed_ms(candidate_matmul_op)
    copy_samples_ms = [elapsed_ms(copy_op) for _ in range(REPEAT_STEPS)]
    peak_matmul_samples_ms = [elapsed_ms(peak_matmul_op) for _ in range(REPEAT_STEPS)]
    candidate_matmul_samples_ms = [elapsed_ms(candidate_matmul_op) for _ in range(REPEAT_STEPS)]
    copy_median_s = statistics.median(copy_samples_ms) / 1000.0
    peak_matmul_median_s = statistics.median(peak_matmul_samples_ms) / 1000.0
    candidate_matmul_median_s = statistics.median(candidate_matmul_samples_ms) / 1000.0
    copy_bytes = 2 * COPY_ELEMENTS * 4
    measured_bandwidth = copy_bytes / copy_median_s
    peak_workload = _gpu_matmul_workload(PEAK_MATMUL_SIZE)
    candidate_workload = _gpu_matmul_workload(CANDIDATE_MATMUL_SIZE)
    empirical_compute_ceiling = peak_workload["flops"] / peak_matmul_median_s
    candidate_measured_compute = candidate_workload["flops"] / candidate_matmul_median_s
    report = _gpu_roofline_report(
        candidate_workload, empirical_compute_ceiling, measured_bandwidth, candidate_measured_compute
    )

    result_dir.mkdir(parents=True, exist_ok=True)
    valid_measurement = all(math.isfinite(value) and value > 0 for value in (measured_bandwidth, empirical_compute_ceiling, candidate_measured_compute))
    record = {
        "schema_version": "performance-roofline-mechanism/v2",
        "profile_id": ENVIRONMENT_PROFILE,
        "semantic_id": SEMANTIC_ID,
        "run_label": RUN_LABEL,
        "framework": {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda},
        "hardware": {"device": torch.cuda.get_device_name(0), "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory},
        "workload": {"id": WORKLOAD_ID, "version": WORKLOAD_VERSION, "copy_elements": COPY_ELEMENTS, "peak_matmul_size": PEAK_MATMUL_SIZE, "candidate_matmul_size": CANDIDATE_MATMUL_SIZE, "matmul_precision": MATMUL_PRECISION, "warmup_steps": WARMUP_STEPS, "repeat_steps": REPEAT_STEPS},
        "empirical_ceilings": {"bandwidth_bytes_per_s": measured_bandwidth, "compute_flops_per_s": empirical_compute_ceiling},
        "metrics": {"copy_samples_ms": copy_samples_ms, "peak_matmul_samples_ms": peak_matmul_samples_ms, "candidate_matmul_samples_ms": candidate_matmul_samples_ms, "candidate_workload": candidate_workload, "roofline": report},
        "failure": None,
        "evidence_level": "local_mechanism_benchmark",
        "decision": "ready_for_bottleneck_hypothesis" if valid_measurement else "reject_invalid_measurement",
    }
    save_json_record_once(result_path, record)
else:
    print("⏭️ RUN_MODE=dry_run；未执行 GPU Roofline 实验。")
```

### 5.3 Read the results

After changing `RUN_LABEL` to an existing one, read directly without enabling `real_gpu`. First check the version and measurement conditions, then inspect the three sample categories and the reference ratio; the historical field `empirical_ceilings` keeps its original name and is interpreted as an empirical reference.

```python
from pathlib import Path
import json
from tools.project_runtime import resolve_project_root

result_path = resolve_project_root() / RESULT_RELATIVE_DIR / f"{WORKLOAD_ID}_{RUN_LABEL}.json"
if not result_path.is_file():
    if RUN_MODE == "real_gpu":
        raise FileNotFoundError(f"未找到结果：{result_path}")
    roofline_record = {"status": "not_run", "result_path": str(result_path)}
    print(roofline_record)
else:
    roofline_record = json.loads(result_path.read_text(encoding="utf-8"))
    print(json.dumps({key: roofline_record.get(key) for key in (
        "schema_version", "run_label", "framework", "hardware", "workload",
        "failure", "evidence_level", "decision", "empirical_ceilings",
    )}, ensure_ascii=False, indent=2))
    print("模型与相对吞吐：", roofline_record.get("metrics", {}).get("roofline"))
    print("测量对象 | 轮次 | CUDA 时间 ms")
    for name in ("copy_samples_ms", "peak_matmul_samples_ms", "candidate_matmul_samples_ms"):
        for index, value in enumerate(roofline_record.get("metrics", {}).get(name, []), 1):
            print(name, index, value)
```

### 5.4 Interpret the evidence and make a decision

This is currently registered as [rtx5070ti_roofline_v1](../../benchmarks/results/perf_roofline/perf-empirical-roofline_rtx5070ti_roofline_v1.json), with workload version v2. The RTX 5070 Ti measurement established the empirical bandwidth and empirical compute reference in the same environment. The Roofline model built from that reference places the 2048 square-matrix candidate in the compute-side constrained regime, and the measured throughput is close to the reference value. The candidate and the reference use different matrix sizes, so the existing record is insufficient to distinguish how much of the difference comes from shape, sampling fluctuation, and other factors.

| Observation | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Empirical resource reference | Empirical bandwidth, empirical compute throughput, and machine balance point | 394.76 GB/s; 20.04 TFLOP/s; 50.75 FLOPs/Byte | These values serve as the empirical reference for the current environment and measurement shape, not as a strict upper bound |
| Resource regime | Arithmetic intensity and `regime` | 341.33 FLOPs/Byte; `compute_bound` | The candidate intensity is clearly above the machine balance point; per the model, check the compute path first and use the actual traffic to verify the movement assumption |
| Throughput relative to the reference | Measured throughput / empirical compute reference | 20.12 TFLOP/s; ratio 1.004 | The candidate is about 0.4% higher than the reference; it is close to the empirical reference value, and the source of the difference has not been verified separately |
| End-to-end consistency | Operator regime and critical-path position | This page only forms an operator-level resource hypothesis | The execution timeline is still needed to confirm whether this matrix multiplication lies on the critical path of the target workload |
## Related Reading

To consult the original model or analysis tools, or to locate a bottleneck from measurements, continue with the following material.

- [Roofline: An Insightful Visual Performance Model](https://doi.org/10.1145/1498765.1498785)
- [NVIDIA Nsight Compute Roofline Charts](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#roofline-charts)
- [Performance Analysis · 05 Bottleneck Attribution](../topic_discussion/performance_analysis/05_bottleneck_attribution.md)