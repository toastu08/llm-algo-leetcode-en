# 11. CUDA Graph and JIT Compile | CUDA Graph 与 JIT 编译

**Difficulty:** Advanced | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `CUDA Graph`, `JIT`, `submission overhead` | **Audience:** learners who understand asynchronous submission and Stream dependencies

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/11_CUDA_Graph_and_JIT_Compile.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

When one round of computation contains many short operations, the CPU still has to submit the same set of tasks repeatedly even if device computation is fast. CUDA Graph re-executes a captured sequence of operations to reduce per-submission overhead; compilation fusion may change the number of operations and intermediate reads and writes. Start by screening candidates with a time model, then update inputs in fixed buffers, verify replay results, and finally compare preparation cost with steady-state time.

<a id="runtime-environment"></a>

## Runtime Environment

- **CPU exercise:** Use [BASE-CPU](../guide.md#base-cpu) to complete candidate screening and boundary tests.
- **GPU verification and measurement:** Reuse an existing CUDA PyTorch environment, for example [PERF-CUDA-MECHANISM](../topic_discussion/performance_analysis/quickstart.md#perf-cuda-mechanism-quickstart); an existing `llm_algo_cnb_gpu` can also be entered via the [operator environment check](../topic_discussion/operator_optimization/quickstart.md#triton-environment). Use the PyTorch Runtime, and no CUDA C++ extension needs to be compiled. Standalone GPU units are executed by `--mode benchmark`, while ordinary problem/answer tests run on CPU only.

## Prerequisite Reading

First look at task submission and Stream dependencies in [10. PyTorch CUDA Streams and Transfer](./10_PyTorch_CUDA_Streams_and_Transfer.md), then decide whether a Graph can be used when the same workflow is executed repeatedly.
## Step 1: How do per-submission execution and replay perform the same set of operations?

Suppose a fixed workflow executes addition, multiplication, and a reduction in sequence. Ordinary execution has the host submit each item every round, and the device executes according to dependencies; the host can keep submitting while the device is busy, so the two sides' times may overlap. When operations are very short and the host has not yet submitted a successor task, the device may also wait.

CUDA Graph first captures this set of operations and their dependencies, then resubmits the entire graph. The figure below compares only the steady-state submission method, and block widths do not represent measured duration. The device still performs the same set of computations; how much workflow completion time is saved depends on how much of the per-submission cost was originally exposed on the critical path.

![Per-operation submission and whole-graph replay preserve the same device dependencies](../public/04_CUDA_and_System_Optimization/cuda_graph_submission_replay.svg)
## Step 2: Distinguish code compilation, graph capture, and repeated execution

Code compilation changes how operations are implemented, graph capture records a set of operations and their dependencies, and replay resubmits this set of captured tasks. They can be combined, and some compilation backends also use Graphs; when comparing ordinary submission with an explicit Graph, first keep the workflow and operation implementation identical, so that the effect of the submission method is easy to explain.

Preparation cost must be considered together with the number of executions. Using a set of constructed values: the ordinary path takes 1 ms per round, the Graph steady state takes 0.8 ms per round, with an extra 20 ms of preparation, and after 100 repeats the two are both 100 ms; only beyond 100 does it begin to offset the preparation cost. This explains why short tasks and long-running services may choose different paths; below, the mechanisms are listed together with the preparatory work each must account for.

| Mechanism | What it changes | Preparation cost accounted for separately |
| --- | --- | --- |
| Triton JIT | Compiles kernel source and configuration into device code | First compilation and the corresponding cache |
| PyTorch compilation optimization | May fuse operators, change intermediate reads and writes, or select an execution implementation | Compilation, specialization, and recompilation |
| CUDA Graph replay | Repeats execution according to captured dependencies, reducing per-item submission | Warmup, capture, and graph instantiation |

## Step 3: Keep addresses and dependencies, update the contents of buffers

Capture records the addresses and execution dependencies used by the operations. When processing a fixed 4096 elements, new values can be written into the original input buffer, then replayed and the original output read; if a Python variable is merely pointed at another block of memory, the graph still reads the old address. Input, output, and temporary buffers must all remain valid during replay, and input updates must precede the current round's reads. When the batch changes to another shape, it may be necessary to match another graph, pad to an existing bucket, or fall back to the ordinary path; padding adds invalid computation, multiple graphs consume resources, and recapture also has a preparation cost.

Comparisons must also preserve the same timing boundary. CPU submission and GPU work may overlap, and the two cannot simply be added together as end-to-end time; the CPU exercise therefore uses a non-overlapping serial estimate that only produces candidates to be measured. GPU measurement uses host wall-clock timing between synchronization boundaries of the same workflow, separating capture preparation from the steady state; CUDA Events can help observe device intervals, but device time alone cannot confirm that host submission cost has decreased.


![Updating the contents of the original static addresses versus merely rebinding variables](../public/04_CUDA_and_System_Optimization/graph_static_address_input_update.svg)
## Step 4: Implement submission-share and replay-candidate screening

Given the host submission time and device work time in the serial estimate, plus whether execution repeats and whether the buffers are stable, complete the three local judgments. The default threshold of 20% is used only for screening in this exercise and does not predict the speedup factor.

| TODO / Function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `assess_graph_candidate` | Validate times and threshold | Times finite and non-negative, sum finite and positive; threshold in the closed interval [0,1] | Zero values, negative values, non-finite values, overflow, and invalid thresholds |
| TODO 2 · `assess_graph_candidate` | Compute the submission share in the serial model | Preserve computation precision, retaining six decimal places only on return | 0%, 100%, and exactly the threshold |
| TODO 3 · `assess_graph_candidate` | Combine repeatability, stability, and share into a recommendation | All three conditions must hold to recommend measurement; threshold comparison uses unrounded values | Non-repeating, unstable, low share, and rounding boundaries |


```python
import json
import math
import statistics

from pathlib import Path
from tools.project_runtime import resolve_project_root, save_json_record_once

```


```python
def assess_graph_candidate(cpu_submit_ms, gpu_work_ms, repeated, stable_io, minimum_submission_share=0.2):
    """Screen workflows worth measuring with Graph using a serial-time estimate; does not predict performance gains."""
    # ==========================================
    # TODO 1: Validate times and threshold
    # Purpose: exclude invalid times, non-positive totals, and out-of-range thresholds so that the share is defined.
    # Note: check finiteness separately; the sum of two finite times may also overflow.
    # valid_inputs = ???  # whether times, total, and threshold satisfy the constraints
    # ==========================================
    valid_inputs = None
    if valid_inputs is None:
        raise NotImplementedError("请完成 TODO 1：valid_inputs")
    if not valid_inputs:
        raise ValueError("时间须有限非负、总和为正，阈值须在 [0,1]")
    if not isinstance(repeated, bool) or not isinstance(stable_io, bool):
        raise ValueError("repeated 和 stable_io 必须为布尔值")

    # ==========================================
    # TODO 2: Compute the submission share in the serial estimate
    # Purpose: derive the unrounded share from cpu_submit_ms and gpu_work_ms.
    # share = ???  # host submission's proportion of the serial total time
    # ==========================================
    share = None
    if share is None:
        raise NotImplementedError("请完成 TODO 2：share")

    # ==========================================
    # TODO 3: Combine replay-candidate conditions
    # Purpose: combine repeated, stable_io, and share to decide whether measurement is worthwhile.
    # Note: the threshold is inclusive; use the unrounded share for the decision.
    # recommend_graph = ???  # whether all three gates hold at the same time
    # ==========================================
    recommend_graph = None
    if recommend_graph is None:
        raise NotImplementedError("请完成 TODO 3：recommend_graph")
    return {
        "submission_share": round(share, 6),
        "recommendation": "benchmark_graph" if recommend_graph else "keep_standard_path",
    }
```

## Tests

```python
def test_graph_candidate_assessment():
    """Recommend only when all three gates hold; repeatability and stability are each indispensable."""
    assert assess_graph_candidate(2, 3, True, True) == {
        "submission_share": 0.4, "recommendation": "benchmark_graph",
    }
    for args in [(1, 9, True, True), (4, 1, False, True), (4, 1, True, False)]:
        assert assess_graph_candidate(*args)["recommendation"] == "keep_standard_path"


def test_graph_threshold_boundaries():
    """The threshold is inclusive; the decision uses the raw share, not the six-decimal display value."""
    assert assess_graph_candidate(2, 8, True, True)["recommendation"] == "benchmark_graph"
    assert assess_graph_candidate(0, 1, True, True)["submission_share"] == 0.0
    assert assess_graph_candidate(1, 0, True, True, 1)["recommendation"] == "benchmark_graph"
    assert assess_graph_candidate(0, 1, True, True, 0)["recommendation"] == "benchmark_graph"
    row = assess_graph_candidate(0.19999996, 0.80000004, True, True)
    assert row["submission_share"] == 0.2
    assert row["recommendation"] == "keep_standard_path"


def test_graph_invalid_inputs():
    """Reject non-finite values, negative numbers, an overflowing total, invalid thresholds, and non-boolean gates."""
    cases = [
        (0, 0, True, True, 0.2), (-1, 2, True, True, 0.2),
        (float("nan"), 1, True, True, 0.2), (1, float("inf"), True, True, 0.2),
        (1e308, 1e308, True, True, 0.2), (1, 2, True, True, -0.1),
        (1, 2, True, True, 1.1), (1, 2, True, True, float("nan")),
        (1, 2, True, True, float("inf")), (1, 2, True, False, "0.2"),
        (None, 2, True, True, 0.2), (True, 2, True, True, 0.2),
        (1, 2, True, True, True), (1, 2, 1, True, 0.2),
        (1, 2, True, "yes", 0.2),
    ]
    for args in cases:
        try:
            assess_graph_candidate(*args)
        except ValueError:
            continue
        raise AssertionError(f"未拒绝非法输入：{args}")


test_graph_candidate_assessment()
test_graph_threshold_boundaries()
test_graph_invalid_inputs()
print("PASS: CPU 串行估算、候选门槛及边界测试通过。")
```

---

🛑 **STOP HERE** 🛑

Complete the problem area first, then look at the reference implementation.
## Reference Code and Analysis

### Code

```python
def assess_graph_candidate(cpu_submit_ms, gpu_work_ms, repeated, stable_io, minimum_submission_share=0.2):
    """Screen workflows worth measuring with Graph using a serial-time estimate; does not predict performance gains."""
    # ==========================================
    # TODO 1: Validate times and threshold
    # Purpose: exclude invalid times, non-positive totals, and out-of-range thresholds so that the share is defined.
    # Note: check finiteness separately; the sum of two finite times may also overflow.
    # valid_inputs = ???  # whether times, total, and threshold satisfy the constraints
    # ==========================================
    valid_inputs = (
        all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0
            for value in (cpu_submit_ms, gpu_work_ms)
        )
        and math.isfinite(cpu_submit_ms + gpu_work_ms)
        and cpu_submit_ms + gpu_work_ms > 0
        and isinstance(minimum_submission_share, (int, float))
        and not isinstance(minimum_submission_share, bool)
        and math.isfinite(minimum_submission_share)
        and 0 <= minimum_submission_share <= 1
    )
    if valid_inputs is None:
        raise NotImplementedError("请完成 TODO 1：valid_inputs")
    if not valid_inputs:
        raise ValueError("时间须有限非负、总和为正，阈值须在 [0,1]")
    if not isinstance(repeated, bool) or not isinstance(stable_io, bool):
        raise ValueError("repeated 和 stable_io 必须为布尔值")

    # ==========================================
    # TODO 2: Compute the submission share in the serial estimate
    # Purpose: derive the unrounded share from cpu_submit_ms and gpu_work_ms.
    # share = ???  # host submission's proportion of the serial total time
    # ==========================================
    share = cpu_submit_ms / (cpu_submit_ms + gpu_work_ms)
    if share is None:
        raise NotImplementedError("请完成 TODO 2：share")

    # ==========================================
    # TODO 3: Combine replay-candidate conditions
    # Purpose: combine repeated, stable_io, and share to decide whether measurement is worthwhile.
    # Note: the threshold is inclusive; use the unrounded share for the decision.
    # recommend_graph = ???  # whether all three gates hold at the same time
    # ==========================================
    recommend_graph = repeated and stable_io and share >= minimum_submission_share
    if recommend_graph is None:
        raise NotImplementedError("请完成 TODO 3：recommend_graph")
    return {
        "submission_share": round(share, 6),
        "recommendation": "benchmark_graph" if recommend_graph else "keep_standard_path",
    }
```

### Analysis

#### TODO 1: Validate serial times and threshold

- The two times may each be zero, but the sum must be finite and positive; the threshold lies in the closed interval [0,1], and repeatability and stability must be explicit booleans to form a valid screening condition.
- The invalid-input tests check both a zero sum and overflow when two finite large numbers are added; the non-boolean gate cases prevent integers or strings from being implicitly treated as a valid declaration.

#### TODO 2: Compute the unrounded submission share

- Submission time divided by the serial total time gives the raw share; zero submission and zero device time correspond to 0 and 1 respectively. Round only when returning the display value, and do not let display precision change subsequent judgments.
- 0.19999996 displays as 0.2 and should still be below the default threshold; this boundary case can reveal an incorrect recommendation caused by rounding before comparison.

#### TODO 3: Combine conditions into a measurement recommendation

- Only when repeated execution, stable buffers, and a raw share reaching the threshold all hold does the workflow become a candidate for paired Graph measurement; equality with the threshold also satisfies the condition.
- The tests disable repeatability or stability separately, then check low-share and exactly-at-boundary inputs, confirming that every condition participates in the judgment. The result is only a recommendation for measurement, not a speedup prediction.


## Step 5: Compare completion times of ordinary submission and Graph replay (optional)

The serial share can only screen out workflows worth trying. Here, first let a fixed buffer receive different inputs and check whether Graph replay produces new results, then compare ordinary submission and whole-graph replay of the same short operation chain, accounting separately for the one-time capture cost and the savings from repeated execution.

### 5.1 Environment and fixed workload

Use the [Operator Optimization Quickstart](../topic_discussion/operator_optimization/quickstart.md#triton-environment) to prepare the environment and repository runtime; device and toolchain requirements follow this page's runtime environment; existing records are in the [experiment asset table](../topic_discussion/operator_optimization/experiment_assets.md). The read only checks the JSON; the whole page still requires importing the frameworks used in this section.

Fix an FP32 short operation chain and capture each shape separately; first replace three sets of input values and clear the output to check replay, then compare ordinary submission with Graph. Record the capture and first-replay cost.

| Configuration or protocol | Default value and meaning | Modification rule |
| --- | --- | --- |
| Mode, label, and result | read; default; a record already exists at the root | Change to measure for measurement, using a unique label and a new file name |
| Workload | 4096/65536 FP32 elements, 16-step operation chain | Changing the length or chain length requires recapture and saving results separately |
| Repetition strategy | Warmup, window count, and six rounds in forward/reverse or AB/BA pairing | Counts are configured together below; the number of rounds must be a positive even number |
| Comparison requirement | Numerical checks pass first, then execution, resources, and time are interpreted | Thresholds follow the given implementation; slower samples are also retained |


```python
RUN_MODE = "read"  # By default read loads an existing record; switch to measure to run the device experiment.
RUN_LABEL = "default"  # Defaults to default; before measuring, change to a unique alphanumeric label that may contain underscores or hyphens.
RESULT_PATH = "benchmarks/results/18_cuda_graph_replay_rtx5070ti_20261110.json"  # Defaults to an existing record; use a new file name for measurement, overwriting is refused.
N_ELEMENTS = (4096, 65536)  # Defaults to two element counts; each is captured independently, and changing them requires saving a separate record.
CHAIN_STEPS = 16  # Defaults to 16 steps of addition and multiplication; changing it changes the workflow accordingly.
WARMUP = 3  # Defaults to warming up the side Stream 3 times; does not enter the steady-state window.
ITERATIONS = 50  # Defaults to repeating the same workflow 50 times per window.
REPEATS = 6  # Defaults to 6 rounds; use a positive even number to balance ordinary-first and Graph-first.

```

### 5.2 Execute and save results

Under fixed addresses, replace three sets of input values in turn, clear the output, and replay, to detect incorrect reuse of old results. After correctness passes, compare ordinary submission and Graph at two fixed shapes, swapping the order each round. Capture, instantiation, and first replay together count as preparation time; warmup, allocation, input update, and independent reference computation do not enter the steady-state window. Synchronization is placed only at the two ends of the timing window, and the same workflow repeats within the window.

measure mode checks the new label and output path before executing, and saves exclusively only after completion; read mode skips device execution. Numerical, compilation, or timing exceptions are retained as failures, and existing results are not overwritten.


```python
def run_graph_replay_benchmark():
    """First verify replay after updating inputs, then measure completion times of the same fixed workflow in pairs."""
    import json
    import statistics
    import time
    import torch

    if not torch.cuda.is_available():
        print("SKIPPED: Graph 捕获、重放和性能测量需要 CUDA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    for value in (*N_ELEMENTS, CHAIN_STEPS, WARMUP, ITERATIONS, REPEATS):
        if not isinstance(value, int) or value <= 0:
            raise ValueError("元素数、链长度、预热及测量轮数必须为正整数")

    device = torch.device("cuda")
    rows = []

    def workload(source, output, temporary):
        """Execute the same allocation-free arithmetic chain on the static buffers."""
        current = source
        for _ in range(CHAIN_STEPS):
            torch.add(current, 0.125, out=temporary)
            torch.mul(temporary, 0.99, out=output)
            current = output

    def reference(source):
        """Generate reference values independently, without using the captured output buffer."""
        value = source.clone()
        for _ in range(CHAIN_STEPS):
            value = (value + 0.125) * 0.99
        return value

    def completion_ms(callback):
        """Wall-clock time between synchronization boundaries, divided by the same execution count."""
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for _ in range(ITERATIONS):
            callback()
        torch.cuda.synchronize(device)
        return (time.perf_counter() - start) * 1000 / ITERATIONS

    with torch.no_grad():
        for size in N_ELEMENTS:
            x = torch.zeros(size, device=device, dtype=torch.float32)
            y = torch.empty_like(x)
            temporary = torch.empty_like(x)
            addresses = (x.data_ptr(), y.data_ptr(), temporary.data_ptr())
            current_stream = torch.cuda.current_stream(device)
            warmup_stream = torch.cuda.Stream(device=device)
            warmup_stream.wait_stream(current_stream)
            with torch.cuda.stream(warmup_stream):
                for _ in range(WARMUP):
                    workload(x, y, temporary)
            current_stream.wait_stream(warmup_stream)
            torch.cuda.synchronize(device)

            graph = torch.cuda.CUDAGraph()
            start = time.perf_counter()
            with torch.cuda.graph(graph):
                workload(x, y, temporary)
            graph.replay()
            torch.cuda.synchronize(device)
            capture_and_first_replay_ms = (time.perf_counter() - start) * 1000

            max_error = 0.0
            for value in (-0.5, 0.0, 0.75):
                x.fill_(value)
                expected = reference(x)
                y.fill_(float("nan"))  # Without a real replay, the previous output must not be misread.
                graph.replay()
                torch.cuda.synchronize(device)
                assert addresses == (x.data_ptr(), y.data_ptr(), temporary.data_ptr())
                assert y.shape == x.shape and y.dtype == x.dtype and y.device == x.device
                torch.testing.assert_close(y, expected, atol=1e-6, rtol=1e-5)
                max_error = max(max_error, (y - expected).abs().max().item())

            x.fill_(0.25)
            expected = reference(x)
            for _ in range(WARMUP):
                workload(x, y, temporary)
                graph.replay()
            pairs = []
            for repeat in range(REPEATS):
                order = ("eager", "graph") if repeat % 2 == 0 else ("graph", "eager")
                measured = {}
                for name in order:
                    callback = (lambda: workload(x, y, temporary)) if name == "eager" else graph.replay
                    measured[name] = completion_ms(callback)
                    torch.testing.assert_close(y, expected, atol=1e-6, rtol=1e-5)
                pairs.append({
                    "repeat": repeat + 1, "order": list(order),
                    "eager_completion_ms": measured["eager"],
                    "graph_completion_ms": measured["graph"],
                    "speedup": measured["eager"] / measured["graph"],
                })

            eager_ms = statistics.median(p["eager_completion_ms"] for p in pairs)
            graph_ms = statistics.median(p["graph_completion_ms"] for p in pairs)
            saving_ms = eager_ms - graph_ms
            rows.append({
                "elements": size, "dtype": str(x.dtype),
                "correctness": "passed", "max_abs_error": max_error,
                "capture_and_first_replay_ms": capture_and_first_replay_ms,
                "eager_median_ms": eager_ms, "graph_median_ms": graph_ms,
                "median_paired_speedup": statistics.median(p["speedup"] for p in pairs),
                "estimated_setup_amortization_calls": (
                    math.ceil(capture_and_first_replay_ms / saving_ms) if saving_ms > 0 else None
                ),
                "decision": "steady_state_candidate" if saving_ms > 0 else "no_steady_state_gain",
                "pairs": pairs,
            })
            del graph  # Recapture for the next shape; the buffer lifetime covers all replays.

    report = {
        "status": "measured", "evidence_scope": "local_fixed_workflow",
        "device": torch.cuda.get_device_name(device),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "chain_steps": CHAIN_STEPS, "warmup": WARMUP,
        "iterations": ITERATIONS, "repeats": REPEATS,
        "timing": "host_wall_clock_with_device_sync_at_window_boundaries",
        "input_update_in_timed_window": False, "rows": rows,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report



```


```python
relative_result = Path(RESULT_PATH)
if relative_result.is_absolute() or ".." in relative_result.parts:
    raise ValueError("结果路径须为仓库内相对路径")
project_root = resolve_project_root()
if not (project_root / "03_Triton_Kernels").is_dir():
    raise RuntimeError("未定位到仓库，请按Quickstart注册仓库运行时")
result_path = (project_root / relative_result).resolve()
if not result_path.is_relative_to((project_root / "benchmarks/results").resolve()):
    raise ValueError("结果必须位于根目录benchmarks/results")
if RUN_MODE not in {"read", "measure"}:
    raise ValueError("RUN_MODE仅支持read或measure")
if RUN_MODE == "measure":
    if (RUN_LABEL == "default" or not RUN_LABEL
            or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in RUN_LABEL)):
        raise ValueError("测量前请填写唯一的字母数字标签")
    if result_path.exists():
        raise FileExistsError(f"已有结果不得覆盖，请更换RESULT_PATH：{result_path}")
    if type(REPEATS) is not int or REPEATS <= 0 or REPEATS % 2:
        raise ValueError("REPEATS须为正的偶数")
    if any(type(v) is not int or v <= 0 for v in (*N_ELEMENTS, CHAIN_STEPS, WARMUP, ITERATIONS)):
        raise ValueError("元素数、链长、预热和窗口次数须为正整数")
    measured = run_graph_replay_benchmark()
    if measured["status"] != "measured":
        raise RuntimeError("设备实验未完成，不保存成功记录")
    payload = {
        "schema_version": "tutorial-local-benchmark-record/v1",
        "provenance": {"kind": "notebook_execution", "run_label": RUN_LABEL,
                       "notebook": "04_CUDA_and_System_Optimization/11_CUDA_Graph_and_JIT_Compile.ipynb"},
        "report": measured,
    }
    save_json_record_once(result_path, payload)
    print(f"已保存：{result_path}")
else:
    print(f"读取已有记录，不执行设备实验：{result_path}")

```

### 5.3 Read and verify results

After running the imports and the 5.1 configuration, the read cell below can be run directly without executing 5.2. It verifies samples, pairing order, and summary values according to the record's own protocol, then displays the record's comparison results.


```python
relative_result = Path(RESULT_PATH)
if relative_result.is_absolute() or ".." in relative_result.parts:
    raise ValueError("结果路径须为仓库内相对路径")
project_root = resolve_project_root()
if not (project_root / "03_Triton_Kernels").is_dir():
    raise RuntimeError("未定位到仓库，请按Quickstart注册仓库运行时")
result_path = (project_root / relative_result).resolve()
if not result_path.is_relative_to((project_root / "benchmarks/results").resolve()):
    raise ValueError("结果必须位于根目录benchmarks/results")
record = json.loads(result_path.read_text(encoding="utf-8"))
report = record.get("report", record)
assert report["status"] == "measured" and report["rows"]
assert type(report["repeats"]) is int and report["repeats"] > 0 and report["repeats"] % 2 == 0
assert report["timing"] == "host_wall_clock_with_device_sync_at_window_boundaries"
assert report["input_update_in_timed_window"] is False
assert report["chain_steps"] > 0 and report["iterations"] > 0
seen_sizes = set()
for row in report["rows"]:
    assert row["elements"] > 0 and row["elements"] not in seen_sizes
    seen_sizes.add(row["elements"])
    assert row["correctness"] == "passed" and math.isfinite(row["max_abs_error"])
    assert row["max_abs_error"] >= 0 and row["capture_and_first_replay_ms"] >= 0
    pairs = row["pairs"]
    assert len(pairs) == report["repeats"]
    for index, pair in enumerate(pairs, 1):
        assert pair["repeat"] == index
        assert pair["order"] == (["eager", "graph"] if index % 2 else ["graph", "eager"])
        a, b = pair["eager_completion_ms"], pair["graph_completion_ms"]
        assert math.isfinite(a) and a > 0 and math.isfinite(b) and b > 0
        assert math.isclose(pair["speedup"], a / b, rel_tol=1e-12)
    eager = statistics.median(p["eager_completion_ms"] for p in pairs)
    graph = statistics.median(p["graph_completion_ms"] for p in pairs)
    assert math.isclose(row["eager_median_ms"], eager, rel_tol=1e-12)
    assert math.isclose(row["graph_median_ms"], graph, rel_tol=1e-12)
    assert math.isclose(row["median_paired_speedup"], statistics.median(p["speedup"] for p in pairs), rel_tol=1e-12)
    estimate = math.ceil(row["capture_and_first_replay_ms"] / (eager - graph)) if eager > graph else None
    assert row["estimated_setup_amortization_calls"] == estimate
summary = [{"elements": r["elements"], "eager_ms": r["eager_median_ms"],
            "graph_ms": r["graph_median_ms"], "paired_ratio": r["median_paired_speedup"],
            "setup_calls": r["estimated_setup_amortization_calls"]} for r in report["rows"]]

print(json.dumps({"status": "record_checked", "source": RESULT_PATH,
                  "device": report["device"], "repeats": report["repeats"], "rows": summary},
                 ensure_ascii=False, indent=2))

```

### 5.4 Interpret results and applicability conditions

First look at `correctness` and the input-update error for each shape, then read the per-round `pairs`: the latency speedup uses the ordinary path's time divided by the Graph time, and only a value above 1 indicates that the round's completion time decreased. The six paired rounds are only for observing local trends on this machine and do not constitute proof of stability or a serving SLO; no steady-state gain is also a valid conclusion.

`estimated_setup_amortization_calls` divides this capture and first-replay time by the steady-state per-round savings and is only an amortization estimate of the recorded preparation cost; warmup, allocation, and application initialization are counted separately, and it is recorded as empty when the steady state is not faster. Actual serving must also add input updates, batch shape changes, bucketing, and queueing costs.

On an RTX 5070 Ti Laptop GPU with PyTorch 2.11.0+cu128, both shapes of the FP32 short operation chain passed the replay check after updating inputs, with a maximum absolute error of 0. Each shape was warmed up 3 times, each timing window repeated the workflow 50 times, and then the order of ordinary/Graph was swapped to measure 6 rounds; the full configuration and per-round data are in the [registry record](../../benchmarks/results/18_cuda_graph_replay_rtx5070ti_20261110.json), sourced from terminal output provided on 2026-11-10.

The speedup is first computed per round as ordinary time / Graph time, then the median is taken, so it is not required to equal the ratio of the two columns' median times. The results support this fixed workflow as a steady-state candidate; input updates do not enter the timing window, and the amortization of about 9 calls also covers only the recorded capture and first-replay cost. Complete models, dynamic batches, or serving requests still need their own re-measurement and cannot directly adopt the multipliers in the table.

| Elements | Ordinary path median time (ms) | Graph median time (ms) | Median paired speedup | Capture and first replay (ms) | Estimated amortization calls |
| --- | --- | --- | --- | --- | --- |
| 4096 | 0.107727 | 0.026714 | 4.03× | 0.707 | 9 |
| 65536 | 0.108104 | 0.030793 | 3.51× | 0.650 | 9 |
## Related Reading

Continue by comparing the computation path changed by compilation with the submission method changed by Graph, and verify the constraints of static buffers.

- [Execution Fusion and Dispatch](../02_PyTorch_Algorithms/INF-EXECUTION-DISPATCH_Inference_Fusion_and_Backend_Dispatch.md): Compare compilation preparation, steady state, and fallback.
- [PyTorch 2.11: CUDA Graph](https://docs.pytorch.org/docs/2.11/notes/cuda.html#cuda-graphs): Capture constraints, static buffers, and replay with new inputs.