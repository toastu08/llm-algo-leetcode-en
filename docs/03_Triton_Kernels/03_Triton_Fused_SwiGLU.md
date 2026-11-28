# 03. Triton Fused SwiGLU | Triton 融合门控激活函数

**Difficulty:** Medium | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `operator fusion` | **Audience:** learners who have mastered element-wise tensor operations

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/03_Triton_Fused_SwiGLU.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

After the input passes through two linear transforms (projections), one path first applies the SiLU activation and is then immediately multiplied element-wise by the other path. Since the intermediate activation is consumed right away, can the gated output be obtained directly without separately storing the whole tensor?

The two steps can go into the same kernel, but fusion involves both the dataflow and floating-point rounding: eliminating the intermediate tensor does not mean the intermediate values may arbitrarily change computation type. This section explains these two constraints along corresponding elements, tail boundaries, and intermediate precision.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). It requires an NVIDIA GPU, CUDA-enabled PyTorch, and Triton.
- **Standalone experiment (optional):** run [Step 5](#gpu-experiment); the environment and fixed workload are described in [5.1](#gpu-experiment-setup).

**Execution condition:** complete the repository runtime registration as described in the Quickstart so that the current interpreter can import the tools module used by this page.

## Prerequisite Reading

First be able to locate valid elements by Program, then review the two inputs of the gated multiplication.

- [Part 03 · 01 Vector addition](./01_Triton_Vector_Addition.md): contiguous offsets and tail-block masks.
- [Part 02 · 02 SwiGLU](../02_PyTorch_Algorithms/02_SwiGLU_Activation.md): the relationship between projection, SiLU, and the gated multiplication.

## Step 1: How the activation result is consumed by the gated multiplication

The inputs $x,y$ are contiguous tensors of the same shape, the total number of elements is denoted $N$, and the output at each position is $z_i=\operatorname{SiLU}(x_i)y_i$, where $\operatorname{SiLU}(x_i)=x_i\sigma(x_i)$ and $\sigma$ is the Sigmoid function, $\sigma(x)=1/(1+e^{-x})$, which maps the input between 0 and 1 and determines how much activation this position retains. What is received here is the result of the two projections; the linear projections themselves are performed upstream. Each output depends only on the corresponding $x_i,y_i$ and does not need to combine computation results from other positions.

If $u=\operatorname{SiLU}(x)$ is computed first and then $z=u\odot y$, the intermediate value $u$ must be stored between the two calls. Counting element-wise logical reads and writes, the separate path reads $x$, writes $u$, reads $u,y$, and writes $z$, for $5N$ accesses in total; fusion can write $z$ directly after reading $x,y$, for $3N$ accesses in total. What is saved is one write and one read of $u$; the actual memory transactions and elapsed time are still affected by caches, generated code, and input size.

![Where the activation intermediate value is consumed during separate and fused execution](../public/03_Triton_Kernels/03_swiglu_intermediate_lifetime.svg)

## Step 2: How one Program handles two paths of corresponding elements

View the contiguous tensor as a vector of length $N$ in storage order. With block width $B$, in-block position $r$ of Program $p$ corresponds to global position $i=pB+r$; both input paths and the output use the same position. The tensor's original shape is retained in the output; flattening is only used to determine addresses.

For example, with $N=10,B=4$, the three Programs cover 0–3, 4–7, and 8–11 respectively, and only 8 and 9 are valid at the end. If the two input paths used different starting points, a result with the correct shape could still be produced while multiplying gate values from different positions; if the write-back position omits the Program starting point, different Programs would also overwrite each other. Reads and writes of valid positions must be paired.

## Step 3: How the tail block and intermediate precision affect the result

Invalid positions in the tail block are padded with zeros, and write-back happens only at positions where $i<N$. Both reads and writes need masks: protecting the write-back cannot prevent the earlier out-of-bounds read. Whether the two inputs are zero, positive, or negative, the computation still follows the same formula; for example, when $x_i=0$ the output is zero, and the gated computation must not be mistakenly written as adding the inputs.

FP16 and FP32 are 16-bit and 32-bit floating-point formats respectively; when an intermediate value is converted to some format, numbers that format cannot represent exactly are rounded to nearby representable values. The reference path first obtains a SiLU tensor of the same type as the input, then multiplies it by $y$. With FP16 inputs, rounding the Sigmoid to FP16 early may change later results. To preserve the rounding order in which the SiLU tensor is formed first, compute the Sigmoid and the first multiplication in FP32, convert the SiLU result back to the input type, and finally complete the second multiplication. Different exponent implementations may still have small errors; keeping intermediate precision and requiring bitwise identity are different conditions.

![In the same computation chain, different rounding positions change the result](../public/03_Triton_Kernels/03_swiglu_rounding_order.svg)

<a id="mechanism-practice"></a>

## Step 4: Implement fused SwiGLU and check the tail block

The inputs are restricted to same-device, same-shape, non-empty, contiguous CUDA FP16/FP32 tensors with at least one dimension. Addresses and masks, input checks, and the launcher are already provided; complete the three mechanism points. The problems stop at local TODOs in the kernel; remove the assertion at each point after completing the corresponding statement, and the Python launcher needs no separate unprotection.

| TODO / Function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `fused_swiglu_kernel` | Read the two corresponding inputs | Same offsets and mask, zero padding at invalid positions | Lengths 1023/1024/1025, multi-dimensional contiguous inputs |
| TODO 2 / `fused_swiglu_kernel` | Compute the SiLU gate and the second multiplication | Keep intermediate precision consistent with the reference path | FP16/FP32, positive and negative values, zero, and large magnitudes |
| TODO 3 / `fused_swiglu_kernel` | Write the valid positions | Output positions correspond to the inputs, and the inputs are not modified | Tail-block values; shape/type/device stay the same as the inputs |


```python
import itertools
import json
import math
import statistics
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

from tools.project_runtime import resolve_project_root, save_json_record_once


def reference_swiglu(x, y):
    """Multiply the second input by the PyTorch SiLU output, preserving the intermediate tensor type."""
    return torch.nn.functional.silu(x) * y

```


```python
@triton.jit
def fused_swiglu_kernel(x_ptr, y_ptr, out_ptr, n_elements,
                       BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # TODO 1: Read the two inputs at the same position; zero-fill invalid positions.
    # x = ???  # Use x_ptr, offsets, mask.
    # y = ???  # Read y_ptr at the same position.
    tl.static_assert(False, "TODO 1：请填写 x、y，并移除此断言")

    # TODO 2: Compute the SiLU gate, then multiply by the second input.
    # The SiLU result is converted back to the input type first, matching the intermediate rounding of the reference path.
    # x_f32 = ???
    # silu = ???  # After the FP32 activation and multiplication, convert back to x's type.
    # out = ???  # Use silu and y.
    tl.static_assert(False, "TODO 2：请填写门控计算，并移除此断言")

    # TODO 3: Write back only to valid output positions.
    # Use out_ptr, offsets, out, mask to write the result.
    tl.static_assert(False, "TODO 3：请填写有效位置写回，并移除此断言")


def triton_fused_swiglu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute SiLU(x) * y for same-shape contiguous CUDA FP16/FP32 tensors."""
    if not (x.is_cuda and y.is_cuda) or x.device != y.device:
        raise ValueError("两路输入必须位于同一 CUDA 设备")
    if x.ndim == 0 or x.shape != y.shape or x.numel() == 0:
        raise ValueError("两路输入须为同形状、非空且至少一维的张量")
    if x.dtype != y.dtype or x.dtype not in (torch.float16, torch.float32):
        raise ValueError("两路输入须使用相同的 float16 或 float32 类型")
    if not (x.is_contiguous() and y.is_contiguous()):
        raise ValueError("本题要求两路输入连续存储")
    out = torch.empty_like(x)
    block_size = 1024
    grid = (triton.cdiv(x.numel(), block_size),)
    with torch.cuda.device(x.device):
        fused_swiglu_kernel[grid](x, y, out, x.numel(), BLOCK_SIZE=block_size)
    return out

```

## Correctness Tests


```python
def test_fused_swiglu():
    """Check the gating, the type, the tail block, shape preservation, and rejection of invalid inputs."""
    if not torch.cuda.is_available():
        print("SKIPPED: SwiGLU 正确性测试需要 NVIDIA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    torch.manual_seed(42)
    numeric_cases = 0
    shapes = [(1,), (100,), (1023,), (1024,), (1025,), (3195,), (2, 3, 5)]
    for dtype in (torch.float16, torch.float32):
        for shape in shapes + [(7,)]:
            x = torch.randn(shape, device="cuda", dtype=dtype)
            y = torch.randn_like(x)
            if shape == (7,):
                x = torch.tensor([-40, -20, -2, 0, 2, 20, 40], device="cuda", dtype=dtype)
                y = torch.tensor([-2, 1, 0.5, 3, -1, 2, 0], device="cuda", dtype=dtype)
            before_x, before_y = x.clone(), y.clone()
            actual = triton_fused_swiglu(x, y)
            expected = reference_swiglu(x, y)
            assert actual.shape == x.shape and actual.dtype == dtype
            assert actual.device == x.device and actual.is_contiguous()
            atol, rtol = (2e-3, 2e-3) if dtype == torch.float16 else (1e-6, 1e-5)
            torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol,
                                       msg=f"shape={shape}, dtype={dtype}")
            torch.testing.assert_close(x, before_x, atol=0, rtol=0)
            torch.testing.assert_close(y, before_y, atol=0, rtol=0)
            numeric_cases += 1
    x = torch.ones(8, device="cuda")
    invalid_pairs = [
        (x.cpu(), x.cpu()), (x, torch.ones(9, device="cuda")),
        (x, x.half()), (x.long(), x.long()), (x[::2], x[::2]),
        (x[:0], x[:0]), (x[0], x[0]),
    ]
    for left, right in invalid_pairs:
        try:
            triton_fused_swiglu(left, right)
        except ValueError:
            continue
        raise AssertionError(f"未拒绝非法输入：shape={left.shape}, dtype={left.dtype}")
    print(f"PASSED: SwiGLU {numeric_cases} 个数值用例与 {len(invalid_pairs)} 个非法输入。")
    return {"status": "passed", "numeric_cases": numeric_cases,
            "invalid_cases": len(invalid_pairs)}


test_fused_swiglu()

```

## Reference Code and Analysis

### Code


```python
@triton.jit
def fused_swiglu_kernel(x_ptr, y_ptr, out_ptr, n_elements,
                       BLOCK_SIZE: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements

    # TODO 1: Read the two inputs at the same position; zero-fill invalid positions.
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)

    # TODO 2: Compute the SiLU gate, then multiply by the second input.
    # The SiLU result is converted back to the input type first, matching the intermediate rounding of the reference path.
    x_f32 = x.to(tl.float32)
    silu = (x_f32 * tl.sigmoid(x_f32)).to(x.dtype)
    out = silu.to(tl.float32) * y.to(tl.float32)

    # TODO 3: Write back only to valid output positions.
    tl.store(out_ptr + offsets, out, mask=mask)


def triton_fused_swiglu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute SiLU(x) * y for same-shape contiguous CUDA FP16/FP32 tensors."""
    if not (x.is_cuda and y.is_cuda) or x.device != y.device:
        raise ValueError("两路输入必须位于同一 CUDA 设备")
    if x.ndim == 0 or x.shape != y.shape or x.numel() == 0:
        raise ValueError("两路输入须为同形状、非空且至少一维的张量")
    if x.dtype != y.dtype or x.dtype not in (torch.float16, torch.float32):
        raise ValueError("两路输入须使用相同的 float16 或 float32 类型")
    if not (x.is_contiguous() and y.is_contiguous()):
        raise ValueError("本题要求两路输入连续存储")
    out = torch.empty_like(x)
    block_size = 1024
    grid = (triton.cdiv(x.numel(), block_size),)
    with torch.cuda.device(x.device):
        fused_swiglu_kernel[grid](x, y, out, x.numel(), BLOCK_SIZE=block_size)
    return out

```

### Analysis

#### TODO 1: Read the two corresponding inputs

- The activation input and the gate input must come from the same element position; both tail-block reads need protection.
- Both `tl.load` calls share offsets and mask and pad invalid positions with zeros; boundary lengths and multi-dimensional contiguous inputs check pairing and coverage.

#### TODO 2: Preserve the intermediate rounding order of SiLU

- The SiLU tensor in the reference path has the same type as the input, so rounding should happen after the whole SiLU computation is complete, not by rounding the Sigmoid early.
- Complete `x * sigmoid(x)` in FP32, convert back to the input type, and then multiply by y; both types, positive and negative values, zero, and large-magnitude inputs check the gated computation and the error.

#### TODO 3: Write back to valid output positions

- Read protection and write protection constrain different accesses and cannot replace each other.
- `tl.store` keeps using the same offsets and mask; the tail-block values, the output attributes, and the assertion that the inputs stay unchanged together check the write positions.

<a id="gpu-experiment"></a>

## Step 5: Compare the invocation cost of eager, graph compilation, and hand-written fusion (optional)

Step 4 has checked the gated computation and boundaries of the hand-written kernel; here we go one step further: when the same inputs are handed to eager, graph compilation, and hand-written fusion, is the device-call saving enough to offset each path's own submission and preparation cost? First look at the existing record, then decide whether to re-measure on the current device; measuring slower also answers this question.

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

Use the [Triton environment in the operator optimization Quickstart](../topic_discussion/operator_optimization/quickstart.md#triton-environment), and first complete the repository runtime registration and the device pre-check; the existing records and verification scope are listed in the [experiment asset table](../topic_discussion/operator_optimization/experiment_assets.md). Reading a record does not start GPU measurement, but importing the whole page still requires PyTorch, Triton, and the repository runtime.

Eager execution runs the PyTorch operations one by one; the graph-compilation path chooses Inductor, fixed shapes, and fullgraph, does not allow execution in segments after a graph break, but does not guarantee a single device kernel. CUDA Graph replay is disabled to compare the three current complete invocations separately. The hand-written path keeps the SiLU intermediate rounding, while the compilation path may omit that rounding; a common tolerance is therefore used, and bitwise identity is not required. Each path is checked against both eager and an FP64 mathematical reference. The random inputs include zero, large positive and negative magnitudes, and small values, and the inputs are checked to be unchanged.

| Configuration or protocol | Default value and meaning | Modification rule |
| --- | --- | --- |
| Run mode | read reads an existing JSON; measure executes and saves | Switch explicitly when re-measuring; do not record reading as a new measurement |
| Label and result path | default; v1 is already registered under the root benchmarks/results | When measuring, change both to a unique label and a new file name; existing files refuse to be overwritten |
| Input matrix | 4096/65536/1048576 elements, FP16/FP32, seed 42 | Length changes are saved as separate records; types, seed, and numeric protocol stay fixed |
| Numeric requirement | FP16: atol=rtol=0.002; FP32: atol=0.000001, rtol=0.00001 | Decide before running; do not relax based on results; the per-element threshold is atol+rtol·absolute value of the reference |
| Repetition strategy | 5 warm-up rounds, 50 calls per window, 6 rounds in total | The round count must be a multiple of 6 so that the six permutations of the three paths appear in equal numbers |
| Preparation and steady state | Wrapper build and the first call at the current shape recorded separately; complete calls measured afterwards | The cache is not cleared; the first call is not called pure compilation or cold start; preparation is not mixed into the steady state |


```python
RUN_MODE = "read"  # By default read loads an existing record; the GPU matrix runs only after switching to measure.
RUN_LABEL = "default"  # Default is default; before measuring, change to a unique alphanumeric label that may contain underscores or hyphens.
RESULT_PATH = "benchmarks/results/swiglu_three_path_rtx5070ti_20261111_v1.json"  # v1 already exists by default; re-measurement must use a new file name and must not overwrite history.
LENGTHS = (4096, 65536, 1048576)  # Three element counts by default; each must be at least 7, and changes are saved as separate results.
WARMUP = 5  # 5 warm-up rounds by default; not counted in the steady state, and a new configuration is recorded after changes.
ITERATIONS = 50  # 50 complete calls per window by default; increasing it lengthens the measurement.
REPEATS = 6  # 6 rounds by default; must be a multiple of 6 to keep the three paths balanced in order.

```

### 5.2 Execute and save the results

The measure mode first rejects an existing output, then invokes the three-path benchmark with the 5.1 configuration; the read mode only parses the path and goes straight to 5.3. The wrapper build and the first call for each shape are listed separately; the latter may include compilation or cache reads, allocation, and first execution.

The steady state uses the host wall clock, with the device synchronized at both ends of each window; it includes Python submission, output allocation, and the completion wait, and excludes input generation, H2D transfer, high-precision checks, and the profiler. Device activity is collected separately outside the windows to check that the hand-written kernel really appears; a device event name is not a unique product identity and does not directly prove HBM traffic. If a value or path check fails, the exception is kept and no success record is generated.


```python
def benchmark_fused_swiglu(lengths=(4096, 65536, 1048576),
                           warmup=5, iterations=50, repeats=6):
    """Check the three paths against the predetermined tolerances, separating preparation, activity collection, and steady-state paired windows."""
    if not torch.cuda.is_available():
        print("SKIPPED: benchmark 需要 NVIDIA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    if (not lengths or any(type(n) is not int or n < 7 for n in lengths)
            or len(lengths) != len(set(lengths))):
        raise ValueError("lengths 需为互不重复且至少为7的整数")
    if any(type(v) is not int or v <= 0 for v in (warmup, iterations, repeats)):
        raise ValueError("预热、窗口调用数和轮数须为正整数")
    if repeats % 6:
        raise ValueError("三路径的平衡测量要求轮数是6的倍数")
    torch.manual_seed(42)
    path_names = ("eager", "compile", "triton")
    orders = tuple(itertools.permutations(path_names))
    compile_options = {"triton.cudagraphs": False}
    started = time.perf_counter()
    compiled_swiglu = torch.compile(
        reference_swiglu, backend="inductor", fullgraph=True, dynamic=False,
        options=compile_options,
    )
    wrapper_build_ms = (time.perf_counter() - started) * 1000

    def completed_call_ms(call, count):
        """Synchronize both ends of the window and measure the mean completion time of a complete call with the host wall clock."""
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(count):
            output = call()
            del output
        torch.cuda.synchronize()
        return (time.perf_counter() - started) * 1000 / count

    def check_output(actual, expected, mathematical, x, atol, rtol):
        """Check the output contract, the teaching reference, and the high-precision mathematical reference at the same time."""
        assert actual.shape == x.shape and actual.dtype == x.dtype
        assert actual.device == x.device and actual.is_contiguous()
        assert torch.isfinite(actual).all().item()
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        torch.testing.assert_close(
            actual.double(), mathematical, atol=atol, rtol=rtol,
        )
        return {
            "max_abs_error_vs_eager": (actual - expected).abs().max().item(),
            "max_abs_error_vs_fp64": (actual.double() - mathematical).abs().max().item(),
        }

    rows = []
    with torch.inference_mode():
        for dtype in (torch.float16, torch.float32):
            atol, rtol = (2e-3, 2e-3) if dtype == torch.float16 else (1e-6, 1e-5)
            for n in lengths:
                x = torch.randn(n, device="cuda", dtype=dtype)
                y = torch.randn_like(x)
                x[:7] = torch.tensor([-40, -20, -2, 0, 0.001, 2, 40],
                                     device=x.device, dtype=dtype)
                y[:7] = torch.tensor([-2, 1, 0.5, 3, -1, 2, 0.5],
                                     device=x.device, dtype=dtype)
                before_x, before_y = x.clone(), y.clone()
                calls = {
                    "eager": lambda: reference_swiglu(x, y),
                    "compile": lambda: compiled_swiglu(x, y),
                    "triton": lambda: triton_fused_swiglu(x, y),
                }
                # First call for the current shape in this process; no claim that the compilation cache is empty.
                preparation_ms = {
                    name: completed_call_ms(calls[name], 1) for name in path_names
                }
                expected = reference_swiglu(x, y)
                x64, y64 = x.double(), y.double()
                mathematical = (x64 * torch.sigmoid(x64)) * y64
                errors = {
                    name: check_output(calls[name](), expected, mathematical,
                                       x, atol, rtol)
                    for name in path_names
                }
                for _ in range(warmup):
                    for name in path_names:
                        calls[name]()
                torch.cuda.synchronize()

                pairs = []
                for repeat in range(repeats):
                    order = orders[repeat % len(orders)]
                    sample = {"repeat": repeat + 1, "order": list(order)}
                    for name in order:
                        sample[name + "_ms"] = completed_call_ms(calls[name], iterations)
                    sample["eager_over_compile"] = sample["eager_ms"] / sample["compile_ms"]
                    sample["eager_over_triton"] = sample["eager_ms"] / sample["triton_ms"]
                    sample["compile_over_triton"] = sample["compile_ms"] / sample["triton_ms"]
                    pairs.append(sample)

                # The profiler is separate from timing; only the current call's activity is checked, and event names are not used to infer HBM counts.
                activities = {}
                for name in path_names:
                    with torch.profiler.profile(activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ]) as profile:
                        with torch.profiler.record_function("swiglu_path_" + name):
                            calls[name]()
                        torch.cuda.synchronize()
                    events = [
                        event.name for event in profile.events()
                        if (event.device_type == torch.autograd.DeviceType.CUDA
                            and not event.name.startswith("swiglu_path_"))
                    ]
                    assert events, f"{name} 未采集到设备活动"
                    activities[name] = {
                        "device_events": sorted(set(events)),
                        "device_event_count": len(events),
                    }
                assert any("fused_swiglu_kernel" in event
                           for event in activities["triton"]["device_events"]), (
                    "手写路径没有观察到本节 kernel"
                )
                torch.testing.assert_close(x, before_x, atol=0, rtol=0)
                torch.testing.assert_close(y, before_y, atol=0, rtol=0)
                rows.append({
                    "elements": n, "dtype": str(dtype),
                    "correctness": "passed", "atol": atol, "rtol": rtol,
                    "errors": errors,
                    "first_call_completion_ms": preparation_ms,
                    "execution_activity": activities,
                    "median_ms": {
                        name: statistics.median(p[name + "_ms"] for p in pairs)
                        for name in path_names
                    },
                    "median_paired_ratios": {
                        key: statistics.median(p[key] for p in pairs)
                        for key in ("eager_over_compile", "eager_over_triton",
                                    "compile_over_triton")
                    },
                    "pairs": pairs,
                })

    result = {
        "schema_version": "swiglu-three-path-benchmark/v1",
        "status": "measured", "evidence_scope": "local_full_call_microbenchmark",
        "device": torch.cuda.get_device_name(), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "triton": triton.__version__,
        "device_capability": list(torch.cuda.get_device_capability()),
        "compile": {"backend": "inductor", "fullgraph": True, "dynamic": False,
                    "options": compile_options},
        "compiler_wrapper_build_ms": wrapper_build_ms,
        "preparation_scope": "process_first_call_per_shape; cache_not_cleared; not_pure_compilation",
        "seed": 42, "autograd": "inference_mode",
        "warmup": warmup, "iterations": iterations, "repeats": repeats,
        "timing": "host_wall_clock_with_device_sync_at_window_boundaries",
        "includes": ["python_dispatch", "output_allocation", "completion_wait"],
        "excludes": ["input_generation", "h2d", "preparation", "profiling", "numeric_checks"],
        "rows": rows,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result



```


```python
if RUN_MODE not in {"read", "measure"}:
    raise ValueError("RUN_MODE仅支持read或measure")
relative_result = Path(RESULT_PATH)
if relative_result.is_absolute() or ".." in relative_result.parts:
    raise ValueError("RESULT_PATH必须为仓库内的相对路径")
project_root = resolve_project_root()
if not (project_root / "03_Triton_Kernels").is_dir():
    raise RuntimeError("未定位到仓库，请先按Quickstart注册仓库运行时")
result_path = (project_root / relative_result).resolve()
if not result_path.is_relative_to((project_root / "benchmarks/results").resolve()):
    raise ValueError("结果必须位于根目录benchmarks/results下")
if RUN_MODE == "measure":
    if (RUN_LABEL == "default" or not RUN_LABEL
            or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in RUN_LABEL)):
        raise ValueError("测量前请填写唯一RUN_LABEL，仅用字母、数字、下划线或连字符")
    if result_path.exists():
        raise FileExistsError(f"已有结果不得覆盖，请更换RESULT_PATH：{result_path}")
    measured = benchmark_fused_swiglu(
        lengths=LENGTHS, warmup=WARMUP, iterations=ITERATIONS, repeats=REPEATS,
    )
    if measured["status"] != "measured":
        raise RuntimeError("本次没有完成GPU测量，不保存成功记录")
    measured.update({
        "run_label": RUN_LABEL,
        "source_notebook": "03_Triton_Kernels/03_Triton_Fused_SwiGLU.ipynb",
    })
    save_json_record_once(result_path, measured)
    print(f"已保存：{result_path}")
else:
    print(f"读取已有记录，不执行GPU测量：{result_path}")

```

### 5.3 Read and check the results

After running the import cell and the 5.1 configuration, you can run this cell directly without executing 5.2. The following only reads the selected JSON, checks the protocol, the input matrix, the numeric status, the device activity, the six permutations, and the per-round ratios, and then displays that record's preparation cost and steady-state summary. The output uses the record's own configuration and does not rewrite historical data with the current WARMUP and other variables.


```python
relative_result = Path(RESULT_PATH)
if relative_result.is_absolute() or ".." in relative_result.parts:
    raise ValueError("RESULT_PATH必须为仓库内的相对路径")
project_root = resolve_project_root()
if not (project_root / "03_Triton_Kernels").is_dir():
    raise RuntimeError("未定位到仓库，请先按Quickstart注册仓库运行时")
result_path = (project_root / relative_result).resolve()
if not result_path.is_relative_to((project_root / "benchmarks/results").resolve()):
    raise ValueError("结果必须位于根目录benchmarks/results下")
record = json.loads(result_path.read_text(encoding="utf-8"))
assert record["schema_version"] == "swiglu-three-path-benchmark/v1"
assert record["status"] == "measured"
assert record["compile"] == {
    "backend": "inductor", "fullgraph": True, "dynamic": False,
    "options": {"triton.cudagraphs": False},
}
assert record["seed"] == 42 and record["autograd"] == "inference_mode"
assert record["warmup"] > 0 and record["iterations"] > 0
assert record["repeats"] > 0 and record["repeats"] % 6 == 0
assert record["timing"] == "host_wall_clock_with_device_sync_at_window_boundaries"
expected_orders = set(itertools.permutations(("eager", "compile", "triton")))
assert record["rows"], "记录没有输入与测量样本"
seen_inputs = set()
for row in record["rows"]:
    identity = (row["elements"], row["dtype"])
    assert identity not in seen_inputs and row["elements"] >= 7
    seen_inputs.add(identity)
    assert row["correctness"] == "passed"
    tolerance = {"torch.float16": (2e-3, 2e-3), "torch.float32": (1e-6, 1e-5)}
    assert (row["atol"], row["rtol"]) == tolerance[row["dtype"]]
    assert set(row["errors"]) == {"eager", "compile", "triton"}
    assert set(row["first_call_completion_ms"]) == {"eager", "compile", "triton"}
    assert all(math.isfinite(v) and v >= 0 for v in row["first_call_completion_ms"].values())
    assert all(math.isfinite(value) and value >= 0
               for values in row["errors"].values() for value in values.values())
    pairs = row["pairs"]
    assert len(pairs) == record["repeats"]
    assert {tuple(pair["order"]) for pair in pairs} == expected_orders
    for order in expected_orders:
        assert sum(tuple(pair["order"]) == order for pair in pairs) == len(pairs) // 6
    for index, pair in enumerate(pairs, 1):
        assert pair["repeat"] == index
        assert all(math.isfinite(pair[name + "_ms"]) and pair[name + "_ms"] > 0
                   for name in ("eager", "compile", "triton"))
        for left, right, key in (
            ("eager", "compile", "eager_over_compile"),
            ("eager", "triton", "eager_over_triton"),
            ("compile", "triton", "compile_over_triton"),
        ):
            assert math.isclose(pair[key], pair[left + "_ms"] / pair[right + "_ms"],
                                rel_tol=1e-12)
    for name in ("eager", "compile", "triton"):
        assert math.isclose(row["median_ms"][name],
                            statistics.median(p[name + "_ms"] for p in pairs), rel_tol=1e-12)
        assert row["execution_activity"][name]["device_event_count"] > 0
        assert row["execution_activity"][name]["device_events"]
    assert any("fused_swiglu_kernel" in event
               for event in row["execution_activity"]["triton"]["device_events"])
    for key, value in row["median_paired_ratios"].items():
        assert math.isclose(value, statistics.median(p[key] for p in pairs), rel_tol=1e-12)
lengths_in_record = {n for n, _ in seen_inputs}
assert seen_inputs == {(n, dtype) for n in lengths_in_record
                       for dtype in ("torch.float16", "torch.float32")}
print(json.dumps({
    "status": "record_checked", "run_label": record["run_label"],
    "device": record["device"], "torch": record["torch"], "triton": record["triton"],
    "compiler_wrapper_build_ms": record["compiler_wrapper_build_ms"],
    "warmup": record["warmup"], "iterations": record["iterations"], "repeats": record["repeats"],
    "rows": [{
        "elements": row["elements"], "dtype": row["dtype"],
        "first_call_completion_ms": row["first_call_completion_ms"],
        "median_ms": row["median_ms"], "median_paired_ratios": row["median_paired_ratios"],
    } for row in record["rows"]],
}, ensure_ascii=False, indent=2))

```

### 5.4 Interpret the results and applicable conditions

The [three-path record v1](../../benchmarks/results/swiglu_three_path_rtx5070ti_20261111_v1.json) from RTX 5070 Ti Laptop, PyTorch 2.11.0+cu128, and Triton 3.6.0 passed the numeric checks for six shape/type combinations and the device activity checks. The table below gives the median of the per-round ratios; a value greater than 1 means the denominator path is faster in the current complete invocation window, not a pure device-kernel throughput ratio.

| Type | Elements | eager/compile | eager/Triton | compile/Triton |
| --- | --- | --- | --- | --- |
| float16 | 4096 | 0.296 | 0.561 | 1.901 |
| float16 | 65536 | 0.378 | 0.677 | 1.692 |
| float16 | 1048576 | 0.428 | 0.711 | 1.642 |
| float32 | 4096 | 0.427 | 0.730 | 1.659 |
| float32 | 65536 | 0.421 | 0.711 | 1.697 |
| float32 | 1048576 | 0.656 | 1.108 | 1.685 |

For most small inputs, both candidate paths are slower than eager; the hand-written path shows a local gain at the largest FP32 input. In the device collection, eager has two compute events, while compile and the hand-written path have one each, which shows that reducing device calls is not enough to guarantee a faster complete invocation. Preparation time is kept in the original record and is not mixed into the steady state; this run did not measure peak memory, real HBM transactions, or full-model gains.

## Related Reading

Continue with another kind of fused computation, or learn how to compare configurations:

- [04 Row-wise RMSNorm](./04_Triton_Fused_RMSNorm.md): move from independent elements to a shared row scale.
- [09 Autotuning and benchmarking](./09_Triton_Autotune_and_Profiling.md): separate compilation, search, and steady-state time.
