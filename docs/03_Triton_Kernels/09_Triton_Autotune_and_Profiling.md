# 09. Triton Autotune and Profiling | Triton 自动调优与基准测量

**Difficulty:** Medium | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `autotuning`, `benchmarking` | **Audience:** learners who can run basic Triton kernels

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/09_Triton_Autotune_and_Profiling.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

For the same vector addition, why can the runtime change when the block size changes? If the first call also includes compilation and search, how do you judge whether the elapsed time comes from the preparation process or from execution after the configuration is chosen?

Whether a configuration is legal, whether the computation is correct, and whether a given choice is faster are three different judgments. The input length changes the grid and the tail-block ratio, and the preparation phase changes the first-call cost; this section explains separately how these factors affect autotuning and comparable measurement.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). It requires an NVIDIA GPU, CUDA-enabled PyTorch, and Triton.
- **Performance measurement (optional):** reuse the above environment and run [performance measurement](#performance-measurement).

## Prerequisite Reading

First be able to generate the indices and mask for vector addition, then distinguish workload from the timing window.

- [01 Vector addition](./01_Triton_Vector_Addition.md): Program, grid, and tail-block masks.
- [Part 01 · 13 Profiling and bottleneck localization](../01_Hardware_Math_and_Systems/13_Profiling_and_Bottleneck_Analysis.md): measurement scope and bottleneck hypotheses.

## Step 1: Why the same addition needs configuration comparisons

Vector addition always reads x and y for each position and writes x+y. BLOCK_SIZE determines the number of elements each Program handles, and num_warps determines the number of warps used; a warp is a 32-thread execution group on an NVIDIA GPU and is counted separately from the number of elements in a block. A larger block can reduce the number of Programs, and at the same time changes tail waste and resource requirements. For matrix kernels with a tiled loop, the number of pipeline stages can also be chosen, that is, the interleaving depth of data preparation and computation; the addition on this page has no such loop, so the current candidates compare block width and warp count.

Autotuning (autotune) runs the given candidates separately and selects the configuration measured to be faster. It compares a finite set, does not replace algorithm design, and does not guarantee that all inputs and devices use the same choice. Compilation and trial runs of candidates may be interleaved; the figure groups both into the preparation phase. Benchmarking then answers a different question: is the selected path faster or slower than PyTorch under the same workload?

![Autotuning preparation and steady-state timing](../public/03_Triton_Kernels/autotune_cost_phases.svg)

## Step 2: How the input length changes the grid and the tuning choice

With 10000 input elements, block widths 512, 1024, and 2048 need 20, 10, and 5 Programs respectively, and the tail blocks have 272, 784, and 1808 valid elements; all three cover 10240 logical positions, and the mask excludes the extra 240 items. The block width is known at compile time, so different block widths correspond to different code versions, which is called specialization; a smaller number of Programs does not mean that the total number of logical positions shrinks proportionally.

The tuning key distinguishes the input conditions for which configurations must be chosen separately. Making the length a tuning key means looking up or comparing the corresponding configuration for different lengths. The compilation cache stores usable code, and the tuning-selection cache stores the choice made after comparing candidates; the two have different reuse conditions: a new length may already have code but no corresponding tuning result yet. This page fixes the type and layout and distinguishes only by length; when extending to different data types, strides, matrix shapes, or devices, the conditions that affect configuration choice should be included in the distinction, and the applicability range of the candidates should be re-checked.

![Logical coverage and tail blocks of three block sizes at the same length](../public/03_Triton_Kernels/09_autotune_grid_tail.svg)

## Step 3: Separate preparation cost from steady-state elapsed time

The first call may include compilation, candidate search, and execution at the same time. Comparing this total time directly with an already warmed-up PyTorch call mixes preparation cost with running cost. When comparing steady-state paths, first let compilation and search finish, then repeat the measurement with the same inputs, types, devices, and warm-up strategy; if you care whether short tasks are worth tuning, you also need to measure the preparation time and the number of amortizable calls separately.

Autotuning runs the kernel multiple times. Overwriting writes does not accumulate old outputs because of repeated execution; in-place accumulation would change the initial state of subsequent trial runs and needs to be reset or restored. Timing only provides elapsed time, not cache hit rates or actual memory traffic; a speed ratio close to 1 should be judged together with repeated samples, without rushing to attribute it to a hardware bottleneck.

| Phase | Work that happens | Effect on the comparison |
| --- | --- | --- |
| Compilation | Generate candidate code | Affects the first call and may be skipped on a cache hit |
| Search | Compare candidates and determine the configuration | Executes the computation multiple times and must not be mixed into the steady-state elapsed time of the selected path |
| Warm-up | Enter a state where execution can be repeated | Both paths need consistent preparation conditions |
| Steady-state measurement | Repeatedly execute the selected path | Compare elapsed-time distributions after fixing inputs and windows |

<a id="mechanism-practice"></a>

## Step 4: Implement candidate search and a dynamic grid

The skeleton provides vector-addition indexing, masks, output allocation, and a function that lazily creates the tuning object; complete the candidate set, the two loads, the addition, and the dynamic grid. The input is a contiguous, non-empty one-dimensional CUDA FP32 tensor. `BLOCK_SIZE: tl.constexpr` denotes the compile-time block width, `key=['n_elements']` distinguishes choices by length; the `meta` dictionary at launch provides the current candidate parameters, and the grid should change with the block width in it. The tuning object is created only on the first call, so defining the problem does not start the search.

The tests run each candidate directly and then check the automatic selection path, so that not only the selected configuration is verified. After completing `configs` and `grid`, the checks continue; after filling in the local kernel variables, remove the corresponding TODO assertions. The standalone microbenchmark uses a uniform warm-up and records steady-state samples at multiple lengths; it does not measure compilation and search cost separately, nor does it require being faster than PyTorch.

| TODO / Function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Limit the candidate set<br>`make_add_configs` | Choose different block sizes and warp counts | The configurations are finite, legal, and non-duplicate, and all execute the same addition | Check each candidate on a full block, the smallest tail block, and multi-block inputs |
| TODO 2: Load valid elements<br>`vector_add_autotune_kernel` | Read x and y with the same mask | Invalid positions do not access the inputs | The boundaries before and after each candidate's block width match the reference |
| TODO 3: Compute the element-wise sum<br>`vector_add_autotune_kernel` | Produce x+y for the current position | Do not modify the two inputs | Random numeric comparison and comparison of the inputs before and after the call |
| TODO 4: Generate the grid from the candidate<br>`add_triton` | Compute the number of Programs from the current configuration | Round up; do not hard-code the block size | Autotuned calls at multiple lengths match the reference result |


```python
import torch
import triton
import triton.language as tl
import triton.testing
import statistics
from functools import lru_cache

```


```python
def make_add_configs():
    """Give the finite set of configurations to compare on the current device."""
    # TODO 1: Choose block size and warp count candidates
    # Compare a finite set of configurations under the same addition semantics, rather than enumerating all parameters.
    # configs = [triton.Config({'BLOCK_SIZE': ???}, num_warps=???), ...]
    configs = None
    if configs is None:
        raise NotImplementedError("TODO 1：请填写 configs")
    return configs


@triton.jit
def vector_add_autotune_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Compute the vector sum with a tail mask for the current candidate block size."""
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    # TODO 2: Load the two inputs
    # The same mask protects the tail accesses of x and y, padding invalid positions with zero.
    # x = ???
    # y = ???
    tl.static_assert(False, "TODO 2：补全 x、y 的加载并移除此断言")
    # TODO 3: Compute the element-wise sum of the current block
    # The output must depend on both inputs; the write-back and mask are provided by the skeleton.
    # out = ???
    tl.static_assert(False, "TODO 3：补全逐元素和并移除此断言")
    tl.store(out_ptr + offsets, out, mask=mask)


@lru_cache(maxsize=1)
def get_autotuned_add():
    """Lazily build the tuning object; the problem-definition stage performs no search or compilation."""
    return triton.autotune(configs=make_add_configs(), key=['n_elements'])(
        vector_add_autotune_kernel
    )


def add_triton(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute the element-wise sum of same-device, contiguous FP32 one-dimensional CUDA tensors."""
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x、y 必须是相同形状的一维张量")
    if not (x.is_cuda and y.is_cuda) or x.device != y.device:
        raise ValueError("x、y 必须位于同一 CUDA 设备")
    if x.dtype != torch.float32 or y.dtype != torch.float32:
        raise ValueError("本节使用 float32")
    if not (x.is_contiguous() and y.is_contiguous()) or x.numel() == 0:
        raise ValueError("本节要求连续且非空的输入")
    n_elements = x.numel()
    out = torch.empty_like(x)
    kernel = get_autotuned_add()
    # TODO 4: Generate the launch grid from the current candidate
    # Round up with BLOCK_SIZE from meta to cover all valid elements.
    # grid = lambda meta: (???,)
    grid = None
    if grid is None:
        raise NotImplementedError("TODO 4：请填写 grid")
    with torch.cuda.device(x.device):
        kernel[grid](x, y, out, n_elements)
    return out

```

## Correctness Tests


```python
def _assert_add_output(x, y, actual):
    """Check the addition values and the output shape, type, device, and contiguous layout."""
    assert actual.shape == x.shape and actual.dtype == x.dtype and actual.device == x.device
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, x + y)


def test_add_candidates():
    """Check each candidate for a legal configuration and for actual kernel output before and after the block width."""
    if not torch.cuda.is_available():
        print("SKIPPED: 候选核对需要 NVIDIA GPU。")
        return {"status": "skipped"}
    configs = make_add_configs()
    assert isinstance(configs, (list, tuple)) and len(configs) >= 2
    signatures = set()
    torch.manual_seed(42)
    cases = 0
    for config in configs:
        assert isinstance(config, triton.Config)
        block = config.kwargs["BLOCK_SIZE"]
        assert type(block) is int and 1 <= block <= 4096 and block & (block - 1) == 0
        assert config.num_warps in (1, 2, 4, 8)
        signature = (block, config.num_warps)
        assert signature not in signatures
        signatures.add(signature)
        for size in sorted({1, max(1, block - 1), block, block + 1, 10000}):
            x = torch.randn(size, device="cuda")
            y = torch.randn_like(x)
            before_x, before_y = x.clone(), y.clone()
            out = torch.empty_like(x)
            vector_add_autotune_kernel[(triton.cdiv(size, block),)](
                x, y, out, size, **config.kwargs, num_warps=config.num_warps,
                num_stages=config.num_stages,
            )
            _assert_add_output(x, y, out)
            torch.testing.assert_close(x, before_x, atol=0, rtol=0)
            torch.testing.assert_close(y, before_y, atol=0, rtol=0)
            cases += 1
    assert len({block for block, _ in signatures}) >= 2
    print(f"PASSED: {len(configs)} 个候选、{cases} 组直接启动数值核对。")
    return {"status": "passed", "candidates": len(configs), "cases": cases}


def test_autotune_correctness():
    """Check multi-length coverage, input protection, and invalid inputs on the automatic selection path."""
    if not torch.cuda.is_available():
        print("SKIPPED: autotune 正确性测试需要 NVIDIA GPU。")
        return {"status": "skipped"}
    torch.manual_seed(43)
    sizes = (1, 257, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 10000)
    for size in sizes:
        x = torch.randn(size, device="cuda")
        y = torch.randn_like(x)
        before_x, before_y = x.clone(), y.clone()
        _assert_add_output(x, y, add_triton(x, y))
        torch.testing.assert_close(x, before_x, atol=0, rtol=0)
        torch.testing.assert_close(y, before_y, atol=0, rtol=0)
    x = torch.ones(8, device="cuda")
    invalid = [(x.cpu(), x.cpu()), (x, x[:7]), (x.half(), x.half()),
               (x.view(2, 4), x.view(2, 4)), (x[::2], x[::2]),
               (x[:0], x[:0]), (x, x.cpu())]
    for left, right in invalid:
        try:
            add_triton(left, right)
        except ValueError:
            continue
        raise AssertionError("非法输入未被拒绝")
    print(f"PASSED: 自动选择路径 {len(sizes)} 组数值、{len(invalid)} 组输入约束。")
    return {"status": "passed", "numeric_cases": len(sizes), "invalid_cases": len(invalid)}


test_add_candidates()
test_autotune_correctness()

```

## Reference Code and Analysis

### Code


```python
def make_add_configs():
    """Give the finite set of configurations to compare on the current device."""
    # TODO 1: Choose block size and warp count candidates
    # Compare a finite set of configurations under the same addition semantics, rather than enumerating all parameters.
    # configs = [triton.Config({'BLOCK_SIZE': ???}, num_warps=???), ...]
    configs = [
        triton.Config({'BLOCK_SIZE': 512}, num_warps=2),
        triton.Config({'BLOCK_SIZE': 1024}, num_warps=4),
        triton.Config({'BLOCK_SIZE': 2048}, num_warps=8),
    ]
    if configs is None:
        raise NotImplementedError("TODO 1：请填写 configs")
    return configs


@triton.jit
def vector_add_autotune_kernel(x_ptr, y_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    """Compute the vector sum with a tail mask for the current candidate block size."""
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    # TODO 2: Load the two inputs
    # The same mask protects the tail accesses of x and y, padding invalid positions with zero.
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)
    # TODO 3: Compute the element-wise sum of the current block
    # The output must depend on both inputs; the write-back and mask are provided by the skeleton.
    out = x + y
    tl.store(out_ptr + offsets, out, mask=mask)


@lru_cache(maxsize=1)
def get_autotuned_add():
    """Lazily build the tuning object; the problem-definition stage performs no search or compilation."""
    return triton.autotune(configs=make_add_configs(), key=['n_elements'])(
        vector_add_autotune_kernel
    )


def add_triton(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Compute the element-wise sum of same-device, contiguous FP32 one-dimensional CUDA tensors."""
    if x.ndim != 1 or x.shape != y.shape:
        raise ValueError("x、y 必须是相同形状的一维张量")
    if not (x.is_cuda and y.is_cuda) or x.device != y.device:
        raise ValueError("x、y 必须位于同一 CUDA 设备")
    if x.dtype != torch.float32 or y.dtype != torch.float32:
        raise ValueError("本节使用 float32")
    if not (x.is_contiguous() and y.is_contiguous()) or x.numel() == 0:
        raise ValueError("本节要求连续且非空的输入")
    n_elements = x.numel()
    out = torch.empty_like(x)
    kernel = get_autotuned_add()
    # TODO 4: Generate the launch grid from the current candidate
    # Round up with BLOCK_SIZE from meta to cover all valid elements.
    # grid = lambda meta: (???,)
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),)
    if grid is None:
        raise NotImplementedError("TODO 4：请填写 grid")
    with torch.cuda.device(x.device):
        kernel[grid](x, y, out, n_elements)
    return out

```

### Analysis

#### TODO 1: Limit the candidate set

- The block size and warp count form a finite search set; each candidate must preserve the same addition, and configuration choice cannot be treated as a guarantee of algorithmic correctness.
- `triton.Config` gives three different block widths, and the input key distinguishes lengths; direct per-candidate tests cover the boundaries before and after the block width rather than only checking the winner of the automatic choice.

#### TODO 2: Read the valid elements of the current Program

- Both inputs share offsets and mask, and invalid positions are padded with zero; safe input reads cannot replace output write-back protection.
- The two `tl.load` calls use the same mask; each candidate's smallest tail block and multi-block inputs are compared with the reference to check element pairing and boundaries.

#### TODO 3: Compute the element-wise sum

- The current output must depend on the two corresponding inputs and must not be changed to subtraction or overwrite one of them.
- `out = x + y` works with the given write-back; the numeric comparison and the input-unchanged check constrain the operation and the write target, and the repeated search overwrites the output without accumulating input state.

#### TODO 4: Generate the grid from the current candidate

- Each candidate has a different block width, so the number of Programs must come from the current meta and must not be hard-coded to one block width.
- `triton.cdiv(n_elements, meta['BLOCK_SIZE'])` rounds up; lengths near the boundaries of multiple candidates check whether the automatic selection path covers the output completely.

<a id="performance-measurement"></a>

## Performance Measurement (optional)

For each length, first complete the configuration selection and check the output, then run five rounds of alternating forward/reverse measurement, recording the selected block size, warp count, and per-round elapsed time. The report keeps both the median elapsed time of the two paths and the median per-round speed ratio; the latter is not necessarily equal to the direct quotient of the former two.

The timed call includes output allocation and excludes input transfer, first compilation, and search. `do_bench` uses warm-up and repeated-execution windows to estimate device elapsed time; this page does not measure preparation cost separately or collect hardware counters, so cache or bandwidth causes cannot be inferred from the speed ratio alone.


```python
def benchmark_autotune_vector_add(warmup_ms=25, repeat_ms=100, repeats=5):
    """After checking the output, record the device timing windows of the two paths at fixed lengths in alternating order."""
    if not torch.cuda.is_available():
        print("SKIPPED: autotune benchmark 需要 NVIDIA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    torch.manual_seed(42)
    rows = []
    for n_elements in (1 << 12, 1 << 16, 1 << 20):
        x = torch.randn(n_elements, device="cuda", dtype=torch.float32)
        y = torch.randn_like(x)
        torch.testing.assert_close(add_triton(x, y), x + y)
        chosen = get_autotuned_add().best_config
        samples = []
        paths = {"triton": lambda: add_triton(x, y), "torch": lambda: x + y}
        for repeat in range(repeats):
            order = ["torch", "triton"] if repeat % 2 == 0 else ["triton", "torch"]
            timings = {}
            for name in order:
                timings[name] = triton.testing.do_bench(paths[name], warmup=warmup_ms, rep=repeat_ms)
            samples.append({"repeat": repeat + 1, "order": order,
                            "triton_ms": timings["triton"], "torch_ms": timings["torch"],
                            "speedup_vs_torch": timings["torch"] / timings["triton"]})
        torch.testing.assert_close(add_triton(x, y), x + y)
        rows.append({"n_elements": n_elements, "dtype": str(x.dtype),
                     "selected_config": {"block_size": chosen.kwargs["BLOCK_SIZE"],
                                         "num_warps": chosen.num_warps, "num_stages": chosen.num_stages},
                     "triton_ms": statistics.median(s["triton_ms"] for s in samples),
                     "torch_ms": statistics.median(s["torch_ms"] for s in samples),
                     "median_paired_speedup_vs_torch": statistics.median(s["speedup_vs_torch"] for s in samples),
                     "samples": samples})
    result = {"status": "measured", "device": torch.cuda.get_device_name(x.device),
              "torch_version": torch.__version__, "triton_version": triton.__version__,
              "warmup_ms": warmup_ms, "repeat_ms": repeat_ms, "repeats": repeats,
              "timing": "CUDA event windows; output allocation included; compilation/search/input transfer excluded",
              "measurements": rows}
    print(result)
    return result


benchmark_autotune_vector_add()

```

## Related Reading

To ask further, starting from timing, why configurations differ, you can examine hardware resources and the tuning interface separately.

- [Part 01 · 24 SRAM optimization](../01_Hardware_Math_and_Systems/24_SRAM_Optimization_Techniques.md): on-chip working sets and resource trade-offs.
- [Triton: autotune](https://triton-lang.org/main/python-api/generated/triton.autotune.html): input keys, repeated execution, and state reset.
