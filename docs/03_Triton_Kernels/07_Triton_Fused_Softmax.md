# 07. Triton Fused Softmax | Triton 融合归约与数值稳定

**Difficulty:** Intermediate | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `Softmax`, `reduction` | **Audience:** learners who understand tensor reductions

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/07_Triton_Fused_Softmax.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

A row of scores `[1000, 1001, 1002]` should produce a set of probabilities that sum to 1, but taking exponentials directly overflows. How do you preserve the relative relationships of the scores without writing every intermediate vector back to GPU memory at each step?

This section puts the maximum subtraction, exponentiation, summation, and normalization into a single kernel, first tracking the maximum and the sum of exponentials shared by the entire row, then handling padded positions when the row width is not a power of 2. Constant rows and scores after a large shift are used to check why the result should still be the same set of probabilities.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** Use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA-enabled PyTorch, and Triton.
- **Performance measurement (optional):** reuse the above environment and run [performance measurement](#performance-measurement).

## Prerequisite Reading

First master how the features of a row are aggregated and share computed results, then handle the two reductions in Softmax that depend on each other in order.

- [Part 03 · 04: RMSNorm](./04_Triton_Fused_RMSNorm.md): How the elements of a row jointly produce a reduced value that is then used for per-column computation.

## Step 1: Why subtract the row maximum first

The input is an $M\times N$ score matrix, the output keeps the same shape, and each row independently becomes probabilities. For the $i$-th element in a row, let the row maximum be $m$; then

$$
p_i=\frac{e^{x_i-m}}{\sum_{j=0}^{N-1}e^{x_j-m}},\qquad m=\max_{0\leq j<N}x_j.
$$

Both the numerator and the denominator are multiplied by the same $e^{-m}$, so the shift does not change the probabilities. Taking `[1000, 1001, 1002]` as an example, subtracting 1002 yields `[-2, -1, 0]`, and none of the exponentials exceeds 1; the exponential of the largest element is 1, which avoids directly computing huge exponentials and also ensures that the denominator is greater than zero for finite inputs.

![A row of scores goes through maximum reduction, exponential transformation, and summation to produce probabilities](../public/03_Triton_Kernels/07_softmax_row_dependencies.svg)

## Step 2: How the elements of a row share the results of two reductions

A Program is responsible for an entire row. The operation that aggregates multiple column values into a single maximum is called a reduction, and the resulting single number is called a scalar. After obtaining the row maximum, it is then used for the subtraction and exponential computation at each position. In the example above, the exponential vector is $[e^{-2},e^{-1},1]$, and the second reduction adds them to obtain $s=e^{-2}+e^{-1}+1$. Each column is finally divided by the same $s$, and the output is approximately `[0.0900, 0.2447, 0.6652]`. Different rows have their own maxima and sums of exponentials, which cannot be mixed across rows.

Computing the exponentials depends on the maximum, and normalization depends on the sum of exponentials; this ordering cannot be omitted. The role of fusion is not to eliminate reductions but to let these interdependent intermediate quantities be consumed within the same kernel call, without explicitly materializing intermediate tensors for subsequent kernels to read. Actual register allocation and memory access still depend on the compilation result; as the row width grows, the resource requirements of a single Program also increase. Loading the entire row hands all columns to the same Program, so a trade-off is needed among row width, parallelism, and per-instance resources.

## Step 3: Why padded positions must use negative infinity

When a row has 3 columns and the logical block width is 4, the padded position still participates in the maximum and the sum-of-exponentials reductions. Filling it with negative infinity makes its exponential exactly zero under a finite row maximum, which preserves the valid maximum and does not increase the denominator; the write-back mask saves only the real 3 columns. Here the valid scores are required to be finite and the row must have at least one valid position. NaN is a not-a-number marker, and negative infinity minus negative infinity can also occur when an entire row is masked; these require separately defined handling. The derivation for finite inputs cannot be applied directly.

Consider a row `[-2, -2, -2]`: if the fourth position is incorrectly padded with 0 and participates in the reduction, the denominator gains the exponential contribution of an invalid position, and the three valid probabilities are no longer each $1/3$. The problem is that an extra contribution is mixed into the sum; at ideal precision, changing only the common shift still preserves the probabilities. After loading, perform the subtraction, exponentiation, and reduction in 32-bit floating point (FP32), then write back in the input type, which separates the precision of intermediate computation from the 16-bit floating-point (FP16) storage format. An all-negative constant row directly exposes the problem of zero padding contaminating the denominator.

![Padded positions are not written back but can still contaminate the normalization denominator first](../public/03_Triton_Kernels/07_softmax_padding_counterexample.svg)

<a id="mechanism-practice"></a>

## Step 4: Implement in-row Softmax with tail masking

Complete the four computation points of `fused_softmax_kernel`. The row address, negative-infinity padding, output mask, and launcher are provided; the input is a contiguous, non-empty two-dimensional CUDA FP16/FP32 tensor with a row width no larger than 4096 and finite score values. The tests cover single elements, non-divisible row widths, constant rows, and scores after a large shift. After completing the computation at the variable hints, remove the corresponding local TODO assertions; the launcher and tests remain unchanged.

| TODO / Function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `fused_softmax_kernel` | Row maximum and common shift | The maximum reduction covers the entire row | Large positive and large negative inputs still produce finite outputs |
| TODO 2 / `fused_softmax_kernel` | Exponentials after the shift | Padded positions contribute zero | A 3-column all-negative constant row yields uniform probabilities |
| TODO 3 / `fused_softmax_kernel` | Sum-of-exponentials reduction | The denominator comes only from the current row | Multiple rows, various widths, and comparison with PyTorch |
| TODO 4 / `fused_softmax_kernel` | Per-column normalization | Share the row denominator and preserve the output type | Non-negative probabilities, row sums, and results before and after the shift |


```python
import torch
import triton
import triton.language as tl
import triton.testing

```


```python
@triton.jit
def fused_softmax_kernel(
    output_ptr, input_ptr, input_row_stride, output_row_stride,
    n_cols, BLOCK_SIZE: tl.constexpr,
):
    """Compute a stable Softmax for one row within the same Program."""
    row_idx = tl.program_id(0)
    columns = tl.arange(0, BLOCK_SIZE)
    mask = columns < n_cols
    row = tl.load(input_ptr + row_idx * input_row_stride + columns,
                  mask=mask, other=-float("inf")).to(tl.float32)

    # TODO 1: Derive the common shift from row, preserving the relative differences within the row.
    # row_max = ???
    # safe_row = ???
    tl.static_assert(False, "TODO 1：补全上方变量并移除此断言")

    # TODO 2: Compute exponentials from safe_row; the exponentials at invalid positions should be zero.
    # numerator = ???
    tl.static_assert(False, "TODO 2：补全上方变量并移除此断言")

    # TODO 3: Reduce numerator to the scalar denominator shared by this row.
    # denominator = ???
    tl.static_assert(False, "TODO 3：补全上方变量并移除此断言")

    # TODO 4: Normalize numerator with this row's denominator.
    # softmax_output = ???
    tl.static_assert(False, "TODO 4：补全上方变量并移除此断言")
    tl.store(output_ptr + row_idx * output_row_stride + columns,
             softmax_output, mask=mask)


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    """Compute row-wise Softmax for finite scores, supporting contiguous CUDA FP16/FP32 inputs with width 1–4096."""
    if not x.is_cuda or x.ndim != 2 or not x.is_contiguous():
        raise ValueError("输入须为连续二维 CUDA 张量")
    if x.dtype not in (torch.float16, torch.float32):
        raise ValueError("输入类型须为 float16 或 float32")
    rows, columns = x.shape
    if rows < 1 or not 1 <= columns <= 4096:
        raise ValueError("输入须非空且行宽介于 1 和 4096")
    y = torch.empty_like(x)
    block_size = triton.next_power_of_2(columns)
    num_warps = 4 if block_size < 2048 else 8
    with torch.cuda.device(x.device):
        fused_softmax_kernel[(rows,)](
            y, x, x.stride(0), y.stride(0), columns,
            BLOCK_SIZE=block_size, num_warps=num_warps,
        )
    return y

```

## Correctness Tests


```python
def test_fused_softmax():
    """Check precision, padding, intermediate numerical stability, shift invariance, and input constraints."""
    if not torch.cuda.is_available():
        print("SKIPPED: Softmax 数值测试需要 NVIDIA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}

    torch.manual_seed(42)
    numeric_cases = 0
    for dtype in (torch.float16, torch.float32):
        tolerance = 1e-3 if dtype == torch.float16 else 1e-5
        cases = [torch.randn(rows, columns, device="cuda", dtype=dtype)
                 for rows, columns in [(1, 1), (3, 3), (7, 257), (8, 1024), (2, 4096)]]
        base = torch.tensor([[-2, -1, 0]], device="cuda", dtype=dtype)
        cases += [torch.full((2, 3), -1000.0, device="cuda", dtype=dtype),
                  torch.zeros((3, 5), device="cuda", dtype=dtype),
                  torch.tensor([[1000, 1001, 1002], [-1002, -1001, -1000]], device="cuda", dtype=dtype),
                  torch.cat([base, base + 1000, base - 1000])]
        for index, x in enumerate(cases):
            original = x.clone()
            actual = triton_softmax(x)
            expected = torch.softmax(x, dim=1)
            assert actual.shape == x.shape and actual.dtype == dtype and actual.device == x.device
            assert actual.is_contiguous() and torch.isfinite(actual).all()
            assert (actual >= 0).all() and (actual <= 1).all()
            torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance,
                                       msg=f"case={index}, dtype={dtype}, shape={tuple(x.shape)}")
            torch.testing.assert_close(actual.float().sum(dim=1), torch.ones(x.shape[0], device=x.device),
                                       atol=tolerance, rtol=tolerance)
            torch.testing.assert_close(x, original, atol=0, rtol=0)
            if index == len(cases) - 1:
                torch.testing.assert_close(actual, actual[:1].expand_as(actual), atol=tolerance, rtol=tolerance)
            numeric_cases += 1

    valid = torch.ones((2, 3), device="cuda")
    invalid = [valid.cpu(), valid.flatten(), valid.unsqueeze(0), valid[0, 0],
               valid[:0], valid[:, :0], valid.double(), valid.to(torch.int64),
               valid.t(), torch.empty((1, 4097), device="cuda")]
    for index, x in enumerate(invalid, 1):
        try:
            triton_softmax(x)
        except ValueError:
            continue
        raise AssertionError(f"无效输入 {index} 未被拒绝")
    print(f"PASSED: Softmax {numeric_cases} 组数值与 {len(invalid)} 组输入约束核对通过。")
    return {"status": "passed", "numeric_cases": numeric_cases, "invalid_cases": len(invalid)}


test_fused_softmax()
```

## Reference Code and Analysis

### Code

```python
@triton.jit
def fused_softmax_kernel(
    output_ptr, input_ptr, input_row_stride, output_row_stride,
    n_cols, BLOCK_SIZE: tl.constexpr,
):
    """Compute a stable Softmax for one row within the same Program."""
    row_idx = tl.program_id(0)
    columns = tl.arange(0, BLOCK_SIZE)
    mask = columns < n_cols
    row = tl.load(input_ptr + row_idx * input_row_stride + columns,
                  mask=mask, other=-float("inf")).to(tl.float32)

    # TODO 1: Derive the common shift from row, preserving the relative differences within the row.
    row_max = tl.max(row, axis=0)
    safe_row = row - row_max

    # TODO 2: Compute exponentials from safe_row; the exponentials at invalid positions should be zero.
    numerator = tl.exp(safe_row)

    # TODO 3: Reduce numerator to the scalar denominator shared by this row.
    denominator = tl.sum(numerator, axis=0)

    # TODO 4: Normalize numerator with this row's denominator.
    softmax_output = numerator / denominator
    tl.store(output_ptr + row_idx * output_row_stride + columns,
             softmax_output, mask=mask)


def triton_softmax(x: torch.Tensor) -> torch.Tensor:
    """Compute row-wise Softmax for finite scores, supporting contiguous CUDA FP16/FP32 inputs with width 1–4096."""
    if not x.is_cuda or x.ndim != 2 or not x.is_contiguous():
        raise ValueError("输入须为连续二维 CUDA 张量")
    if x.dtype not in (torch.float16, torch.float32):
        raise ValueError("输入类型须为 float16 或 float32")
    rows, columns = x.shape
    if rows < 1 or not 1 <= columns <= 4096:
        raise ValueError("输入须非空且行宽介于 1 和 4096")
    y = torch.empty_like(x)
    block_size = triton.next_power_of_2(columns)
    num_warps = 4 if block_size < 2048 else 8
    with torch.cuda.device(x.device):
        fused_softmax_kernel[(rows,)](
            y, x, x.stride(0), y.stride(0), columns,
            BLOCK_SIZE=block_size, num_warps=num_warps,
        )
    return y

```

### Analysis

#### TODO 1: Compute the row maximum and shift by it in common

- The same row must subtract the same maximum, which both preserves the exponential ratios and avoids directly computing exponentials of large positive numbers.
- Subtract column by column after `tl.max(row, axis=0)`; the large positive and negative inputs and the common-shift cases check stability and unchanged probabilities.

#### TODO 2: Compute the exponentials after the shift

- Negative-infinity padding remains negative infinity under a finite row maximum, so the exponentials of invalid columns should be zero.
- `tl.exp(safe_row)` forms the numerator; the 3-column all-negative constant row checks whether the padded position wrongly contributes a nonzero value to the denominator.

#### TODO 3: Reduce to obtain the shared denominator

- The sum of exponentials of each row belongs only to that row; scores from other rows cannot be mixed in, and valid columns cannot be omitted.
- `tl.sum(numerator, axis=0)` reduces the current row; numerical comparisons over multiple rows and various widths check the reduction range and the tail.

#### TODO 4: Normalize by row and write back

- Each valid position is divided by the denominator shared by this row, converted back to the input type on write-back, and the padded columns are masked.
- `numerator / denominator` works with the given store mask; the probability range, the row sum within tolerance, the output attributes, and the input-unchanged assertion jointly check the result.

<a id="performance-measurement"></a>

## Performance Measurement (optional)


```python
def benchmark_softmax(rows=1024, columns=1024, warmup_ms=25, repeat_ms=100):
    """First check the fixed FP32 row reduction, then compare the device time of the two full call paths."""
    if not torch.cuda.is_available():
        print("SKIPPED: Softmax benchmark 需要 NVIDIA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    torch.manual_seed(42)
    x = torch.randn(rows, columns, device="cuda")
    torch.testing.assert_close(triton_softmax(x), torch.softmax(x, dim=1), atol=1e-5, rtol=1e-5)
    reference_ms = triton.testing.do_bench(lambda: torch.softmax(x, dim=1), warmup=warmup_ms, rep=repeat_ms)
    candidate_ms = triton.testing.do_bench(lambda: triton_softmax(x), warmup=warmup_ms, rep=repeat_ms)
    result = {
        "status": "measured", "shape": [rows, columns], "dtype": str(x.dtype),
        "device": torch.cuda.get_device_name(x.device),
        "torch_version": torch.__version__, "triton_version": triton.__version__,
        "warmup_ms": warmup_ms, "repeat_ms": repeat_ms,
        "timing": "CUDA event windows; output allocation included; compilation excluded",
        "reference_ms": reference_ms, "triton_ms": candidate_ms,
        "speedup_vs_torch": reference_ms / candidate_ms,
    }
    print(result)
    return result


benchmark_softmax()

```

## Related Reading

Continue along row reductions to understand gradients, and compare the fused data access with the official example.

- [Part 03 · 08: Softmax Backward](./08_Triton_Softmax_Backward.md): How the shared in-row reduction participates in gradient computation.
- [Triton official: Fused Softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html): Compare row reductions and intermediate tensor reads and writes, and distinguish the example's conditions from local measurements.
