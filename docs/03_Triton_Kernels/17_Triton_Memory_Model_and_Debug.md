# 17. Triton Memory Model and Debug | 内存模型、指针计算与调试

**Difficulty:** Hard | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `stride and mask`, `debugging` | **Audience:** learners who have mastered tensor indexing and are ready to troubleshoot memory access errors

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/17_Triton_Memory_Model_and_Debug.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

The matrix shape does not change, yet the results are misaligned by row; the tail block has only a few real elements, yet the reduction result has an extra portion. Both kinds of error look like "reading the wrong data", but the cause may lie in addresses and padding values respectively. Following a sliced matrix and a dot product that is not a whole block, this section examines how logical coordinates become addresses, how invalid positions participate in later computation, and which debugging observation to choose.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA PyTorch, and Triton; this page checks actual addresses and tail-block results.

## Prerequisite Reading

First review actual strides and logical blocking, then compare them with the input and output addresses in this section.

- [02 Layouts and Memory Access](./02_Triton_Layouts_and_Memory_Access.md): how transpose and slicing change strides.
- [Part 01 · 18 Triton Block Model](../01_Hardware_Math_and_Systems/18_Triton_Block_Model.md): a Program's coverage and tail masking.

## Step 1: Why the same logical coordinate maps to different read and write addresses

Multi-dimensional indices of a tensor are converted into element offsets through the stride of each dimension. For a two-dimensional tensor with row index $i$, column index $j$, and base pointer $X_{base}$, the read address is $X_{base}+i\,stride_0+j\,stride_1$. Strides are counted in elements, and pointer arithmetic then converts bytes according to the data type; only a contiguous row-major layout allows the number of columns to be used directly as the row stride.

For example, two views with the same $2\times3$ shape have input strides $(8,2)$ and output strides $(11,3)$. The input offset of logical coordinate $(1,2)$ is $1\times8+2\times2=12$, while the output offset is $1\times11+2\times3=17$. When reading the input, adding one, and writing back to the output, each conversion uses its own layout; having the same shape does not let them share an offset.

![The same logical coordinate is converted into an address by the input and output strides respectively](../public/03_Triton_Kernels/17_independent_stride_addresses.svg)

## Step 2: Why a safe tail block can still compute the wrong result

Strides map logical coordinates to the correct addresses, and masks exclude positions beyond the actual shape. A position excluded by the mask does not read the corresponding address, but it still occupies a position in the logical computation block; when no padding value is specified, its returned value is undefined. A dot product multiplies corresponding positions of the two operands and then sums them; the sum is a reduction that combines multiple numbers into one result, and what an invalid position should be filled with is determined by this later computation. A sum can be padded with zero, a maximum reduction usually with negative infinity, and a minimum with positive infinity. For example, when all valid values are negative, padding a maximum reduction with zero lets an invalid position win.

Take the dot product of two vectors with length 100 and block width 64 as an example: the first block handles 64 items, and the second block handles only 36. The latter block still has 28 logical positions participating in the multiplication and sum, and both operands must be padded with zero so that the products of these invalid items are zero; if padded with one by mistake, padding both operands with one adds an extra 28. When all inputs are one, the correct results of the two blocks are 64 and 36, not 64 and 64. The output here is the partial sum of each block; summing across blocks is a separate later computation; write-back must also use the valid condition to protect gaps that do not belong to the output view.

![Contributions of valid products and the two padding values in the same tail block](../public/03_Triton_Kernels/17_tail_fill_dot_contribution.svg)

## Step 3: How to narrow down the error layer by layer

First reproduce the address error with different row values and column values, then change the input and output strides separately. Testing only a contiguous layout lets an implementation that "hard-codes the row stride as the number of columns" happen to be correct; letting the output use another layout and checking that the gaps still retain their original values is what distinguishes reading the wrong position from writing the wrong position. For tail problems, use non-divisible lengths and hand-computable values and compare each partial sum, so that summing across blocks does not hide the error.

When the same input occasionally produces different outputs, continue checking whether multiple Programs write the same position normally and whether the read-write dependencies are correct. When a joint update is needed, you can choose atomic addition, which makes one addition update to the same position indivisible, or write the partial sums separately and then reduce in stages. Atomic addition cannot fix a wrong address; the arrival order of multiple floating-point contributions can still change the rounding result. Once correctness holds, analyze performance following [09 Autotune and Profiling](./09_Triton_Autotune_and_Profiling.md); debug output should not enter steady-state timing.

| Tool | Problem suitable for observation | Conditions and limitations |
| --- | --- | --- |
| `TRITON_INTERPRET=1` | Indexing, masks, and intermediate values on small inputs | Set before starting the process; interprets each Program on the CPU, the supported scope must be checked, and it cannot replace GPU validation |
| `tl.device_print` | A small number of device-side intermediate values and valid conditions | Limit the inputs and print range; printing affects execution |
| Compute Sanitizer | Invalid memory access and the race and synchronization problems supported by the selected checker | Tool coverage differs by error type; the absence of a report does not replace an algorithmic numerical comparison |

<a id="mechanism-practice"></a>

## Step 4: Fix the read/write offsets and the tail-block dot product

Complete the three mechanism points in the two kernels. The add-one computation takes a two-dimensional CUDA FP32 view; the input and output may have different strides, and the output must be independent and non-overlapping. The block-wise dot product takes contiguous vectors of the same length and returns the partial sum of each block. Input checks, output allocation, device protection, and launch are provided by the skeleton; the local TODOs keep the variable hints, and the corresponding assertions are removed after completion.

The tests compare four input layouts and three output layouts and check that the inputs and view gaps remain unchanged; the dot product covers whole blocks, tail blocks, positive and negative values, and zero values. Invalid inputs are rejected before launch. The tests do not deliberately create out-of-bounds reads or races.

| TODO / function | Mechanism to implement | Constraint to satisfy | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `bug_stride_kernel` | Compute the read offset from the input row and column strides | Strides are counted in elements; the number of columns cannot replace the row stride | Inputs with gaps, column slices, transposed inputs, and an element-wise reference |
| TODO 2 / `bug_stride_kernel` | Compute the write-back offset from the output's own strides | Write only valid positions and protect view gaps | Results under different input/output layouts compared with the complete underlying storage |
| TODO 3 / `bug_mask_kernel` | Masked loads of both operands provide zero padding for the dot product | The tail must not contribute extra products | High-precision reference for each block with multiple block widths and non-divisible lengths |


```python
import torch
import triton
import triton.language as tl

```


```python
@triton.jit
def bug_stride_kernel(X, Y, stride_x_row, stride_x_col,
                      stride_y_row, stride_y_col, N: tl.constexpr,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK_SIZE)
    valid = columns < N
    # ==========================================
    # TODO 1: Convert the read offset with the input row and column strides
    # x_offsets = ???; the unit is elements, and the number of columns cannot be treated as the row stride.
    # ==========================================
    tl.static_assert(False, "TODO 1：补全 x_offsets 并移除此断言")
    values = tl.load(X + x_offsets, mask=valid, other=0.0)
    # ==========================================
    # TODO 2: Convert the write-back offset with the output's own row and column strides
    # y_offsets = ???; the input and output layouts may differ.
    # ==========================================
    tl.static_assert(False, "TODO 2：补全 y_offsets 并移除此断言")
    tl.store(Y + y_offsets, values + 1.0, mask=valid)


@triton.jit
def bug_mask_kernel(X, Y, OUT, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    program = tl.program_id(0)
    offsets = program * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offsets < N
    # ==========================================
    # TODO 3: Load both operands for the local dot product and pad invalid positions with zero
    # x = ???; y = ???; both use valid, and the padding value must suit the following multiplication and sum.
    # ==========================================
    tl.static_assert(False, "TODO 3：补全 x、y 的掩码加载并移除此断言")
    local_sum = tl.sum(x * y, axis=0)
    tl.store(OUT + program, local_sum)


def add_one_strided(x, output=None):
    """Add one to a two-dimensional CUDA FP32 input and write to an independent, non-overlapping output view."""
    if not isinstance(x, torch.Tensor):
        raise ValueError("x 必须是张量")
    if not x.is_cuda or x.ndim != 2 or x.dtype != torch.float32 or x.requires_grad:
        raise ValueError("x 必须是无需梯度的二维 CUDA FP32 张量")
    rows, columns = x.shape
    if rows == 0 or not 1 <= columns <= 4096:
        raise ValueError("行数须为正，列数须在1至4096之间")
    if output is None:
        output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if not isinstance(output, torch.Tensor):
        raise ValueError("output 必须是张量")
    if (output.shape != x.shape or output.device != x.device
            or output.dtype != x.dtype or output.requires_grad):
        raise ValueError("output 的形状、设备和类型须匹配输入，且无需梯度")
    row_stride, column_stride = output.stride()
    # The skeleton only accepts row-major/column-major output layouts that can be proven free of internal overlap.
    separated = (row_stride >= columns * column_stride
                 or column_stride >= rows * row_stride)
    if row_stride <= 0 or column_stride <= 0 or not separated:
        raise ValueError("output 须为不重叠的正步长行式或列式视图")
    if output.untyped_storage().data_ptr() == x.untyped_storage().data_ptr():
        raise ValueError("output 不得与输入共享存储")
    with torch.cuda.device(x.device):
        bug_stride_kernel[(rows,)](
            x, output, *x.stride(), *output.stride(), columns,
            BLOCK_SIZE=triton.next_power_of_2(columns),
        )
    return output


def partial_dot_products(x, y, block_size=64):
    """Return the block-wise dot product of two contiguous CUDA FP32 vectors without a cross-block reduction."""
    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        raise ValueError("x、y 必须是张量")
    if (not x.is_cuda or x.device != y.device or x.ndim != 1 or y.ndim != 1
            or x.shape != y.shape or x.numel() == 0
            or x.dtype != torch.float32 or y.dtype != torch.float32
            or not x.is_contiguous() or not y.is_contiguous()
            or x.requires_grad or y.requires_grad):
        raise ValueError("输入须为同设备、同长度、连续且无需梯度的非空 CUDA FP32 向量")
    if type(block_size) is not int or block_size not in (32, 64, 128, 256):
        raise ValueError("block_size 仅支持32、64、128、256")
    output = torch.empty(triton.cdiv(x.numel(), block_size), device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device):
        bug_mask_kernel[(output.numel(),)](x, y, output, x.numel(), BLOCK_SIZE=block_size)
    return output

```

## Correctness Tests

Check addresses and padding values separately, then reject unsupported inputs; a run is recorded as successful only when real CUDA computation passes. When the problems are not yet complete, the tests stop at the local TODO of the corresponding kernel.


```python
def test_strided_add():
    """Check four input layouts and three output layouts, and that storage outside the view remains unchanged."""
    cases = 0
    for rows, columns in ((1, 1), (3, 5), (4, 128), (2, 129)):
        for layout in ("contiguous", "padded", "column_slice", "transpose"):
            if layout == "contiguous":
                x = torch.randn(rows, columns, device="cuda")
            elif layout == "padded":
                x = torch.randn(rows + 1, columns + 3, device="cuda")[1:, 1:columns + 1]
            elif layout == "column_slice":
                x = torch.randn(rows + 1, 2 * columns + 3, device="cuda")[1:, 1:2 * columns + 1:2]
            else:
                x = torch.randn(columns + 1, rows + 1, device="cuda")[:columns, 1:].t()
            original_x = x.clone()
            for output_layout in ("contiguous", "column_slice", "transpose"):
                if output_layout == "contiguous":
                    backing = torch.full((rows, columns), -999.0, device="cuda")
                    output = backing
                    expected_backing = backing.clone()
                    expected_view = expected_backing
                elif output_layout == "column_slice":
                    backing = torch.full((rows, 2 * columns + 3), -999.0, device="cuda")
                    output = backing[:, 1:2 * columns + 1:2]
                    expected_backing = backing.clone()
                    expected_view = expected_backing[:, 1:2 * columns + 1:2]
                else:
                    backing = torch.full((columns + 2, rows + 1), -999.0, device="cuda")
                    output = backing[:columns, :rows].t()
                    expected_backing = backing.clone()
                    expected_view = expected_backing[:columns, :rows].t()
                expected_view.copy_(x + 1.0)
                actual = add_one_strided(x, output)
                assert actual is output
                assert actual.shape == x.shape and actual.dtype == x.dtype and actual.device == x.device
                torch.testing.assert_close(backing, expected_backing, atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(x, original_x, atol=0, rtol=0)
                cases += 1
    # The default output path should also allocate independently and must not change the input in place.
    x = torch.arange(15, device="cuda", dtype=torch.float32).view(3, 5)
    output = add_one_strided(x)
    assert output.data_ptr() != x.data_ptr()
    torch.testing.assert_close(output, x + 1.0)
    return cases + 1


def test_masked_partial_dot():
    """Cover whole blocks, tail blocks, positive and negative values, and zero values, and compare each block with a high-precision reference."""
    cases = 0
    for size in (1, 31, 32, 64, 65, 100, 257):
        for block_size in (32, 64, 128):
            x = torch.randn(size, device="cuda")
            y = torch.randn(size, device="cuda")
            for values_x, values_y in ((x, y), (-torch.ones_like(x), torch.ones_like(y))):
                actual = partial_dot_products(values_x, values_y, block_size)
                expected = torch.stack([
                    (values_x[start:start + block_size].double()
                     * values_y[start:start + block_size].double()).sum().float()
                    for start in range(0, size, block_size)
                ])
                assert actual.shape == expected.shape and actual.dtype == x.dtype and actual.device == x.device
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
                cases += 1
    x = torch.zeros(257, device="cuda")
    torch.testing.assert_close(partial_dot_products(x, x, 256), torch.zeros(2, device="cuda"))
    return cases + 1


def test_invalid_debug_inputs():
    """Reject input-range, output-alias, and overlapping-layout errors before launching the kernel."""
    x = torch.ones(3, 5, device="cuda")
    vector = torch.ones(65, device="cuda")
    cases = [
        lambda: add_one_strided(torch.ones(3, 5)),
        lambda: add_one_strided(x.half()),
        lambda: add_one_strided(vector),
        lambda: add_one_strided(torch.empty(0, 5, device="cuda")),
        lambda: add_one_strided(torch.empty(2, 4097, device="cuda")),
        lambda: add_one_strided(x, x),
        lambda: add_one_strided(x, torch.zeros(1, 5, device="cuda").expand(3, 5)),
        lambda: add_one_strided(x, torch.empty(3, 4, device="cuda")),
        lambda: partial_dot_products(vector, vector[:-1]),
        lambda: partial_dot_products(vector.half(), vector.half()),
        lambda: partial_dot_products(vector[::2], vector[::2]),
        lambda: partial_dot_products(vector, vector, 48),
        lambda: partial_dot_products(vector, vector, True),
        lambda: partial_dot_products(vector[:0], vector[:0]),
    ]
    for index, call in enumerate(cases):
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法输入用例{index}未被拒绝")
    return len(cases)


def test_memory_debug():
    """Verify addresses, padding values, and input constraints separately; skip explicitly when no device is available."""
    if not torch.cuda.is_available():
        print("SKIPPED: 地址和尾块计算需要 NVIDIA GPU，本轮未执行。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    torch.manual_seed(42)
    address_cases = test_strided_add()
    mask_cases = test_masked_partial_dot()
    invalid_cases = test_invalid_debug_inputs()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.randn(3, 17, device="cuda")
        output = add_one_strided(x)
        partial = partial_dot_products(x.flatten(), x.flatten())
        expected = x + 1.0
    stream.synchronize()
    torch.testing.assert_close(output, expected)
    torch.testing.assert_close(partial.sum(), x.double().square().sum().float(), atol=2e-5, rtol=2e-5)
    report = {"status": "passed", "address_cases": address_cases, "mask_cases": mask_cases,
              "invalid_cases": invalid_cases, "nondefault_stream": "passed"}
    print(report)
    return report


test_memory_debug()

```

---

🛑 **STOP HERE** 🛑

Complete the problems and run the tests first, then look at the reference implementation.

---

## Reference Code and Analysis
### Code

```python
@triton.jit
def bug_stride_kernel(X, Y, stride_x_row, stride_x_col,
                      stride_y_row, stride_y_col, N: tl.constexpr,
                      BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, BLOCK_SIZE)
    valid = columns < N
    # ==========================================
    # TODO 1: Convert the read offset with the input row and column strides
    # x_offsets = ???; the unit is elements, and the number of columns cannot be treated as the row stride.
    # ==========================================
    x_offsets = row * stride_x_row + columns * stride_x_col
    values = tl.load(X + x_offsets, mask=valid, other=0.0)
    # ==========================================
    # TODO 2: Convert the write-back offset with the output's own row and column strides
    # y_offsets = ???; the input and output layouts may differ.
    # ==========================================
    y_offsets = row * stride_y_row + columns * stride_y_col
    tl.store(Y + y_offsets, values + 1.0, mask=valid)


@triton.jit
def bug_mask_kernel(X, Y, OUT, N: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    program = tl.program_id(0)
    offsets = program * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    valid = offsets < N
    # ==========================================
    # TODO 3: Load both operands for the local dot product and pad invalid positions with zero
    # x = ???; y = ???; both use valid, and the padding value must suit the following multiplication and sum.
    # ==========================================
    x = tl.load(X + offsets, mask=valid, other=0.0)
    y = tl.load(Y + offsets, mask=valid, other=0.0)
    local_sum = tl.sum(x * y, axis=0)
    tl.store(OUT + program, local_sum)


def add_one_strided(x, output=None):
    """Add one to a two-dimensional CUDA FP32 input and write to an independent, non-overlapping output view."""
    if not isinstance(x, torch.Tensor):
        raise ValueError("x 必须是张量")
    if not x.is_cuda or x.ndim != 2 or x.dtype != torch.float32 or x.requires_grad:
        raise ValueError("x 必须是无需梯度的二维 CUDA FP32 张量")
    rows, columns = x.shape
    if rows == 0 or not 1 <= columns <= 4096:
        raise ValueError("行数须为正，列数须在1至4096之间")
    if output is None:
        output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    if not isinstance(output, torch.Tensor):
        raise ValueError("output 必须是张量")
    if (output.shape != x.shape or output.device != x.device
            or output.dtype != x.dtype or output.requires_grad):
        raise ValueError("output 的形状、设备和类型须匹配输入，且无需梯度")
    row_stride, column_stride = output.stride()
    # The skeleton only accepts row-major/column-major output layouts that can be proven free of internal overlap.
    separated = (row_stride >= columns * column_stride
                 or column_stride >= rows * row_stride)
    if row_stride <= 0 or column_stride <= 0 or not separated:
        raise ValueError("output 须为不重叠的正步长行式或列式视图")
    if output.untyped_storage().data_ptr() == x.untyped_storage().data_ptr():
        raise ValueError("output 不得与输入共享存储")
    with torch.cuda.device(x.device):
        bug_stride_kernel[(rows,)](
            x, output, *x.stride(), *output.stride(), columns,
            BLOCK_SIZE=triton.next_power_of_2(columns),
        )
    return output


def partial_dot_products(x, y, block_size=64):
    """Return the block-wise dot product of two contiguous CUDA FP32 vectors without a cross-block reduction."""
    if not isinstance(x, torch.Tensor) or not isinstance(y, torch.Tensor):
        raise ValueError("x、y 必须是张量")
    if (not x.is_cuda or x.device != y.device or x.ndim != 1 or y.ndim != 1
            or x.shape != y.shape or x.numel() == 0
            or x.dtype != torch.float32 or y.dtype != torch.float32
            or not x.is_contiguous() or not y.is_contiguous()
            or x.requires_grad or y.requires_grad):
        raise ValueError("输入须为同设备、同长度、连续且无需梯度的非空 CUDA FP32 向量")
    if type(block_size) is not int or block_size not in (32, 64, 128, 256):
        raise ValueError("block_size 仅支持32、64、128、256")
    output = torch.empty(triton.cdiv(x.numel(), block_size), device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device):
        bug_mask_kernel[(output.numel(),)](x, y, output, x.numel(), BLOCK_SIZE=block_size)
    return output

```

### Analysis

#### TODO 1: The read address uses the input's complete strides

- The read offset is the row index times the row stride plus the column index times the column stride; the two strides respectively state how many elements must be crossed to move one position along that dimension.
- Column slices and transposed inputs change the column stride or which dimension is fast, and an element-wise reference exposes an implementation that only changes the row start and still assumes a column stride of one.

#### TODO 2: The write-back address is converted independently

- The same shape does not guarantee the same layout, so the write-back offset must use the output's own two strides; each valid coordinate writes only its own position.
- The test fills the output's underlying storage with preset values, updates only the positions corresponding to the view, and then compares the entire backing store; it checks both numerical correctness and that gaps are not written by mistake.

#### TODO 3: Invalid products do not change the partial sum

- Both loads use the valid condition and are padded with zero, so invalid products are zero and do not change the partial sum of the current dot product.
- Different block widths, non-divisible lengths, negative values, and zero values are compared block by block with an FP64 reference; a block-wise comparison can reveal a wrong output ownership that the total sum might happen to hide.

## Related Reading

After locating the specific input, choose an observation method according to the tool's supported scope.

- [Triton debugging guide](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html): interpreted execution, device-side printing, and checking tools.
- [`tl.load` documentation](https://triton-lang.org/main/python-api/generated/triton.language.load.html): definitions of masked loads and padding values.
