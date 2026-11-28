# 02. Triton Layouts and Memory Access | Triton 二维访存映射与矩阵转置

**Difficulty:** Intermediate | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `tensor strides`, `2D memory access` | **Audience:** learners who understand two-dimensional tensor indexing

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/02_Triton_Layouts_and_Memory_Access.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

After calling transpose on a matrix, the shape has already been swapped, but the data may still be stored in its original positions. If subsequent operations need a contiguous transposed result, the data must actually be moved: which address should one input position read from, and which output position should it write to?

This section uses rectangular data tiles to produce independent, contiguous transposed outputs, starting from non-square matrices and then handling transposed views and strided slices. Through these inputs, you can distinguish coordinate swapping, real strides, and data write-back, and discover implementations that are "correct in shape but wrong in read addresses".

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** Use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA-enabled PyTorch, and Triton.

## Prerequisite Reading

First learn to use Program numbers to generate one-dimensional positions, then extend to two-dimensional tiles and two-dimensional strides.

- [01 Vector Addition](./01_Triton_Vector_Addition.md): Program, in-block positions, and tail-block masking.

## Step 1: How do transposed coordinates become a new contiguous output

The input $X$ has shape $M\times N$, and the output $Y$ has shape $N\times M$, with each position satisfying $Y_{j,i}=X_{i,j}$. For example, a two-row, three-column input stored by rows as $(0,1,2,3,4,5)$ should be stored as $(0,3,1,4,2,5)$ in a contiguous transposed output. The value 2 moves from input coordinate $(0,2)$ to output coordinate $(2,0)$, with input and output offsets of 2 and 4 respectively.

A stride indicates the number of elements advanced in storage when the index along a dimension increases by 1. PyTorch's transposed view can swap only the shape and strides while still sharing the original storage; if an independent, contiguous transposed result is required, each input element must actually be read and then written to its new transposed position. Changing the meaning of coordinates, changing address computation, and moving data are different actions; swapping dimension names alone cannot be treated as a completed write-back.

![The same element is read from an input coordinate and written to a contiguous transposed output](../public/03_Triton_Kernels/02_transpose_coordinate_stride.svg)

## Step 2: How do row and column coordinates use real strides for addressing

The offset of input position $(i,j)$ relative to the first element of the view is $is_0+js_1$, where $s_0,s_1$ are the actual strides in units of elements. A contiguous $2\times3$ input has strides $(3,1)$; its transposed view has shape $3\times2$ and strides $(1,3)$, and the offset of logical position $(0,1)$ is 3, not 1 as computed by treating the logical row width as the stride.

Strided slicing also changes the start and the spacing. For example, in a contiguous $5\times7$ matrix, taking rows 1 and 3 and columns 2, 4, and 6 yields a $2\times3$ view with strides $(14,2)$. The first element of this view is already at storage offset 9; position $(1,2)$ then advances by $14+2\times2=18$ elements, landing at storage offset 27. The tensor pointer passed in already points to the first element of the view, so the storage offset must not be added again. When the independent output uses a contiguous layout, the offset of $Y_{j,i}$ is uniformly $jM+i$.

![The view start and strides jointly determine the actual read position](../public/03_Triton_Kernels/02_slice_stride_address.svg)

## Step 3: Why a rectangular tile and its mask are transposed together

A Program handles a $B_M\times B_N$ tile of the input. For example, when $B_M=16,B_N=32$, the row coordinates have shape $16\times1$ and the column coordinates have shape $1\times32$; broadcasting and adding along compatible dimensions produces a $16\times32$ address matrix, and only positions valid in both dimensions can be read. On write-back, the data, coordinates, and validity condition are transposed together to become a $32\times16$ output tile. Each valid input coordinate belongs to exactly one tile and corresponds to exactly one output coordinate after transposition, so each Program can write back independently.

For example, a $19\times35$ input requires two rows and two columns of Programs. The bottom-right tile has only the 3×3 valid elements at input rows 16–18 and columns 32–34; the remaining positions are filled with zero and masked from write-back. If only the data were transposed while the original mask were kept, data positions would be mismatched with write permission; a rectangular tile also directly exposes the problem of mixing up the two-dimensional shapes. These relationships determine logical coverage; which memory transactions the actual thread accesses form and how long they take are jointly determined by the generated code and hardware execution.

<a id="mechanism-practice"></a>

## Step 4: Implement the two-dimensional transpose and check strides and the tail block

The input is a non-empty two-dimensional CUDA 16-bit/32-bit floating-point tensor (FP16/FP32) that may be a non-contiguous view; the output is independently allocated as a contiguous transposed tensor. The skeleton provides the grid, row and column positions, and input checks; fill in the four mechanism points. Each local TODO assertion is removed after filling in the variable; do not modify the Python launch function to bypass the problem protection.

| TODO / Function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `transpose_kernel` | Generate input offsets from rows, columns, and real strides | Do not treat the logical row width as the actual stride, and do not add the start offset twice | Contiguous input, transposed input, strided slice, and nonzero storage offset |
| TODO 2 / `transpose_kernel` | Generate the two-dimensional validity condition | Both rows and columns are within the real range | Single row/column, full blocks, and tail blocks in both directions |
| TODO 3 / `transpose_kernel` | Read the current input tile | The mask shape matches the addresses, and invalid values are filled with zero | Both types, broadcast views, and exact elementwise comparison |
| TODO 4 / `transpose_kernel` | Transpose the tile, mask, and output coordinates together | The output position is $(j,i)$, and the input is not rewritten | 16×32 rectangular blocks, contiguous output, and two transposes restoring the values |


```python
import torch
import triton
import triton.language as tl
```


```python
@triton.jit
def transpose_kernel(x_ptr, y_ptr, M, N, stride_x0, stride_x1,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)

    # TODO 1: Generate addresses from the real strides of the two input dimensions.
    # x_offsets = ???  # Broadcast rows and cols, multiplying by the corresponding input strides.
    tl.static_assert(False, "TODO 1：请填写输入偏移，并移除此断言")

    # TODO 2: Only positions valid in both dimensions can be read.
    # mask = ???  # Shape is BLOCK_M×BLOCK_N, with both rows and columns valid.
    tl.static_assert(False, "TODO 2：请填写二维 mask，并移除此断言")

    # TODO 3: Read the 16×32 logical tile and fill invalid positions with zero.
    # tile = ???  # Use x_ptr, x_offsets, and mask, and fill invalid positions with zero.
    tl.static_assert(False, "TODO 3：请填写 tile 读取，并移除此断言")

    # TODO 4: Transpose the output coordinates, data, and validity condition together.
    # y_offsets = ???  # Output rows come from cols, and columns come from rows.
    # tl.store(???, ???, mask=???)  # The data and mask are transposed together.
    tl.static_assert(False, "TODO 4：请填写转置写回，并移除此断言")


def triton_transpose(x: torch.Tensor) -> torch.Tensor:
    """Transpose a non-empty two-dimensional CUDA FP16/FP32 tensor, supporting views and returning a contiguous independent output."""
    if not x.is_cuda or x.ndim != 2:
        raise ValueError("x 必须是二维 CUDA 张量")
    if x.numel() == 0 or x.dtype not in (torch.float16, torch.float32):
        raise ValueError("x 须非空且使用 float16 或 float32")
    m, n = x.shape
    y = torch.empty((n, m), device=x.device, dtype=x.dtype)
    block_m, block_n = 16, 32
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    with torch.cuda.device(x.device):
        transpose_kernel[grid](x, y, m, n, *x.stride(), BLOCK_M=block_m, BLOCK_N=block_n)
    return y

```

## Correctness Tests

```python
def test_triton_transpose():
    """Check both types, rectangular blocks, view strides, storage offsets, and input protection."""
    if not torch.cuda.is_available():
        print("SKIPPED: 本测试需要 NVIDIA GPU；请按 Quickstart 准备环境。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    torch.manual_seed(15)
    numeric_cases = 0
    for dtype in (torch.float16, torch.float32):
        base = torch.randn((37, 53), device="cuda", dtype=dtype)
        shapes = [(1, 1), (1, 33), (17, 1), (16, 32), (17, 33), (37, 53)]
        cases = [(str(shape), torch.randn(shape, device="cuda", dtype=dtype)) for shape in shapes]
        cases += [
            ("transposed", base.t()),
            ("strided_slice", base[1:36:2, 2:52:3]),
            ("offset_slice", base[3:28, 4:45]),
            ("broadcast_row", base[:1, :].expand(7, -1)),
        ]
        for label, x in cases:
            before = x.clone()
            actual = triton_transpose(x)
            expected = x.t().contiguous()
            assert actual.shape == expected.shape and actual.dtype == dtype
            assert actual.device == x.device and actual.is_contiguous()
            assert actual.data_ptr() != x.data_ptr(), "输出必须独立分配，不能只返回视图"
            torch.testing.assert_close(actual, expected, atol=0, rtol=0,
                                       msg=f"case={label}, dtype={dtype}, stride={x.stride()}")
            torch.testing.assert_close(triton_transpose(actual), x, atol=0, rtol=0)
            torch.testing.assert_close(x, before, atol=0, rtol=0)
            numeric_cases += 1
    x = torch.ones((2, 3), device="cuda")
    invalid = [x.cpu(), x[0], x.view(1, 2, 3), x[0, 0], x[:0], x[:, :0], x.double(), x.long()]
    for features in invalid:
        try:
            triton_transpose(features)
        except ValueError:
            continue
        raise AssertionError(f"未拒绝非法输入：shape={features.shape}, dtype={features.dtype}")
    print(f"PASSED: 转置 {numeric_cases} 个数值用例与 {len(invalid)} 个非法输入。")
    return {"status": "passed", "numeric_cases": numeric_cases, "invalid_cases": len(invalid)}


test_triton_transpose()

```

## Reference Code and Analysis

### Code

```python
@triton.jit
def transpose_kernel(x_ptr, y_ptr, M, N, stride_x0, stride_x1,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)

    # TODO 1: Generate addresses from the real strides of the two input dimensions.
    x_offsets = rows[:, None] * stride_x0 + cols[None, :] * stride_x1

    # TODO 2: Only positions valid in both dimensions can be read.
    mask = (rows[:, None] < M) & (cols[None, :] < N)

    # TODO 3: Read the 16×32 logical tile and fill invalid positions with zero.
    tile = tl.load(x_ptr + x_offsets, mask=mask, other=0.0)

    # TODO 4: Transpose the output coordinates, data, and validity condition together.
    y_offsets = cols[:, None] * M + rows[None, :]
    tl.store(y_ptr + y_offsets, tl.trans(tile), mask=tl.trans(mask))


def triton_transpose(x: torch.Tensor) -> torch.Tensor:
    """Transpose a non-empty two-dimensional CUDA FP16/FP32 tensor, supporting views and returning a contiguous independent output."""
    if not x.is_cuda or x.ndim != 2:
        raise ValueError("x 必须是二维 CUDA 张量")
    if x.numel() == 0 or x.dtype not in (torch.float16, torch.float32):
        raise ValueError("x 须非空且使用 float16 或 float32")
    m, n = x.shape
    y = torch.empty((n, m), device=x.device, dtype=x.dtype)
    block_m, block_n = 16, 32
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    with torch.cuda.device(x.device):
        transpose_kernel[grid](x, y, m, n, *x.stride(), BLOCK_M=block_m, BLOCK_N=block_n)
    return y

```

### Analysis

#### TODO 1: Generate input offsets from real strides

- Logical rows and columns must each be multiplied by the actual strides, and the storage offset of the first element of the view is already included in the passed pointer.
- `rows * stride_x0 + cols * stride_x1` produces the address matrix through broadcasting; the transposed input, the strided slice, and the zero-stride broadcast input check these three kinds of address variation respectively.

#### TODO 2: Combine the validity conditions of both dimensions

- An input element is valid only when its row number is less than M and its column number is less than N; neither condition can be omitted.
- After broadcasting, the row and column masks are combined; single-row, single-column, and 17×33 inputs check tail blocks in one or both directions, and 16×32 checks a full block.

#### TODO 3: Read the input tile under the mask

- Transposition only moves values and should not change numerical precision; the zero padding must not become valid output either.
- The tile is loaded at the real addresses under the mask, and both types are compared exactly against the reference; a wrong stride cannot pass by loosening the tolerance, and the input-unchanged assertion checks the write target.

#### TODO 4: Transpose the data, coordinates, and mask before write-back

- Output rows come from input columns and output columns come from input rows, so the data and write permission must be permuted together.
- `y_offsets`, `tl.trans(tile)`, and `tl.trans(mask)` correspond to the same output position; rectangular blocks, independent contiguous output, and the second transpose check distinguish an actual write-back from merely returning a view.

## Related Reading

Continue locating two-dimensional addressing errors, or apply two-dimensional tiling to computation:

- [17 Triton Memory Model and Debugging](./17_Triton_Memory_Model_and_Debug.md): Check strides, masks, and boundaries.
- [05 Triton GEMM](./05_Triton_GEMM_Tutorial.md): Two-dimensional output blocks and accumulation along the K dimension.
