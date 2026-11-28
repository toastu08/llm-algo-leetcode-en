# 01. Triton Vector Addition | Triton 向量加法入门

**Difficulty:** Easy | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `program mapping`, `tail-block masking` | **Audience:** learners who have mastered tensor operations

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/01_Triton_Vector_Addition.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Two vectors can be added with elementwise computation alone, but an implementation on the GPU must also answer: which parallel program handles each segment of data, and how does the last segment avoid going out of bounds when it is not a full block? The same formula does not mean that the indices and read/write boundaries are inherently correct.

The global position of a one-dimensional vector can be decomposed into the number of the parallel program instance (Program) and the offset within the block. The segmentation must cover all valid elements, while reads and writes each observe their boundaries; these relationships jointly determine why each output is produced exactly once.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** Use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA-enabled PyTorch, and Triton.
- **Performance measurement (optional):** reuse the above environment and run [performance measurement](#performance-measurement).

## Prerequisite Reading

If you are not yet familiar with parallel programs, logical blocks, and read/write boundaries, review their correspondence first.

- [Part 01 · 18 Triton Block Model](../01_Hardware_Math_and_Systems/18_Triton_Block_Model.md)

## Step 1: How do you split vector addition across multiple Programs

Let the two input vectors be $x$ and $y$, both of length $N$, and let the output $z$ satisfy $z_i=x_i+y_i$, where $0\le i<N$. Each output depends only on the two inputs at the same position, so the output can be divided into contiguous segments that do not overlap. A GPU kernel is a computational function submitted to the GPU for execution, and a Program is one parallel execution instance of the same kernel; when work is divided by contiguous segments, each instance handles one of them. Let the logical block width of each Program be $B$. The Program grid for this call is called the grid, and a one-dimensional grid needs to launch $\lceil N/B\rceil$ Programs: each Program generates at most $B$ logical positions and handles the reads and writes of the valid positions among them. The block width here is the amount of data a program processes, not the number of physical threads; one kernel launch contains these Programs, rather than each Program launching a kernel separately.

For example, when $N=10$ and $B=4$, the three Programs generate positions 0–3, 4–7, and 8–11 respectively. The first two segments are full, and the last segment has only two valid positions, 8 and 9.

![Vectors segmented by Program, with the tail block masking logical positions beyond the length](../public/03_Triton_Kernels/01_vector_add_mapping.svg)

## Step 2: How does a Program number become a global element position

Let the zero-based Program number be $p$ and the position within the block be $r$, where $0\le r<B$. The global position consists of the block start plus the offset within the block:

$$
i=pB+r,\qquad 0\le p<\lceil N/B\rceil.
$$

In the example above, the start of $p=2$ is 8; adding the in-block positions 0, 1, 2, and 3 gives 8, 9, 10, and 11. The validity condition $i<N$ therefore yields true, true, false, false. This set of Boolean conditions controlling whether each position may be read or written is called a mask. Rounding up ensures that the last two elements are not omitted, while the mask excludes the two extra positions added to pad the logical block. The starts of adjacent Programs differ by $B$, and the intervals they handle do not overlap; every valid position can also be written as a unique $pB+r$. These two properties guarantee "no duplicate writes" and "no omissions" respectively. If the number of Programs were rounded down, the tail elements would not be processed; if all Programs started from position 0, multiple Programs would overwrite the same output segment.

## Step 3: Why both reads and writes must use the mask

For each logical position, the Program reads $x_i,y_i$ in turn, computes the sum, and writes back $z_i$. The validity condition is always $i<N$, but it must be applied separately to the two reads and the output write. If only the output write is protected, invalid positions may still read inputs out of bounds; if only the input reads are protected, the output may still write outside the allocated range. Therefore "the computed value at a position will not be used" cannot substitute for read/write boundary protection.

At implementation time, the fill value for invalid reads can be set to zero. Each valid output of vector addition uses only the two inputs at the corresponding position and does not depend on these fill values; even if invalid positions compute zero, they must still be prohibited from writing back. For $N=B$, all positions are valid; for $N=B+1$, only the first position of the second Program is valid. These two kinds of input can distinguish the full-block path from the minimal tail-block path.

![The same validity condition separately protects reads and writes](../public/03_Triton_Kernels/01_tail_mask_read_write.svg)

<a id="mechanism-practice"></a>

## Step 4: Implement vector addition and check the tail block

This problem uses one-dimensional contiguous CUDA floating-point vectors, i.e., elements stored next to each other on the GPU as the index increases. `triton_add` is the Python launch function (wrapper) and already provides input checks, output allocation, and grid launch; fill in the indices, the mask, the two reads, and the sum write-back. The problem stops at each local TODO in the kernel; after filling in the corresponding variable or statement, remove the assertion at that point, and the launch function does not need to be modified. The tests use single-element, smaller-than-one-block, exactly-one-block, before-and-after-full-block, and multi-block tail inputs, and compare elementwise against PyTorch; they also check output attributes and unsupported inputs.

Tensor attributes `shape`, `dtype`, and `device` denote the shape, data type, and device respectively. The tests use 16-bit and 32-bit floating point (FP16/FP32); `offsets` in the code are offsets from the pointer start, in units of elements. `@triton.jit` compiles a Triton function into GPU code when needed, and `tl.constexpr` marks parameters known at compile time; the block width in this problem is such a parameter.

| TODO / Function | Mechanism to implement | Constraint that must hold | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Generate global positions<br>`add_kernel` | Use the Program start and in-block position to generate offsets | Segments do not overlap and cover all valid elements | Lengths 1025 and 98432 check cross-block outputs against the reference |
| TODO 2: Construct the validity condition<br>`add_kernel` | Determine whether offsets are less than the real length | The boundary is strictly less than and excludes position N | Lengths 1, 1023, and 1025 cover partially valid blocks |
| TODO 3: Read the two inputs<br>`add_kernel` | Read x and y under the same offsets and mask | Invalid positions do not access inputs and are filled with zero | Elementwise comparison for ordinary lengths and tail blocks under both dtypes |
| TODO 4: Sum and write back<br>`add_kernel` | Write the sum to the corresponding output position | The store is also protected by the mask and does not modify the input | Check values, shape, dtype, device, and that the inputs remain unchanged |


```python
import torch
import triton
import triton.language as tl
import triton.testing

```


```python
@triton.jit
def add_kernel(x_ptr, y_ptr, z_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)

    # TODO 1: Generate global positions
    # Hint: pid selects the segment, and BLOCK_SIZE gives the segment width.
    # block_start = ???
    # offsets = ???
    tl.static_assert(False, "TODO 1：请填写全局位置，并移除此断言")

    # TODO 2: Construct the validity condition
    # Hint: Compare offsets with the real length n_elements.
    # mask = ???
    tl.static_assert(False, "TODO 2：请填写有效条件，并移除此断言")

    # TODO 3: Read the two inputs
    # Hint: Use the same offsets and mask; set invalid reads to zero.
    # x = ???
    # y = ???
    tl.static_assert(False, "TODO 3：请填写两路读取，并移除此断言")

    # TODO 4: Sum and write back
    # Hint: Write back to the corresponding position in z_ptr and use the same mask.
    # z = ???
    # tl.store(???, ???, mask=???)
    tl.static_assert(False, "TODO 4：请填写求和写回，并移除此断言")


def triton_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Add two one-dimensional contiguous CUDA floating-point vectors of the same shape and device."""
    if not (x.is_cuda and y.is_cuda):
        raise ValueError("x 和 y 必须是 CUDA 张量")
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape or x.numel() == 0:
        raise ValueError("x 和 y 必须是同形状的非空一维向量")
    if x.device != y.device or x.dtype != y.dtype:
        raise ValueError("x 和 y 的设备与 dtype 必须一致")
    if not (x.is_contiguous() and y.is_contiguous()):
        raise ValueError("x 和 y 必须连续存储")
    if x.dtype not in (torch.float16, torch.float32):
        raise ValueError("本练习支持 float16 和 float32")

    n_elements = x.numel()
    z = torch.empty_like(x)
    block_size = 1024
    grid = (triton.cdiv(n_elements, block_size),)
    with torch.cuda.device(x.device):
        add_kernel[grid](x, y, z, n_elements, BLOCK_SIZE=block_size)
    return z

```

---

> Complete the problem and run the correctness tests first, then view the reference implementation below.
## Correctness Tests

Numerical checks use absolute tolerance atol and relative tolerance rtol, allowing the error at each position to be no more than atol+rtol·|reference value|; the former constrains the error near zero, and the latter scales with the magnitude of the reference value. Tolerances are determined before running and cannot be loosened because the candidate fails.


```python
def test_vector_add():
    """Check the two dtypes, block boundaries, input attributes, and unsupported inputs."""
    if not torch.cuda.is_available():
        print("SKIPPED: 本测试需要 NVIDIA GPU；请按算子优化 Quickstart 准备环境。")
        return {"status": "skipped", "reason": "cuda_unavailable"}

    torch.manual_seed(0)
    sizes = [1, 100, 1023, 1024, 1025, 98432]
    for dtype in (torch.float16, torch.float32):
        for size in sizes:
            x = torch.randn(size, device="cuda", dtype=dtype)
            y = torch.randn_like(x)
            x_before, y_before = x.clone(), y.clone()
            actual = triton_add(x, y)
            assert actual.shape == x.shape and actual.dtype == dtype
            assert actual.device == x.device and actual.is_contiguous()
            torch.testing.assert_close(actual, x + y, msg=f"size={size}, dtype={dtype}")
            torch.testing.assert_close(x, x_before, rtol=0, atol=0)
            torch.testing.assert_close(y, y_before, rtol=0, atol=0)

    x = torch.ones(8, device="cuda")
    invalid_pairs = [
        (x, torch.ones(9, device="cuda")),
        (x, x.half()),
        (x.view(2, 4), x.view(2, 4)),
        (x[::2], x[::2]),
        (x[:0], x[:0]),
        (x.long(), x.long()),
        (x.cpu(), x.cpu()),
    ]
    for left, right in invalid_pairs:
        try:
            triton_add(left, right)
        except ValueError:
            continue
        raise AssertionError(f"未拒绝非法输入：shape={left.shape}, dtype={left.dtype}")

    print("PASSED: 12 个数值用例及 7 个非法输入用例通过。")
    return {"status": "passed", "numeric_cases": 12, "invalid_cases": 7}


test_vector_add()
```

## Reference Code and Analysis

### Code

```python
@triton.jit
def add_kernel(x_ptr, y_ptr, z_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)

    # TODO 1: Generate global positions
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)

    # TODO 2: Construct the validity condition
    mask = offsets < n_elements

    # TODO 3: Read the two inputs
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0)
    y = tl.load(y_ptr + offsets, mask=mask, other=0.0)

    # TODO 4: Sum and write back
    z = x + y
    tl.store(z_ptr + offsets, z, mask=mask)


def triton_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Add two one-dimensional contiguous CUDA floating-point vectors of the same shape and device."""
    if not (x.is_cuda and y.is_cuda):
        raise ValueError("x 和 y 必须是 CUDA 张量")
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape or x.numel() == 0:
        raise ValueError("x 和 y 必须是同形状的非空一维向量")
    if x.device != y.device or x.dtype != y.dtype:
        raise ValueError("x 和 y 的设备与 dtype 必须一致")
    if not (x.is_contiguous() and y.is_contiguous()):
        raise ValueError("x 和 y 必须连续存储")
    if x.dtype not in (torch.float16, torch.float32):
        raise ValueError("本练习支持 float16 和 float32")

    n_elements = x.numel()
    z = torch.empty_like(x)
    block_size = 1024
    grid = (triton.cdiv(n_elements, block_size),)
    with torch.cuda.device(x.device):
        add_kernel[grid](x, y, z, n_elements, BLOCK_SIZE=block_size)
    return z

```

### Analysis

#### TODO 1: Generate global positions

- The starts of adjacent Programs differ by one block width, and the in-block position is then added to the in-segment offset, so that every valid output has a unique owner.
- `block_start = pid * BLOCK_SIZE` together with the increasing indices produces `offsets`; length cases spanning multiple Programs can reveal duplicate coverage caused by a missing start.

#### TODO 2: Construct the validity condition

- Valid positions are exactly zero through `n_elements - 1`, so the boundary comparison must use strictly less than, not less than or equal to.
- `offsets < n_elements` is used for both reads and writes; 1023/1024/1025 cover a partial block, a full block, and the minimal tail block. A numerical comparison can reveal wrong results but cannot by itself prove the absence of out-of-bounds access.

#### TODO 3: Read the two inputs

- The same output depends only on the two inputs at the same position, so the two pointers must share `offsets` and `mask`.
- The two `tl.load` calls fill invalid positions with zero; the FP16/FP32 numerical comparison checks element pairing, and valid outputs do not depend on these fill values.

#### TODO 4: Sum and write back

- Computing a value locally does not mean that the position may be written back; the output must still use the original validity condition.
- `x + y` is written to `z_ptr + offsets` with the same mask; the result attributes and the input-unchanged assertions check that the input is not overwritten by mistake.

<a id="performance-measurement"></a>

## Performance Measurement (optional)

The inputs are prepared on the GPU in advance; first check the output for the current inputs, then measure the full PyTorch and Triton calls separately. Timing includes output allocation but excludes input transfer and first compilation; this is an introductory comparison on fixed inputs, and multi-round alternating measurement and performance attribution are covered in the autotuning and benchmark measurement page.


```python
def benchmark_vector_add(size=1 << 20, warmup_ms=25, repeat_ms=100):
    """After checking the current inputs, measure a GPU vector addition call that includes output allocation."""
    if not torch.cuda.is_available():
        print("SKIPPED: benchmark 需要 NVIDIA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    torch.manual_seed(0)
    x = torch.rand(size, device="cuda")
    y = torch.rand_like(x)
    torch.testing.assert_close(triton_add(x, y), x + y)
    reference_ms = triton.testing.do_bench(lambda: x + y, warmup=warmup_ms, rep=repeat_ms)
    candidate_ms = triton.testing.do_bench(lambda: triton_add(x, y), warmup=warmup_ms, rep=repeat_ms)
    result = {
        "status": "measured", "size": size, "dtype": str(x.dtype),
        "device": torch.cuda.get_device_name(x.device),
        "torch_version": torch.__version__, "triton_version": triton.__version__,
        "warmup_ms": warmup_ms, "repeat_ms": repeat_ms,
        "timing": "triton.testing.do_bench; GPU-resident inputs; output allocation included",
        "reference_ms": reference_ms, "triton_ms": candidate_ms,
        "speedup_vs_torch": reference_ms / candidate_ms,
    }
    print(result)
    return result


benchmark_vector_add()

```

## Related Reading

Continue with two-dimensional addressing, or check one-dimensional indexing and boundary protection against the official example.

- [Two-dimensional layouts and matrix transpose](./02_Triton_Layouts_and_Memory_Access.md): Understand stride and transposed reads and writes.
- [Triton official: Vector Addition](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html): Compare Program numbering, in-block offsets, and tail masking.