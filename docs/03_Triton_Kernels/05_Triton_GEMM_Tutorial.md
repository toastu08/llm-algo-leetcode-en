# 05. Triton GEMM Tutorial | Triton 矩阵乘法：分块与累加

**Difficulty:** Advanced | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `GEMM`, `tiling` | **Audience:** learners who understand matrix multiplication

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/05_Triton_GEMM_Tutorial.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

In general matrix multiplication (GEMM), one output element reads a row of A and a column of B, and neighboring outputs reuse much of the same data. How can one Program compute one block of outputs and reuse input sub-blocks across multiple outputs?

This section explains round-by-round accumulation along the shared dimension in which the two inputs are multiplied (the K dimension), tracks how the partial sums are retained, and handles boundaries of incomplete blocks; it then compares the input sub-block sets involved in two output-block numbering schemes, distinguishing reuse opportunities from actual cache gains.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). It requires an NVIDIA GPU, CUDA-enabled PyTorch, and Triton.
- **Performance measurement (optional):** reuse the above environment and run [performance measurement](#performance-measurement).

## Prerequisite Reading

First check two-dimensional coordinates and address strides; if on-chip reuse and its relation to memory are unfamiliar, review the hardware notes again.

- [Part 03 · 02 Layouts and memory access](./02_Triton_Layouts_and_Memory_Access.md): two-dimensional indexing, stride, and boundary masks.
- [Part 01 · 03 GPU architecture and memory](../01_Hardware_Math_and_Systems/03_GPU_Architecture_and_Memory.md): review compute units, caches, and data supply as needed.

## Step 1: How one Program is responsible for one output block

In matrix multiplication $C_{M\times N}=A_{M\times K}B_{K\times N}$, M and N are the number of output rows and columns respectively, and K is the dimension along which the two inputs are multiplied and summed. One output must be accumulated along the whole K dimension. This section lets one Program handle $B_M\times B_N$ outputs: in each round it reads a $B_M\times B_K$ sub-block of A and a $B_K\times B_N$ sub-block of B, multiplies and adds them into the same accumulator, and finally writes back only its own output region. The accumulator is the variable that holds the intermediate result of the current output block; the result retained before K has been traversed completely is called the partial sum, and storing partial sums in 32-bit floating point (FP32) avoids rounding the accumulated result back to FP16 in every round.

For example, with $B_M=B_N=B_K=16$, the 256 A elements read in each round each participate in 16 output columns, and the 256 B elements each participate in 16 output rows, completing 4096 multiply-adds. The reuse here happens within one Program; whether other Programs can obtain the same data from the cache depends on access order, cache capacity, and actual execution. If a SiLU activation follows the matrix multiplication, fusion has an opportunity to consume the complete accumulated result directly and save intermediate-tensor reads and writes; this differs from SwiGLU, which has an additional gate input, and the intermediate rounding required by the reference path must be preserved. The activation should apply to the result synthesized from all K segments, not to each segment before summing them.

![GEMM sub-blocks accumulated along K](../public/03_Triton_Kernels/gemm_tile_accumulation.svg)

## Step 2: Advance along the K dimension and handle the last sub-block

Suppose $K=35$ and $B_K=16$; the same output block must go through three rounds of accumulation, handling K coordinates 0–15, 16–31, and 32–34 respectively. Only three positions are valid in the last round, and the remaining positions are loaded as zero. The accumulator must be retained across rounds, while the A and B pointers advance by 16 elements along the column and row directions respectively, and must not restart from K=0 in each round.

The M and N tail blocks may also be incomplete: protect the output rows when loading A, protect the output columns when loading B, and protect both when writing back. The K mask ensures that zero-padded terms do not change the partial sum; the M and N masks ensure that edge outputs do not access positions outside the matrix.

## Step 3: How grouped mapping provides cache reuse opportunities

Output blocks can first merge several rows by group height, with Program IDs assigned along the M direction within a group, and then move on to the next column; the last group converts coordinates with the actual number of remaining rows, keeping output blocks neither duplicated nor missing. Taking 4×4 output blocks with group height 2 as an example, with the same K segment fixed, the first four IDs in row-by-row order involve one A sub-block and four B sub-blocks; two rows per group involve two A sub-blocks and two B sub-blocks. Grouping changes the input access footprint of these Programs so that adjacent IDs have an opportunity to reuse the same B sub-block; the actual execution order is still decided by GPU scheduling.

The access footprint describes potential reuse; the cache hit rate and memory traffic need further measurement. In-block design also involves on-chip resources: a larger output tile needs more accumulator state, and software pipelining interleaves data preparation of different rounds with computation; more pipeline stages can extend the prefetch distance but also increase register or shared-memory demand. Logical tiles and Programs map to threads and instructions only after compilation; the actual matrix instructions and resources can be observed through [compilation artifacts and execution checks](./18_Triton_Compilation_Artifacts_and_Execution.md); after changing devices, judge whether these reuse arrangements still hold according to the target's supported range and resource budget.

![Two-dimensional positions and input footprints of the first four Program IDs](../public/03_Triton_Kernels/05_gemm_grouped_footprint.svg)

<a id="mechanism-practice"></a>

## Step 4: Implement tiled loading, accumulation, and pointer advancement

Complete the three positions of `matmul_kernel` so that the same output block completes accumulation along the whole K dimension. The Program mapping, candidate configurations, and output write-back are already given; this problem focuses on the coordination of load addresses, partial sums, and the reduction step; after completing the variables, remove the corresponding local TODO assertions and keep the launcher and tests unchanged.

The given `@triton.autotune` times the listed candidates under the shape key of M, N, and K and selects a configuration. `num_warps` is the number of warps used by each Program; a warp is a 32-thread execution group on an NVIDIA GPU and is not equal to the number of elements in a logical tile. `tl.constexpr` parameters such as the block width are known at compile time and can be used to generate fixed-shape computation blocks.

| TODO / Function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `matmul_kernel` | Load the A and B sub-blocks | Protect the M/K and K/N boundaries separately, padding invalid positions with zero | Numeric checks on non-square, non-tile-divisible shapes |
| TODO 2 / `matmul_kernel` | Accumulate the matrix product into the partial sum | Do not reset the accumulator inside the K loop | Comparison with the PyTorch matrix multiplication result |
| TODO 3 / `matmul_kernel` | Advance the K-dimension pointers of A and B | Use the respective strides to cover subsequent K sub-blocks | Multi-round K accumulation and tail-block result checks |


```python
import torch
import triton
import triton.language as tl
import triton.testing

```


```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=5, num_warps=2),
        triton.Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=5, num_warps=2),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """Compute the matrix multiplication C = A @ B."""
    # Map Program IDs by group; the actual cache gain must be measured separately
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # 2. Locate the data pointers of the A, B, C blocks handled by the current Program
    # Note: no modulo wraparound is used here; boundaries are handled explicitly through masks.
    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # Retain the FP32 partial sum of the logical output block; the physical resources are decided by the compiled result
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # 4. Load data in tiles along the K dimension and accumulate
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_offset = k * BLOCK_SIZE_K
        k_remaining = K - k_offset
        k_mask = offs_k < k_remaining

        # TODO 1: Load the two input sub-blocks
        # The M/K and K/N masks together protect the boundaries, padding invalid terms with zero.
        # a = ???
        # b = ???
        tl.static_assert(False, "TODO 1：补全 a、b 的加载并移除此断言")
        
        # TODO 2: Accumulate the product of the current sub-block
        # Update the partial sum retained across K rounds.
        # accumulator += ???
        tl.static_assert(False, "TODO 2：补全部分和更新并移除此断言")
        
        # TODO 3: Advance both pointers along the K dimension
        # Use the reduction-dimension stride of A and B respectively to avoid rereading the first block.
        # a_ptrs += ???
        # b_ptrs += ???
        tl.static_assert(False, "TODO 3：补全指针步进并移除此断言")

    # 5. Write the valid outputs into C
    c_ptrs = c_ptr + stride_cm * offs_am[:, None] + stride_cn * offs_bn[None, :]
    c_mask = (offs_am[:, None] < M) & (offs_bn[None, :] < N)
    tl.store(c_ptrs, accumulator.to(tl.float16), mask=c_mask)

def triton_gemm(a: torch.Tensor, b: torch.Tensor):
    """Run the autotuned GEMM; the inputs are CUDA FP16 matrices."""
    # Check dimensions and types
    if not (a.is_cuda and b.is_cuda):
        raise ValueError("a 和 b 必须是 CUDA 张量")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("a、b 必须是可相乘的二维矩阵")
    if a.device != b.device or a.dtype != torch.float16 or b.dtype != torch.float16:
        raise ValueError("a、b 必须位于同一设备且为 float16")
    if not (a.is_contiguous() and b.is_contiguous()):
        raise ValueError("当前实现要求 a、b 连续")
    if min(*a.shape, *b.shape) < 1:
        raise ValueError("本节要求非空矩阵")
    M, K = a.shape
    K, N = b.shape
    
    # Preallocate a contiguous output tensor
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    
    # Launch a 1D Grid (a flattened array containing all computation blocks)
    grid = lambda META: (triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']), )
    
    with torch.cuda.device(a.device):
        matmul_kernel[grid](
            a, b, c,
            M, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
        )
    return c

```

## Correctness Tests


```python
def test_fused_gemm():
    """Check K accumulation, the end of a group, the output layout, and input constraints."""
    if not torch.cuda.is_available():
        print("SKIPPED: GEMM 数值测试需要 NVIDIA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}

    torch.manual_seed(42)
    cases = [(1, 1, 1), (17, 19, 35), (128, 128, 64),
             (127, 193, 61), (1153, 97, 65), (1024, 1536, 768)]
    for m, n, k in cases:
        a = torch.randn((m, k), device="cuda", dtype=torch.float16)
        b = torch.randn((k, n), device="cuda", dtype=torch.float16)
        original_a, original_b = a.clone(), b.clone()
        actual = triton_gemm(a, b)
        expected = torch.matmul(a, b)
        assert actual.shape == (m, n) and actual.dtype == a.dtype and actual.device == a.device
        assert actual.is_contiguous()
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2, msg=f"M/N/K={m}/{n}/{k}")
        torch.testing.assert_close(a, original_a, atol=0, rtol=0)
        torch.testing.assert_close(b, original_b, atol=0, rtol=0)

    valid = torch.ones((2, 2), device="cuda", dtype=torch.float16)
    invalid = [
        (valid.cpu(), valid), (valid, valid.cpu()),
        (valid.flatten(), valid), (valid, valid.unsqueeze(0)),
        (valid, valid[:1]), (valid.float(), valid),
        (valid, valid.float()), (valid.t(), valid),
        (valid, valid.t()), (valid[:0], valid),
    ]
    for index, (a, b) in enumerate(invalid, 1):
        try:
            triton_gemm(a, b)
        except ValueError:
            continue
        raise AssertionError(f"无效输入 {index} 未被拒绝")
    print(f"PASSED: GEMM {len(cases)} 组数值与 {len(invalid)} 组输入约束核对通过。")
    return {"status": "passed", "numeric_cases": len(cases), "invalid_cases": len(invalid)}


test_fused_gemm()

```

## Reference Code and Analysis

### Code


```python
@triton.autotune(
    configs=[
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 64, 'GROUP_SIZE_M': 8}, num_stages=3, num_warps=8),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 256, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 128, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 128, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=4, num_warps=4),
        triton.Config({'BLOCK_SIZE_M': 64, 'BLOCK_SIZE_N': 32, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=5, num_warps=2),
        triton.Config({'BLOCK_SIZE_M': 32, 'BLOCK_SIZE_N': 64, 'BLOCK_SIZE_K': 32, 'GROUP_SIZE_M': 8}, num_stages=5, num_warps=2),
    ],
    key=['M', 'N', 'K'],
)
@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
):
    """Compute the matrix multiplication C = A @ B."""
    # Map Program IDs by group; the actual cache gain must be measured separately
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    # 2. Locate the data pointers of the A, B, C blocks handled by the current Program
    # Note: no modulo wraparound is used here; boundaries are handled explicitly through masks.
    offs_am = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    offs_k = tl.arange(0, BLOCK_SIZE_K)
    
    a_ptrs = a_ptr + (offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    # Retain the FP32 partial sum of the logical output block; the physical resources are decided by the compiled result
    accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)

    # 4. Load data in tiles along the K dimension and accumulate
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_offset = k * BLOCK_SIZE_K
        k_remaining = K - k_offset
        k_mask = offs_k < k_remaining

        # TODO 1: Load the two input sub-blocks
        # The M/K and K/N masks together protect the boundaries, padding invalid terms with zero.
        a = tl.load(a_ptrs, mask=(offs_am[:, None] < M) & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & (offs_bn[None, :] < N), other=0.0)
        
        # TODO 2: Accumulate the product of the current sub-block
        # Update the partial sum retained across K rounds.
        accumulator += tl.dot(a, b)
        
        # TODO 3: Advance both pointers along the K dimension
        # Use the reduction-dimension stride of A and B respectively to avoid rereading the first block.
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    # 5. Write the valid outputs into C
    c_ptrs = c_ptr + stride_cm * offs_am[:, None] + stride_cn * offs_bn[None, :]
    c_mask = (offs_am[:, None] < M) & (offs_bn[None, :] < N)
    tl.store(c_ptrs, accumulator.to(tl.float16), mask=c_mask)

def triton_gemm(a: torch.Tensor, b: torch.Tensor):
    """Run the autotuned GEMM; the inputs are CUDA FP16 matrices."""
    # Check dimensions and types
    if not (a.is_cuda and b.is_cuda):
        raise ValueError("a 和 b 必须是 CUDA 张量")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("a、b 必须是可相乘的二维矩阵")
    if a.device != b.device or a.dtype != torch.float16 or b.dtype != torch.float16:
        raise ValueError("a、b 必须位于同一设备且为 float16")
    if not (a.is_contiguous() and b.is_contiguous()):
        raise ValueError("当前实现要求 a、b 连续")
    if min(*a.shape, *b.shape) < 1:
        raise ValueError("本节要求非空矩阵")
    M, K = a.shape
    K, N = b.shape
    
    # Preallocate a contiguous output tensor
    c = torch.empty((M, N), device=a.device, dtype=torch.float16)
    
    # Launch a 1D Grid (a flattened array containing all computation blocks)
    grid = lambda META: (triton.cdiv(M, META['BLOCK_SIZE_M']) * triton.cdiv(N, META['BLOCK_SIZE_N']), )
    
    with torch.cuda.device(a.device):
        matmul_kernel[grid](
            a, b, c,
            M, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
        )
    return c

```

### Analysis

#### TODO 1: Load according to the dimensions of each matrix

- The A sub-block must satisfy the M and K boundaries at once, and the B sub-block must satisfy the K and N boundaries at once; only zero-padded tail terms leave the product unchanged.
- The two `tl.load` calls use their respective masks, and the K condition is updated with each round; non-square inputs and M/N/K non-divisible inputs check the tail-block results.

#### TODO 2: Retain and update the partial sum of the output block

- All K segments of the same output block should be summed; the product of the current round must not overwrite earlier results.
- `accumulator += tl.dot(a, b)` retains the FP32 partial sum; a case with K larger than one sub-block can catch errors that reset inside the loop or keep only the last segment.

#### TODO 3: Advance the pointers along the reduction direction

- A and B must enter the same new K coordinates, but their reduction-dimension strides differ, and the output-block coordinates stay unchanged.
- Add `BLOCK_SIZE_K * stride_ak` and `BLOCK_SIZE_K * stride_bk` respectively; multi-round K and tail-block inputs can expose errors that reread the first block.

<a id="performance-measurement"></a>

## Performance Measurement (optional)


```python
def benchmark_gemm(m=1024, n=1024, k=1024, warmup_ms=25, repeat_ms=100):
    """After checking the fixed FP16 GEMM shape, measure the elapsed time of the PyTorch and Triton paths."""
    if not torch.cuda.is_available():
        print("SKIPPED: GEMM benchmark 需要 NVIDIA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}

    torch.manual_seed(42)
    a = torch.randn((m, k), device="cuda", dtype=torch.float16)
    b = torch.randn((k, n), device="cuda", dtype=torch.float16)
    expected = torch.matmul(a, b)
    actual = triton_gemm(a, b)
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)

    reference_ms = triton.testing.do_bench(
        lambda: torch.matmul(a, b), warmup=warmup_ms, rep=repeat_ms
    )
    candidate_ms = triton.testing.do_bench(
        lambda: triton_gemm(a, b), warmup=warmup_ms, rep=repeat_ms
    )
    flops = 2 * m * n * k
    result = {
        "status": "measured",
        "shape_mnk": [m, n, k],
        "dtype": str(a.dtype),
        "device": torch.cuda.get_device_name(a.device),
        "torch_version": torch.__version__,
        "triton_version": triton.__version__,
        "warmup_ms": warmup_ms,
        "repeat_ms": repeat_ms,
        "timing": "CUDA event windows; output allocation included; compilation and autotuning excluded",
        "reference_ms": reference_ms,
        "triton_ms": candidate_ms,
        "speedup_vs_torch": reference_ms / candidate_ms,
        "triton_tflops": flops / candidate_ms * 1e-9,
    }
    print(result)
    return result

benchmark_gemm()

```

## Related Reading

Continue with the hardware path of matrix multiplication, or look at the complete derivation of grouped mapping.

- [Part 01 · 23 Tensor Core](../01_Hardware_Math_and_Systems/23_TensorCore_Deep_Dive.md): matrix instructions, input types, and the accumulation path.
- [Triton: Matrix Multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html): Program grouping and cache locality.
