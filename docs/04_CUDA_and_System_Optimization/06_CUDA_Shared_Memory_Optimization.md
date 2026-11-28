# 06. CUDA Shared Memory Optimization | CUDA 共享内存：分块 GEMM 与块内同步
**Difficulty:** Advanced | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `CUDA C++`, `shared memory`, `GEMM` | **Audience:** learners who understand thread-block indexing and want to implement intra-block data reuse

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/06_CUDA_Shared_Memory_Optimization.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Adjacent outputs often need to read the same segment of matrix input repeatedly. Letting threads first cooperate to move the data into shared memory and then each compute an output can reuse this data; but while one thread is reading, can another start loading the next tile? Following the order of loading, consuming, and overwriting makes clear what each of the two intra-block synchronizations protects.

<a id="runtime-environment"></a>
## Runtime Environment

- **GPU exercise:** Use the [operator optimization environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) to run the [shared-memory GEMM exercise and tests](#mechanism-practice); requires an NVIDIA GPU and CUDA PyTorch.
- **Toolchain conditions:** A local CUDA Toolkit (`nvcc`) and a compatible C++ host compiler.

## Prerequisite Reading

First review how a thread determines its output position, then understand the scope of the data shared within a thread block.

- [Part 04 · 01 Thread Indexing and Boundaries](./01_CUDA_Custom_Kernel_Intro.md)
- [Part 01 · 16 Warp, Block, and Shared Memory](../01_Hardware_Math_and_Systems/16_Warp_Block_SharedMemory_Basics.md)
## Step 1: How a shared sub-block reduces repeated loads

Computing one K=16 product segment for a 16×16 output sub-block requires 4096 multiply-adds. If each of the 256 threads computes one output and loads both inputs separately every time, that logically means loading 8192 elements; cooperatively loading two 16×16 input sub-blocks needs only 512 elements, which are then reused within the block. Each A element takes part in the outputs of 16 columns, and each B element takes part in the outputs of 16 rows.

The above 16× difference comes from the number of logical loads at the code level. Real memory traffic also depends on cache hits; the shared-memory path also adds cooperative movement and synchronization. To decide whether it is worth adopting, you need to keep checking the data ownership of each thread, the read and write order, and the full call duration.

![Cooperative loading and the two block-level synchronizations](../public/04_CUDA_and_System_Optimization/shared_gemm_reuse_barriers.svg)

## Step 2: How threads load inputs and accumulate outputs

Each thread uses `threadIdx.y` and `threadIdx.x` to determine one output coordinate, and at the same time moves one A element and one B element. Each round advances 16 along K; the thread loads the corresponding elements into the shared arrays, then iterates over the K coordinates of the shared sub-block to update its own partial sum. The two FP32 input sub-blocks together occupy $2\times16^2\times4=2048$ bytes, i.e. 2 KiB; the output partial sum is retained across rounds.

When the matrix side length is 35, there are three rounds of K sub-blocks in total, and the last round has only three valid K positions, with the remaining positions filled with zeros. The threads corresponding to the last output row and column must still take part in loading and synchronization, and exclude invalid outputs only at the final write-back; they must not exit the whole kernel early.

![Threads with out-of-range outputs still supply shared inputs to valid outputs](../public/04_CUDA_and_System_Optimization/06_gemm_tail_thread_contribution.svg)

## Step 3: What the two synchronizations protect, and what limits the tile

The first `__syncthreads()` after loading ensures that the whole block of data is ready, so that threads can read positions written by other threads; the second synchronization after the multiply-add ensures that the current sub-block has been read, so that fast threads can overwrite the shared arrays with the next segment of data. The boundary checks must wrap only the data accesses, and must not let some threads skip the block-level barrier. The two synchronizations protect "write→read" and "read→overwrite" respectively.

Enlarging the tile increases reuse, but it also changes the number of threads per block and the shared-memory requirement. With a one-thread-per-output mapping, tile=16 corresponds to 256 threads and 2 KiB of input buffer; tile=32 corresponds to 1024 threads and 8 KiB. tile=64 would need 4096 threads, exceeding CUDA's limit of at most 1024 threads per block, and requires a different mapping such as multiple outputs per thread. Once the launch is legal, compute the residency upper bound together with the target device limits, the compiler's register allocation, and the shared-memory requirement, and finally measure the elapsed time.
<a id="mechanism-practice"></a>

## Step 4: Implement cooperative loading and the two synchronizations

Complete the four named CUDA fragments in `build_cuda_source`, so that the square GEMM with a fixed tile still matches PyTorch when the edges are incomplete. The output coordinates, the write-back, the template, and the launcher are already given; when a variable is `None`, the actual test stops at the corresponding TODO, and only after completion does it compile and run.

The tests cover side lengths that are not divisible by 16, multi-round K accumulation, and identity and constant matrices. The numerical comparison checks the current inputs and outputs; the necessity of the synchronization still has to be explained by the order of loading, consuming, and overwriting, and numerical agreement must not be taken as completed dynamic race detection.

| TODO / function | Mechanism to implement | Constraint to satisfy | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `build_cuda_source` → `shared_gemm_kernel` | Cooperatively load the A and B sub-blocks | Zero-fill invalid rows, columns, and K positions | Comparison at side lengths such as 1, 17, 35, and 65 and on the identity matrix |
| TODO 2 / `build_cuda_source` → `shared_gemm_kernel` | Synchronize after loading completes | Read the shared arrays only after all threads have reached the barrier | Numerical check of the actual GPU output |
| TODO 3 / `build_cuda_source` → `shared_gemm_kernel` | Multiply-add on the shared sub-block | The accumulator is retained across K sub-blocks | Comparison with the PyTorch reference on random and constant matrices |
| TODO 4 / `build_cuda_source` → `shared_gemm_kernel` | Synchronize before overwriting the shared arrays | Enter the next round only after the current sub-block has been read | Checks with multi-round K accumulation and the tail block |

```python
import torch
from functools import lru_cache
from string import Template
from torch.utils.cpp_extension import load_inline

```


```python
def build_cuda_source():
    """Assemble the CUDA source; gaps are reported when the actual test calls it."""
    # ==========================================
    # TODO 1: Cooperatively load the two input sub-blocks
    # Purpose: use row, col, t, and threadIdx; zero-fill out-of-range positions.
    # load_statements = r"""???"""
    # ==========================================
    load_statements = None
    if load_statements is None:
        raise NotImplementedError("TODO 1：请填写 load_statements")
    # ==========================================
    # TODO 2: Wait for the whole block to finish loading
    # Purpose: before reading the shared sub-block, make all threads in the block reach the barrier.
    # ready_barrier = r"""???"""
    # ==========================================
    ready_barrier = None
    if ready_barrier is None:
        raise NotImplementedError("TODO 2：请填写 ready_barrier")
    # ==========================================
    # TODO 3: Accumulate the current shared sub-block
    # Purpose: update sum; use the two shared arrays and do not reinitialize the partial sum.
    # accumulate_statements = r"""???"""
    # ==========================================
    accumulate_statements = None
    if accumulate_statements is None:
        raise NotImplementedError("TODO 3：请填写 accumulate_statements")
    # ==========================================
    # TODO 4: Wait until reading finishes before overwriting
    # Purpose: enter the next round of loading only after all threads have finished reading this round's data.
    # reuse_barrier = r"""???"""
    # ==========================================
    reuse_barrier = None
    if reuse_barrier is None:
        raise NotImplementedError("TODO 4：请填写 reuse_barrier")
    template = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#define TILE_SIZE 16

__global__ void shared_gemm_kernel(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    
    __shared__ float s_A[TILE_SIZE][TILE_SIZE];
    __shared__ float s_B[TILE_SIZE][TILE_SIZE];
    
    float sum = 0.0f;
    int num_tiles = (N + TILE_SIZE - 1) / TILE_SIZE;
    
    for (int t = 0; t < num_tiles; ++t) {
        $load_statements
        $ready_barrier
        
        $accumulate_statements
        $reuse_barrier
    }
    
    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

torch::Tensor shared_gemm_cuda(torch::Tensor A, torch::Tensor B) {
    c10::cuda::CUDAGuard guard(A.device());
    int N = A.size(0);
    auto C = torch::empty_like(A);
    
    dim3 threads(TILE_SIZE, TILE_SIZE);
    dim3 blocks((N + TILE_SIZE - 1) / TILE_SIZE, (N + TILE_SIZE - 1) / TILE_SIZE);
    
    shared_gemm_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        A.data_ptr<float>(), 
        B.data_ptr<float>(), 
        C.data_ptr<float>(), 
        N
    );
    
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}
'''
    return Template(template).substitute(
        load_statements=load_statements,
        ready_barrier=ready_barrier,
        accumulate_statements=accumulate_statements,
        reuse_barrier=reuse_barrier,
    )


@lru_cache(maxsize=1)
def compile_cuda_source(source):
    """Cache the extension by complete source; do not inspect TODO comments in the source."""
    return load_inline(
        name='tutorial_shared_gemm_v2',
        cpp_sources='torch::Tensor shared_gemm_cuda(torch::Tensor A, torch::Tensor B);',
        cuda_sources=source,
        functions=['shared_gemm_cuda'],
        with_cuda=True,
        extra_cflags=['-O3'],
        extra_cuda_cflags=['-O3'],
    )


def shared_gemm_cuda(a, b):
    """Compute the tiled matrix multiplication of same-device, contiguous FP32 square matrices."""
    if a.ndim != 2 or b.shape != a.shape or a.shape[0] != a.shape[1] or a.numel() == 0:
        raise ValueError("本节要求同形状的非空方阵")
    if not (a.is_cuda and b.is_cuda) or a.device != b.device:
        raise ValueError("输入必须位于同一 CUDA 设备")
    if a.dtype != torch.float32 or b.dtype != torch.float32 or not (a.is_contiguous() and b.is_contiguous()):
        raise ValueError("本节要求连续 float32 输入")
    extension = compile_cuda_source(build_cuda_source())
    return extension.shared_gemm_cuda(a, b)

```

## Tests
Use square side lengths that are not divisible by 16 to check the output values and the boundary handling of the last tile.


```python
def test_shared_gemm():
    """Check edge inputs, accumulation across K, structured matrices, input constraints, and the current stream."""
    if not torch.cuda.is_available():
        print("SKIPPED: 共享内存 GEMM 需要 NVIDIA GPU。")
        return {"status": "skipped", "reason": "cuda_unavailable"}
    torch.manual_seed(42)
    sizes = (1, 16, 17, 31, 32, 35, 65)
    cases = [(torch.randn(size, size, device="cuda"), torch.randn(size, size, device="cuda")) for size in sizes]
    cases.extend((
        (torch.eye(35, device="cuda"), torch.randn(35, 35, device="cuda")),
        (torch.ones(35, 35, device="cuda"), torch.full((35, 35), 2, device="cuda", dtype=torch.float32)),
    ))
    for a, b in cases:
        actual = shared_gemm_cuda(a, b)
        expected = (a.cpu().double() @ b.cpu().double()).float()
        torch.testing.assert_close(actual.cpu(), expected, atol=2e-4, rtol=2e-4)
        assert actual.shape == a.shape and actual.dtype == a.dtype and actual.device == a.device
    valid = torch.ones(16, 16, device="cuda")
    invalid = ((valid.cpu(), valid), (valid.double(), valid.double()),
               (valid.t(), valid), (valid[:, :15], valid),
               (valid[:0, :0], valid[:0, :0]), (valid, valid[:8]),
               (valid.flatten(), valid.flatten()))
    for a, b in invalid:
        try:
            shared_gemm_cuda(a, b)
        except ValueError:
            pass
        else:
            raise AssertionError("非法 GEMM 输入应被拒绝")
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        a = torch.full((35, 35), 0.5, device="cuda")
        b = torch.full((35, 35), 2, device="cuda", dtype=torch.float32)
        consumed = shared_gemm_cuda(a, b) + 1
    stream.synchronize()
    torch.testing.assert_close(consumed, torch.full_like(consumed, 36), atol=0, rtol=0)
    print({"status": "passed", "numeric_cases": len(cases), "invalid_cases": len(invalid), "current_stream": "passed"})
    return {"status": "passed"}


test_shared_gemm()
```

---
> Complete the exercise section and run the tests before consulting the reference implementation.

## Reference Code and Analysis

### Code


```python
def build_cuda_source():
    """Assemble the CUDA source; gaps are reported when the actual test calls it."""
    # ==========================================
    # TODO 1: Cooperatively load the two input sub-blocks
    # Purpose: use row, col, t, and threadIdx; zero-fill out-of-range positions.
    # load_statements = r"""???"""
    # ==========================================
    load_statements = r"""
int a_col = t * TILE_SIZE + threadIdx.x;
        int b_row = t * TILE_SIZE + threadIdx.y;
        s_A[threadIdx.y][threadIdx.x] = (row < N && a_col < N) ? A[row * N + a_col] : 0.0f;
        s_B[threadIdx.y][threadIdx.x] = (b_row < N && col < N) ? B[b_row * N + col] : 0.0f;
"""
    if load_statements is None:
        raise NotImplementedError("TODO 1：请填写 load_statements")
    # ==========================================
    # TODO 2: Wait for the whole block to finish loading
    # Purpose: before reading the shared sub-block, make all threads in the block reach the barrier.
    # ready_barrier = r"""???"""
    # ==========================================
    ready_barrier = "__syncthreads();"
    if ready_barrier is None:
        raise NotImplementedError("TODO 2：请填写 ready_barrier")
    # ==========================================
    # TODO 3: Accumulate the current shared sub-block
    # Purpose: update sum; use the two shared arrays and do not reinitialize the partial sum.
    # accumulate_statements = r"""???"""
    # ==========================================
    accumulate_statements = r"""
for (int k = 0; k < TILE_SIZE; ++k) {
            sum += s_A[threadIdx.y][k] * s_B[k][threadIdx.x];
        }
"""
    if accumulate_statements is None:
        raise NotImplementedError("TODO 3：请填写 accumulate_statements")
    # ==========================================
    # TODO 4: Wait until reading finishes before overwriting
    # Purpose: enter the next round of loading only after all threads have finished reading this round's data.
    # reuse_barrier = r"""???"""
    # ==========================================
    reuse_barrier = "__syncthreads();"
    if reuse_barrier is None:
        raise NotImplementedError("TODO 4：请填写 reuse_barrier")
    template = r'''
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#define TILE_SIZE 16

__global__ void shared_gemm_kernel(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    
    __shared__ float s_A[TILE_SIZE][TILE_SIZE];
    __shared__ float s_B[TILE_SIZE][TILE_SIZE];
    
    float sum = 0.0f;
    int num_tiles = (N + TILE_SIZE - 1) / TILE_SIZE;
    
    for (int t = 0; t < num_tiles; ++t) {
        $load_statements
        $ready_barrier
        
        $accumulate_statements
        $reuse_barrier
    }
    
    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

torch::Tensor shared_gemm_cuda(torch::Tensor A, torch::Tensor B) {
    c10::cuda::CUDAGuard guard(A.device());
    int N = A.size(0);
    auto C = torch::empty_like(A);
    
    dim3 threads(TILE_SIZE, TILE_SIZE);
    dim3 blocks((N + TILE_SIZE - 1) / TILE_SIZE, (N + TILE_SIZE - 1) / TILE_SIZE);
    
    shared_gemm_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        A.data_ptr<float>(), 
        B.data_ptr<float>(), 
        C.data_ptr<float>(), 
        N
    );
    
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}
'''
    return Template(template).substitute(
        load_statements=load_statements,
        ready_barrier=ready_barrier,
        accumulate_statements=accumulate_statements,
        reuse_barrier=reuse_barrier,
    )


@lru_cache(maxsize=1)
def compile_cuda_source(source):
    """Cache the extension by complete source; do not inspect TODO comments in the source."""
    return load_inline(
        name='tutorial_shared_gemm_v2',
        cpp_sources='torch::Tensor shared_gemm_cuda(torch::Tensor A, torch::Tensor B);',
        cuda_sources=source,
        functions=['shared_gemm_cuda'],
        with_cuda=True,
        extra_cflags=['-O3'],
        extra_cuda_cflags=['-O3'],
    )


def shared_gemm_cuda(a, b):
    """Compute the tiled matrix multiplication of same-device, contiguous FP32 square matrices."""
    if a.ndim != 2 or b.shape != a.shape or a.shape[0] != a.shape[1] or a.numel() == 0:
        raise ValueError("本节要求同形状的非空方阵")
    if not (a.is_cuda and b.is_cuda) or a.device != b.device:
        raise ValueError("输入必须位于同一 CUDA 设备")
    if a.dtype != torch.float32 or b.dtype != torch.float32 or not (a.is_contiguous() and b.is_contiguous()):
        raise ValueError("本节要求连续 float32 输入")
    extension = compile_cuda_source(build_cuda_source())
    return extension.shared_gemm_cuda(a, b)

```

### Analysis

#### TODO 1: Load both input paths into the shared arrays

- The columns of A and the rows of B advance with the K segment, and each thread moves one A element and one B element; invalid rows, columns, or K positions are zero-filled, so that the multiply-add of a complete sub-block still represents the original matrix.
- The side length 35 is split into three K rounds, and the last round has only three valid positions; the random tail block, the identity matrix, and the constant matrix separately check the zero-filling and the correspondence of the two input paths.

#### TODO 2: Finish writing before reading together

- Threads will read shared values loaded by other threads, so the first barrier must lie after loading and before the joint read. Threads whose output positions are out of range may also carry valid loads and must not exit the barrier early.
- The comparison of edge matrices with the reference result checks the current data path; when explaining the barrier, check the producer-consumer ordering along "which thread writes and which thread reads".

#### TODO 3: Reuse the inputs and retain the partial sum

- Each thread performs multiply-add along the K direction of the current shared sub-block, and the accumulator is initialized before the whole K loop, thereby retaining the contributions of earlier sub-blocks.
- The 35×35 constant matrix requires all three segments to be accumulated fully, which can expose the error of clearing every round or keeping only the last segment; the current answer uses scalar multiply-add to perform these accumulations.

#### TODO 4: Finish reading before overwriting for the next round

- The second barrier protects the reuse of the shared addresses: only after the whole block has finished reading the current K segment may fast threads write the next segment into the same arrays; together with the first barrier it protects "read after write" and "write after read" respectively.
- Side lengths such as 35 and 65 contain multiple overwrites, and the numerical comparison checks whether the contributions across segments are retained. The synchronization order is explained by the above dependencies, and races require separate dedicated tools to check; different blocks each compute independent output sub-blocks.


## Related Reading

Continue by analyzing the address mapping of the shared arrays, or turn loading and consumption into asynchronous stages.

- [Part 04 · 04 Bank Conflicts](./04_Bank_Conflict_Deep_Dive.md): distinguish same-address broadcast from accesses to different addresses in the same bank; do not treat the same bank as a conflict in every case.
- [09. CUDA Asynchronous Copy Pipeline](./09_CUDA_Async_Copy_Pipeline.md): buffer rotation and the coordination of commit and wait.