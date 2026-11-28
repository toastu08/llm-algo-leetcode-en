# 06. Triton Persistent GEMM and Tile Scheduling | Triton 持久化 GEMM 与任务分配

**Difficulty:** Advanced | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `GEMM`, `task assignment` | **Audience:** learners who can implement a tiled GEMM

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/06_Triton_Persistent_GEMM_and_Tile_Scheduling.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Matrix multiplication has hundreds of output tiles; must you necessarily assign just as many Programs? If a Program continues with the next tile after finishing the current one, how should the tasks be assigned so that nothing is missed, and when should the partial sum of the previous tile be cleared?

This section compares two task splits, "one Program per tile" and "a finite number of Programs looping over tiles", and explains their differences along task ownership, inter-tile state, and the number of parallelizable tasks. The matrix multiplication itself does not change; what changes is the execution order of the output tiles. Fewer Programs do not necessarily mean a shorter time.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA PyTorch, and Triton.
- **Standalone experiment (optional):** run [Step 5](#gpu-experiment); the environment and fixed workload are described in [5.1](#gpu-experiment-setup).

**Execution condition:** complete the repository runtime registration as described in the Quickstart so that the current interpreter can import the tools module used by this page.

## Prerequisite Reading

You should first be able to accumulate one output tile along the K dimension, then learn how to hand multiple output tiles to the same Program.

- [05. GEMM Tiling and Accumulation](./05_Triton_GEMM_Tutorial.md): output tiles, K subtiles, partial sums, and masks.
- [09. Autotuning and Benchmark Measurement](./09_Triton_Autotune_and_Profiling.md): configuration control, preparation cost, and comparable timing.

## Step 1: How the same GEMM can adopt two task splits

The input $A$ has shape $M\times K$, $B$ has shape $K\times N$, and the output is still $C=AB$. After slicing C into output tiles of 32 rows and 64 columns, you can give each tile one Program, or launch fewer Programs and let them process the next tile after finishing the current one. Persistence changes who completes this work and in what order; it does not change the K-dimension dot product required by one output element.

The figure has 7 output tiles. The ordinary split uses 7 Programs, each handling one item; the finite split uses only 3, with Program 0 processing 0, 3, and 6 in turn, and the others processing 1, 4 and 2, 5 respectively. A streaming multiprocessor (SM) is the hardware unit in the GPU that hosts thread-block execution. Here the Program ID is not the SM ID, and launching a number close to the SM count does not mean binding the Programs to SMs one by one.

![Ordinary one-tile split and finite-Program cyclic split](../public/03_Triton_Kernels/persistent_gemm_tile_assignment.svg)

## Step 2: How a Program claims subsequent output tiles

Suppose there are $T$ output tiles in total and $P$ Programs are launched; Program p is responsible for $p,p+P,p+2P,\ldots$ until the ID reaches T. A legal tile ID divided by P gives a unique remainder, so every item has a unique owner; when P exceeds T, the grid can be trimmed to T. Each time a Program receives a new output tile, it first clears the FP32 accumulator, then walks all K segments of that tile; only the different K segments of the same tile share a partial sum.

For example, with $M=65,N=193$, slicing by 32×64 gives 3 rows and 4 columns, 12 output tiles in total. When 5 Programs are launched, Program 0 processes IDs 0, 5, and 10 in turn, which map row-major to (0,0), (1,1), and (2,2); the tile row comes from the ID divided by the number of tile columns, and the tile column comes from the remainder. If K=61 and the K tile width is 32, each output requires two rounds, the second round has 29 valid positions and the rest are zero-padded; the M and N tails are also masked separately. After finishing ID 0, accumulation for ID 5 must start over; the previous result does not become the initial value of the next item.

![Clearing when a Program switches tiles, accumulation along K within the same tile](../public/03_Triton_Kernels/06_persistent_accumulator_reset.svg)

## Step 3: What is gained and lost by reducing the number of Programs

Both the ordinary grid and the finite grid issue one kernel launch from the CPU; the change happens in how the device assigns output tiles. Fewer Programs may reduce device-side block scheduling work and change the access order, while also reducing the parallelizable output tiles and making each Program run longer. Cyclic assignment makes the task counts of the Programs differ by at most one item, and the amount of valid data in tail blocks also affects completion time; when the number of tasks is smaller than both Program budgets, the two schemes are trimmed to the same grid and the work assignment is therefore the same.

These logical tasks also have to be mapped to threads and thread blocks by the generated code. A warp is a 32-thread execution group, and the number of pipeline stages indicates the depth of interleaving between data preparation and computation in the loop; tile size, warp count, and pipeline stages jointly affect register and shared-memory requirements. Input reuse is then affected by access order, cache capacity, and other concurrent work. Only by keeping the intra-tile computation and compilation configuration the same and then changing the task scale and Program budget can you observe the trade-off among loop length, parallelizable blocks, and data reuse.

<a id="mechanism-practice"></a>

## Step 4: Implement cyclic task assignment and check the real coverage

Complete the four mechanism points in the CPU plan and the kernel. The plan returns an empty list for zero tasks and trims the grid when the budget exceeds the number of tasks; the kernel then has to apply the plan to real output tiles. Inputs are restricted to same-device, contiguous, non-empty 2D FP16 matrices, with FP32 accumulation; the output tile is 32×64, the K tile width is 32, with a fixed 4 warps and 2 pipeline stages and no candidate search. After filling in the variables, remove the corresponding local TODO assertions.

The correctness test reads the tile visit counts and Program ownership written by the GPU and compares them against the ordinary/finite split values; passing the CPU plan cannot replace the actual coverage check. The performance path disables extra recording, keeps the same tile, warps, pipeline stages, and row-major mapping, and checks the binary and resources before pairing the timings; PyTorch serves only as a numerical reference.

| TODO / function | Mechanism to implement | Constraint to satisfy | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `plan_tiles` | List the tasks for each Program | No omissions, no duplicates; handle zero tasks and a budget exceeding the task count | 7 items / 3 Programs, remainder and empty-task plans |
| TODO 2 / `scheduled_gemm_kernel` | Map the tile ID to the tile row and column | Divisor is the number of output tile columns; keep row-major | Non-square output, M/N tail blocks and numerical reference |
| TODO 3 / `scheduled_gemm_kernel` | Reset the partial sum for the current tile | Start over for every new tile; accumulate within the same K loop | Multiple rounds per Program, K tail block, and element-wise match with the ordinary path |
| TODO 4 / `scheduled_gemm_kernel` | Claim the next owned task | Step by the actual number of Programs, not by one | Actual GPU visit counts are all 1; ownership matches the cyclic plan |


```python
from datetime import datetime, timezone
import hashlib
import json
import math
import statistics
import subprocess

import torch
import triton
import triton.language as tl

from pathlib import Path
from tools.project_runtime import resolve_project_root, save_json_record_once

```


```python
def plan_tiles(total_tiles, requested_workers):
    """Assign tiles by cyclic stepping; launch no Program when the task count is zero."""
    if type(total_tiles) is not int or total_tiles < 0:
        raise ValueError("total_tiles 必须是非负整数")
    if type(requested_workers) is not int or requested_workers <= 0:
        raise ValueError("requested_workers 必须是正整数")
    if total_tiles == 0:
        return []
    workers = min(total_tiles, requested_workers)
    # ==========================================
    # TODO 1: List the tile IDs handled by each Program
    # Purpose: start from your own ID, step by the actual number of Programs, cover without duplicates.
    # assignments = ???  # Return a list of workers lists.
    # ==========================================
    assignments = None
    if assignments is None:
        raise NotImplementedError("TODO 1：请填写 assignments")
    return assignments


@triton.jit(do_not_specialize=["M", "N", "K"])
def scheduled_gemm_kernel(A, B, C, VISITS, OWNERS, M, N, K,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                          RECORD_ASSIGNMENT: tl.constexpr):
    """The same binary uses a single-tile or multi-tile cyclic split depending on the grid size."""
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    total_tiles = num_m * num_n
    tile_id = tl.program_id(0)
    workers = tl.num_programs(0)
    while tile_id < total_tiles:
        # ==========================================
        # TODO 2: Map the flat tile ID to the output-block row and column
        # Purpose: traverse the num_m × num_n output blocks in row-major order.
        # tile_m = ???
        # tile_n = ???
        # ==========================================
        tl.static_assert(False, "TODO 2：补全 tile_m、tile_n 并移除此断言")
        rows = tile_m * BM + tl.arange(0, BM)
        cols = tile_n * BN + tl.arange(0, BN)
        k_offsets = tl.arange(0, BK)
        # ==========================================
        # TODO 3: Initialize the FP32 partial sum for the current output block
        # Purpose: accumulate within the K loop; the next tile of the same Program must start over.
        # accumulator = ???
        # ==========================================
        tl.static_assert(False, "TODO 3：初始化 accumulator 并移除此断言")
        for k_tile in range(tl.cdiv(K, BK)):
            ks = k_tile * BK + k_offsets
            a = tl.load(A + rows[:, None] * K + ks[None, :],
                        mask=(rows[:, None] < M) & (ks[None, :] < K), other=0.0)
            b = tl.load(B + ks[:, None] * N + cols[None, :],
                        mask=(ks[:, None] < K) & (cols[None, :] < N), other=0.0)
            accumulator += tl.dot(a, b)
        tl.store(C + rows[:, None] * N + cols[None, :], accumulator.to(tl.float16),
                 mask=(rows[:, None] < M) & (cols[None, :] < N))
        if RECORD_ASSIGNMENT:
            tl.atomic_add(VISITS + tile_id, 1, sem="relaxed")
            tl.store(OWNERS + tile_id, tl.program_id(0))
        # ==========================================
        # TODO 4: Claim the next task of this Program
        # Purpose: step by the actual grid, not by one or by the number of tile columns.
        # tile_id += ???
        # ==========================================
        tl.static_assert(False, "TODO 4：补全 tile_id 步进并移除此断言")


def prepare_gemm(a, b, requested_workers, *, record_assignment=False):
    """Fix the tile and compilation options; only change the number of grid Programs."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("a、b 必须是可相乘的二维矩阵")
    if not (a.is_cuda and b.is_cuda) or a.device != b.device:
        raise ValueError("a、b 必须位于同一 CUDA 设备")
    if a.dtype != torch.float16 or b.dtype != torch.float16:
        raise ValueError("本节要求 FP16 输入、FP32 累加")
    if not (a.is_contiguous() and b.is_contiguous()) or min(*a.shape, *b.shape) < 1:
        raise ValueError("本节要求连续、非空的输入")
    if type(record_assignment) is not bool:
        raise ValueError("record_assignment 必须是 bool")
    m, k = a.shape
    _, n = b.shape
    bm, bn, bk = 32, 64, 32
    total_tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    assignments = plan_tiles(total_tiles, requested_workers)
    workers = len(assignments)
    with torch.cuda.device(a.device):
        output = torch.full((m, n), float("nan"), device=a.device, dtype=a.dtype)
        if record_assignment:
            visits = torch.zeros(total_tiles, device=a.device, dtype=torch.int32)
            owners = torch.full((total_tiles,), -1, device=a.device, dtype=torch.int32)
        else:
            visits = torch.empty(1, device=a.device, dtype=torch.int32)
            owners = torch.empty(1, device=a.device, dtype=torch.int32)
        compiled = scheduled_gemm_kernel.warmup(
            a, b, output, visits, owners, m, n, k,
            BM=bm, BN=bn, BK=bk, RECORD_ASSIGNMENT=record_assignment,
            num_warps=4, num_stages=2, grid=(workers,),
        )
        runner = compiled[(workers, 1, 1)]

    def run():
        """Launch the same prepared artifact; the output and record buffers are held by the caller."""
        with torch.cuda.device(a.device):
            runner(a, b, output, visits, owners, m, n, k, bm, bn, bk, record_assignment)

    return {
        "run": run, "output": output, "visits": visits, "owners": owners,
        "compiled": compiled, "total_tiles": total_tiles, "workers": workers,
        "requested_workers": requested_workers, "tile": [bm, bn, bk],
        "record_assignment": record_assignment,
    }


def verify_assignment(prepared):
    """Read the visit counts and ownership written by the actual kernel, not just the CPU plan."""
    if not prepared["record_assignment"]:
        raise ValueError("本次运行未启用任务记录")
    total = prepared["total_tiles"]
    visits = prepared["visits"].cpu()
    owners = prepared["owners"].cpu()
    torch.testing.assert_close(visits, torch.ones_like(visits), atol=0, rtol=0)
    expected_owners = torch.arange(total, dtype=torch.int32) % prepared["workers"]
    torch.testing.assert_close(owners, expected_owners, atol=0, rtol=0)


def compiled_identity(prepared):
    """Record the current binary and compiled resources; do not treat the Program count as occupancy."""
    compiled = prepared["compiled"]
    return {
        "compile_hash": compiled.hash,
        "binary_sha256": hashlib.sha256(compiled.asm["cubin"]).hexdigest(),
        "source_sha256": hashlib.sha256(compiled.src.fn.src.encode("utf-8")).hexdigest(),
        "registers_per_thread": compiled.n_regs,
        "shared_bytes_per_block": compiled.metadata.shared,
        "num_warps": compiled.metadata.num_warps,
        "num_stages": compiled.metadata.num_stages,
    }


def capture_repeated_launches(prepared, launches=50, warmup=5):
    """Prepare a unified timing carrier so that Python loop gaps around a small kernel do not dominate the comparison."""
    if prepared["record_assignment"]:
        raise ValueError("计时不得包含访问计数或归属记录")
    with torch.cuda.device(prepared["output"].device):
        for _ in range(warmup):
            prepared["run"]()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(launches):
                prepared["run"]()
    return graph


def time_graph_window(graph, launches):
    """Record the GPU completion window of the same batch of fixed-address kernels; capture and input updates are excluded."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / launches

```

## Correctness and Task Coverage Check


```python
def test_persistent_gemm():
    """Check CPU coverage first, then the actual kernel task records and multi-tile values."""
    assert plan_tiles(0, 3) == []
    assert plan_tiles(1, 8) == [[0]]
    assert plan_tiles(7, 3) == [[0, 3, 6], [1, 4], [2, 5]]
    for total, requested in ((2, 8), (6, 3), (9, 2), (25, 4)):
        plan = plan_tiles(total, requested)
        flat = [tile for row in plan for tile in row]
        assert sorted(flat) == list(range(total)) and len(flat) == len(set(flat))
        assert len(plan) == min(total, requested)
        assert max(map(len, plan)) - min(map(len, plan)) <= 1
    for total, requested in ((-1, 3), (7, 0), (7, -1), (True, 2)):
        try:
            plan_tiles(total, requested)
        except ValueError:
            pass
        else:
            raise AssertionError(f"未拒绝非法计划 {(total, requested)}")
    print("PASS: CPU 任务覆盖、余数分配与空任务核对通过。")
    if not torch.cuda.is_available():
        print("SKIPPED: 持久化 GEMM、实际任务记录与资源需要 NVIDIA GPU。")
        return {"status": "skipped", "cpu_plan": "passed"}

    torch.manual_seed(37)
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    cases = [
        (1, 1, 1, 8), (17, 77, 35, 8), (65, 193, 61, 5),
        (96, 128, 64, 3), (129, 257, 97, 4),
        (512, 768, 256, sm_count), (1024, 1536, 768, sm_count),
    ]
    rows = []
    for m, n, k, requested in cases:
        a = torch.randn(m, k, device="cuda", dtype=torch.float16)
        b = torch.randn(k, n, device="cuda", dtype=torch.float16)
        total = triton.cdiv(m, 32) * triton.cdiv(n, 64)
        ordinary = prepare_gemm(a, b, total, record_assignment=True)
        persistent = prepare_gemm(a, b, requested, record_assignment=True)
        ordinary["run"]()
        persistent["run"]()
        torch.cuda.synchronize()
        verify_assignment(ordinary)
        verify_assignment(persistent)
        expected = a @ b
        for mode in (ordinary, persistent):
            actual = mode["output"]
            assert actual.shape == expected.shape and actual.dtype == a.dtype and actual.device == a.device
            torch.testing.assert_close(actual, expected, atol=2e-2, rtol=1e-2, msg=f"M/N/K={m}/{n}/{k}")
        torch.testing.assert_close(ordinary["output"], persistent["output"], atol=0, rtol=0)
        identity = compiled_identity(ordinary)
        assert identity == compiled_identity(persistent), "改变任务网格不应同时切换二进制或资源"
        rows.append({
            "shape_mnk": [m, n, k], "total_tiles": total,
            "ordinary_programs": ordinary["workers"], "persistent_programs": persistent["workers"],
            "requested_workers": requested,
            "max_abs_error_vs_torch": (persistent["output"] - expected).abs().max().item(),
            "assignment": "each_tile_once", "identity": identity,
        })
    report = {
        "status": "passed", "evidence_scope": "persistent_tile_assignment_and_gemm",
        "device": torch.cuda.get_device_name(0), "sm_count": sm_count,
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "triton": triton.__version__, "cases": rows,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


test_persistent_gemm()

```

---
> Complete the problem area and run the tests first, then view the reference implementation.

## Reference Code and Analysis

### Code


```python
def plan_tiles(total_tiles, requested_workers):
    """Assign tiles by cyclic stepping; launch no Program when the task count is zero."""
    if type(total_tiles) is not int or total_tiles < 0:
        raise ValueError("total_tiles 必须是非负整数")
    if type(requested_workers) is not int or requested_workers <= 0:
        raise ValueError("requested_workers 必须是正整数")
    if total_tiles == 0:
        return []
    workers = min(total_tiles, requested_workers)
    # ==========================================
    # TODO 1: List the tile IDs handled by each Program
    # Purpose: start from your own ID, step by the actual number of Programs, cover without duplicates.
    # assignments = ???  # Return a list of workers lists.
    # ==========================================
    assignments = [list(range(worker, total_tiles, workers)) for worker in range(workers)]
    if assignments is None:
        raise NotImplementedError("TODO 1：请填写 assignments")
    return assignments


@triton.jit(do_not_specialize=["M", "N", "K"])
def scheduled_gemm_kernel(A, B, C, VISITS, OWNERS, M, N, K,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                          RECORD_ASSIGNMENT: tl.constexpr):
    """The same binary uses a single-tile or multi-tile cyclic split depending on the grid size."""
    num_m = tl.cdiv(M, BM)
    num_n = tl.cdiv(N, BN)
    total_tiles = num_m * num_n
    tile_id = tl.program_id(0)
    workers = tl.num_programs(0)
    while tile_id < total_tiles:
        # ==========================================
        # TODO 2: Map the flat tile ID to the output-block row and column
        # Purpose: traverse the num_m × num_n output blocks in row-major order.
        # tile_m = ???
        # tile_n = ???
        # ==========================================
        tile_m = tile_id // num_n
        tile_n = tile_id % num_n
        rows = tile_m * BM + tl.arange(0, BM)
        cols = tile_n * BN + tl.arange(0, BN)
        k_offsets = tl.arange(0, BK)
        # ==========================================
        # TODO 3: Initialize the FP32 partial sum for the current output block
        # Purpose: accumulate within the K loop; the next tile of the same Program must start over.
        # accumulator = ???
        # ==========================================
        accumulator = tl.zeros((BM, BN), dtype=tl.float32)
        for k_tile in range(tl.cdiv(K, BK)):
            ks = k_tile * BK + k_offsets
            a = tl.load(A + rows[:, None] * K + ks[None, :],
                        mask=(rows[:, None] < M) & (ks[None, :] < K), other=0.0)
            b = tl.load(B + ks[:, None] * N + cols[None, :],
                        mask=(ks[:, None] < K) & (cols[None, :] < N), other=0.0)
            accumulator += tl.dot(a, b)
        tl.store(C + rows[:, None] * N + cols[None, :], accumulator.to(tl.float16),
                 mask=(rows[:, None] < M) & (cols[None, :] < N))
        if RECORD_ASSIGNMENT:
            tl.atomic_add(VISITS + tile_id, 1, sem="relaxed")
            tl.store(OWNERS + tile_id, tl.program_id(0))
        # ==========================================
        # TODO 4: Claim the next task of this Program
        # Purpose: step by the actual grid, not by one or by the number of tile columns.
        # tile_id += ???
        # ==========================================
        tile_id += workers


def prepare_gemm(a, b, requested_workers, *, record_assignment=False):
    """Fix the tile and compilation options; only change the number of grid Programs."""
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("a、b 必须是可相乘的二维矩阵")
    if not (a.is_cuda and b.is_cuda) or a.device != b.device:
        raise ValueError("a、b 必须位于同一 CUDA 设备")
    if a.dtype != torch.float16 or b.dtype != torch.float16:
        raise ValueError("本节要求 FP16 输入、FP32 累加")
    if not (a.is_contiguous() and b.is_contiguous()) or min(*a.shape, *b.shape) < 1:
        raise ValueError("本节要求连续、非空的输入")
    if type(record_assignment) is not bool:
        raise ValueError("record_assignment 必须是 bool")
    m, k = a.shape
    _, n = b.shape
    bm, bn, bk = 32, 64, 32
    total_tiles = triton.cdiv(m, bm) * triton.cdiv(n, bn)
    assignments = plan_tiles(total_tiles, requested_workers)
    workers = len(assignments)
    with torch.cuda.device(a.device):
        output = torch.full((m, n), float("nan"), device=a.device, dtype=a.dtype)
        if record_assignment:
            visits = torch.zeros(total_tiles, device=a.device, dtype=torch.int32)
            owners = torch.full((total_tiles,), -1, device=a.device, dtype=torch.int32)
        else:
            visits = torch.empty(1, device=a.device, dtype=torch.int32)
            owners = torch.empty(1, device=a.device, dtype=torch.int32)
        compiled = scheduled_gemm_kernel.warmup(
            a, b, output, visits, owners, m, n, k,
            BM=bm, BN=bn, BK=bk, RECORD_ASSIGNMENT=record_assignment,
            num_warps=4, num_stages=2, grid=(workers,),
        )
        runner = compiled[(workers, 1, 1)]

    def run():
        """Launch the same prepared artifact; the output and record buffers are held by the caller."""
        with torch.cuda.device(a.device):
            runner(a, b, output, visits, owners, m, n, k, bm, bn, bk, record_assignment)

    return {
        "run": run, "output": output, "visits": visits, "owners": owners,
        "compiled": compiled, "total_tiles": total_tiles, "workers": workers,
        "requested_workers": requested_workers, "tile": [bm, bn, bk],
        "record_assignment": record_assignment,
    }


def verify_assignment(prepared):
    """Read the visit counts and ownership written by the actual kernel, not just the CPU plan."""
    if not prepared["record_assignment"]:
        raise ValueError("本次运行未启用任务记录")
    total = prepared["total_tiles"]
    visits = prepared["visits"].cpu()
    owners = prepared["owners"].cpu()
    torch.testing.assert_close(visits, torch.ones_like(visits), atol=0, rtol=0)
    expected_owners = torch.arange(total, dtype=torch.int32) % prepared["workers"]
    torch.testing.assert_close(owners, expected_owners, atol=0, rtol=0)


def compiled_identity(prepared):
    """Record the current binary and compiled resources; do not treat the Program count as occupancy."""
    compiled = prepared["compiled"]
    return {
        "compile_hash": compiled.hash,
        "binary_sha256": hashlib.sha256(compiled.asm["cubin"]).hexdigest(),
        "source_sha256": hashlib.sha256(compiled.src.fn.src.encode("utf-8")).hexdigest(),
        "registers_per_thread": compiled.n_regs,
        "shared_bytes_per_block": compiled.metadata.shared,
        "num_warps": compiled.metadata.num_warps,
        "num_stages": compiled.metadata.num_stages,
    }


def capture_repeated_launches(prepared, launches=50, warmup=5):
    """Prepare a unified timing carrier so that Python loop gaps around a small kernel do not dominate the comparison."""
    if prepared["record_assignment"]:
        raise ValueError("计时不得包含访问计数或归属记录")
    with torch.cuda.device(prepared["output"].device):
        for _ in range(warmup):
            prepared["run"]()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(launches):
                prepared["run"]()
    return graph


def time_graph_window(graph, launches):
    """Record the GPU completion window of the same batch of fixed-address kernels; capture and input updates are excluded."""
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / launches

```

### Analysis

#### TODO 1: Form disjoint task sequences

- Each Program starts from its own ID and steps by the actual number of Programs; task sequences with different remainders are disjoint.
- `range(worker, total_tiles, workers)` forms the ownership plan; the CPU cases check the remainder, a budget exceeding the task count, and zero tasks, but they do not replace the GPU execution record.

#### TODO 2: Map the flat ID to output-block coordinates

- The divisor of a row-major grid is the number of output tile columns, not the number of matrix element columns or tile rows.
- Locate the block row and column with `tile_id // num_n`, `tile_id % num_n`; non-square and tail-block numerical checks expose an error in the divided dimension.

#### TODO 3: Reset the partial sum for every new tile

- The clear should sit inside the tile loop and outside the K loop: accumulate within the same tile, start over for a different tile.
- Create an FP32 accumulator for the current tile; an input check where one Program receives multiple tasks catches cross-block contamination and requires the outputs of the two splits to match element by element.

#### TODO 4: Claim the next task by the grid size

- The actual grid width determines the next ownership; writing the step as 1 makes multiple Programs process the same task repeatedly.
- Advance the tile ID by `workers`; the GPU visit count and ownership record verify that it is processed exactly once, avoiding a duplicate write of the same value that would still pass the reference comparison.

<a id="gpu-experiment"></a>

## Step 5: Compare the execution cost of an ordinary grid and a finite number of Programs (optional)

The task record has already checked the visit count and ownership of every output block. Next, keeping the computation and binary the same, compare the device time of one Program per tile versus cyclic processing by a finite number of Programs: as the number of tasks grows, can the scheduling change from fewer parallel Programs offset the longer intra-block loop?

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

Use the [operator optimization Quickstart](../topic_discussion/operator_optimization/quickstart.md#triton-environment) to prepare the environment and repository runtime; the device and toolchain requirements follow this page's runtime environment; existing records are listed in the [experiment asset table](../topic_discussion/operator_optimization/experiment_assets.md). Reading only checks JSON, and the whole page still requires importing the frameworks used in this section.

Fix the 32×64×32 tile, 4 warps, and 2 pipeline stages, and change only the number of grid Programs. The ordinary grid and the 1×/2×SM budgets use the same binary; small tasks trim the budget to the actual number of tiles.

| Configuration or protocol | Default value and meaning | Modification rule |
| --- | --- | --- |
| Mode, label, and result | read; default; an existing record in the root directory | Change to measure when measuring, with a unique label and a new file name |
| Workload | Four groups of M/N/K; FP16 input, FP32 accumulation, seed 37 | Change the shape and save a separate record; keep the tile, types, and budget multiple under the original protocol |
| Repetition strategy | Warmup, window count, and six rounds of forward/reverse or AB/BA pairing | Counts are configured together below; rounds must be a positive even number |
| Comparison requirement | Numerical checks pass first, then explain execution, resources, and duration | The thresholds follow the given implementation; slower samples are also kept |


```python
RUN_MODE = "read"  # Default read loads an existing record; switch to measure to run the device experiment.
RUN_LABEL = "default"  # Default is default; before measuring, change to a unique alphanumeric label that may contain underscores or hyphens.
RESULT_PATH = "benchmarks/results/persistent_gemm_rtx5070ti_20261110.json"  # Default existing record; use a new file name when measuring; overwriting is refused.
SHAPES = ((128, 128, 128), (512, 512, 256), (1024, 1536, 512), (1536, 1024, 768))  # Default four M/N/K groups; all positive integers; save a separate record after changing.
LAUNCHES = 50  # Default 50 identical launches per Graph; changing it changes the timing window.
WARMUP = 5  # Default 5 warmup runs, excluded from the steady-state window.
REPEATS = 6  # Default 6 rounds; use a positive even number to balance forward and reverse order.

```

### 5.2 Execute and save the results

Using the shape matrix from 5.1, compare the ordinary grid and the finite-Program grids requesting 1× and 2× the SM count; the budget determines the number of instances, and actual residency is decided by device scheduling. For each group, check the values, binary, and compiled resources first, then swap the forward and reverse order for the configured number of rounds, keeping all paired samples.

To reduce the Python gap of repeatedly submitting a small kernel, all three paths use a CUDA Graph (an execution graph that pre-captures GPU operations and later replays them as a whole) to carry 50 fixed-address launches; compilation, warmup, capture, allocation, input updates, and task recording are all excluded from timing. A CUDA event (device-side timing event) records the replay window and divides by 50; it does not represent the end-to-end latency of a single Python call. The ordinary and finite splits have the same number of kernel launches, so this result cannot be interpreted as persistence reducing CPU calls. For the replay mechanism, see [Part04·11](../04_CUDA_and_System_Optimization/11_CUDA_Graph_and_JIT_Compile.md) as needed; it is not part of the problems on this page.

measure mode executes after checking the new label and output path, and saves only after completion, exclusively; read mode skips device execution. Numerical, compilation, or timing exceptions are kept as failures, and existing results are not overwritten.


```python
def benchmark_persistent_gemm(shapes=((128, 128, 128), (512, 512, 256), (1024, 1536, 512), (1536, 1024, 768)),
                              launches=50, warmup=5, repeats=6):
    """Fix the kernel and binary; pair six rounds using four shapes and two finite Program budgets."""
    if not torch.cuda.is_available():
        print("SKIPPED: 持久化 GEMM 计时需要 NVIDIA GPU。")
        return {"status": "skipped"}
    torch.manual_seed(37)
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    rows = []
    for m, n, k in shapes:
        a = torch.randn(m, k, device="cuda", dtype=torch.float16)
        b = torch.randn(k, n, device="cuda", dtype=torch.float16)
        total = triton.cdiv(m, 32) * triton.cdiv(n, 64)
        variants = {
            "ordinary": prepare_gemm(a, b, total),
            "persistent_1x_sm": prepare_gemm(a, b, sm_count),
            "persistent_2x_sm": prepare_gemm(a, b, 2 * sm_count),
        }
        expected = a @ b
        for prepared in variants.values():
            prepared["run"]()
            torch.testing.assert_close(prepared["output"], expected, atol=2e-2, rtol=1e-2)
        identity = compiled_identity(variants["ordinary"])
        assert all(compiled_identity(prepared) == identity for prepared in variants.values())
        graphs = {name: capture_repeated_launches(prepared, launches, warmup)
                  for name, prepared in variants.items()}
        samples = {name: [] for name in variants}
        names = list(variants)
        for repeat in range(repeats):
            order = names if repeat % 2 == 0 else list(reversed(names))
            for position, name in enumerate(order):
                elapsed = time_graph_window(graphs[name], launches)
                assert math.isfinite(elapsed) and elapsed > 0
                samples[name].append({
                    "repeat": repeat + 1, "order_position": position + 1, "ms": elapsed,
                })
        for name, prepared in variants.items():
            torch.testing.assert_close(prepared["output"], expected, atol=2e-2, rtol=1e-2)
            paired = [
                baseline["ms"] / candidate["ms"]
                for baseline, candidate in zip(samples["ordinary"], samples[name])
            ]
            rows.append({
                "shape_mnk": [m, n, k], "variant": name, "total_tiles": total,
                "programs": prepared["workers"], "requested_workers": prepared["requested_workers"],
                "same_grid_as_ordinary": prepared["workers"] == total,
                "median_ms": statistics.median(item["ms"] for item in samples[name]),
                "median_paired_speedup_vs_ordinary": statistics.median(paired),
                "samples": samples[name], "identity": identity,
            })
    report = {
        "schema_version": "persistent-gemm-assignment/v1",
        "measured_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "measured", "evidence_scope": "local_fixed_binary_tile_assignment",
        "device": torch.cuda.get_device_name(0), "sm_count": sm_count,
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "triton": triton.__version__,
        "driver_versions": sorted(set(subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
        ).splitlines())),
        "dtype": str(torch.float16), "tile_mnk": [32, 64, 32],
        "launches_per_graph": launches, "warmup": warmup, "repeats": repeats,
        "timing": "cuda_event_graph_replay_window_per_kernel",
        "timed": "same binary, fixed-address launches; capture, compilation, allocation, input update and assignment recording excluded",
        "library_reference": "PyTorch matmul is a numerical reference, not the timed baseline",
        "rows": rows,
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
    if type(LAUNCHES) is not int or LAUNCHES <= 0 or type(WARMUP) is not int or WARMUP <= 0:
        raise ValueError("启动数与预热次数须为正整数")
    if not SHAPES or any(len(shape) != 3 or any(type(v) is not int or v <= 0 for v in shape) for shape in SHAPES):
        raise ValueError("SHAPES须为非空的正整数M/N/K矩阵")
    measured = benchmark_persistent_gemm(shapes=SHAPES, launches=LAUNCHES, warmup=WARMUP, repeats=REPEATS)
    if measured["status"] != "measured":
        raise RuntimeError("设备实验未完成，不保存成功记录")
    payload = dict(measured, run_label=RUN_LABEL, source_notebook="03_Triton_Kernels/06_Triton_Persistent_GEMM_and_Tile_Scheduling.ipynb")
    save_json_record_once(result_path, payload)
    print(f"已保存：{result_path}")
else:
    print(f"读取已有记录，不执行设备实验：{result_path}")

```

### 5.3 Read and check the results

After running the imports and the 5.1 configuration, you can run the read cell below directly without executing 5.2. It checks the samples, pairing order, and summary values according to the record's own protocol, then displays the comparison results of that record.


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
assert report["schema_version"] == "persistent-gemm-assignment/v1"
assert report["tile_mnk"] == [32, 64, 32]
assert report["timing"] == "cuda_event_graph_replay_window_per_kernel"
assert report["sm_count"] > 0 and report["launches_per_graph"] > 0
groups = {}
for row in report["rows"]:
    shape = tuple(row["shape_mnk"])
    assert len(shape) == 3 and all(type(v) is int and v > 0 for v in shape)
    group = groups.setdefault(shape, {})
    assert row["variant"] not in group
    group[row["variant"]] = row
for shape, group in groups.items():
    names = ("ordinary", "persistent_1x_sm", "persistent_2x_sm")
    assert set(group) == set(names)
    total = math.ceil(shape[0] / 32) * math.ceil(shape[1] / 64)
    for position, name in enumerate(names, 1):
        row = group[name]
        requested = total if position == 1 else (position - 1) * report["sm_count"]
        assert row["total_tiles"] == total and row["requested_workers"] == requested
        assert row["programs"] == min(total, requested)
        assert row["identity"] == group["ordinary"]["identity"]
        samples = row["samples"]
        assert len(samples) == report["repeats"]
        for index, sample in enumerate(samples, 1):
            assert sample["repeat"] == index
            assert sample["order_position"] == (position if index % 2 else 4 - position)
            assert math.isfinite(sample["ms"]) and sample["ms"] > 0
        assert math.isclose(row["median_ms"], statistics.median(s["ms"] for s in samples), rel_tol=1e-12)
        ratios = [a["ms"] / b["ms"] for a, b in zip(group["ordinary"]["samples"], samples)]
        assert math.isclose(row["median_paired_speedup_vs_ordinary"], statistics.median(ratios), rel_tol=1e-12)
summary = [{"shape_mnk": r["shape_mnk"], "variant": r["variant"], "programs": r["programs"],
            "median_ms": r["median_ms"], "paired_ratio": r["median_paired_speedup_vs_ordinary"]}
           for r in report["rows"]]

print(json.dumps({"status": "record_checked", "source": RESULT_PATH,
                  "device": report["device"], "repeats": report["repeats"], "rows": summary},
                 ensure_ascii=False, indent=2))

```

### 5.4 Interpret the results and applicable conditions

2026-11-10, RTX 5070 Ti Laptop GPU (46 SMs), PyTorch 2.11.0+cu128, Triton 3.6.0. As expected, the problems stop at the unfinished TODOs, and the answer passes 7 GPU scenarios; the output matches the ordinary split element by element, and the actual visit record confirms that each tile is processed exactly once and that ownership follows the round-robin plan. The three counterexamples — a mapping error, cross-tile accumulation, and duplicate processing — are all rejected by the tests.

The table below shows the median steady-state duration of the same kernel under three grids, in ms. The two finite Program budgets are 46 and 92; the paired ratio is computed per round as "ordinary duration ÷ candidate duration" and then the median is taken, not the direct division of the two medians in the table.

| M×N×K | Ordinary grid | Finite Programs: 46 | Finite Programs: 92 | Paired ratio for the two budgets |
| --- | --- | --- | --- | --- |
| 128×128×128 | 0.00341 | 0.00342 | 0.00339 | 1.003× / 1.004× |
| 512×512×256 | 0.00747 | 0.01674 | 0.01187 | 0.442× / 0.623× |
| 1024×1536×512 | 0.07256 | 0.25390 | 0.13692 | 0.299× / 0.563× |
| 1536×1024×768 | 0.14747 | 0.42469 | 0.23165 | 0.350× / 0.606× |

128×128×128 has only 8 tiles, and the actual grid of all three paths is 8, so the tiny differences do not indicate a persistence benefit. In the other three groups, the finite Programs are all slower than the ordinary grid; the difference between the two budgets also shows that reducing Programs is not a one-way optimization. This compares only a fixed tile, compilation configuration, and two budgets; it does not judge all persistent GEMMs, and the cause certainly cannot be attributed directly to some hardware bottleneck.

The [complete results and per-round samples](../../benchmarks/results/persistent_gemm_rtx5070ti_20261110.json) keep 72 windows, the compiled resources, and the source/binary digests. Larger shapes fluctuate between rounds; no slow sample was deleted and no retuning was used to pick a benefit; compilation, capture, allocation, input updates, and visit recording are all excluded from the window. PyTorch is only a numerical reference; library performance was not measured.

## Related Reading

Check the number of Programs in the grid first, then compare different implementations of persistent matrix multiplication under the target device's support conditions.

- [Triton: num_programs](https://triton-lang.org/main/python-api/generated/triton.language.num_programs.html): the number of Programs in the actual grid.
- [Triton: Persistent Matmul](https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html): an extension path that compares ordinary persistence with hardware-assisted data movement.
