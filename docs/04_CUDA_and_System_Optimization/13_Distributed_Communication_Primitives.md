# 13. Distributed Communication Primitives | 用本地进程核对集合通信语义

**Difficulty:** Advanced | **Environment:** [CPU multiprocessing](#runtime-environment) | **Tags:** `torch.distributed`, `All-Reduce`, `All-Gather` | **Audience:** learners who have mastered tensor operations

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/13_Distributed_Communication_Primitives.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Two processes each hold a vector: which operations let them obtain the same sum, and which operations let them keep their own data and then combine it into a complete list? All-Reduce and All-Gather both let multiple processes obtain a result, but the numeric meaning and data organization differ.

In this section, two or three local processes actually exchange CPU tensors. Gloo provides the collective communication implementation, and PyTorch treats it as a selectable communication backend; CPU says where the tensors live, and Gloo says which implementation performs the communication. Tracking each input along the rank, process group, and call order lets you check how the result changes as participants are added.

<a id="runtime-environment"></a>

## Runtime Environment

- **Multiprocess check:** For environment preparation, see the [communication CPU entry](../topic_discussion/communication_parallelism/quickstart.md#par-cpu-quickstart), and run the [questions and tests](#mechanism-practice). This requires PyTorch with Gloo backend support; the tests start 2 and 3 local CPU processes respectively; an existing PyTorch environment that meets the conditions can be reused.

For backend support of specific collective operations, see the [PyTorch 2.11 documentation](https://docs.pytorch.org/docs/2.11/distributed.html#which-backend-to-use).

The command line uses spawn: the child process starts a new Python interpreter and must be able to import the worker functions. Worker functions in Jupyter are kept in the current memory, and this page uses fork on Linux to inherit the parent process state, so it should be run in a new kernel that has not initialized CUDA and has no background thread tasks. If CUDA has been used, background tasks exist, or the platform does not support fork, use the script test entry in the repository root instead; for differences in startup methods, see the [Python multiprocessing documentation](https://docs.python.org/3/library/multiprocessing.html#contexts-and-start-methods).

```bash
python tools/test_notebook_answers.py \
  04_CUDA_and_System_Optimization/13_Distributed_Communication_Primitives.ipynb \
  --mode both --strict-question-failure
```

This checks the values, data ownership, and order of each process; network bandwidth and multi-GPU performance require a corresponding workload set up separately.

## Prerequisite Reading

First understand the participants and goals of collective communication, then observe the data before and after an operation.

- [Part 01 · 20 NCCL and AllReduce](../01_Hardware_Math_and_Systems/20_NCCL_and_AllReduce_Basics.md): The difference between collective semantics and the backend.

## Step 1: What information do reduction and gathering each preserve

rank is the number of a participating process within the group's communication; here each process holds its own CPU tensor. All-Reduce lets values at corresponding positions across ranks be combined by the specified operation, and every rank obtains the reduced tensor. For example, if rank0 inputs [1,2] and rank1 inputs [2,4], after reduction by SUM both obtain [3,6]; this element-wise sum must not be misunderstood as reducing the local vector to a single scalar.

All-Gather does not perform numeric reduction. rank0 provides [0,10] and rank1 provides [1,11]; every rank obtains both tensors in rank order, with their sources and order preserved. This section uses equal-length inputs and equal-length receive buffers and does not discuss uneven sharding.

![The different results of reduction and gathering in the same process group](../public/04_CUDA_and_System_Optimization/collective_sum_and_gather.svg)

## Step 2: How ranks and process groups agree on participants

A process group defines the scope of participants for one collective communication, and world size is the number of processes in the group. Two local CPU processes can form a group of size 2; after expanding to a third process, the inputs, expected results, and receive positions all need to include the new participant. Running across machines also requires preparing connections between the hosts.

Every rank must enter a compatible sequence of operations. For example, all processes reduce first and then gather, and the buffer types and sizes on both sides also satisfy the corresponding interface requirements; if one side reduces first while the other gathers first, it is no longer the same operation, and an error or wait may occur. Collective semantics specify the result, but do not require the backend to use Ring, Tree, or a particular network link.

## Step 3: How in-place reduction changes data used later

The All-Reduce used in this section modifies the input tensor in place. Therefore, if the local vector before reduction is still to be used as later input, keep an independent copy first; otherwise the later gather may produce the same reduced result for every rank instead of each rank's original data. All-Gather, in contrast, places the local input into a receive buffer list ordered by rank number.

When participants are added, the expected SUM value must include the new rank, and the gather list must also gain the corresponding position. For example, if the third rank inputs [3,6], the three-way reduction should be [6,12], and you cannot keep expecting the two-process [3,6]. Normal, negative, zero, and different-length inputs should all preserve this semantics; identical results also do not indicate which collective algorithm was actually used.

<a id="mechanism-practice"></a>

## Step 4: Implement sum reduction and gathering by rank

Process group initialization, timeouts, the temporary rendezvous file, and subprocess startup are all provided by the skeleton. Complete the three locations in `collective_values`; return the reduction result and the gather list while keeping the caller's two inputs unchanged.

The local tests start 2 and 3 Gloo processes respectively, and each process checks 6 groups of inputs; the launcher permits these two sizes and does not install packages while the exercise runs. All ranks use the same operation order, and the tests do not deliberately reorder operations or omit calls to create a hang.

| TODO / function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `collective_values` | Choose `reduction_op` | Perform SUM at corresponding positions, not MAX or the mean | Both process counts, negative values, and zero values |
| TODO 2 / `collective_values` | Construct `gathered` | One independent receive tensor of the same type and shape per rank | List length, per-rank values, and buffer independence |
| TODO 3 / `collective_values` | Choose `gather_operation` | Gather each party's original local tensor while preserving rank order | Integer markers, different input lengths, and source order |


```python
import datetime
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

```


```python
def collective_values(local_values, local_shard, world_size):
    """Return the element-wise SUM and the local tensors arranged by rank without modifying the caller's inputs."""
    reduced = local_values.clone()
    # TODO 1: reduction_op; choose the ReduceOp for element-wise summation.
    reduction_op = None
    if reduction_op is None:
        raise NotImplementedError("请完成 TODO 1：reduction_op")
    dist.all_reduce(reduced, op=reduction_op)
    # TODO 2: gathered; create an independent receive buffer matching local_shard for each rank.
    gathered = None
    if gathered is None:
        raise NotImplementedError("请完成 TODO 2：gathered")
    # TODO 3: gather_operation; choose the collective operation that gives every rank the complete list.
    gather_operation = None
    if gather_operation is None:
        raise NotImplementedError("请完成 TODO 3：gather_operation")
    gather_operation(gathered, local_shard)
    return reduced, gathered


def _local_case(rank, case_index):
    """Construct inputs of different lengths, types, and signs whose expected values can be computed independently."""
    lengths = (1, 3, 7, 5, 11, 4)
    dtypes = (torch.float32, torch.float32, torch.float64,
              torch.int64, torch.float32, torch.float64)
    values = (torch.arange(lengths[case_index], dtype=dtypes[case_index])
              - case_index) * (rank + 1)
    if case_index == 5:
        values.zero_()
    shard = torch.arange(lengths[case_index], dtype=torch.int64) + 100 * rank + 10 * case_index
    return values, shard


def distributed_worker(rank, world_size, init_method):
    """Check in each subprocess whether this rank's results are correct and the inputs remain unchanged."""
    torch.set_num_threads(1)
    dist.init_process_group(
        backend="gloo", init_method=init_method, rank=rank,
        world_size=world_size, timeout=datetime.timedelta(seconds=30),
    )
    try:
        for case_index in range(6):
            local_values, local_shard = _local_case(rank, case_index)
            before_values, before_shard = local_values.clone(), local_shard.clone()
            reduced, gathered = collective_values(local_values, local_shard, world_size)
            expected_sum = sum((_local_case(other, case_index)[0]
                                for other in range(world_size)), torch.zeros_like(local_values))
            torch.testing.assert_close(reduced, expected_sum)
            torch.testing.assert_close(local_values, before_values)
            torch.testing.assert_close(local_shard, before_shard)
            assert len(gathered) == world_size
            assert len({part.data_ptr() for part in gathered}) == world_size
            for other, part in enumerate(gathered):
                torch.testing.assert_close(part, _local_case(other, case_index)[1])
    finally:
        dist.destroy_process_group()


def run_two_process_check(world_size=2):
    """Start two or three local Gloo processes with a temporary file and wait for all assertions to complete."""
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size not in (2, 3):
        raise ValueError("this local check supports world_size 2 or 3")
    if not dist.is_available() or not dist.is_gloo_available():
        raise RuntimeError("本节需要支持 Gloo 的 PyTorch，请按通信 Quickstart 准备环境")
    # In a script the worker can be imported as a module; notebook definitions live in memory, so use CPU fork.
    start_method = "spawn" if globals().get("__file__") else "fork"
    if start_method not in mp.get_all_start_methods():
        raise RuntimeError("当前 Notebook 平台不支持 fork；请用命令行脚本运行本节")
    with tempfile.TemporaryDirectory(prefix="part04_gloo_") as directory:
        init_method = (Path(directory) / "store").resolve().as_uri()
        mp.start_processes(distributed_worker, args=(world_size, init_method),
                           nprocs=world_size, join=True, start_method=start_method)
    return {"world_size": world_size, "cases_per_rank": 6}

```

## Tests


```python
def test_two_process_collectives():
    """Check the startup size boundaries, then verify the collective results on all ranks."""
    for invalid in (0, 1, 4, 2.0, True, "2"):
        try:
            run_two_process_check(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError: {invalid!r}")
    results = [run_two_process_check(size) for size in (2, 3)]
    assert results == [{"world_size": 2, "cases_per_rank": 6},
                       {"world_size": 3, "cases_per_rank": 6}]
    print({"status": "passed", "backend": "gloo", "groups": results,
           "rank_case_checks": 30, "invalid_cases": 6})


if __name__ == "__main__":
    test_two_process_collectives()

```

## Reference Code and Analysis

### Code


```python
def collective_values(local_values, local_shard, world_size):
    """Return the element-wise SUM and the local tensors arranged by rank without modifying the caller's inputs."""
    reduced = local_values.clone()
    # TODO 1: reduction_op; choose the ReduceOp for element-wise summation.
    reduction_op = dist.ReduceOp.SUM
    if reduction_op is None:
        raise NotImplementedError("请完成 TODO 1：reduction_op")
    dist.all_reduce(reduced, op=reduction_op)
    # TODO 2: gathered; create an independent receive buffer matching local_shard for each rank.
    gathered = [torch.empty_like(local_shard) for _ in range(world_size)]
    if gathered is None:
        raise NotImplementedError("请完成 TODO 2：gathered")
    # TODO 3: gather_operation; choose the collective operation that gives every rank the complete list.
    gather_operation = dist.all_gather
    if gather_operation is None:
        raise NotImplementedError("请完成 TODO 3：gather_operation")
    gather_operation(gathered, local_shard)
    return reduced, gathered


def _local_case(rank, case_index):
    """Construct inputs of different lengths, types, and signs whose expected values can be computed independently."""
    lengths = (1, 3, 7, 5, 11, 4)
    dtypes = (torch.float32, torch.float32, torch.float64,
              torch.int64, torch.float32, torch.float64)
    values = (torch.arange(lengths[case_index], dtype=dtypes[case_index])
              - case_index) * (rank + 1)
    if case_index == 5:
        values.zero_()
    shard = torch.arange(lengths[case_index], dtype=torch.int64) + 100 * rank + 10 * case_index
    return values, shard


def distributed_worker(rank, world_size, init_method):
    """Check in each subprocess whether this rank's results are correct and the inputs remain unchanged."""
    torch.set_num_threads(1)
    dist.init_process_group(
        backend="gloo", init_method=init_method, rank=rank,
        world_size=world_size, timeout=datetime.timedelta(seconds=30),
    )
    try:
        for case_index in range(6):
            local_values, local_shard = _local_case(rank, case_index)
            before_values, before_shard = local_values.clone(), local_shard.clone()
            reduced, gathered = collective_values(local_values, local_shard, world_size)
            expected_sum = sum((_local_case(other, case_index)[0]
                                for other in range(world_size)), torch.zeros_like(local_values))
            torch.testing.assert_close(reduced, expected_sum)
            torch.testing.assert_close(local_values, before_values)
            torch.testing.assert_close(local_shard, before_shard)
            assert len(gathered) == world_size
            assert len({part.data_ptr() for part in gathered}) == world_size
            for other, part in enumerate(gathered):
                torch.testing.assert_close(part, _local_case(other, case_index)[1])
    finally:
        dist.destroy_process_group()


def run_two_process_check(world_size=2):
    """Start two or three local Gloo processes with a temporary file and wait for all assertions to complete."""
    if isinstance(world_size, bool) or not isinstance(world_size, int) or world_size not in (2, 3):
        raise ValueError("this local check supports world_size 2 or 3")
    if not dist.is_available() or not dist.is_gloo_available():
        raise RuntimeError("本节需要支持 Gloo 的 PyTorch，请按通信 Quickstart 准备环境")
    # In a script the worker can be imported as a module; notebook definitions live in memory, so use CPU fork.
    start_method = "spawn" if globals().get("__file__") else "fork"
    if start_method not in mp.get_all_start_methods():
        raise RuntimeError("当前 Notebook 平台不支持 fork；请用命令行脚本运行本节")
    with tempfile.TemporaryDirectory(prefix="part04_gloo_") as directory:
        init_method = (Path(directory) / "store").resolve().as_uri()
        mp.start_processes(distributed_worker, args=(world_size, init_method),
                           nprocs=world_size, join=True, start_method=start_method)
    return {"world_size": world_size, "cases_per_rank": 6}

```

### Analysis

#### TODO 1: Choose element-wise SUM

- `dist.ReduceOp.SUM` adds corresponding positions across ranks; the skeleton copies the input before reduction so that the in-place collective operation does not rewrite the caller's tensor.
- In 2/3 processes, every rank is compared with an independently computed reference sum, and the negative-value and zero-value cases can distinguish summation from taking the maximum; checking only that all ranks have identical results is not enough to show that the reduction is correct.

#### TODO 2: Prepare an independent receive buffer per participant

- Create an independent buffer of the same shape and type as the local tensor for each source, avoiding multiple list items pointing to the same storage.
- The worker checks the list length, the distinct storage addresses, and the per-source values at the same time; repeatedly referencing the same tensor fails these checks even if the length is correct.

#### TODO 3: Gather while preserving rank order

- `dist.all_gather` gives every participant the original local input from each rank, with the list position corresponding to the source rank rather than a reduced copy.
- Integer source markers and different lengths check the source order item by item, and a before/after comparison checks that the input is unchanged. The current Gloo execution verifies collective semantics, not a specific network algorithm or GPU communication performance.

## Related Reading

Once the result semantics hold, trace the shard flow and byte volume of one algorithm.

- [14 Ring-AllReduce](./14_Ring_AllReduce_Deep_Dive.md): Reduce-scatter, all-gather, and per-rank communication volume.
- [PyTorch 2.11: Distributed Communication](https://docs.pytorch.org/docs/2.11/distributed.html): Process groups and collective operation contracts.
