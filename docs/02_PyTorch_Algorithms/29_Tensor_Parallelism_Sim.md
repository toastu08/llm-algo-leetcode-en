# 29. Tensor Parallelism Sim | Tensor 并行模拟

**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `parallel communication`, `Tensor Parallelism`, `communication` | **Audience:** learners of parallel communication

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/29_Tensor_Parallelism_Sim.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

When the weights, computation, or intermediate activations of a single Linear cannot be efficiently carried by one device, the same layer can be split along the tensor dimension onto multiple ranks and computed jointly. Tensor Parallelism (TP) is therefore used both for the MLP and for the projection layers of Attention.

The core of TP is not to cut the matrix apart in isolation, but to keep the layout of adjacent operators continuous: the feature or head shards produced by Column Parallel should be consumed directly by the subsequent operator as far as possible; Row Parallel then reduces at the position where a complete output is needed. This section first builds the common Column / Row model, then compares the paired MLP path with Attention's Q/K/V, output projection, and KV head mapping.

**Keywords:** `Tensor Parallelism`, `Column Parallel`, `Row Parallel`

---

## Prerequisite Reading

**Introduction:** First use the parallel strategy decision framework to identify the problem that tensor sharding solves; ZeRO and Pipeline are side-by-side comparison items, not required prerequisites for this section.

- [P1: 26. Parallel Strategy Decision Framework](../01_Hardware_Math_and_Systems/26_Parallel_Strategy_Decision_Framework.md)


---
### Step 1: Understand the two tensor layouts, Column / Row

Assume the input $X$ has shape `(batch, in_dim)` and the weight $A$ has shape `(in_dim, out_dim)`; after the linear layer it becomes $Y = XA$, with shape `(batch, out_dim)`.

> **Column Parallel (column sharding): shard the columns of $A$, that is, the output dimension**
> After $A=[A_0,A_1]$, each rank computes $Y_i=XA_i$ and obtains an output feature shard. If downstream needs the complete $Y$, concatenate the shards with All-Gather; if downstream happens to accept the same shard layout, aggregation can be skipped for now.

> **Row Parallel (row sharding): shard the rows of $A$, that is, the input dimension**
> The input must also be sharded into $X_i$ over the same range. Each rank computes the local partial sum $Y_i=X_iA_i$; the complete output is $Y=\sum_iY_i$, so an All-Reduce (Sum) is required at the end.

The two layouts usually appear in pairs in an MLP: the expansion layer uses Column Parallel, the activation stays sharded, and the reduction layer uses a matching Row Parallel; this way the intermediate activation does not need to be concatenated into a complete tensor and then sharded again.

![Tensor Parallelism: weight sharding determines where communication happens](../public/02_PyTorch_Algorithms/29_tensor_parallel_split.svg)

### Step 2: Keep the layout continuous in MLP and Attention

In the two-layer feed-forward network $Y=\operatorname{act}(XW_1)W_2$, sharding $W_1$ by column produces hidden shards $H_i$; after sharding $W_2$ by row, rank $i$ can consume exactly the same range of $H_i$. Attention follows the same idea: Q/K/V projections are usually sharded by head along the output dimension, each rank completes local Attention, and the output projection is then sharded along the input dimension and reduced.

The key point here is **layout continuity**: restoring the complete activation midway is numerically correct but adds one extra transfer. For GQA, the Query head count usually must be divisible by the TP degree; KV heads are sharded first when they can be split evenly, and may be replicated when there are fewer of them than TP ranks. Replication satisfies the mapping constraint but increases KV state occupancy. TP shards the head / feature dimension and is not the same as Context Parallelism, which shards the sequence length.

![Tensor Parallelism: the sharding direction determines the collective operator](../public/02_PyTorch_Algorithms/29_tensor_parallel_communication.svg)

### Step 3: Compare layout benefits with the collective cost
Tensor Parallel reduces the weights and single-layer computation held per card, but introduces high-frequency collectives within a layer. Whether it is worth using depends on whether the layout is continuous, whether the payload falls on the critical path, and whether the interconnect can withstand these repeated synchronizations.

| Path | What is sharded | How the local output is restored | Typical location | Main cost |
|---|---|---|---|---|
| Column Parallel | Output dimension of the weight | Output shards can be held; All-Gather only when the complete output is needed | MLP expansion layer | Input replication and optional output aggregation |
| Row Parallel | Input dimension of the input and the weight | All-Reduce / sum | MLP reduction layer | Output reduction |
| Column → Row pairing | Intermediate activation stays sharded | Unified reduction at the end | Two-layer MLP | A layout mismatch reintroduces intermediate synchronization |
| Q/K/V projection | Output dimension sharded by head | Each rank keeps its local heads | Attention input projection | The head count must satisfy the mapping constraint |
| Attention output projection | Input head dimension sharded | All-Reduce / Reduce-Scatter at the end | Attention output | The reduction lies on the critical path within the layer |
| GQA KV head mapping | KV heads sharded or replicated across ranks | Local Q heads access the corresponding KV heads | Compact KV representation | Replication increases KV state occupancy |

### Step 4: CPU implementation — verify the TP layout of the paired MLP

This exercise first implements the Column / Row paths of an independent Linear, then connects them into a two-layer MLP; finally, based on the Query head, KV head, and TP degree, it decides whether Attention should shard or replicate the KV heads. The implementation focus is the local layout, the restoration position, and the head mapping constraint.

The test section separately checks numerical equivalence between Column / Row and the dense linear layer, the layout continuity of the paired MLP, and the behavior of GQA under shardable, replication-requiring, and incompatible configurations.

| Task and purpose | Known conditions | Completion criteria | Test verification |
| --- | --- | --- | --- |
| TODO 1: Complete the Column Parallel path | `X`, weights sharded along the output dimension | Each rank computes an output shard; concatenate along the feature dimension when a complete view is needed | Numerical equivalence and the shape contract with the dense output |
| TODO 2: Complete the Row Parallel path | `X` and weights sharded along the same input dimension | Each rank computes a partial sum; sum element-wise at the end | Numerical equivalence and the shape contract with the dense output |
| TODO 3: Keep the hidden shards of the paired MLP | Matching hidden ranges of `W1 / W2`, `partial_outputs` | The intermediate activation is not concatenated early; only the final output is reduced | Equivalence of the paired MLP with dense, and hidden dimension boundaries |
| TODO 4: Plan the Attention head mapping | `num_q_heads`, `num_kv_heads`, `tp_size` | Q heads sharded evenly; KV heads sharded when divisible, replicated when there are few, incompatible configurations rejected | Sharding, replication, and invalid input |


```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
```


```python
def tensor_parallel_column_sim(X: torch.Tensor, A: torch.Tensor, num_gpus: int = 2):
    """
    Simulate Column Parallel Linear: Y = X @ A
    Split the weight A along the columns (output feature dimension), distribute it to different GPUs for computation, and concatenate at the end.
    
    Parameters:
    X: shape (batch, in_features)
    A: shape (in_features, out_features)
    """
    in_features, out_features = A.shape
    assert out_features % num_gpus == 0, "输出维度必须能被 GPU 数量整除"
    
    # ==========================================
    # TODO 1 (Column Parallel): Complete the output-dimension sharding, local computation, and result restoration.
    # weight_chunks = ???  # Form num_gpus weight shards along the output feature dimension.
    # local_outputs = ???  # The local output of each weight shard against the complete input.
    # Y_tp = ???  # Restore the complete result along the output feature dimension.
    # ==========================================
    raise NotImplementedError
    return Y_tp


def tensor_parallel_row_sim(X: torch.Tensor, A: torch.Tensor, num_gpus: int = 2):
    """
    Simulate Row Parallel Linear: Y = X @ A
    Split the weight A along the rows (input feature dimension), split the input X in sync, and sum the outputs of each card at the end.
    
    Parameters:
    X: shape (batch, in_features)
    A: shape (in_features, out_features)
    """
    in_features, out_features = A.shape
    assert in_features % num_gpus == 0, "输入维度必须能被 GPU 数量整除"
    
    # ==========================================
    # TODO 2 (Row Parallel): Complete the paired input-dimension sharding, local partial sums, and result reduction.
    # input_chunks = ???  # Form num_gpus input shards along the input feature dimension.
    # weight_chunks = ???  # Weight shards covering the same feature range as the input shards.
    # partial_outputs = ???  # The local partial sums each rank contributes to the complete output.
    # Y_tp = ???  # Reduce all local partial sums element-wise.
    # ==========================================
    raise NotImplementedError
    return Y_tp


def tensor_parallel_mlp_sim(X: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor, num_gpus: int = 2):
    """
    Simulate a two-layer MLP of Column Parallel → ReLU → Row Parallel.

    W1 is sharded along the output dimension, and W2 is sharded along the input dimension over the same range. The intermediate activation
    always stays sharded, and only the final output performs a logical All-Reduce.
    """
    if W1.shape[1] != W2.shape[0]:
        raise ValueError('W1 的输出维必须与 W2 的输入维一致')
    hidden_dim = W1.shape[1]
    if hidden_dim % num_gpus != 0:
        raise ValueError('hidden 维度必须能被 GPU 数量整除')
    hidden_per_rank = hidden_dim // num_gpus
    partial_outputs = []

    for rank in range(num_gpus):
        start = rank * hidden_per_rank
        end = start + hidden_per_rank
        # ==========================================
        # TODO 3 (Paired MLP): Keep the hidden activation sharded and compute the local partial sum.
        # w1_local = ???  # The output feature shard of the first layer that belongs to the current rank.
        # hidden_local = ???  # The activation shard of the current rank; the complete hidden is not restored.
        # w2_local = ???  # The input shard of the second layer that consumes the same hidden range.
        # partial_output = ???  # The local contribution of the current rank to the final output.
        # ==========================================
        raise NotImplementedError
        partial_outputs.append(partial_output)

    # Only the final output needs its complete view restored, simulating All-Reduce (Sum).
    return torch.stack(partial_outputs, dim=0).sum(dim=0)


def plan_attention_tp(num_q_heads: int, num_kv_heads: int, tp_size: int):
    """Plan the mapping of GQA Query / KV heads across TP ranks.

    Use shard when the KV heads can be split evenly; when there are fewer KV heads than ranks and they can be
    replicated evenly, use replicate. Other combinations have no stable one-to-many mapping and should be rejected explicitly.
    """
    if min(num_q_heads, num_kv_heads, tp_size) <= 0:
        raise ValueError('Head 数与 tp_size 必须为正整数')
    if num_q_heads % tp_size != 0:
        raise ValueError('Query Head 数必须能被 tp_size 整除')

    q_heads_per_rank = num_q_heads // tp_size
    # ==========================================
    # TODO 4 (Attention TP): Choose how to shard or replicate the KV heads.
    # ==========================================
    if num_kv_heads % tp_size == 0:
        # kv_plan = ???  # Give the layout, the number per rank, and the number of replicas of a single KV head in order.
        raise NotImplementedError
    elif tp_size % num_kv_heads == 0:
        # kv_plan = ???  # Give the layout, the number per rank, and the number of replicas of a single KV head in order.
        raise NotImplementedError
    else:
        raise ValueError('KV Head 无法在 TP rank 间均匀分片或复制')

    kv_mode, kv_heads_per_rank, kv_replication = kv_plan
    return {
        'q_heads_per_rank': q_heads_per_rank,
        'kv_mode': kv_mode,
        'kv_heads_per_rank': kv_heads_per_rank,
        'kv_replication': kv_replication,
    }

```


```python
# Test your implementation
def test_column_parallel_contract():
    """After column sharding, the complete linear layer result must be restored along the output dimension."""
    torch.manual_seed(42)
    X = torch.randn(2, 8)
    A = torch.randn(8, 12)
    assert torch.allclose(tensor_parallel_column_sim(X, A, 2), X @ A)

def test_row_parallel_contract():
    """After row sharding, the complete linear layer result must be restored from the local partial sums."""
    torch.manual_seed(42)
    X = torch.randn(2, 8)
    A = torch.randn(8, 12)
    assert torch.allclose(tensor_parallel_row_sim(X, A, 2), X @ A, atol=1e-5)

def test_tensor_parallel_shape_contract():
    """The two TP paths must not change the batch or output feature dimension."""
    X = torch.randn(2, 8)
    A = torch.randn(8, 12)
    assert tensor_parallel_column_sim(X, A, 2).shape == (2, 12)
    assert tensor_parallel_row_sim(X, A, 2).shape == (2, 12)

def test_tensor_parallel_dimension_contract():
    """It must fail explicitly when the sharding dimension is not divisible by the TP degree."""
    X = torch.randn(2, 8)
    try:
        tensor_parallel_column_sim(X, torch.randn(8, 11), 2)
    except AssertionError:
        pass
    else:
        raise AssertionError('Column 输出维不可整除时应失败')
    try:
        tensor_parallel_row_sim(torch.randn(2, 7), torch.randn(7, 12), 2)
    except AssertionError:
        pass
    else:
        raise AssertionError('Row 输入维不可整除时应失败')

def test_paired_tensor_parallel_mlp_contract():
    """The Column → Row paired MLP should be equivalent to the dense MLP, and the intermediate hidden can stay sharded."""
    torch.manual_seed(7)
    X = torch.randn(3, 8)
    W1 = torch.randn(8, 16)
    W2 = torch.randn(16, 8)
    dense = torch.relu(X @ W1) @ W2
    parallel = tensor_parallel_mlp_sim(X, W1, W2, num_gpus=2)
    assert parallel.shape == dense.shape
    assert torch.allclose(parallel, dense, atol=1e-5)
    try:
        tensor_parallel_mlp_sim(X, W1[:, :15], W2[:15], num_gpus=2)
    except ValueError:
        pass
    else:
        raise AssertionError('hidden 维度不可整除时应抛出 ValueError')

def test_attention_tp_head_mapping_contract():
    """GQA KV heads should be sharded when divisible and replicated when there are few."""
    sharded = plan_attention_tp(num_q_heads=32, num_kv_heads=8, tp_size=4)
    assert sharded == {
        'q_heads_per_rank': 8,
        'kv_mode': 'shard',
        'kv_heads_per_rank': 2,
        'kv_replication': 1,
    }

    replicated = plan_attention_tp(num_q_heads=32, num_kv_heads=2, tp_size=4)
    assert replicated == {
        'q_heads_per_rank': 8,
        'kv_mode': 'replicate',
        'kv_heads_per_rank': 1,
        'kv_replication': 2,
    }

def test_attention_tp_invalid_mapping():
    """Configurations that cannot form an even head mapping must fail explicitly."""
    for args in [(30, 8, 4), (32, 6, 4), (32, 8, 0)]:
        try:
            plan_attention_tp(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f'不兼容配置应抛出 ValueError: {args}')

test_column_parallel_contract()
test_row_parallel_contract()
test_tensor_parallel_shape_contract()
test_tensor_parallel_dimension_contract()
test_paired_tensor_parallel_mlp_contract()
test_attention_tp_head_mapping_contract()
test_attention_tp_invalid_mapping()

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code yourself and get the tests passing first.<br>
> If you are running in Colab and encounter difficulties, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code


```python
def tensor_parallel_column_sim(X: torch.Tensor, A: torch.Tensor, num_gpus: int = 2):
    """Shard the weight along the output dimension and concatenate the local outputs to simulate Column Parallel."""
    in_features, out_features = A.shape
    assert out_features % num_gpus == 0, '输出维度必须能被 GPU 数量整除'
    # TODO 1: Shard the output dimension, compute the local output of each rank, and restore the complete feature view.
    weight_chunks = torch.chunk(A, num_gpus, dim=1)
    local_outputs = [X @ weight_chunk for weight_chunk in weight_chunks]
    Y_tp = torch.cat(local_outputs, dim=-1)
    return Y_tp


def tensor_parallel_row_sim(X: torch.Tensor, A: torch.Tensor, num_gpus: int = 2):
    """Shard the input and weight along the input dimension and sum the local outputs to simulate Row Parallel."""
    in_features, out_features = A.shape
    assert in_features % num_gpus == 0, '输入维度必须能被 GPU 数量整除'
    # TODO 2: Shard the input and weight along the same input dimension, then compute and reduce the local partial sums.
    input_chunks = torch.chunk(X, num_gpus, dim=1)
    weight_chunks = torch.chunk(A, num_gpus, dim=0)
    partial_outputs = [
        x_chunk @ weight_chunk
        for x_chunk, weight_chunk in zip(input_chunks, weight_chunks)
    ]
    Y_tp = torch.stack(partial_outputs, dim=0).sum(dim=0)
    return Y_tp


def tensor_parallel_mlp_sim(X: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor, num_gpus: int = 2):
    """Column → ReLU → Row Parallel MLP that keeps the hidden dimension sharded."""
    if W1.shape[1] != W2.shape[0]:
        raise ValueError('W1 的输出维必须与 W2 的输入维一致')
    hidden_dim = W1.shape[1]
    if hidden_dim % num_gpus != 0:
        raise ValueError('hidden 维度必须能被 GPU 数量整除')
    hidden_per_rank = hidden_dim // num_gpus
    partial_outputs = []

    for rank in range(num_gpus):
        start = rank * hidden_per_rank
        end = start + hidden_per_rank
        # TODO 3: The Column output shard directly serves as the input of the matching Row weight shard.
        w1_local = W1[:, start:end]
        hidden_local = torch.relu(X @ w1_local)
        w2_local = W2[start:end, :]
        partial_output = hidden_local @ w2_local
        partial_outputs.append(partial_output)

    return torch.stack(partial_outputs, dim=0).sum(dim=0)


def plan_attention_tp(num_q_heads: int, num_kv_heads: int, tp_size: int):
    """Plan the mapping of GQA Query / KV heads across TP ranks."""
    if min(num_q_heads, num_kv_heads, tp_size) <= 0:
        raise ValueError('Head 数与 tp_size 必须为正整数')
    if num_q_heads % tp_size != 0:
        raise ValueError('Query Head 数必须能被 tp_size 整除')

    q_heads_per_rank = num_q_heads // tp_size
    # TODO 4: Prefer even sharding of the KV heads; replicate across ranks when there are fewer KV heads.
    if num_kv_heads % tp_size == 0:
        kv_plan = ('shard', num_kv_heads // tp_size, 1)
    elif tp_size % num_kv_heads == 0:
        kv_plan = ('replicate', 1, tp_size // num_kv_heads)
    else:
        raise ValueError('KV Head 无法在 TP rank 间均匀分片或复制')

    kv_mode, kv_heads_per_rank, kv_replication = kv_plan
    return {
        'q_heads_per_rank': q_heads_per_rank,
        'kv_mode': kv_mode,
        'kv_heads_per_rank': kv_heads_per_rank,
        'kv_replication': kv_replication,
    }

```

### Analysis

**TODO 1: Column Parallel path**

The weight is sharded along the output feature dimension, and the input `X` is visible on every rank, so each rank obtains one output feature shard. Concatenate along the feature dimension when a complete view is needed; this corresponds to a logical All-Gather.

**TODO 2: Row Parallel path**

The input and the weight must be sharded over the same input-dimension range, so that each rank obtains the partial sum of the complete output. Element-wise summation at the end restores the output, corresponding to All-Reduce (Sum); concatenation cannot replace it.

**TODO 3: Shard continuity of the paired MLP**

- The column shard of the first layer produces hidden feature shards; the second layer does row sharding over the same hidden range, so it can consume that shard directly.
- Therefore the intermediate activation does not need to be restored to a complete tensor first, and communication is concentrated at the boundary where the complete output is needed.

**TODO 4: Head mapping of Attention TP**

- Query heads must be distributed evenly across TP ranks so that the local Attention workload is the same on every rank.
- KV heads are sharded directly when there are enough of them; when there are fewer KV heads than ranks and they can be covered evenly, they are replicated, and each KV head serves multiple ranks.
- Replication avoids irregular mappings but increases KV state occupancy; configurations that cannot be evenly sharded or replicated should fail before execution.

### Step 5 (Optional): GPU Tensor Parallel mechanism benchmark

First use the CPU experiment to verify the equivalence relationship of Column / Row Parallel, then run the real Column → activation → Row paired MLP on multiple GPUs. Each rank holds only its local weight shard, performs All-Reduce at the end, and checks against the dense output.

| Learning question | Already confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Whether Column / Row sharding preserves correctness and reduces per-rank state | Local matrix computation, reduction, and hidden shard continuity | Record the dense equivalence error, sharded MLP time, end payload, per-rank peak memory, and throughput proxy, then go to 79 for a combined-parallelism re-measurement |

#### 5.1 Environment and fixed workload

Installation and the dual-GPU preflight are described in the communication topic Quickstart. The following configuration fixes the shape, dtype, warmup, and repeat count of the paired MLP.

| Category | Field fixed and recorded | Purpose |
| --- | --- | --- |
| Runtime environment | Number of GPUs, PyTorch / CUDA, NCCL, world size | Confirm that the collective path can run |
| workload | dtype, batch, input / hidden / output dimensions, payload, warmup, repeats | Fix the communication size per rank |
| Comparison | dense numerical reference, real sharded MLP | Verify correctness and the end-to-end mechanism cost at the same time |
| Output | `RESULT_PATH`, switch off by default | Save the benchmark JSON, failure, and evidence level |


```python
RUN_MODE = 'dry_run'  # Default dry_run; change to real_gpu after the dual-GPU Profile preflight passes.
RUN_LABEL = 'default'  # Default default; formal re-measurement uses a unique label and keeps historical JSON.
ENVIRONMENT_PROFILE = 'PAR-CUDA-MECHANISM'  # Dual-GPU environment used by the TP collective.
WORKLOAD_ID = 'par-tensor-column-row-mlp'  # Column → activation → Row paired MLP.
WORLD_SIZE = 2  # Number of TP ranks; the hidden dimension must be divisible by this value.
BATCH_SIZE = 8  # Number of Token/sample rows per forward pass.
IN_DIM = 4096  # MLP input dimension.
HIDDEN_DIM = 11008  # Intermediate dimension, also the Column/Row paired sharding dimension.
OUT_DIM = 4096  # MLP output dimension and the width of the final All-Reduce.
DTYPE = 'bf16'  # Notebook configuration name; the runner converts it to bfloat16.
RUNNER_DTYPE = 'bfloat16' if DTYPE == 'bf16' else 'float32'
WARMUP = 5  # Number of warmup rounds, not included in the statistics.
REPEATS = 20  # Number of formal repeat rounds.
RESULT_PATH = f'benchmarks/results/29_tensor_parallel_benchmark_{RUN_LABEL}.json'  # Labels isolate historical results.
print({'run_mode': RUN_MODE, 'profile': ENVIRONMENT_PROFILE, 'world_size': WORLD_SIZE, 'shape': [BATCH_SIZE, IN_DIM, HIDDEN_DIM, OUT_DIM], 'dtype': DTYPE, 'result': RESULT_PATH})

```

#### 5.2 Execute and save JSON

After enabling it, use `torchrun` to initialize NCCL, execute the local Column / Row GEMM and the final All-Reduce. The JSON also records the dense equivalence error, the slowest rank time, peak memory, and the actual reduction payload.


```python
# 5.2: Run the real sharded MLP benchmark.
if RUN_MODE == 'real_gpu':
    import subprocess
    command = [
        'torchrun', '--standalone', '--nproc_per_node', str(WORLD_SIZE),
        'tools/run_parallel_mechanism_benchmark.py', '--mode', 'tp_mlp',
        '--run-label', RUN_LABEL, '--workload-id', WORKLOAD_ID,
        '--batch-size', str(BATCH_SIZE), '--in-dim', str(IN_DIM),
        '--hidden-dim', str(HIDDEN_DIM), '--out-dim', str(OUT_DIM),
        '--warmup', str(WARMUP), '--repeats', str(REPEATS),
        '--dtype', RUNNER_DTYPE, '--output', RESULT_PATH,
    ]
    subprocess.run(command, check=True)
else:
    print('dry_run：完成配置检查后，将 RUN_MODE 改为 real_gpu 再执行 5.2。')

```

#### 5.3 Read the results

Read correctness, the slowest rank time, peak memory, the end payload, and the throughput proxy. Interpretation and decisions are concentrated in 5.4.


```python
# 5.3: Read the real TP mechanism results; do not interpret performance when correctness fails.
import json
from pathlib import Path
if Path(RESULT_PATH).exists():
    result = json.loads(Path(RESULT_PATH).read_text())
    required = {'workload', 'hardware', 'metrics', 'evidence_level', 'failure', 'decision'}
    missing = required - set(result)
    if missing:
        raise ValueError(f'结果 JSON 缺少字段：{sorted(missing)}')
    print(result)
else:
    print(f'尚无 TP benchmark 结果：{RESULT_PATH}')

```

#### 5.4 Interpret the evidence and form a decision

First check the dense equivalence error; stop interpreting performance if correctness fails. After correctness passes, put the per-rank weight state, the final All-Reduce payload, the slowest rank time, and throughput together to judge whether sharding has solved the single-layer capacity problem.

| Observation | Field to read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Correctness | `max_abs_error`, `failure` | Filled in after the run | If it does not pass, check the sharding dimension and the reduction semantics |
| State and communication | Per-rank peak memory, `all_reduce_payload_bytes_per_rank` | Filled in after the run | Check whether the capacity benefit comes with the expected payload |
| Time and throughput | `max_rank_step_ms`, `tokens_per_s_proxy` | Filled in after the run | Judge whether synchronization within the layer swallows the local computation benefit |
| Evidence and decision | `evidence_level`, `decision` | Filled in after the run | After passing, re-measure the collective with 46 under the same payload basis |
## Related Reading

The key to Tensor Parallelism is not sharding itself, but how computation and communication alternate after sharding. You can continue with the Megatron-LM and distributed benchmark projects.

- [The original Megatron-LM paper](https://arxiv.org/abs/2104.04473)
- [Megatron-LM open-source repository](https://github.com/NVIDIA/Megatron-LM)
- [P1: Communication Scheduling Optimization](../01_Hardware_Math_and_Systems/27_Communication_Scheduling_Optimization.md)
- [79. Distributed Parallel Benchmark](../02_PyTorch_Algorithms/79_Distributed_Parallel_Benchmark.md)
