# PAR-CONTEXT. Context and Sequence Parallelism | 上下文与序列并行

**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `parallel communication`, `Context Parallelism`, `long context` | **Audience:** learners of parallel communication

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PAR-CONTEXT_Context_and_Sequence_Parallelism.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Tensor Parallelism splits the computation of a single layer along the head or feature dimension; as the context keeps growing, each rank may still hold the complete sequence state. Context Parallelism (CP) instead shards along the sequence dimension, so that different ranks each hold one segment of tokens and obtain the remote K/V needed to complete Attention through communication.

This section explains CP through three steps: sequence sharding, remote K/V access, and chunked Softmax merging. The point is not to memorize a framework parameter, but to understand which state stays local after the sequence is split, which information must be exchanged, and why the communication volume changes with the context and the parallelism degree.

**Keywords:** `Context Parallelism`, `Sequence Parallelism`, `Ring Attention`, `online softmax`

---

## Prerequisite Reading

**Introduction:** First master the shapes of Q/K/V in Attention and the head sharding of Tensor Parallelism, then compare what changes when we "split the feature dimension" versus "split the sequence dimension".

- [04. Attention MHA/GQA](./04_Attention_MHA_GQA.md)
- [29. Tensor Parallelism Sim](./29_Tensor_Parallelism_Sim.md)
- [47. Communication Profiling with NCCL](./47_Communication_Profiling_with_NCCL.md)

---
### Step 1: Locate sequence sharding from long-context pressure

For a sequence of length $S$, TP can reduce the head or hidden-dimension burden per rank, but it does not automatically spread the $S$ tokens across ranks. CP splits the sequence into contiguous shards; each rank keeps its local Q/K/V, and computing a local Query still requires visiting every K/V shard in turn to preserve global visibility.

| Parallelism dimension | What each rank mainly holds | Main communication | Pressure relieved |
|---|---|---|---|
| TP | Part of the heads or feature dimension | All-Reduce / Reduce-Scatter | Single-layer weights and matrix computation |
| CP | Part of the sequence tokens and their state | K/V exchange, Ring or Gather | Long-context state and Attention work |
| TP × CP | Part of the heads × part of the sequence | Separate communication within the two parallel groups | Scaling a large model and a long context at the same time |

![Context Parallelism: from full-sequence state to sequence shards](../public/02_PyTorch_Algorithms/par_context_overview.svg)

### Step 2: Let local Queries see all K/V

After sequence sharding, a local Query can directly access only the local K/V. Ring Attention moves K/V shards between ranks round by round: each round computes one block of local scores and maintains the current maximum, the exponential sum, and the weighted value. After all shards have been visited, each Query still sees the complete context.

Chunked Softmax cannot normalize each part separately and then average them. Let the running statistics be $(m, l, o)$ and the new shard statistics be $(m_i, l_i, o_i)$; both parts must first be rescaled with $m' = \max(m,m_i)$, and only then are the denominator and the weighted sum merged. This online-normalization invariant is also the common basis of FlashAttention and chunked Attention.

![Context Parallelism: K/V shard rotation and online normalization](../public/02_PyTorch_Algorithms/par_context_ring_softmax.svg)

### Step 3: Compare the capacity benefit with the communication cost

The capacity benefit of CP comes from sharding the sequence state, and the cost comes from remote K/V access. If the local length on each rank is $S/P$, the single-round K/V payload is roughly proportional to $2(S/P)D$; the Ring path usually requires $P-1$ remote exchanges. The real benefit also depends on the link topology, communication-computation overlap, and whether the load is balanced.

| Check item | Mechanism question | Evidence that must be kept |
|---|---|---|
| Shard integrity | Are the tokens assigned to each rank without duplication or omission? | shard range, local sequence length |
| Numerical consistency | Can the chunked statistics recover dense Attention? | maximum error, dtype, mask convention |
| Communication ledger | How much K/V is moved per round, and how many rounds are needed? | payload bytes, rounds, world size |
| Composition constraint | Do the TP group and the CP group correctly factor the world size? | TP degree, CP degree, rank mesh |
| Performance conclusion | Is communication hidden by computation? | exposed communication, overlap, throughput |

### Step 4: CPU implementation — chunked Attention and the communication ledger

This exercise uses a small set of Q/K/V tensors to reproduce sequence sharding and global Attention. The skeleton already provides input validation and result containers; you will complete the contiguous sharding, the local Softmax statistics, the cross-shard online merge, and the Ring communication ledger.

The test section separately covers shard integrity, numerical equivalence with dense Attention, stability on large-magnitude inputs, and the growth pattern of the communication round count and payload.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
|---|---|---|---|
| TODO 1 · `split_sequence_contiguous` | Split the sequence contiguously and guarantee that no token is duplicated or omitted | The sequence length must be divisible; return ordered shards of equal length | Concatenation recovery and invalid input |
| TODO 2 · `local_softmax_statistics` | Compute the maximum, denominator, and weighted sum of a local Softmax | Do not treat the locally normalized result as the final output | Shapes and large-magnitude stability |
| TODO 3 · `merge_softmax_statistics` | Merge cross-shard statistics online | Rescale both sides to the same `merged_max` first | Numerical equivalence with dense Attention |
| TODO 4 · `estimate_ring_kv_communication` | Build the Ring K/V communication ledger | Separate the per-round payload, the round count, and the per-rank total | `cp_size=1` and scaling growth |


```python
import math
from typing import Dict, List, Tuple

import torch
```


```python
def split_sequence_contiguous(tensor: torch.Tensor, cp_size: int) -> List[torch.Tensor]:
    """Split the sequence contiguously and evenly among CP ranks along the second-to-last dimension."""
    if cp_size <= 0:
        raise ValueError('cp_size 必须为正整数')
    sequence_length = tensor.shape[-2]
    if sequence_length % cp_size != 0:
        raise ValueError('序列长度必须能被 cp_size 整除')

    # TODO 1 (sequence sharding): compute local_sequence_length and return ordered shards along the sequence dimension.
    # local_sequence_length = ???
    # shards = ???
    raise NotImplementedError


def local_softmax_statistics(scores: torch.Tensor, value_shard: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute stable Softmax statistics for one K/V shard without emitting the final normalized result inside the shard."""
    # TODO 2 (local statistics): compute the maximum, denominator, and weighted sum of a stable Softmax along the key dimension.
    # local_max = ???
    local_exp = torch.exp(scores - local_max)
    # local_denominator = ???
    # local_numerator = ???
    raise NotImplementedError


def merge_softmax_statistics(
    running: Tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    local: Tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merge the statistics of a new shard into the global online Softmax state."""
    if running is None:
        return local
    running_max, running_denominator, running_numerator = running
    local_max, local_denominator, local_numerator = local

    merged_max = torch.maximum(running_max, local_max)
    # TODO 3 (online merge): rescale both sides of the statistics to the same merged_max baseline.
    # running_scale = ???
    # local_scale = ???
    merged_denominator = running_denominator * running_scale + local_denominator * local_scale
    merged_numerator = running_numerator * running_scale + local_numerator * local_scale
    return merged_max, merged_denominator, merged_numerator


def context_parallel_attention_sim(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, cp_size: int) -> torch.Tensor:
    """Simulate the Attention of each local Query over the full sequence using K/V shards and online Softmax."""
    key_shards = split_sequence_contiguous(key, cp_size)
    value_shards = split_sequence_contiguous(value, cp_size)
    running = None
    scale = 1.0 / math.sqrt(query.shape[-1])
    for key_shard, value_shard in zip(key_shards, value_shards):
        scores = torch.matmul(query, key_shard.transpose(-2, -1)) * scale
        running = merge_softmax_statistics(running, local_softmax_statistics(scores, value_shard))
    _, denominator, numerator = running
    return numerator / denominator


def estimate_ring_kv_communication(sequence_length: int, hidden_size: int, dtype_bytes: int, cp_size: int) -> Dict[str, int]:
    """Estimate the communication ledger for each rank moving K/V shards on the Ring path."""
    if min(sequence_length, hidden_size, dtype_bytes, cp_size) <= 0:
        raise ValueError('输入参数必须为正整数')
    if sequence_length % cp_size != 0:
        raise ValueError('序列长度必须能被 cp_size 整除')

    local_sequence_length = sequence_length // cp_size
    rounds = cp_size - 1
    # TODO 4 (communication ledger): compute the K/V payload per round and the cumulative exchange volume per rank.
    # payload_per_round_bytes = ???
    # total_payload_per_rank_bytes = ???
    raise NotImplementedError
```


```python
def test_sequence_partition_contract():
    """Contiguous sharding must not duplicate or omit tokens and must restore the sequence in the original order."""
    tensor = torch.arange(24).reshape(1, 6, 4)
    shards = split_sequence_contiguous(tensor, cp_size=3)
    assert [shard.shape[-2] for shard in shards] == [2, 2, 2]
    assert torch.equal(torch.cat(shards, dim=-2), tensor)
    try:
        split_sequence_contiguous(tensor, cp_size=4)
    except ValueError:
        pass
    else:
        raise AssertionError('不可整除的序列长度应显式失败')


def test_context_parallel_attention_equivalence():
    """Chunked online normalization should recover the numerical result of dense Attention."""
    torch.manual_seed(7)
    query = torch.randn(2, 4, 8)
    key = torch.randn(2, 8, 8)
    value = torch.randn(2, 8, 6)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(query.shape[-1])
    dense = torch.softmax(scores, dim=-1) @ value
    partitioned = context_parallel_attention_sim(query, key, value, cp_size=4)
    assert torch.allclose(partitioned, dense, atol=1e-5)


def test_online_softmax_stability():
    """Large-magnitude scores should still produce finite results consistent with the dense path."""
    query = torch.tensor([[[100.0, 0.0]]])
    key = torch.tensor([[[1.0, 0.0], [0.9, 0.0], [-1.0, 0.0], [0.0, 1.0]]])
    value = torch.arange(8, dtype=torch.float32).reshape(1, 4, 2)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(2)
    dense = torch.softmax(scores, dim=-1) @ value
    partitioned = context_parallel_attention_sim(query, key, value, cp_size=2)
    assert torch.isfinite(partitioned).all()
    assert torch.allclose(partitioned, dense, atol=1e-5)


def test_ring_communication_ledger():
    """The communication ledger should distinguish the local length, the remote round count, and the total payload per rank."""
    single = estimate_ring_kv_communication(1024, 4096, 2, cp_size=1)
    assert single['rounds'] == 0
    assert single['total_payload_per_rank_bytes'] == 0
    distributed = estimate_ring_kv_communication(1024, 4096, 2, cp_size=4)
    assert distributed['local_sequence_length'] == 256
    assert distributed['rounds'] == 3
    assert distributed['payload_per_round_bytes'] == 2 * 256 * 4096 * 2
    assert distributed['total_payload_per_rank_bytes'] == distributed['rounds'] * distributed['payload_per_round_bytes']


test_sequence_partition_contract()
test_context_parallel_attention_equivalence()
test_online_softmax_stability()
test_ring_communication_ledger()
print('✅ 序列分片、在线 Softmax 与 Ring 通信账本验证通过。')
```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please try to complete the code yourself and get the tests passing first.<br>
> If you are running in Colab and encounter difficulties, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
def split_sequence_contiguous(tensor: torch.Tensor, cp_size: int) -> List[torch.Tensor]:
    """Split the sequence contiguously and evenly among CP ranks along the second-to-last dimension."""
    if cp_size <= 0:
        raise ValueError('cp_size 必须为正整数')
    sequence_length = tensor.shape[-2]
    if sequence_length % cp_size != 0:
        raise ValueError('序列长度必须能被 cp_size 整除')
    local_sequence_length = sequence_length // cp_size
    return list(torch.split(tensor, local_sequence_length, dim=-2))


def local_softmax_statistics(scores: torch.Tensor, value_shard: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute stable Softmax statistics for one K/V shard."""
    local_max = scores.max(dim=-1, keepdim=True).values
    local_exp = torch.exp(scores - local_max)
    local_denominator = local_exp.sum(dim=-1, keepdim=True)
    local_numerator = torch.matmul(local_exp, value_shard)
    return local_max, local_denominator, local_numerator


def merge_softmax_statistics(running, local):
    """Merge the new shard statistics into the global online Softmax state."""
    if running is None:
        return local
    running_max, running_denominator, running_numerator = running
    local_max, local_denominator, local_numerator = local
    merged_max = torch.maximum(running_max, local_max)
    running_scale = torch.exp(running_max - merged_max)
    local_scale = torch.exp(local_max - merged_max)
    merged_denominator = running_denominator * running_scale + local_denominator * local_scale
    merged_numerator = running_numerator * running_scale + local_numerator * local_scale
    return merged_max, merged_denominator, merged_numerator


def context_parallel_attention_sim(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, cp_size: int) -> torch.Tensor:
    """Simulate global Attention with K/V shards and online Softmax."""
    key_shards = split_sequence_contiguous(key, cp_size)
    value_shards = split_sequence_contiguous(value, cp_size)
    running = None
    scale = 1.0 / math.sqrt(query.shape[-1])
    for key_shard, value_shard in zip(key_shards, value_shards):
        scores = torch.matmul(query, key_shard.transpose(-2, -1)) * scale
        running = merge_softmax_statistics(running, local_softmax_statistics(scores, value_shard))
    _, denominator, numerator = running
    return numerator / denominator


def estimate_ring_kv_communication(sequence_length: int, hidden_size: int, dtype_bytes: int, cp_size: int) -> Dict[str, int]:
    """Estimate the communication ledger for each rank moving K/V shards on the Ring path."""
    if min(sequence_length, hidden_size, dtype_bytes, cp_size) <= 0:
        raise ValueError('输入参数必须为正整数')
    if sequence_length % cp_size != 0:
        raise ValueError('序列长度必须能被 cp_size 整除')
    local_sequence_length = sequence_length // cp_size
    rounds = cp_size - 1
    payload_per_round_bytes = 2 * local_sequence_length * hidden_size * dtype_bytes
    total_payload_per_rank_bytes = rounds * payload_per_round_bytes
    return {
        'local_sequence_length': local_sequence_length,
        'rounds': rounds,
        'payload_per_round_bytes': payload_per_round_bytes,
        'total_payload_per_rank_bytes': total_payload_per_rank_bytes,
    }
```

### Analysis

**TODO 1: Sequence sharding**

- Contiguous equal-length shards let each token belong to exactly one rank and let the communication ledger use a uniform local length.
- A configuration that does not divide evenly should fail before execution instead of silently dropping trailing tokens.

**TODO 2: Local Softmax statistics**

- Subtract the local maximum first to avoid overflow when large scores are exponentiated.
- The local denominator and weighted sum are still incomplete and must not be used directly as the final Attention output.

**TODO 3: Online merge**

- The two shards must first be aligned to the new global maximum, then their exponential sums and weighted sums are merged.
- This invariant guarantees that the shard order does not change the final normalized result.

**TODO 4: Ring communication ledger**

- Each shard contains both K and V, so every round's payload carries two copies of the state.
- `cp_size=1` has no remote exchange; increasing CP shortens the local sequence but increases the number of remote rounds. A real conclusion still requires measuring the link and the overlap.

### Step 5: Optional multi-GPU re-measurement — K/V exchange and local Query

The CPU experiment verifies chunked Softmax and the communication ledger; this experiment has each rank keep local Q/K/V, forms global K/V through a real NCCL all-gather, and compares it with a computation path that replicates the full K/V in advance. It verifies communication exposure, not a dedicated Ring Attention kernel.

| Value of the CPU mechanism | Value of the GPU experiment | What still cannot be concluded |
| --- | --- | --- |
| Verify sharding, online Softmax, and the theoretical payload | Verify global K/V exchange, output consistency, and exposed exchange time | Dedicated Ring kernels, long-context model quality, and production throughput |

#### 5.1 Environment and fixed workload

Installation and the dual-GPU preflight are described in the [communication and parallelism experiment Quickstart](../topic_discussion/communication_parallelism/quickstart.md). This unit fixes the global sequence length, the head layout, and the repetition protocol.

```python
from tools.project_runtime import resolve_project_root

PROJECT_ROOT = resolve_project_root()
RUN_MODE = 'dry_run'  # Defaults to dry_run; change to real_gpu after the dual-GPU Profile preflight passes.
RUN_LABEL = 'default'  # Defaults to default; for a formal re-measurement use a unique label and keep the historical JSON.
ENVIRONMENT_PROFILE = 'PAR-CUDA-MECHANISM'  # Dual-GPU mechanism environment used for K/V exchange.
WORKLOAD_ID = 'par-context-kv-exchange'  # Experiment exchanging local Queries with global K/V.
WORLD_SIZE = 2  # Number of sequence shards and NCCL ranks.
SEQ_LEN = 2048  # Global context length; must be divisible by WORLD_SIZE.
NUM_HEADS = 8  # Number of Query heads, identical on each rank.
HEAD_DIM = 64  # Dimension of a single Attention head.
DTYPE = 'bfloat16'  # Data type of Attention and communication tensors.
WARMUP = 3  # Warmup rounds, excluded from statistics.
REPEATS = 10  # Number of formal repetition rounds.
RESULT_PATH = str(PROJECT_ROOT / f'benchmarks/results/par_context_attention_{RUN_LABEL}.json')  # Label isolates historical results.
print({'run_mode': RUN_MODE, 'profile': ENVIRONMENT_PROFILE, 'world_size': WORLD_SIZE, 'seq_len': SEQ_LEN, 'heads': NUM_HEADS, 'head_dim': HEAD_DIM, 'result': RESULT_PATH})

```

#### 5.2 Execute the K/V exchange and Attention


```python
if RUN_MODE == 'real_gpu':
    import subprocess
    command = [
        'torchrun', '--standalone', '--nproc_per_node', str(WORLD_SIZE),
        str(PROJECT_ROOT / 'tools/run_parallel_mechanism_benchmark.py'), '--mode', 'cp_attention',
        '--seq-len', str(SEQ_LEN), '--num-heads', str(NUM_HEADS), '--head-dim', str(HEAD_DIM),
        '--dtype', DTYPE, '--warmup', str(WARMUP), '--repeats', str(REPEATS),
        '--run-label', RUN_LABEL, '--workload-id', WORKLOAD_ID,
        '--output', RESULT_PATH,
    ]
    subprocess.run(command, check=True)
else:
    print('dry_run：完成配置检查后，将 RUN_MODE 改为 real_gpu 再执行 5.2。')

```

#### 5.3 Read the results

#### 5.4 Interpret the evidence and make a decision

First confirm that local Queries produce correct outputs using the exchanged global K/V, then compare the local state bytes, the exchanged bytes, and the exposed exchange time. The current implementation uses All-Gather to verify the data dependency and does not present the result as evidence for a dedicated Ring Attention compute kernel.

| Observation | Field to read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Correctness | `max_abs_error`, `failure` | Fill in after running | On failure, check the sequence shards and the K/V concatenation order |
| Capacity | `local_kv_bytes_per_rank`, `replicated_kv_bytes_per_rank` | Fill in after running | Confirm the local-state benefit from sequence sharding |
| Communication | `kv_exchange_bytes_per_rank`, `exposed_exchange_ms_proxy` | Fill in after running | Judge whether the exchange cost is acceptable as the context grows |
| Evidence exit | `evidence_level`, `decision` | Fill in after running | Leave the dedicated Ring compute kernel and model quality to project re-measurement |

```python
import json
from pathlib import Path
result_path = Path(RESULT_PATH)
if result_path.exists():
    result = json.loads(result_path.read_text(encoding='utf-8'))
    required = {'workload', 'hardware', 'metrics', 'evidence_level', 'failure', 'decision'}
    missing = required - set(result)
    if missing:
        raise ValueError(f'结果 JSON 缺少字段：{sorted(missing)}')
    print(result)
else:
    print(f'尚无 Context Parallel 结果：{RESULT_PATH}')

```

## Related Reading

- [Ring Attention paper](https://arxiv.org/abs/2310.01889)
- [PyTorch Distributed: Context Parallel](https://docs.pytorch.org/tutorials/unstable/context_parallel.html)
- [49. Parallelism Strategy Selection](./49_Parallelism_Strategy_Selection.md)
- [79. Distributed Parallel Benchmark](./79_Distributed_Parallel_Benchmark.md)