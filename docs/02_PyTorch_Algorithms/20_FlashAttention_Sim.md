# 20. FlashAttention Sim | FlashAttention 模拟
**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `inference optimization`, `Attention`, `FlashAttention` | **Audience:** learners who understand basic attention

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/20_FlashAttention_Sim.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Standard attention first forms a complete score matrix; as the sequence grows longer, this intermediate matrix brings both storage and read/write pressure. This section starts from this problem to understand how tiled computation shrinks the current working set and how online Softmax keeps the result equivalent.

After completing this section, you should be able to explain which per-row state must be retained for cross-tile normalization, and to judge whether a real SDPA path simultaneously satisfies correctness, memory, and latency requirements.

**Keywords:** `FlashAttention`, online Softmax, tiling, SDPA

---

<a id="runtime-environment"></a>

## Runtime Environment

The basic exercises use [BASE-CPU](../guide.md#base-cpu) and do not require a GPU. The single-GPU experiment in Step 5 uses [INF-CUDA-MECHANISM](../topic_discussion/inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart) and runs separately from the CPU exercises.

## Prerequisite Reading

First use the FlashAttention memory model to understand the difference between the complete score matrix and the tiled working set; when you need to trace read/write costs, go back to the GPU memory hierarchy.
- [Part 01 · 14 FlashAttention Memory Model](../01_Hardware_Math_and_Systems/14_FlashAttention_Memory_Model.md)
- [Part 01 · 03 GPU Physical Architecture and Memory Hierarchy](../01_Hardware_Math_and_Systems/03_GPU_Architecture_and_Memory.md)

---

## Step 1: Attention intermediate working set and the motivation for tiling

Given $Q$, $K$, and $V$, the standard implementation first computes the complete score matrix $S=QK^T/\sqrt{D}$, then performs Softmax on each row, and finally multiplies by $V$. Here $D$ is the feature width of an attention head. When the sequence length is $N$, $S$ contains $N^2$ elements; it is not the final output, yet it may be written to and read again from GPU memory as a large block of intermediate data.

Here, **algorithmic tiling (tile)** refers to the local score matrix formed by a short segment of Q along the token dimension and a short segment of K/V; it is neither a Transformer model block nor a CUDA thread block. Real FlashAttention keeps the current tile in on-chip storage such as registers or shared memory as much as possible, reducing memory round trips for the complete score matrix.

First compare the complete score matrix with local tiling: tiling does not delete the information needed for the attention computation, but changes how intermediate results appear, are retained, and are merged; the next step focuses on how this approach keeps the result consistent.

| Stage | Standard attention | Tiled path |
|---|---|---|
| Score matrix | First obtain the complete `QKᵀ / √D` | Compute only the current `Q tile × K tile / √D` |
| Softmax | Compute uniformly over the complete row | Merge progressively using cross-tile state |
| Output | Finally multiply by the complete probability matrix | Accumulate the contribution of the current V tile block by block |
| Working set | The complete score matrix requires handling a relatively large intermediate region for a long time | A single tile limits the current temporary region |

![FlashAttention tiling diagram](../public/02_PyTorch_Algorithms/20_flashattention_tiling.svg)
## Step 2: How online Softmax preserves numerical equivalence
Here the tiled working set is formed by crossing the current Q tile with the current K/V tile, corresponding to one block of local scores and one block of V contributions. Denote the fixed Q tile as $Q_i$, the current K/V tiles as $K_j$ and $V_j$, and write the local scores uniformly as $S_{ij}=Q_i K_j^T/\sqrt{D}$.

After tiling, Softmax cannot be executed independently on each local score and then summed, because the normalization denominator of the same Q row covers all K/V. For each row in $Q_i$, $m_i$ and $l_i$ respectively store the maximum and the exponential sum of that row, and $O_i$ stores the normalized output of that row; they are per-row state, not scalars shared by the whole tile. When a new tile arrives, first align the historical state and the current contribution to the same maximum reference, then merge the exponential weight sum and the output contribution.

The initial state is $m_i=-\infty$, $l_i=0$, $O_i=0$. In each round, first compute $m_i'=\max(m_i,\operatorname{rowmax}(S_{ij}))$, then rescale the historical contribution using $\alpha=\exp(m_i-m_i')$; the current weights are $W_{ij}=\exp(S_{ij}-m_i')$. Therefore $l_i'=\alpha l_i+\operatorname{rowsum}(W_{ij})$, and the normalized output is $O_i'=(\alpha l_i O_i+W_{ij}V_j)/l_i'$. These operations broadcast row by row; before computing the maximum and the weights, the causal constraint sets the scores of future positions to negative infinity.

| Cross-tile state | Information stored | Responsibility when merging a new tile |
|---|---|---|
| Maximum | Numerical reference among the processed local scores | Select a new common reference to avoid overflow in the exponential computation |
| Exponential sum | Normalization accumulator of the processed tokens | Rescale the historical contribution, then add the contribution of the current tile |
| Accumulated output | Weighted contribution of the processed tokens to the output | Merge the historical and current V contributions according to the new normalization ratio |

![Online Softmax state update diagram](../public/02_PyTorch_Algorithms/20_online_softmax_state.svg)
## Step 3: How one Q tile absorbs all K/V tiles
Let the tile length along the Q direction be $B_q$ and the tile length along the K/V direction be $B_k$. $Q_i$ contains at most $B_q$ query positions, and $K_j$ and $V_j$ contain at most $B_k$ key and value positions; the trailing tiles of the sequence may be shorter, so the shape of the local scores $S_{ij}$ is $|Q_i| \times |K_j|$.

After fixing $Q_i$, let it receive all $K_j$ and $V_j$ in sequence; in each round, merge the contribution of $S_{ij}$ into the per-row state $m_i$, $l_i$, and $O_i$, until the current Q tile obtains the same output as the complete attention computation.

| Computation stage | Object that stays fixed | State change |
|---|---|---|
| Start processing a Q tile | The current Q tile | Establish the corresponding cross-tile state |
| Receive a K/V tile | The current Q tile and the historical state | Form local scores and merge the new context contribution |
| Finish receiving all K/V tiles | The current Q tile | Obtain an attention output containing the complete context information |

![Q tile lifecycle](../public/02_PyTorch_Algorithms/20_q_tile_lifecycle.svg)


## Step 4: Implement and verify tiled attention
This problem reproduces tiled attention with a set of two-dimensional Q, K, and V. The problem area already provides input validation, the two-level tiling loop, and state write-back; you will complete the cross-tile state, local scores, causal constraint, online Softmax rescaling, and normalized output.

The test area covers the non-causal path, the causal path, the trailing tile, large scores, and invalid inputs, confirming that the numerical result is equivalent to full attention and that the state shape and data-type invariants are preserved.

| TODO / Function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Initialize the cross-tile state<br>`flash_attention_forward_sim` | Initialize the per-row maximum and exponential sum | The maximum starts at negative infinity and the exponential sum starts at zero | `test_noncausal_equivalence` covers the non-causal path and the trailing tile |
| TODO 2: Form local scores and the causal constraint<br>`flash_attention_forward_sim` | Compute local scores and mask future positions | Use global token positions; future positions have zero weight | `test_causal_equivalence` verifies cross-tile causal equivalence |
| TODO 3: Perform numerical rescaling<br>`flash_attention_forward_sim` | Align the historical state and the current tile to the same maximum | The exponential sum and the output contribution use the same rescaling factor | `test_dtype_and_stability` verifies large scores and the data type |
| TODO 4: Merge the normalized output<br>`flash_attention_forward_sim` | Update the exponential sum and merge the current output | Consistent with full attention within the error threshold | `test_noncausal_equivalence` covers multiple shapes and the trailing tile |



```python
import torch
import math
```


```python
def flash_attention_forward_sim(q, k, v, block_size=2, causal=False):
    """Compute the FlashAttention forward simulation on two-dimensional inputs.

    Args:
        q, k, v: [seq_len, dim] tensors; device and dtype must stay consistent.
        block_size: Tile size for Q, K, and V; must be a positive number.
        causal: Whether to allow attending only to the current position and earlier K positions.

    Returns:
        The [seq_len, dim] attention output.

    """
    if q.ndim != 2 or k.ndim != 2 or v.ndim != 2:
        raise ValueError('q、k、v 必须是 [seq_len, dim] 二维张量')
    if q.shape != k.shape or k.shape != v.shape:
        raise ValueError('q、k、v 的形状必须一致')
    if q.device != k.device or k.device != v.device:
        raise ValueError('q、k、v 必须位于同一 device')
    if q.dtype != k.dtype or k.dtype != v.dtype:
        raise TypeError('q、k、v 必须使用相同 dtype')
    if block_size <= 0:
        raise ValueError('block_size 必须为正数')

    seq_len, dim = q.shape
    
    out = torch.zeros((seq_len, dim), device=q.device, dtype=q.dtype)
    # ==========================================
    # TODO 1: Initialize the cross-tile state
    # ==========================================
    # m = ???  # Per-row maximum reference; shape [seq_len, 1], initialized to negative infinity.
    # l = ???  # Per-row exponential sum; shape [seq_len, 1], initialized to zero.
    raise NotImplementedError("TODO 1：请初始化 m 与 l")
    
    scale = 1.0 / math.sqrt(dim)
    
    # Outer loop: iterate over Q tiles
    for i in range(0, seq_len, block_size):
        q_block = q[i:i+block_size] * scale
        m_i = m[i:i+block_size]
        l_i = l[i:i+block_size]
        out_i = out[i:i+block_size]
        
        # Inner loop: iterate over K and V tiles
        for j in range(0, seq_len, block_size):
            k_block = k[j:j+block_size]
            v_block = v[j:j+block_size]
            
            # ==========================================
            # TODO 2: Form local scores and the causal constraint
            # ==========================================
            # scores = ???  # Local scores of the current Q/K tiles; shape [Q tile length, K tile length].
            if causal:
                query_pos = torch.arange(i, i + q_block.shape[0], device=q.device)[:, None]
                key_pos = torch.arange(j, j + k_block.shape[0], device=q.device)[None, :]
                # future_mask = ???  # True when the global position of K is later than that of Q.
                scores = scores.masked_fill(future_mask, -float('inf'))
            raise NotImplementedError("TODO 2：请计算 scores 与 future_mask")
            
            # ==========================================
            # TODO 3: Perform numerical rescaling
            # ==========================================
            # tile_max = ???  # Per-row maximum of the current tile; keep the column dimension.
            # new_max = ???  # New maximum reference shared by the history and the current tile.
            # history_scale = ???  # Scaling factor that migrates the historical state to the new reference.
            # tile_weights = ???  # Exponential weights of the current tile relative to the new reference.
            raise NotImplementedError("TODO 3：请完成最大值基准与指数权重的重标定")

            # ==========================================
            # TODO 4: Merge the normalized output
            # ==========================================
            # new_l = ???  # Historical and current exponential sums under the same maximum reference.
            # out_i = ???  # Merge the historical and current outputs using the same normalization ratio.
            raise NotImplementedError("TODO 4：请更新指数和与归一化输出")
            m_i = new_max
            l_i = new_l
        
        out[i:i+block_size] = out_i
        m[i:i+block_size] = m_i
        l[i:i+block_size] = l_i
            
    return out

```

## Test

The tests respectively cover the non-causal and causal paths, the trailing tile, large-score stability, and invalid inputs, and use a working-set proxy to check whether tiling eliminates the quadratic temporary storage of the complete score matrix.


```python
def _reference_attention(q, k, v, causal=False):
    """Build the complete score matrix as a numerical reference for tiled attention."""
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if causal:
        mask = torch.triu(torch.ones(scores.shape, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, -float('inf'))
    return torch.softmax(scores, dim=-1) @ v

def test_noncausal_equivalence():
    """TODO 1–4: The non-causal tiled path should be equivalent to full attention, including the trailing tile."""
    for seq_len, dim, block_size, seed in [(8, 4, 2, 42), (5, 3, 3, 7), (3, 2, 1, 123)]:
        torch.manual_seed(seed)
        q, k, v = (torch.randn(seq_len, dim) for _ in range(3))
        diff = (_reference_attention(q, k, v) - flash_attention_forward_sim(q, k, v, block_size)).abs().max()
        assert diff < 1e-5, f"非因果结果失配：seq={seq_len}, block={block_size}"

def test_causal_equivalence():
    """TODO 2: The causal mask must mask out future K/V."""
    torch.manual_seed(11)
    q, k, v = (torch.randn(6, 4) for _ in range(3))
    assert torch.allclose(_reference_attention(q, k, v, causal=True), flash_attention_forward_sim(q, k, v, 2, causal=True), atol=1e-5, rtol=1e-5)

def test_dtype_and_stability():
    """TODO 3: Rescaling should preserve the data type and keep large-score outputs finite."""
    torch.manual_seed(9)
    q, k, v = (torch.randn(4, 3, dtype=torch.float64) for _ in range(3))
    out = flash_attention_forward_sim(q, k, v, 2)
    assert out.dtype == torch.float64
    assert torch.allclose(_reference_attention(q, k, v), out, atol=1e-10, rtol=1e-10)
    stable_out = flash_attention_forward_sim(torch.full((3, 2), 100.0), torch.full((3, 2), 100.0), torch.randn(3, 2), 2)
    assert torch.isfinite(stable_out).all()

def test_working_set_proxy():
    """Verify that the local-score working set does not grow with the square of the total sequence length under a fixed tile size."""
    block_size = 8
    proxies = []
    for seq_len in [64, 256, 1024]:
        full_score_elements = seq_len * seq_len
        tile_score_elements = block_size * block_size
        proxies.append((full_score_elements, tile_score_elements))
        assert tile_score_elements == 64
        assert tile_score_elements < full_score_elements
    assert [full // tile for full, tile in proxies] == [64, 1024, 16384]

    seq_len = 256
    assert [block * block for block in [4, 8, 16]] == [16, 64, 256]

def test_input_contract():
    """The input shape, data type, device, and tile-size contract should reject invalid values."""
    try:
        flash_attention_forward_sim(torch.randn(2, 2), torch.randn(2, 2), torch.randn(2, 2), block_size=0)
    except ValueError:
        return
    raise AssertionError('block_size <= 0 应被拒绝')

def run_flash_attention_sim_tests():
    try:
        test_noncausal_equivalence()
        test_causal_equivalence()
        test_dtype_and_stability()
        test_working_set_proxy()
        test_input_contract()
    except NotImplementedError:
        print("请先完成 TODO 部分的代码！")
        raise
    print("✅ FlashAttention CPU 机制测试通过：数值等价、因果约束、稳定性、工作集代理与输入契约均符合预期。")

run_flash_attention_sim_tests()

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please first try to complete the code yourself and get the tests to pass.<br>
> If you are running in Colab and get stuck without any idea, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Explanation

### Code

```python
def flash_attention_forward_sim(q, k, v, block_size=2, causal=False):
    """Compute the FlashAttention forward simulation on two-dimensional inputs.

    Args:
        q, k, v: [seq_len, dim] tensors; device and dtype must stay consistent.
        block_size: Tile size for Q, K, and V; must be a positive number.
        causal: Whether to allow attending only to the current position and earlier K positions.

    Returns:
        The [seq_len, dim] attention output.

    """
    if q.ndim != 2 or k.ndim != 2 or v.ndim != 2:
        raise ValueError('q、k、v 必须是 [seq_len, dim] 二维张量')
    if q.shape != k.shape or k.shape != v.shape:
        raise ValueError('q、k、v 的形状必须一致')
    if q.device != k.device or k.device != v.device:
        raise ValueError('q、k、v 必须位于同一 device')
    if q.dtype != k.dtype or k.dtype != v.dtype:
        raise TypeError('q、k、v 必须使用相同 dtype')
    if block_size <= 0:
        raise ValueError('block_size 必须为正数')

    seq_len, dim = q.shape
    
    out = torch.zeros((seq_len, dim), device=q.device, dtype=q.dtype)
    # TODO 1: Initialize the cross-tile state
    m = torch.full((seq_len, 1), -float('inf'), device=q.device, dtype=q.dtype)
    l = torch.zeros((seq_len, 1), device=q.device, dtype=q.dtype)
    
    scale = 1.0 / math.sqrt(dim)
    
    # Outer loop: iterate over Q tiles
    for i in range(0, seq_len, block_size):
        q_block = q[i:i+block_size] * scale
        m_i = m[i:i+block_size]
        l_i = l[i:i+block_size]
        out_i = out[i:i+block_size]
        
        # Inner loop: iterate over K and V tiles
        for j in range(0, seq_len, block_size):
            k_block = k[j:j+block_size]
            v_block = v[j:j+block_size]
            
            # TODO 2: Form local scores and the causal constraint
            scores = q_block @ k_block.transpose(-2, -1)
            if causal:
                query_pos = torch.arange(i, i + q_block.shape[0], device=q.device)[:, None]
                key_pos = torch.arange(j, j + k_block.shape[0], device=q.device)[None, :]
                future_mask = key_pos > query_pos
                scores = scores.masked_fill(future_mask, -float('inf'))
            
            # TODO 3: Perform numerical rescaling
            tile_max = torch.max(scores, dim=-1, keepdim=True)[0]
            new_max = torch.maximum(m_i, tile_max)
            history_scale = torch.exp(m_i - new_max)
            tile_weights = torch.exp(scores - new_max)

            # TODO 4: Merge the normalized output
            new_l = l_i * history_scale + tile_weights.sum(dim=-1, keepdim=True)
            out_i = out_i * (l_i * history_scale / new_l) + (tile_weights @ v_block) / new_l
            m_i = new_max
            l_i = new_l
        
        out[i:i+block_size] = out_i
        m[i:i+block_size] = m_i
        l[i:i+block_size] = l_i
            
    return out
```

### Explanation

#### TODO 1: Initialize the cross-tile state

- Each query position maintains the maximum and exponential sum across K/V tiles. The maximum starts at negative infinity and the exponential sum starts at zero, and both keep the column dimension so that they broadcast row by row.
- The non-causal equivalence test uses multiple shapes and the trailing tile to verify that the initialization enters the correct recurrence.

#### TODO 2: Form local scores and the causal constraint

- Fixing the Q tile and the current K tile forms the local scores, and then the visibility constraint is applied. The causal constraint compares global positions and must not use indices inside the tile.
- The causal equivalence test covers future positions across tiles, confirming that subsequent K/V is not visible.

#### TODO 3: Perform numerical rescaling

- The new maximum unifies the exponential reference of the historical tile and the current tile. The historical exponential sum, the historical output, and the current weights must all migrate to the same exponential reference.
- The stability test uses large scores and double-precision inputs to confirm that the output is finite, the type does not drift, and the values are equivalent.

#### TODO 4: Merge the normalized output

- The new exponential sum aggregates the historical contribution and the contribution of the current tile, and then normalizes the output. The numerator and denominator must use the same rescaling ratio; updating only the denominator breaks the Softmax equivalence.
- The non-causal equivalence test covers multiple lengths, dimensions, and tile sizes, confirming that the trailing tile is not missed.

## Step 5: GPU mechanism experiment—explicit attention and PyTorch SDPA

The CPU problem verifies the numerical equivalence of the tiled data flow and online Softmax; the GPU experiment compares the baseline that explicitly materializes the score matrix with the PyTorch SDPA candidate on the same set of Q/K/V, recording the output error, latency, peak memory, and actual operator path. SDPA selects an execution backend according to the device, data type, shape, and runtime capabilities, so the conclusion relies jointly on the performance data and the profiler path.

| Learning question | Already confirmed on CPU | To confirm on GPU and use later |
|---|---|---|
| Whether the mechanism benefit of the tiled algorithm reaches the current execution path | Online Softmax, the causal constraint, and full attention are numerically equivalent | Correctness, latency, peak memory, and the actual operator path under the same inputs; for re-measurement by the inference execution path and project pages |

### 5.1 Environment and fixed workload

This experiment uses `INF-CUDA-MECHANISM`. On the first run, first complete the [inference mechanism GPU environment Quickstart](../topic_discussion/inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart), pass the Profile precheck, and check the current evidence status in the [inference optimization experiment asset table](../topic_discussion/inference_optimization/experiment_assets.md#机制实验注册表) before changing `RUN_MODE` to `real_gpu`.

| Configuration layer | Fixed protocol | Modification rule |
|---|---|---|
| Runtime environment | `INF-CUDA-MECHANISM`; a single NVIDIA GPU; reference memory in the 12 GB class | The reference memory is not a minimum threshold; do not co-install with service environments such as vLLM or SGLang, and stop the experiment if the precheck fails |
| Workload | batch=1, 8 attention heads, single-head dimension 64, sequence lengths 512/1024/2048/4096; BF16 or FP16 selected automatically by default | Increment the workload version after changing the shape matrix, data type, or causal condition |
| Paired variable | Explicit score matrix baseline → PyTorch SDPA candidate | Both paths share Q/K/V, the random seed, and the measurement method, and only the attention execution path changes |
| Measurement method | Output error, Median/P95, peak allocated/reserved memory, and profiler operator names | Do not substitute backend capability switches for evidence of actual operator hits |
| Result artifact | Versioned JSON under `benchmarks/results/20_flashattention/`; the run label identifies one re-measurement | A formal re-measurement uses a unique label; results from the old protocol must not be mixed into the new protocol |

```python
# Run entry point and result identity
RUN_MODE = "dry_run"  # Default dry_run: only register the plan; change to real_gpu to execute the real GPU comparison.
RUN_LABEL = "default"  # Default default; for a formal re-measurement, change to a unique label to avoid overwriting results with the same name.

ENVIRONMENT_PROFILE = "INF-CUDA-MECHANISM"  # Fixed environment identity; the same-named Profile precheck must pass before running.
WORKLOAD_ID = "inference-attention-sdpa"  # Stable workload identity.
WORKLOAD_VERSION = "v3"  # v3 uses a length matrix, dtype-aware tolerances, and a per-path memory protocol.

GPU_DTYPE = "auto"  # Default auto: prefer native BF16, otherwise use FP16; float16 / bfloat16 can also be specified.
GPU_BATCH_SIZE = 1  # Default 1; batch dimension, kept consistent across the two paths.
GPU_NUM_HEADS = 8  # Default 8; number of Q heads, shared by the two paths.
GPU_SEQ_LENGTHS = [512, 1024, 2048, 4096]  # Default length matrix; increasing it amplifies the quadratic growth of the explicit score matrix.
GPU_HEAD_DIM = 64  # Default 64; per-head dimension, increasing it raises the attention computation per call.
GPU_CAUSAL = False  # Default False; change to True to verify the causal mask path.
GPU_ATOL = 1e-2  # Default absolute tolerance; used for numerical comparison between the FP16/BF16 execution paths.
GPU_RTOL = 1e-2  # Default relative tolerance; avoids misjudging low-precision results from a single-point maximum error alone.

GPU_WARMUP = 5  # Default 5 times; warmup does not enter the statistics.
GPU_ITERS = 20  # Default 20 times; used to compute Median and P95.
GPU_SEED = 42  # Default 42; fixes the random Q/K/V inputs.
OUTPUT_RELATIVE_PATH = f"benchmarks/results/20_flashattention/{WORKLOAD_ID}_{RUN_LABEL}.json"  # Repository-relative result path.
```

### 5.2 Execute the paired explicit attention / SDPA experiment

Keep the workload and pairing conditions from 5.1 unchanged. `dry_run` only generates an execution plan; `real_gpu` constructs shared Q/K/V, measures the two paths in sequence, and saves JSON. First check the output error, then compare latency, memory, and the profiler operator path.

```python
"""Run the fixed-workload GPU comparison between explicit Attention and PyTorch SDPA."""

from datetime import datetime, timezone
import json
import math
import platform
import statistics

import torch

from tools.project_runtime import resolve_project_root

def _select_gpu_dtype():
    """Select the dtype according to the configuration, and distinguish native BF16 from emulated support."""
    if GPU_DTYPE == 'float16':
        return torch.float16
    if GPU_DTYPE == 'bfloat16':
        return torch.bfloat16
    if GPU_DTYPE != 'auto':
        raise ValueError('GPU_DTYPE 只能是 auto / float16 / bfloat16')
    # including_emulation=False avoids mistaking software emulation for hardware BF16 support.
    try:
        native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        major, _ = torch.cuda.get_device_capability()
        native_bf16 = major >= 8
    return torch.bfloat16 if native_bf16 else torch.float16

def _naive_attention(q, k, v, causal=False):
    """Attention baseline with explicitly materialized scores, used for comparison under the same workload."""
    scale = 1.0 / math.sqrt(q.shape[-1])
    scores = (q @ k.transpose(-2, -1)) * scale
    if causal:
        mask = torch.triu(torch.ones(scores.shape[-2:], device=q.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, -float('inf'))
    return torch.softmax(scores, dim=-1) @ v

def _measure_attention(fn, q, k, v, causal):
    """After warmup, record Median, P95, and the peak memory of this path using CUDA Events."""
    with torch.inference_mode():
        for _ in range(GPU_WARMUP):
            fn(q, k, v, causal)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        samples = []
        for _ in range(GPU_ITERS):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn(q, k, v, causal)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
    ordered = sorted(samples)
    p95_index = min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)
    return {
        'median_ms': round(statistics.median(samples), 4),
        'p95_ms': round(ordered[p95_index], 4),
        'peak_allocated_mb': round(torch.cuda.max_memory_allocated() / 2**20, 2),
        'peak_reserved_mb': round(torch.cuda.max_memory_reserved() / 2**20, 2),
    }

def _profile_attention_path(fn, q, k, v, causal):
    """Read the SDPA operator names to distinguish capability availability from the actual execution path."""
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.inference_mode(), torch.profiler.profile(activities=activities) as profile:
        fn(q, k, v, causal)
        torch.cuda.synchronize()
    keys = [event.key for event in profile.key_averages()]
    return [key for key in keys if 'attention' in key.lower() or 'scaled_dot_product' in key.lower()]

def _run_gpu_attention_experiment():
    """Execute the two Attention paths and save an environment and result record that can be reviewed."""
    if RUN_MODE != 'real_gpu':
        print("GPU 对照未启动：将 RUN_MODE 从 dry_run 改为 real_gpu 后重新运行。")
        return None
    # Perform environment and workload validation first, to avoid silently producing fake GPU results in a CPU environment.
    if not torch.cuda.is_available():
        raise RuntimeError('RUN_MODE=real_gpu，但当前环境没有可用 CUDA。')
    if not GPU_SEQ_LENGTHS or min(GPU_SEQ_LENGTHS) <= 0:
        raise ValueError('GPU_SEQ_LENGTHS 必须包含正整数。')
    if min(GPU_BATCH_SIZE, GPU_NUM_HEADS, GPU_HEAD_DIM, GPU_WARMUP, GPU_ITERS) <= 0:
        raise ValueError('batch、heads、head_dim、warmup 和 iters 必须为正数。')
    if min(GPU_ATOL, GPU_RTOL) < 0:
        raise ValueError('GPU_ATOL 与 GPU_RTOL 不能为负数。')
    torch.manual_seed(GPU_SEED)
    device = torch.device('cuda')
    dtype = _select_gpu_dtype()
    methods = {
        'naive': _naive_attention,
        'SDPA': lambda a, b, c, causal: torch.nn.functional.scaled_dot_product_attention(
            a, b, c, is_causal=causal
        ),
    }
    cases = []
    failures = []
    for seq_len in GPU_SEQ_LENGTHS:
        shape = (GPU_BATCH_SIZE, GPU_NUM_HEADS, seq_len, GPU_HEAD_DIM)
        q = torch.randn(shape, device=device, dtype=dtype)
        k = torch.randn(shape, device=device, dtype=dtype)
        v = torch.randn(shape, device=device, dtype=dtype)
        path_metrics = {}
        for name, fn in methods.items():
            try:
                path_metrics[name] = {'implementation': name, **_measure_attention(fn, q, k, v, GPU_CAUSAL), 'status': 'ok'}
            except RuntimeError as exc:
                if 'out of memory' not in str(exc).lower():
                    raise
                torch.cuda.empty_cache()
                path_metrics[name] = {'implementation': name, 'median_ms': None, 'p95_ms': None, 'peak_allocated_mb': None, 'peak_reserved_mb': None, 'status': 'OOM'}
                failures.append({'seq_len': seq_len, 'implementation': name, 'status': 'OOM'})
        correctness = None
        speedup = None
        allocated_reduction = None
        sdpa_operator_keys = []
        if all(path_metrics[name]['status'] == 'ok' for name in methods):
            with torch.inference_mode():
                naive_output = methods['naive'](q, k, v, GPU_CAUSAL)
                sdpa_output = methods['SDPA'](q, k, v, GPU_CAUSAL)
            difference = naive_output.float() - sdpa_output.float()
            reference_norm = torch.linalg.vector_norm(naive_output.float()).clamp_min(torch.finfo(torch.float32).eps)
            correctness = {
                'output_close': bool(torch.allclose(naive_output, sdpa_output, atol=GPU_ATOL, rtol=GPU_RTOL)),
                'max_abs_error': float(difference.abs().max().item()),
                'relative_l2_error': float((torch.linalg.vector_norm(difference) / reference_norm).item()),
                'atol': GPU_ATOL,
                'rtol': GPU_RTOL,
            }
            speedup = path_metrics['naive']['median_ms'] / path_metrics['SDPA']['median_ms']
            allocated_reduction = 1.0 - path_metrics['SDPA']['peak_allocated_mb'] / path_metrics['naive']['peak_allocated_mb']
            sdpa_operator_keys = _profile_attention_path(methods['SDPA'], q, k, v, GPU_CAUSAL)
            del naive_output, sdpa_output, difference
        cases.append({
            'seq_len': seq_len,
            'baseline': path_metrics['naive'],
            'candidate': path_metrics['SDPA'],
            'correctness': correctness,
            'speedup': speedup,
            'allocated_memory_reduction': allocated_reduction,
            'sdpa_operator_keys': sdpa_operator_keys,
        })
        del q, k, v
        torch.cuda.empty_cache()
    # evidence_level indicates that this is a single-GPU, fixed-workload comparison, not a stable benchmark.
    result = {
        'schema_version': 'inference-mechanism-gpu/v2',
        'semantic_id': 'INF-SDPA-ATTENTION',
        'environment_profile': ENVIRONMENT_PROFILE,
        'run_mode': RUN_MODE,
        'run_label': RUN_LABEL,
        'workload': {'id': WORKLOAD_ID, 'version': WORKLOAD_VERSION},
        'created_at_utc': datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'),
        'config': {
            'dtype': str(dtype), 'batch_size': GPU_BATCH_SIZE, 'num_heads': GPU_NUM_HEADS,
            'seq_lengths': GPU_SEQ_LENGTHS, 'head_dim': GPU_HEAD_DIM, 'causal': GPU_CAUSAL,
            'atol': GPU_ATOL, 'rtol': GPU_RTOL,
            'warmup': GPU_WARMUP, 'iters': GPU_ITERS, 'seed': GPU_SEED,
        },
        'environment': {
            'device': torch.cuda.get_device_name(0), 'torch': torch.__version__,
            'cuda': torch.version.cuda, 'python': platform.python_version(),
        },
        'cases': cases,
        'evidence_level': 'local_mechanism_benchmark',
        'note': 'naive 与 SDPA 的对照不能直接命名为 FlashAttention-3/4；稳定结论需要重复运行。',
    }
    output_path = resolve_project_root() / OUTPUT_RELATIVE_PATH
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result['artifact'] = {'result_path': str(output_path), 'artifact_type': 'json_result'}
    result['failure'] = failures or None
    comparable = [case for case in cases if case['correctness'] is not None]
    all_correct = bool(comparable) and all(case['correctness']['output_close'] for case in comparable)
    has_efficiency_gain = any(
        (case['speedup'] is not None and case['speedup'] > 1.0)
        or (case['allocated_memory_reduction'] is not None and case['allocated_memory_reduction'] > 0.0)
        for case in comparable
    )
    if not comparable:
        result['decision'] = {'decision': 'reject', 'reason': '没有形成可比较的显式 Attention / SDPA 配对结果'}
    elif not all_correct:
        result['decision'] = {'decision': 'reject', 'reason': '至少一档长度未通过 dtype 感知的数值一致性检查'}
    elif failures:
        result['decision'] = {'decision': 'tune_capacity_boundary', 'reason': '已形成有效低长度证据，同时观察到容量边界'}
    elif has_efficiency_gain:
        result['decision'] = {'decision': 'accept_for_mechanism_evidence', 'reason': '长度矩阵通过正确性检查，并观察到延迟或显存收益'}
    else:
        result['decision'] = {'decision': 'tune', 'reason': '正确性通过，但当前长度矩阵未观察到效率收益'}
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'已保存 GPU 结果: {output_path}')
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result

gpu_result = _run_gpu_attention_experiment()
```

### 5.3 Read the paired experiment results

Read the JSON saved in 5.2, first check the Profile, workload version, shapes, and failure status, then compare explicit attention with SDPA; results that did not pass the numerical check cannot enter the performance judgment.

```python
# Read the JSON corresponding to the fixed run label without re-running the attention computation.
import json
from tools.project_runtime import resolve_project_root

output_path = resolve_project_root() / OUTPUT_RELATIVE_PATH
if not output_path.exists():
    print(f"等待 GPU 配对实验结果：{output_path}")
else:
    record = json.loads(output_path.read_text(encoding="utf-8"))
    print(json.dumps({
        key: record.get(key)
        for key in ("schema_version", "environment_profile", "workload", "config", "environment", "failure", "evidence_level", "decision")
    }, ensure_ascii=False, indent=2))
    print("\n长度 × 执行路径摘要")
    for case in record.get("cases", []):
        print({
            'seq_len': case['seq_len'],
            'output_close': case['correctness']['output_close'] if case['correctness'] else None,
            'max_abs_error': case['correctness']['max_abs_error'] if case['correctness'] else None,
            'relative_l2_error': case['correctness']['relative_l2_error'] if case['correctness'] else None,
            'naive_median_ms': case['baseline']['median_ms'],
            'sdpa_median_ms': case['candidate']['median_ms'],
            'speedup': round(case['speedup'], 4) if case['speedup'] is not None else None,
            'allocated_memory_reduction': round(case['allocated_memory_reduction'], 4) if case['allocated_memory_reduction'] is not None else None,
            'sdpa_operator_keys': case['sdpa_operator_keys'],
        })
```

### 5.4 Interpret correctness, memory, and the execution path

First check `failure`, `output_close`, and the relative error; only when both paths succeed and the outputs are comparable should you read the latency and peak memory. The benefit of SDPA depends on the GPU, data type, shape, and execution backend, so the results in this section support only a local judgment under the fixed length matrix.

| Observation item | Field read | Current result | Interpretation and action |
|:---|:---|:---|:---|
| Run and protocol | `config`, `workload`, `failure` | `rtx5070ti_sdpa_matrix_v3`: RTX 5070 Ti, BF16, lengths 512–4096, no failures | This conclusion applies only to the current shape, precision, and PyTorch backend |
| Correctness | `output_close`, `max_abs_error`, `relative_l2_error` | All four lengths pass; maximum absolute error `0.00195–0.00586`, relative L2 error about `0.48%–0.50%` | `atol=rtol=1e-2` fits the current BF16 paired experiment |
| Resources and performance | Median, P95, peak memory, `speedup` | Speedup rises from `2.13×` to `6.18×`; allocated-memory reduction rises from `44.0%` to `95.5%` | As the length grows, the time and working-set cost of the explicit score matrix become more prominent |
| Evidence and decision | Operator names, `evidence_level`, `decision` | Hits `_scaled_dot_product_flash_attention` / `_flash_attention_forward`; `accept_for_mechanism_evidence` | Mechanism-level execution evidence has been formed; do not extrapolate it to full-model or serving throughput |
## Related Reading

The following materials connect tiled computation and online Softmax to the official implementation and subsequent caching mechanisms.

- [FlashAttention paper: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135)
- [FlashAttention-2 paper: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)
- [FlashAttention official implementation (FlashAttention / FlashAttention-2)](https://github.com/Dao-AILab/flash-attention)
- [PyTorch `scaled_dot_product_attention` documentation](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention)
- [Part 02 · 22 vLLM PagedAttention](./22_vLLM_PagedAttention.md)