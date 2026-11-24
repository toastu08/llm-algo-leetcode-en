# 44. Local Sliding and Sparse Attention | 局部、滑动窗口与稀疏注意力

**Difficulty:** Medium | **Environment:** CPU-first | **Tags:** `Attention`, `long context`, `sparse access`

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/44_Local_Sliding_and_Sparse_Attention.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Standard attention lets every token read all historical positions, so it can build global dependencies, but as the sequence becomes longer, the computation and the intermediate score matrix also grow quickly. The shared idea of local, sliding-window, and block-sparse attention is not to change the semantics of Q/K/V but to change which keys (K) each query (Q) is allowed to access.

This section compares how three access patterns trade off among global information, theoretical connection count, and long-context cost, and uses a mask to verify the core mechanism of "what is allowed to be accessed". It provides a shared access-pattern language for later architecture evolution, long-context inference, and sparse operator implementation.

**Keywords:** `dense attention`, `sliding window`, `block sparse`, `access mask`

## Prerequisite Reading

**Introduction:** First understand Q/K/V, the causal mask, and multi-head shapes, then compare how different access ranges limit the historical positions each query can read.

- [Part 02 · 04 Attention (MHA / GQA)](./04_Attention_MHA_GQA.md)
- [LLM Architecture Evolution · Attention Evolution](../topic_discussion/llm_architecture_evolution/04_attention_evolution.md)

### Step 1: The access range of attention

The same set of Q/K/V can be paired with different access rules. Dense causal attention keeps the full history; a sliding window keeps the nearest neighborhood; regular block sparsity keeps a few long-range shortcuts beyond the local connections. They first change which historical keys the current query can directly read, and only then change the connection ledger, the state size, and the execution path.

![Access ranges of dense, sliding-window, and block-sparse attention](../public/02_PyTorch_Algorithms/44_attention_access_patterns.svg)

### Step 2: From access rules to the theoretical connection count

Let the sequence length be `L` and the window width be `w`. The autoregressive pattern always requires that "the key position is not later than the query position": dense attention keeps the full causal triangle; a sliding window keeps only the most recent `w` historical positions; regular block sparsity first selects block pairs and then filters future positions inside the blocks; selective sparsity lets content or retrieval results decide the long-range connections.

| Access pattern | Positions each query can read | Causal connection count | Main risk |
| --- | --- | --- | --- |
| Dense causal attention | All history and the current position | `L(L+1)/2` | The score matrix and memory access grow quickly on long sequences |
| Sliding window | The most recent `min(w, t+1)` positions | `wL - w(w-1)/2` (`L ≥ w`) | Long-distance dependencies beyond the window cannot be reached directly by a single layer |
| Regular block sparsity | Pre-specified local or long-range block pairs | Determined by the active block pairs and the causal filter | Irregular patterns may be hard to map onto an efficient compute kernel |
| Selective sparsity | Positions selected by content or retrieval | Related to the number of selections and the hit rate | A wrong selection misses critical context |

The connection count is a structural ledger, not a speed promise: the actual benefit also depends on whether the tensor shapes, the mask representation, the compute kernel, and the execution backend can exploit this rule.

### Step 3: Reachability and trade-offs in long contexts

A local window reduces the **direct access range of a single layer**; it does not mean that long-distance information can never affect the current position: if every layer is allowed to look back `w-1` positions, then after stacking multiple layers the information can propagate layer by layer. For two tokens at distance `d`, covering it requires at least `ceil(d / (w-1))` layers; the longer this path, the more the cross-position information transfer depends on the model keeping an effective representation in the intermediate layers. Block or selective sparsity can add long-range shortcuts, but only on the premise that the activated block or position really contains the information the task needs.

The connection count or mask density can only indicate "what is allowed to be seen". When comparing long-context schemes, you should also record task quality inside and outside the training length separately, and measure latency and memory under a fixed model, shape, and backend.

| Observation angle | Dense attention | Local / sliding window | Block / selective sparsity |
| --- | --- | --- | --- |
| Direct dependency of a single layer | Full history | The most recent `w` positions | Specified or dynamically selected positions |
| Arrival of long-range information at the current token | Direct read | Multi-layer local propagation | Depends on whether the long-range block / position is selected |
| Connection and state size | Grows with the full triangle | Shrinks with the window | Depends on the active blocks or the number of selections |
| Follow-up evidence | Long-dependency task quality, latency, memory | Distance coverage, long-dependency quality, latency | Selection hit rate, long-dependency quality, regular sparse kernel evidence |

![Local windows propagate through layer stacking, and sparse shortcuts shorten the long-range path](../public/02_PyTorch_Algorithms/44_sparse_reachability.svg)

### Step 4: Implement the access mask, the connection ledger, and the propagation depth

The problem area splits the access policy into four verifiable mechanisms: local causal visibility, block-pair visibility, the connection ledger, and how many layers of propagation long-distance information needs under a local window. The skeleton provides the input checks; all outputs are CPU mechanism ledgers, and the later GPU cells record the cost of the current SDPA execution path.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|---|---|---|---|
| TODO 1: Construct the local causal mask<br>`build_local_causal_mask` | Apply the causal order and the local window constraint at the same time | The output is a boolean `[L,L]` mask; future positions and positions outside the window are both invisible | `test_local_causal_visibility` covers in-window, future, and out-of-window positions |
| TODO 2: Activate the block-sparse region<br>`build_block_sparse_mask` | Map legal block pairs to token-level visible regions | The region shape matches the current block boundary; the causal filter must not be bypassed | `test_block_sparse_pairs_and_bounds` and `test_block_sparse_causal_filter` cover legal, empty, out-of-range, and future blocks |
| TODO 3: Compute the connection ledger<br>`summarize_access` | Count visible connections, total connections, and density | The counts are integers; the density lies in `[0,1]` | `test_access_summary` compares against the exact count of a known local mask |
| TODO 4: Estimate the minimum number of propagation layers<br>`min_local_propagation_layers` | Convert the distance and the per-layer coverage into a layer count | Distance 0 returns 0; a non-zero distance is unreachable when the window is 1 | `test_local_propagation_layers` covers adjacent, long-distance, unreachable, and invalid inputs |


```python
import numpy as np

```


```python
def build_local_causal_mask(seq_len: int, window_size: int) -> np.ndarray:
    """Return a boolean [query, key] mask; True means the current position is allowed to read that key."""
    if not isinstance(seq_len, int) or not isinstance(window_size, int) or seq_len <= 0 or window_size <= 0:
        raise ValueError('seq_len 和 window_size 必须为正整数')
    # ==========================================
    # TODO 1: Construct the local causal mask
    # mask = ???  # [seq_len, seq_len] boolean array; keep only keys inside the window and no later than the query position
    # ==========================================
    raise NotImplementedError('TODO 1：请构造局部因果掩码')
    return mask
def build_block_sparse_mask(
    seq_len: int, block_size: int, active_block_pairs: set[tuple[int, int]], causal: bool = True
) -> np.ndarray:
    """Build a block-sparse mask from (query_block, key_block); when causal=True, mask out future positions."""
    if seq_len <= 0 or block_size <= 0:
        raise ValueError('seq_len 和 block_size 必须为正整数')
    num_blocks = (seq_len + block_size - 1) // block_size
    mask = np.zeros((seq_len, seq_len), dtype=bool)
    for query_block, key_block in active_block_pairs:
        if not (0 <= query_block < num_blocks and 0 <= key_block < num_blocks):
            raise ValueError('active_block_pairs 包含越界 block')
        if causal and key_block > query_block:
            raise ValueError('因果 block 稀疏不能激活未来 block')
        q_start, q_end = query_block * block_size, min((query_block + 1) * block_size, seq_len)
        k_start, k_end = key_block * block_size, min((key_block + 1) * block_size, seq_len)
        # ==========================================
        # TODO 2: Activate the block-sparse region
        # block_mask = ???  # [q_end-q_start, k_end-k_start] boolean array; the current block pair is fully visible
        # ==========================================
        raise NotImplementedError('TODO 2：请激活块稀疏区域')
        mask[q_start:q_end, k_start:k_end] = block_mask
    if causal:
        mask &= np.tri(seq_len, dtype=bool)
    return mask
def summarize_access(mask: np.ndarray) -> dict[str, int | float]:
    """Count the visible connections and the relative density; do not write theoretical sparsity as a real kernel speedup."""
    if mask.ndim != 2 or mask.shape[0] != mask.shape[1] or mask.dtype != bool:
        raise ValueError('mask 必须是方形 bool 数组')
    # ==========================================
    # TODO 3: Compute the connection ledger
    # visible_pairs = ???  # number of True connections in mask, integer
    # total_pairs = ???  # total number of entries in the square access matrix, integer
    # density = ???  # fraction of visible connections, range [0, 1]
    # ==========================================
    raise NotImplementedError('TODO 3：请计算连接账本')
    return {'visible_pairs': visible_pairs, 'total_pairs': total_pairs, 'density': density}


def min_local_propagation_layers(distance: int, window_size: int) -> int | float:
    """Return the minimum number of layers a local window needs to propagate historical information at distance `distance` to the current position.

    Each layer propagates at most window_size - 1 positions forward; returning float('inf') means that with a window of 1, information cannot propagate across positions.
    """
    if not isinstance(distance, int) or not isinstance(window_size, int) or distance < 0 or window_size <= 0:
        raise ValueError('distance 必须为非负整数，window_size 必须为正整数')
    if distance == 0:
        return 0
    if window_size == 1:
        return float('inf')
    # ==========================================
    # TODO 4: Estimate the minimum number of propagation layers
    # step_per_layer = ???  # maximum number of positions propagated forward per layer, must be positive
    # layers = ???  # number of layers rounded up, required to cover distance
    # ==========================================
    raise NotImplementedError('TODO 4：请估算最少传播层数')
    return layers

```


```python
# Test access invariants: the causal window must not leak the future, block pairs must take effect exactly, and the ledger counts only the connections in the mask.
def test_local_causal_visibility():
    """Verify that in-window history is visible, while future and out-of-window history are invisible."""
    mask = build_local_causal_mask(5, 2)
    assert mask[3, 3] and mask[3, 2]
    assert not mask[3, 1] and not mask[2, 3]

def test_block_sparse_pairs_and_bounds():
    """Verify the specified block pairs and out-of-range inputs."""
    mask = build_block_sparse_mask(4, 2, {(0, 0), (1, 0)})
    assert mask[1, 0] and mask[3, 0] and not mask[0, 1] and not mask[0, 3]
    assert not build_block_sparse_mask(4, 2, set()).any()
    try:
        build_block_sparse_mask(4, 2, {(2, 0)})
    except ValueError:
        return
    raise AssertionError('越界 block 必须拒绝')

def test_block_sparse_causal_filter():
    """Verify that causal mode rejects future blocks; bidirectional mode can keep them explicitly."""
    try:
        build_block_sparse_mask(4, 2, {(0, 1)})
    except ValueError:
        pass
    else:
        raise AssertionError('因果 block 稀疏不应激活未来 block')
    bidirectional = build_block_sparse_mask(4, 2, {(0, 1)}, causal=False)
    assert bidirectional[0, 2]

def test_access_summary():
    """Verify that the connection count and density agree with the mask."""
    summary = summarize_access(build_local_causal_mask(4, 2))
    assert summary == {'visible_pairs': 7, 'total_pairs': 16, 'density': 7 / 16}

test_local_causal_visibility()
test_block_sparse_pairs_and_bounds()
test_block_sparse_causal_filter()
def test_local_propagation_layers():
    """Verify the multi-layer propagation range and the unreachable boundary of the local window."""
    assert min_local_propagation_layers(0, 1) == 0
    assert min_local_propagation_layers(1, 2) == 1
    assert min_local_propagation_layers(5, 3) == 3
    assert min_local_propagation_layers(1, 1) == float('inf')
    try:
        min_local_propagation_layers(-1, 2)
    except ValueError:
        return
    raise AssertionError('负距离必须拒绝')

test_access_summary()
test_local_propagation_layers()
print('✅ 局部与稀疏 Attention 访问机制测试通过。')

```

---

🛑 **STOP HERE** 🛑

Complete the problem area and pass the tests first, then continue to the reference code and analysis.

---

## Reference Code and Analysis

### Code


```python
def build_local_causal_mask(seq_len: int, window_size: int) -> np.ndarray:
    """Return a boolean [query, key] mask; True means the current position is allowed to read that key."""
    if not isinstance(seq_len, int) or not isinstance(window_size, int) or seq_len <= 0 or window_size <= 0:
        raise ValueError('seq_len 和 window_size 必须为正整数')
    # TODO 1: Construct the local causal mask
    query, key = np.indices((seq_len, seq_len))
    mask = (key <= query) & ((query - key) < window_size)
    return mask

def build_block_sparse_mask(
    seq_len: int, block_size: int, active_block_pairs: set[tuple[int, int]], causal: bool = True
) -> np.ndarray:
    """Build a block-sparse mask from (query_block, key_block); when causal=True, mask out future positions."""
    if seq_len <= 0 or block_size <= 0:
        raise ValueError('seq_len 和 block_size 必须为正整数')
    num_blocks = (seq_len + block_size - 1) // block_size
    mask = np.zeros((seq_len, seq_len), dtype=bool)
    for query_block, key_block in active_block_pairs:
        if not (0 <= query_block < num_blocks and 0 <= key_block < num_blocks):
            raise ValueError('active_block_pairs 包含越界 block')
        if causal and key_block > query_block:
            raise ValueError('因果 block 稀疏不能激活未来 block')
        q_start, q_end = query_block * block_size, min((query_block + 1) * block_size, seq_len)
        k_start, k_end = key_block * block_size, min((key_block + 1) * block_size, seq_len)
        # TODO 2: Activate the block-sparse region
        block_mask = np.ones((q_end - q_start, k_end - k_start), dtype=bool)
        mask[q_start:q_end, k_start:k_end] = block_mask
    if causal:
        mask &= np.tri(seq_len, dtype=bool)
    return mask

def summarize_access(mask: np.ndarray) -> dict[str, int | float]:
    """Count the visible connections and the relative density; do not write theoretical sparsity as a real kernel speedup."""
    if mask.ndim != 2 or mask.shape[0] != mask.shape[1] or mask.dtype != bool:
        raise ValueError('mask 必须是方形 bool 数组')
    # TODO 3: Compute the connection ledger
    visible_pairs = int(mask.sum())
    total_pairs = mask.size
    density = visible_pairs / total_pairs
    return {'visible_pairs': visible_pairs, 'total_pairs': total_pairs, 'density': density}


def min_local_propagation_layers(distance: int, window_size: int) -> int | float:
    """Return the minimum number of layers a local window needs to propagate historical information at distance `distance` to the current position.

    Each layer propagates at most window_size - 1 positions forward; returning float('inf') means that with a window of 1, information cannot propagate across positions.
    """
    if not isinstance(distance, int) or not isinstance(window_size, int) or distance < 0 or window_size <= 0:
        raise ValueError('distance 必须为非负整数，window_size 必须为正整数')
    # TODO 4: Estimate the minimum number of propagation layers
    step_per_layer = window_size - 1
    if distance == 0:
        return 0
    if window_size == 1:
        return float('inf')
    return (distance + step_per_layer - 1) // step_per_layer

```

### Analysis

#### TODO 1: Construct the local causal access mask

- Local causal visibility satisfies both `key <= query` and `query-key < window_size`; keeping only one of them would wrongly leak the future or out-of-window history.

#### TODO 2: Construct the block-sparse access mask

- The block pairs first determine the candidate regions, and future positions are then filtered according to `causal`. Therefore the same set of blocks cannot be reused directly across autoregressive and bidirectional tasks.

#### TODO 3: Summarize the connection ledger

- `density` describes only the theoretical connection ratio; to judge the benefit you must also fix the model, tensor shapes, and execution backend, and observe latency, memory, and task quality.

#### TODO 4: Estimate the minimum number of propagation layers

- Each layer of a local window propagates information forward by at most `window_size - 1` positions. The propagation depth explains how local attention covers long distances indirectly, but it cannot replace quality verification on real long-dependency tasks.

### Step 5: GPU mechanism experiment — dense attention and sliding-window access

This group of cells compares the prefill calls of dense causal SDPA and an explicit boolean sliding-window mask under the same random Q/K/V, data type, number of attention heads, and sequence length.

| Learning question | Confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Does reducing the access connections translate into an execution benefit? | Verify window visibility, connection count, and propagation range | Compare the storage, latency, and peak memory of the explicit mask; the result is used to decide whether to keep checking the backend and a dedicated sparse kernel |

#### 5.1 Environment and fixed workload

This section uses the `ARCH-CUDA-MECHANISM` Profile. For environment creation and the pre-check, see the [architecture experiment Quickstart](../topic_discussion/llm_architecture_evolution/quickstart.md); for candidates, result paths, and evidence status, see the [architecture experiment asset table](../topic_discussion/llm_architecture_evolution/experiment_assets.md). Both paths share Q/K/V, shapes, data type, random seed, and measurement method, and change only the access range and the mask representation.

| Configuration layer | Fixed value in this section | Modification rule |
| --- | --- | --- |
| Experiment identity | `arch-window-sdpa-v2`; default result label `default` | Increment the workload version after changing the length matrix or the measurement protocol; formal re-measurement uses a unique label |
| Runtime environment | `ARCH-CUDA-MECHANISM`; a single CUDA GPU | Stay in `dry_run` when the Profile pre-check fails, and do not generate mechanism evidence |
| Paired variable | Dense causal SDPA → explicit boolean window SDPA | Both paths must reuse the same Q/K/V, and must not change heads, dtype, or batch at the same time |
| Length ladder | `[256, 512, 1024, 2048]`; the window is fixed at 256 | 256 checks the mask overhead when there is no connection reduction, and the other three steps observe the growth beyond the window |
| Tensor shapes | batch=1, heads=8, head_dim=64, FP16 | Register results separately after changing the shapes, and do not merge them into this length trend |
| Measurement method | warmup=10, repeats=100 | Record output finiteness, visible connections, mask storage, mean latency, and peak memory at the same time |
| Result asset | `benchmarks/results/44_sparse_attention/gpu_sdpa_window_<RUN_LABEL>.json` | Formal re-measurement uses a unique label and keeps the old results |


```python
# By default only the configuration is checked; set this to real_gpu after completing the ARCH-CUDA-MECHANISM pre-check.
RUN_MODE = 'dry_run'  # Default dry_run: register the plan only; set to real_gpu to run the real single-GPU matrix.
RUN_LABEL = 'default'  # Default default; formal re-measurement uses a unique label to avoid overwriting old results.
PROFILE_ID = 'ARCH-CUDA-MECHANISM'  # Fixed environment identity; the Profile pre-check with the same name must pass first.
SEMANTIC_ID = 'ARCH-ATTENTION-ACCESS-MECHANISM'  # Fixed mechanism identity; does not change with re-measurement.
WORKLOAD_ID = 'arch-window-sdpa-v2'  # v2 fixes the length ladder and the explicit boolean mask path.
GPU_CONFIG = {
    "batch_size": 1,  # Default 1; increasing it raises the state and computation of both paths at the same time.
    "heads": 8,  # Default 8; both paths must keep the same number of attention heads.
    "head_dim": 64,  # Default 64; measured in feature dimensions per head.
    "seq_lens": [256, 512, 1024, 2048],  # Unit is token by default; covers the no-reduction and beyond-window steps.
    "window_size": 256,  # Default 256 tokens; increasing it raises the number of visible connections.
    "dtype": "float16",  # Default float16; results cannot be merged directly after changing the precision.
    "warmup": 10,  # Default 10 iterations; used for warm-up only and excluded from the mean time.
    "repeats": 100,  # Default 100 iterations; increasing it reduces timing jitter.
    "mask_representation": "explicit_boolean_mask",  # Fixed candidate identity; increment the workload version after changing the representation.
}
RESULT_RELATIVE_PATH = f'benchmarks/results/44_sparse_attention/gpu_sdpa_window_{RUN_LABEL}.json'  # Repository-relative result path.
print({'run_mode': RUN_MODE, 'profile': PROFILE_ID, 'workload': WORKLOAD_ID, 'result': RESULT_RELATIVE_PATH})

```

#### 5.2 Execute and save the JSON

The dense path uses the causal mode of PyTorch SDPA; the candidate path uses the same Q/K/V together with an explicit boolean sliding-window mask. This mask is itself an `L×L` tensor, which may change the SDPA backend or increase memory, so the result is only used to judge whether the current implementation path is worth further optimization, and is not equivalent to a performance conclusion for a regular sparse kernel.

```python
# Run the dense / sliding-window paired matrix only after it is explicitly enabled.
import json
from pathlib import Path
from tools.project_runtime import resolve_project_root

REPO_ROOT = resolve_project_root()
RESULT_PATH = REPO_ROOT / RESULT_RELATIVE_PATH
GPU_RESULTS_DIR = RESULT_PATH.parent
if RUN_MODE != 'real_gpu':
    print('保持 dry_run；按 Quickstart 完成 Profile 预检后再设置 RUN_MODE=real_gpu。')
else:
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        raise RuntimeError('RUN_MODE=real_gpu 需要 CUDA 可用的 PyTorch 环境。')

    device = torch.device("cuda")
    dtype = getattr(torch, GPU_CONFIG["dtype"])

    def sliding_window_mask(seq_len: int, window_size: int, device: torch.device) -> torch.Tensor:
        """Return a boolean SDPA mask; True means the current Query can read that Key."""
        positions = torch.arange(seq_len, device=device)
        query = positions[:, None]
        key = positions[None, :]
        return (key <= query) & ((query - key) < window_size)

    def measure_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, attn_mask=None, is_causal=False) -> dict:
        """Measure a fixed SDPA workload after warm-up; the result represents only the current local implementation path."""
        for _ in range(GPU_CONFIG["warmup"]):
            F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(GPU_CONFIG["repeats"]):
            output = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
        end.record()
        torch.cuda.synchronize(device)
        return {
            "mean_ms": start.elapsed_time(end) / GPU_CONFIG["repeats"],
            "peak_allocated_mb": torch.cuda.max_memory_allocated(device) / 2**20,
            "output_finite": bool(torch.isfinite(output).all().item()),
        }

    rows = []
    for seq_len in GPU_CONFIG["seq_lens"]:
        torch.manual_seed(44 + seq_len)
        q = torch.randn(GPU_CONFIG["batch_size"], GPU_CONFIG["heads"], seq_len, GPU_CONFIG["head_dim"], device=device, dtype=dtype)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        window_mask = sliding_window_mask(seq_len, GPU_CONFIG["window_size"], device)
        baseline = measure_sdpa(q, k, v, is_causal=True)
        candidate = measure_sdpa(q, k, v, attn_mask=window_mask)
        rows.append({
            "seq_len": seq_len,
            "dense_visible_pairs": seq_len * (seq_len + 1) // 2,
            "window_visible_pairs": int(window_mask.sum().item()),
            "mask_storage_mb": window_mask.numel() * window_mask.element_size() / 2**20,
            "last_token_can_read_first": bool(window_mask[-1, 0].item()),
            "baseline": baseline,
            "candidate": candidate,
        })

    faster_without_more_memory = all(
        row["candidate"]["mean_ms"] <= row["baseline"]["mean_ms"]
        and row["candidate"]["peak_allocated_mb"] <= row["baseline"]["peak_allocated_mb"]
        for row in rows
    )
    decision = "continue_to_model_quality_eval" if faster_without_more_memory else "investigate_mask_backend"
    decision_reason = (
        "窗口 mask 在所有长度上未增加峰值显存且不慢于 Dense；下一步可用真实模型检查长依赖质量。"
        if faster_without_more_memory
        else "显式布尔 mask 没有同时改善时间和峰值显存；先检查 backend、mask 表示与 shape。"
    )
    GPU_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "schema_version": "architecture-mechanism-gpu/v1",
        "identity": {"semantic_id": SEMANTIC_ID, "workload_id": WORKLOAD_ID, "run_label": RUN_LABEL, "profile_id": PROFILE_ID},
        "workload": GPU_CONFIG,
        "baseline": {"name": "dense_causal_sdpa"},
        "candidates": ["explicit_boolean_window_sdpa"],
        "hardware": {"gpu": torch.cuda.get_device_name(device), "torch": torch.__version__, "cuda": torch.version.cuda},
        "backend_note": {
            "flash_sdp_enabled": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient_sdp_enabled": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math_sdp_enabled": torch.backends.cuda.math_sdp_enabled(),
            "caveat": "这些开关不保证本次调用实际选中的 backend；显式 attn_mask 可能改变执行路径。",
        },
        "metrics": {"comparison_type": "paired_explicit_mask_sdpa", "rows": rows},
        "failure": None,
        "evidence_level": "single_gpu_explicit_mask_sdpa_microbenchmark",
        "decision": decision,
        "decision_reason": decision_reason,
        "note": "Random Q/K/V verify access and local SDPA cost only; they do not measure long-context task quality.",
    }
    RESULT_PATH.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Saved GPU result: {RESULT_PATH}")

```

#### 5.3 Read the results

This cell only reads the result JSON and displays all length steps. First check the experiment identity, the failure status, and output finiteness, then look at the connection counts, the explicit mask storage, the mean latency, and the peak memory.

```python
# Read the result for the current RUN_LABEL independently; viewing historical evidence does not require re-running the GPU.
import json
from pathlib import Path
from tools.project_runtime import resolve_project_root

result_path = resolve_project_root() / RESULT_RELATIVE_PATH
if result_path.exists():
    record = json.loads(Path(result_path).read_text(encoding="utf-8"))
    print(f"Result: {result_path}")
    print(f"Evidence: {record['evidence_level']} | GPU: {record['hardware']['gpu']}")
    print(f"Decision: {record['decision']} — {record['decision_reason']}")
    for row in record["metrics"]["rows"]:
        base, cand = row["baseline"], row["candidate"]
        speed_ratio = base["mean_ms"] / cand["mean_ms"] if cand["mean_ms"] else float("nan")
        print(
            f"L={row['seq_len']}: pairs {row['dense_visible_pairs']} -> {row['window_visible_pairs']}; "
            f"direct-first={row['last_token_can_read_first']}; mask MB={row['mask_storage_mb']:.2f}; "
            f"ms {base['mean_ms']:.3f} -> {cand['mean_ms']:.3f} (ratio={speed_ratio:.2f}); "
            f"peak MB {base['peak_allocated_mb']:.1f} -> {cand['peak_allocated_mb']:.1f}"
        )
else:
    print(f'尚无 GPU 结果：{result_path}；如需读取历史结果，请先在 5.1 设置对应 RUN_LABEL。')

```

#### 5.4 Result interpretation and next-step decision

First check `failure`, the paired shapes, and output finiteness, then compare the visible connections, mask storage, latency, and peak memory. The four steps of `rtx5070ti_window_ladder_v2` pass the correctness check, but the explicit boolean mask does not turn the semantic sparsity into an execution benefit.

The complete four-step matrix is displayed by 5.3. The endpoint results show that the mask storage grows approximately quadratically with length, and the current record does not confirm which SDPA kernel was actually selected; therefore the next step is to check the backend and a dedicated sparse kernel, instead of interpreting the reduction in access connections directly as a speedup.

| Observation | Field read | Representative result | Interpretation and action |
| --- | --- | --- | --- |
| Correctness and access range | `output_finite`, visible connection count | All four outputs are finite; at L=2048 the visible connections drop by 76.57% | Accept the window access semantics |
| Mask and execution cost | `mask_storage_mb`, latency, peak memory | At L=256 the connections are not reduced yet but the latency is already 2.16×; at L=2048 the mask is 4 MiB, the latency is 3.52×, and the peak goes from 14.06 → 22.00 MiB | The current explicit mask path has no execution benefit |
| Decision | `decision`, `evidence_level` | `investigate_mask_backend` | Use a profiler to confirm the actual SDPA kernel, then verify a dedicated window or sparse backend |

## Related Reading

- [Longformer paper](https://arxiv.org/abs/2004.05150)
- [BigBird paper](https://arxiv.org/abs/2007.14062)
- [LLM Architecture Evolution · Attention Evolution](../topic_discussion/llm_architecture_evolution/04_attention_evolution.md)
- [Part 02 · 20 FlashAttention Simulation and SDPA Comparison](./20_FlashAttention_Sim.md)
