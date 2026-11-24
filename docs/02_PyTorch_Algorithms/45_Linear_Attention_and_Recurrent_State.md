# 45. Linear Attention and Recurrent State | 线性注意力与递推状态

**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `Attention`, `linear attention`, `recurrent state`

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/45_Linear_Attention_and_Recurrent_State.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Standard causal attention compares the current query (Q) with every historical key (K) pair by pair, so it explicitly keeps an access relationship that grows with the sequence length. Linear attention uses a feature map and a cumulative state to compress the history into statistics that can be updated recursively; what it changes is not "whether the model depends on history" but the form in which history is stored and read.

This section uses a simplified positive feature map to observe how the recurrent state replaces the full score matrix, and places linear attention and SSM side by side in adjacent but different positions: the former is still a kind of attention approximation, while the latter is another class of state-update architecture.

**Keywords:** `linear attention`, `feature map`, `recurrent state`, `SSM`

## Prerequisite Reading

**Introduction:** First understand the Q/K/V, causal visibility, and KV state of standard attention, then compare explicit history access with a fixed-size recurrent state.

- [Part 02 · 04 Attention (MHA / GQA)](./04_Attention_MHA_GQA.md)
- [LLM Architecture Evolution · Attention Evolution](../topic_discussion/llm_architecture_evolution/04_attention_evolution.md)

### Step 1: Explicit access and the recurrent state

Dense attention keeps the relationship between the current query and all historical keys at step `t`; linear attention instead summarizes the historical K/V into a state, and when a new token arrives it updates the state and produces the output. Both depend on history, but one handles token pairs explicitly, while the other compresses history into a fixed-shape cumulative quantity.

![Dense Attention and the linear recurrent state](../public/02_PyTorch_Algorithms/45_linear_attention_state.svg)

### Step 2: The state update of linear attention

After approximating the similarity with a positive feature map `φ`, the history can be compressed into two cumulative quantities: `S_t = Σ φ(k_i)v_iᵀ` keeps the joint state of K/V, and `z_t = Σ φ(k_i)` keeps the normalization term. The current output is computed from `φ(q_t)` and these two states, without explicitly constructing the full `S×S` score matrix.

| Object | Dense causal attention | Recursive form of linear attention |
| --- | --- | --- |
| History representation | The pairwise relationship between historical K/V and the current query | The two cumulative states `S_t` and `z_t` |
| Current output | Normalized weighting over all historical positions | `φ(q_t)ᵀS_t / (φ(q_t)ᵀz_t)` |
| Sequence growth | The score relationship grows with token pairs | The state shape is determined by the feature dimension and the V dimension |
| What needs verification | Global dependencies and the causal mask | State update, normalization stability, and approximation error |

![Linear Attention updates the cumulative state token by token](../public/02_PyTorch_Algorithms/45_recurrent_update.svg)

### Step 3: The relationship between linear attention, KV Cache, and SSM

Linear attention is not a "free replacement" for standard attention: the feature map changes the form of the similarity, and a fixed-size state does not naturally keep all exact token-pair relationships. It differs from KV Cache in that KV Cache stores historical K/V that can be read per token, while the recurrent state stores aggregated statistics. SSM also uses state updates, but its selective update rules and parameterization do not have to go through the Q/K similarity of attention.

| Mechanism | Form of history storage | Whether a single historical token can be read directly | Main trade-off |
| --- | --- | --- | --- |
| Standard attention + KV Cache | K/V of every historical token | Yes | State and read volume grow with length |
| Linear attention | Cumulative state of the feature map | No, it reads aggregated statistics | The approximation form and numerical stability need verification |
| SSM / Mamba | Selective recurrent state | Not read through Q/K retrieval | Not a simple equivalent replacement for standard attention |

### Step 4: Implement the recurrent ledger of linear attention

This problem uses small matrices and a positive feature map to reproduce the state update of linear Attention. The skeleton already provides the input contract and the output containers; you will complete the feature map, the `S_t/z_t` recurrence, and the normalized output. The tests cover state shapes, prefix causality, and invalid dimensions, and do not present this teaching implementation as a throughput conclusion for a real model.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|---|---|---|---|
| TODO 1: Construct a positive feature map<br>`positive_feature_map` | Map the input to positive features of the same shape | The output has the same shape as the input and all elements are positive | `test_feature_map_contract` covers normal input and an empty sequence |
| TODO 2: Update the recurrent state<br>`linear_attention_scan` | Update the joint state and the normalization state with the current K/V | Each step reads only the current token and the previous state; the state shape is fixed | `test_state_contract` covers the final state shape and finiteness |
| TODO 3: Read the current output<br>`linear_attention_scan` | Read the cumulative state with the current query and normalize it | The denominator is positive; the output shape matches the V width and is finite | `test_prefix_causality` verifies that future tokens do not change earlier outputs |


```python
import numpy as np

```


```python
def positive_feature_map(x: np.ndarray) -> np.ndarray:
    """Return a positive feature map with the same shape as x, avoiding a zero normalization term."""
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError('x 必须是非空 [seq_len, feature_dim] 二维数组')
    # ==========================================
    # TODO 1: Construct the positive feature map
    # features = ???  # same shape as x; all elements strictly greater than 0
    # ==========================================
    raise NotImplementedError('TODO 1：请构造正特征映射')
    return features

def linear_attention_scan(queries: np.ndarray, keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recurse S_t and z_t token by token, and return outputs, final_state, final_normalizer."""
    if queries.shape != keys.shape or queries.ndim != 2 or values.ndim != 2 or queries.shape[0] != values.shape[0] or queries.shape[0] == 0:
        raise ValueError('queries、keys、values 必须共享非空序列长度，且 Q/K 形状一致')
    query_features, key_features = positive_feature_map(queries), positive_feature_map(keys)
    state = np.zeros((queries.shape[1], values.shape[1]), dtype=float)
    normalizer = np.zeros(queries.shape[1], dtype=float)
    outputs = []
    for query_feature, key_feature, value in zip(query_features, key_features, values):
        # ==========================================
        # TODO 2: Update the recurrent state
        # state = ???  # [feature_dim, value_dim]; accumulated up to the current token
        # normalizer = ???  # [feature_dim]; accumulated up to the current token
        # ==========================================
        raise NotImplementedError('TODO 2：请更新递推状态')
        # ==========================================
        # TODO 3: Read the current output
        # denominator = ???  # scalar; obtained from the current query and the normalization state, and must be positive
        # output = ???  # [value_dim]; normalized with the same denominator
        # ==========================================
        raise NotImplementedError('TODO 3：请读取当前输出')
        outputs.append(output)
    return np.stack(outputs), state, normalizer

```


```python
# Test the recurrence invariants: the state shape is fixed, the current output does not depend on future tokens, and invalid inputs must be rejected.
def _linear_fixture():
    """Construct three steps of Q/K/V for the state, causality, and input-contract tests."""
    queries = np.array([[1.0, -1.0], [0.5, 2.0], [3.0, -0.5]])
    keys = np.array([[0.0, 1.0], [2.0, -1.0], [1.5, 1.5]])
    values = np.array([[1.0], [2.0], [4.0]])
    return queries, keys, values

def test_state_contract():
    """Verify the shapes of the output, the state, and the normalization term."""
    queries, keys, values = _linear_fixture()
    outputs, state, normalizer = linear_attention_scan(queries, keys, values)
    assert outputs.shape == values.shape and state.shape == (2, 1) and normalizer.shape == (2,)
    assert np.isfinite(outputs).all() and (normalizer > 0).all()

def test_prefix_causality():
    """After modifying a future token, the earlier outputs must stay unchanged."""
    queries, keys, values = _linear_fixture()
    original, _, _ = linear_attention_scan(queries, keys, values)
    changed_keys, changed_values = keys.copy(), values.copy()
    changed_keys[-1] += 100.0
    changed_values[-1] += 100.0
    changed, _, _ = linear_attention_scan(queries, changed_keys, changed_values)
    assert np.allclose(original[:-1], changed[:-1])

def test_input_contract():
    """Verify that mismatched Q/K dimensions and empty sequences are rejected."""
    invalid_inputs = [
        (np.ones((2, 2)), np.ones((2, 3)), np.ones((2, 1))),
        (np.empty((0, 2)), np.empty((0, 2)), np.empty((0, 1))),
    ]
    for queries, keys, values in invalid_inputs:
        try:
            linear_attention_scan(queries, keys, values)
        except ValueError:
            continue
        raise AssertionError('非法输入必须拒绝')

def test_feature_map_contract():
    """Verify that the feature map is positive and rejects empty sequences."""
    assert (positive_feature_map(np.array([[-2.0, 0.0]])) > 0).all()
    try:
        positive_feature_map(np.empty((0, 2)))
    except ValueError:
        return
    raise AssertionError('空序列必须拒绝')

test_state_contract()
test_prefix_causality()
test_input_contract()
test_feature_map_contract()
print('✅ 线性 Attention 递推状态测试通过。')

```

---

🛑 **STOP HERE**: Complete the recurrent state update and run the tests first, then view the reference answer.

## Reference Code and Analysis

### Code


```python
def positive_feature_map(x: np.ndarray) -> np.ndarray:
    """Return a positive feature map with the same shape as x, avoiding a zero normalization term."""
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError('x 必须是非空 [seq_len, feature_dim] 二维数组')
    # TODO 1: Construct the positive feature map
    features = np.maximum(x, 0.0) + 1.0
    return features

def linear_attention_scan(queries: np.ndarray, keys: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recurse S_t and z_t token by token, and return outputs, final_state, final_normalizer."""
    if queries.shape != keys.shape or queries.ndim != 2 or values.ndim != 2 or queries.shape[0] != values.shape[0] or queries.shape[0] == 0:
        raise ValueError('queries、keys、values 必须共享非空序列长度，且 Q/K 形状一致')
    query_features, key_features = positive_feature_map(queries), positive_feature_map(keys)
    state = np.zeros((queries.shape[1], values.shape[1]), dtype=float)
    normalizer = np.zeros(queries.shape[1], dtype=float)
    outputs = []
    for query_feature, key_feature, value in zip(query_features, key_features, values):
        # TODO 2: Update the recurrent state
        state = state + np.outer(key_feature, value)
        normalizer = normalizer + key_feature
        # TODO 3: Read the current output
        denominator = float(query_feature @ normalizer)
        output = (query_feature @ state) / denominator
        outputs.append(output)
    return np.stack(outputs), state, normalizer

```

### Analysis

#### TODO 1: Construct the positive feature map

- `relu(x)+1` is only a positive feature map for teaching; it guarantees that the normalization term is positive, but it does not represent the complete kernel function of any real linear attention.

#### TODO 2: Update the recurrent state

- `state` accumulates `φ(k_t)v_tᵀ`, and `normalizer` accumulates `φ(k_t)`; the shapes of both do not grow with the sequence length.

#### TODO 3: Read the current output

- The current query can only read the historical state updated in this step, so modifying future tokens should not change earlier outputs. This invariant proves the causality of the recurrence, not that it is numerically equivalent to Softmax attention.

### Step 5: GPU mechanism experiment — explicit history and a fixed recurrent state

The CPU experiment verifies the recurrent update invariants of linear attention; this experiment fixes a single layer, the number of attention heads, the dtype, and the length ladder, and compares the explicit K/V history of standard attention with a fixed-size recurrent state. On the first run, first create and pre-check the environment according to the [architecture experiment Quickstart](../topic_discussion/llm_architecture_evolution/quickstart.md).

| Value of the CPU mechanism | Value of the GPU experiment | Follow-up entry |
| --- | --- | --- |
| Verify the recurrent state shape, causality, and update order | Compare how state bytes, per-step time, and peak memory change with length | ARCH-HYBRID compares multi-layer hybrid plans; 77 verifies long-sequence quality on real checkpoints |

#### 5.1 Environment and fixed workload

This section uses the `ARCH-CUDA-MECHANISM` Profile. For environment creation and the pre-check, see the [architecture experiment Quickstart](../topic_discussion/llm_architecture_evolution/quickstart.md); for candidates, result paths, and evidence status, see the [architecture experiment asset table](../topic_discussion/llm_architecture_evolution/experiment_assets.md). Both paths share the query, the state width, the data type, the random seed, and the measurement method, and change only whether the full K/V history is read or a fixed-size recurrent state is updated.

| Configuration layer | Fixed value in this section | Modification rule |
| --- | --- | --- |
| Experiment identity | `arch-linear-recurrence-v2`; default result label `default` | v2 allocates the active state of the two paths separately; increment the workload version after changing the state definition, the length matrix, or the measurement protocol |
| Runtime environment | `ARCH-CUDA-MECHANISM`; a single CUDA GPU | Stay in `dry_run` when the Profile pre-check fails, and do not generate mechanism evidence |
| Paired variable | Full Attention history → fixed recurrent state | Both paths must share batch, head, dtype, and random seed |
| Length ladder | `[512, 2048, 8192]` | Observe that explicit history bytes grow with length while the fixed state bytes stay stable |
| State width | heads=8, head_dim=64, BF16 | Register results separately after changing the width or the dtype |
| Measurement method | warmup=10, repeats=100; CUDA Event batch timing | Record state bytes, output finiteness, mean per-step time, and peak memory at the same time |
| Result asset | `benchmarks/results/45_linear_recurrent_state_<RUN_LABEL>.json` | Formal re-measurement uses a unique label and keeps the old results |


```python
# By default only the configuration is checked; set this to real_gpu after completing the ARCH-CUDA-MECHANISM pre-check.
RUN_MODE = 'dry_run'  # Default dry_run: register the plan only; set to real_gpu to run the real single-GPU matrix.
RUN_LABEL = 'default'  # Default default; formal re-measurement uses a unique label to avoid overwriting old results.
PROFILE_ID = 'ARCH-CUDA-MECHANISM'  # Fixed environment identity; the Profile pre-check with the same name must pass first.
SEMANTIC_ID = 'ARCH-RECURRENT-STATE-MECHANISM'  # Fixed mechanism identity; does not change with re-measurement.
WORKLOAD_ID = 'arch-linear-recurrence-v2'  # v2 separates the active state of the two paths.
SEQUENCE_LENGTHS = [512, 2048, 8192]  # Unit is token by default; explicit history grows with length.
NUM_HEADS = 8  # Default 8; determines the width of the explicit history and the recurrent state.
HEAD_DIM = 64  # Default 64; measured in feature dimensions per head.
DTYPE = 'bfloat16'  # Default bfloat16; after changing it, results cannot be merged directly with the old precision.
WARMUP = 10  # Default 10 iterations; used for warm-up only and excluded from the mean time.
REPEATS = 100  # Default 100 iterations; increasing it reduces timing jitter but lengthens the experiment.
RESULT_RELATIVE_PATH = f'benchmarks/results/45_linear_recurrent_state_{RUN_LABEL}.json'  # Repository-relative result path.
print({'run_mode': RUN_MODE, 'profile': PROFILE_ID, 'workload': WORKLOAD_ID, 'lengths': SEQUENCE_LENGTHS, 'result': RESULT_RELATIVE_PATH})

```

#### 5.2 Execute and save the JSON


```python
import subprocess, sys
from tools.project_runtime import resolve_project_root

REPO_ROOT = resolve_project_root()
RUNNER_PATH = REPO_ROOT / 'tools' / 'run_architecture_mechanism_benchmark.py'
RESULT_PATH = REPO_ROOT / RESULT_RELATIVE_PATH
if RUN_MODE == 'real_gpu':
    command = [
        sys.executable, str(RUNNER_PATH),
        '--mode', 'linear_recurrence', '--output', str(RESULT_PATH),
        '--semantic-id', SEMANTIC_ID, '--workload-id', WORKLOAD_ID,
        '--run-label', RUN_LABEL, '--profile-id', PROFILE_ID,
        '--sequence-lengths', ','.join(map(str, SEQUENCE_LENGTHS)),
        '--query-heads', str(NUM_HEADS), '--head-dim', str(HEAD_DIM),
        '--dtype', DTYPE, '--warmup', str(WARMUP), '--repeats', str(REPEATS),
    ]
    subprocess.run(command, check=True)
else:
    print('保持 dry_run；按 Quickstart 完成 Profile 预检后再设置 RUN_MODE=real_gpu。')

```

#### 5.3 Read the results

This cell only reads the result JSON and displays the state bytes, per-step time, peak memory, and finiteness check of the two state interfaces across all length steps.


```python
import json
from tools.project_runtime import resolve_project_root

result_path = resolve_project_root() / RESULT_RELATIVE_PATH
if result_path.exists():
    result = json.loads(result_path.read_text(encoding='utf-8'))
    required = {'schema_version', 'identity', 'workload', 'hardware', 'baseline', 'candidates', 'metrics', 'evidence_level', 'failure', 'decision'}
    missing = required - set(result)
    if missing:
        raise ValueError(f'结果 JSON 缺少字段：{sorted(missing)}')
    print({'identity': result['identity'], 'baseline': result['baseline'], 'candidates': result['candidates'], 'evidence_level': result['evidence_level'], 'decision': result['decision']})
    for row in result['metrics'].get('rows', []):
        print(row)
else:
    print(f'尚无线性递推结果：{result_path}；如需读取历史结果，请先在 5.1 设置对应 RUN_LABEL。')

```

#### 5.4 Result interpretation and next-step decision

First check `failure`, the workload identity, and output finiteness, then compare state bytes, per-step time, and peak memory. The result of `rtx5070ti_recurrent_v2` confirms that explicit history grows with length, while the fixed recurrent state stays at 0.0625 MiB.

The complete length matrix is displayed by 5.3. Short sequences are still affected by the recurrent workspace, and only long sequences reveal the advantage of a fixed state; this evidence only verifies the single-layer state interface, and does not represent real Mamba, linear attention kernels, or task quality.

| Observation | Field read | Representative result | Interpretation and action |
| --- | --- | --- | --- |
| State growth | `state_bytes` | At L=512 it is 1 / 0.0625 MiB; at L=8192 it is 16 / 0.0625 MiB | Accept the mechanism conclusion that a fixed recurrent state does not grow with the history length |
| Time and peak | `mean_step_ms`, `peak_memory_mb` | At L=512 the workspace makes the recurrent peak higher; at L=8192 the recurrent time is about 53.6% of the explicit history | Keep only the local execution advantage at the long-sequence endpoint, and continue verifying the hybrid layer plan |
| Decision | `decision`, `evidence_level` | `accept_fixed_state_growth_mechanism` | Accept the state-growth mechanism; real model quality and dedicated kernels are re-measured separately |

## Related Reading

- [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention](https://arxiv.org/abs/2006.16236)
- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)
- [LLM Architecture Evolution · Attention Evolution](../topic_discussion/llm_architecture_evolution/04_attention_evolution.md)
- [ARCH-HYBRID-MEMORY: Attention, SSM, and Hybrid Memory](./ARCH-HYBRID-MEMORY_Attention_SSM_Hybrid.md)
- [77 Long-Sequence Memory Architecture Benchmark](./77_Long_Sequence_Memory_Architecture_Benchmark.md)
