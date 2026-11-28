# ARCH-MLA. Multihead Latent Attention | MLA 与紧凑 KV 表示

**Difficulty:** Hard | **Environment:** CPU-first + optional single GPU | **Tags:** `model architecture`, `MLA`, `KV representation`

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/ARCH-MLA_Multihead_Latent_Attention.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

MHA keeps the historical state of every KV Head, while GQA/MQA reduces duplication by sharing KV Heads; MLA further changes the representation of the historical state, writing compressible content into a low-dimensional latent and keeping position-dependent components separately. This section compares the three paths with a unified shape and byte ledger, then observes the reconstruction cost brought by the compact representation.

## Prerequisite Reading

First master the shapes of Q/K/V, MHA/MQA/GQA, and the ordinary KV Cache, then move on to representation compression.

- [04 Attention MHA / GQA](./04_Attention_MHA_GQA.md)
- [Part 01 · 11 KV Cache and Memory Growth](../01_Hardware_Math_and_Systems/11_KV_Cache_and_Memory_Growth.md)

### Step 1: Three KV representation paths

MHA keeps the corresponding K/V for every query head; MQA/GQA reduces the number of K/V heads through sharing; MLA writes historical content into a lower-dimensional latent state and keeps position-dependent state separately.

| Path | Historical state kept | Main compression action | Read cost |
|---|---|---|---|
| MHA | K and V of every K/V head | No sharing | The state participates in attention directly |
| MQA / GQA | K and V of fewer K/V heads | Reduce the number of K/V heads | Mapped to query heads at read time |
| MLA | Latent state and positional component | Compress the historical representation dimension | Requires a projection, absorption, or reconstruction path |

![State representations of MHA, GQA, and MLA](../public/02_PyTorch_Algorithms/arch_mla_overview.svg)

### Step 2: Latent state and decoupled positional component

MLA splits the cache of each historical token into a latent content state and a positional component. The former carries compressible content information, and the latter keeps the positional information required by RoPE. The two must be accounted separately, because position rotation is no longer necessarily equivalent after arbitrary low-dimensional compression.

| State | Main source | Grows with the sequence | What is needed at read time |
|---|---|---|---|
| Latent K/V state | Low-dimensional projection of the hidden state | Yes | A read path after projection or matrix absorption |
| RoPE component | Position-dependent key representation | Yes | Matching with the positional component of the query |
| Current query state | Query projection of the current token | No, not used as a history cache | Computed at the current step |

![Write, cache, and read paths of MLA](../public/02_PyTorch_Algorithms/arch_mla_state_paths.svg)

### Step 3: Training representation, inference cache, and execution conditions

At training time the full sequence can be processed in parallel while keeping the state needed for backpropagation; autoregressive inference appends the cache token by token. A theoretical byte reduction only means the history representation is more compact; it does not automatically mean faster end to end, because reconstruction, transposition, or floating-point fallback may all offset the bandwidth gain.

| Evidence layer | What it can answer | What still needs to be supplemented |
|---|---|---|
| CPU shape and byte ledger | Whether the representation is legal and how the theoretical state volume changes | Real peak memory and latency |
| Model configuration and implementation | How the latent state, RoPE, and projection are realized | Whether the current backend hits the optimized path |
| GPU mechanism comparison | Compact state, reconstruction time, and peak memory | Quality and serving gains of a real model snapshot |
| Backend benchmark | TTFT, TPOT, throughput, memory, and fallback | Cross-model architecture quality conclusion |

### Step 4: Implement the KV representation ledger

This problem uses the same set of Head, dimension, and data type configurations to compare MHA, GQA, and a simplified MLA. The field checks, mode dispatch, and report structure are given; you will complete the configuration invariants, the element counts of the three state types, and the relative ratios. The tests cover invalid dimensions, non-divisible configurations, the byte ledger, and the most compact representation.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Validate the representation configuration<br>`validate_attention_state_config` | Validate the shared configuration of the three representations | Required fields are complete; dimensions are positive integers; query heads can map evenly to K/V heads | Missing fields, invalid dimensions, and non-divisible configurations |
| TODO 2: Compute the history state bytes<br>`cache_bytes_per_token` | Compute the history state bytes per token | MHA / GQA record both K and V; MLA records the latent state and the positional component | Bytes of the three types, unknown modes, and the data type convention |
| TODO 3: Generate a same-convention representation comparison<br>`compare_attention_states` | Generate a same-convention representation comparison | Return the ratio relative to MHA and the most compact candidate | Ratios, ordering, and the same-data-type invariant |

```python
from typing import Dict

```


```python
def validate_attention_state_config(config: Dict[str, int]) -> None:
    """Validate the state configuration shared by MHA/GQA/MLA."""
    required = ('num_heads', 'num_kv_heads', 'head_dim', 'latent_dim', 'rope_dim', 'dtype_bytes')
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f'missing fields: {missing}')
    # ==========================================
    # TODO 1: Validate the representation configuration
    # ==========================================
    # values = ???  # All configuration values corresponding to required.
    # heads_divisible = ???  # True when the number of Query Heads is divisible by the number of KV Heads.
    raise NotImplementedError('TODO 1：请校验表示配置')
    if any(not isinstance(value, int) or value <= 0 for value in values):
        raise ValueError('所有维度和 dtype_bytes 必须是正整数')
    if not heads_divisible:
        raise ValueError('num_heads 必须能被 num_kv_heads 整除')


def cache_bytes_per_token(mode: str, config: Dict[str, int]) -> int:
    """Return the history state bytes for a single layer, a single sample, and a single token."""
    validate_attention_state_config(config)
    # ==========================================
    # TODO 2: Compute the history state bytes
    # ==========================================
    # mha_elements = ???  # Element count of the complete K/V Head.
    # gqa_elements = ???  # K/V element count after sharing KV Heads.
    # mla_elements = ???  # Element count of the latent and the positional component.
    raise NotImplementedError('TODO 2：请计算历史状态字节数')
    elements_by_mode = {'mha': mha_elements, 'gqa': gqa_elements, 'mla': mla_elements}
    if mode not in elements_by_mode:
        raise ValueError(f'unknown mode: {mode}')
    return elements_by_mode[mode] * config['dtype_bytes']


def compare_attention_states(config: Dict[str, int]) -> Dict[str, object]:
    """Compare the three representations and return the state ratio relative to MHA."""
    modes = ('mha', 'gqa', 'mla')
    # ==========================================
    # TODO 3: Generate a same-convention representation comparison
    # ==========================================
    # bytes_by_mode = ???  # Mapping from the three modes to the per-token state bytes.
    # ratio_vs_mha = ???  # Byte ratio of each mode relative to MHA.
    # most_compact = ???  # Name of the mode with the smallest state bytes.
    raise NotImplementedError('TODO 3：请生成同口径表示对照')
    return {
        'bytes_per_token': bytes_by_mode,
        'ratio_vs_mha': ratio_vs_mha,
        'most_compact': most_compact,
    }

```


```python
# Test design: separately verify the configuration invariants, the state bytes of the three types, and the relative ratios.
BASE_CONFIG = {
    "num_heads": 16,
    "num_kv_heads": 4,
    "head_dim": 64,
    "latent_dim": 256,
    "rope_dim": 32,
    "dtype_bytes": 2,
}


def test_attention_state_config_contract():
    """The configuration must contain positive integer dimensions and satisfy the Head divisibility relation."""
    validate_attention_state_config(BASE_CONFIG)
    invalid = dict(BASE_CONFIG, num_heads=15)
    try:
        validate_attention_state_config(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError("num_heads 不能被 num_kv_heads 整除时必须拒绝")


def test_cache_bytes_per_token():
    """The three representations should compute the per-token bytes from the state each keeps."""
    assert cache_bytes_per_token("mha", BASE_CONFIG) == 4096
    assert cache_bytes_per_token("gqa", BASE_CONFIG) == 1024
    assert cache_bytes_per_token("mla", BASE_CONFIG) == 576


def test_attention_state_comparison():
    """The same-dtype comparison should return stable ratios and the most compact candidate."""
    report = compare_attention_states(BASE_CONFIG)
    assert report["most_compact"] == "mla"
    assert report["ratio_vs_mha"]["mha"] == 1.0
    assert report["ratio_vs_mha"]["gqa"] == 0.25
    assert report["ratio_vs_mha"]["mla"] == 0.140625


def run_arch_mla_tests():
    test_attention_state_config_contract()
    test_cache_bytes_per_token()
    test_attention_state_comparison()
    print("✅ MLA：配置、状态字节数与表示对照测试通过")


run_arch_mla_tests()

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code yourself and pass the tests first.<br>
> If you get stuck, scroll down to view the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
from typing import Dict


def validate_attention_state_config(config: Dict[str, int]) -> None:
    """Validate the state configuration shared by MHA/GQA/MLA."""
    required = ('num_heads', 'num_kv_heads', 'head_dim', 'latent_dim', 'rope_dim', 'dtype_bytes')
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f'missing fields: {missing}')
    # TODO 1: Validate the representation configuration
    values = [config[key] for key in required]
    heads_divisible = config['num_heads'] % config['num_kv_heads'] == 0
    if any(not isinstance(value, int) or value <= 0 for value in values):
        raise ValueError('所有维度和 dtype_bytes 必须是正整数')
    if not heads_divisible:
        raise ValueError('num_heads 必须能被 num_kv_heads 整除')


def cache_bytes_per_token(mode: str, config: Dict[str, int]) -> int:
    """Return the history state bytes for a single layer, a single sample, and a single token."""
    validate_attention_state_config(config)
    # TODO 2: Compute the history state bytes
    mha_elements = 2 * config['num_heads'] * config['head_dim']
    gqa_elements = 2 * config['num_kv_heads'] * config['head_dim']
    mla_elements = config['latent_dim'] + config['rope_dim']
    elements_by_mode = {'mha': mha_elements, 'gqa': gqa_elements, 'mla': mla_elements}
    if mode not in elements_by_mode:
        raise ValueError(f'unknown mode: {mode}')
    return elements_by_mode[mode] * config['dtype_bytes']


def compare_attention_states(config: Dict[str, int]) -> Dict[str, object]:
    """Compare the three representations and return the state ratio relative to MHA."""
    modes = ('mha', 'gqa', 'mla')
    # TODO 3: Generate a same-convention representation comparison
    bytes_by_mode = {mode: cache_bytes_per_token(mode, config) for mode in modes}
    mha_bytes = bytes_by_mode['mha']
    ratio_vs_mha = {mode: value / mha_bytes for mode, value in bytes_by_mode.items()}
    most_compact = min(bytes_by_mode, key=bytes_by_mode.get)
    return {
        'bytes_per_token': bytes_by_mode,
        'ratio_vs_mha': ratio_vs_mha,
        'most_compact': most_compact,
    }

```

### Analysis

#### TODO 1: Validate the representation configuration

- Judgment basis: all dimensions and the data type byte count must be positive integers, and the number of query heads must also be divisible by the number of K/V heads.
- Implementation and evidence: read the values from the required fields and compute the divisibility condition; the test uses 15 query heads to verify the rejection path.

#### TODO 2: Compute the history state bytes

- Judgment basis: MHA/GQA both keep K and V, so the element count includes a factor of 2; the simplified MLA keeps the latent state and the positional component.
- Implementation and evidence: write out the element counts of the three types separately, then multiply by the data type byte count; the tests fix three expected byte counts.

#### TODO 3: Generate a same-convention representation comparison

- Judgment basis: the three candidates can be compared in bytes and relative ratios only under the same data type.
- Implementation and evidence: first generate the mapping from mode to bytes, then compute the ratios against MHA and select the most compact representation; the tests check the ratios and the ordering.

### Step 5: GPU mechanism experiment — KV representation, reconstruction, and the absorbed path

The CPU ledger gives the theoretical state volume per token; the GPU experiment compares MHA, GQA, latent state reconstruction, and the absorbed path under the same query head count, sequence length, and data type.

| Learning question | Confirmed on the CPU | What the GPU confirms and how it is used later |
| --- | --- | --- |
| Does a compact representation reduce the state and the execution cost at the same time? | Verify the dimension contract, the theoretical bytes, and the relative ratios | Separate the costs of cache compression, K/V materialization, and the absorbed path; the results can support re-measurement on real models and serving backends |

#### 5.1 Environment and fixed workload

This section uses the `ARCH-CUDA-MECHANISM` Profile. For environment creation and the pre-check, see the [architecture experiment Quickstart](../topic_discussion/llm_architecture_evolution/quickstart.md); for models, candidates, result paths, and current evidence status, see the [architecture experiment asset table](../topic_discussion/llm_architecture_evolution/experiment_assets.md). The four paths share the query head count, the length ladder, the data type, and the measurement method, and change only the history representation and whether the full K/V is materialized.

| Configuration layer | Must be stated | Modification rule |
| --- | --- | --- |
| Experiment identity | `arch-mla-representation-v2`; default result label `default` | Increment the workload version after changing a candidate or the measurement protocol; formal re-measurement uses a unique label |
| Runtime environment | `ARCH-CUDA-MECHANISM`; a single CUDA GPU | Stay in `dry_run` when the Profile pre-check fails, and do not generate mechanism evidence |
| Paired variable | MHA → GQA → latent state reconstruction → latent state absorbed proxy | The two latent paths share the same state and projection; only whether the full historical K/V is materialized changes |
| Length ladder | `[512, 2048, 8192]` | Compare how the state bytes and the per-step cost of the three representations change with the history length |
| Representation width | query heads=16, K/V heads=4, per-head dimension=64, latent dimension=256, RoPE dimension=64 | Register results separately after changing any width |
| Measurement method | BF16, warmup=10, repeats=100; CUDA Event batch timing | Record cache bytes, materialized K/V bytes, mean time, peak memory, and the cosine consistency of the two latent paths |
| Result asset | `benchmarks/results/arch_mla_representation_<RUN_LABEL>.json` | Formal re-measurement uses a unique label and keeps old results |


```python
# ======== Learner configuration: re-run this cell after modifying ========
RUN_MODE = 'dry_run'  # Default dry_run; legal values are dry_run / real_gpu; the real GPU is enabled only after the pre-check passes.
RUN_LABEL = 'default'  # Default default; formal re-measurement uses a unique label to avoid overwriting old results.

SEQUENCE_LENGTHS = [512, 2048, 8192]  # Default unit is token; increasing it grows the history state of the three representations linearly.
QUERY_HEADS = 16  # Default 16; MHA uses the same number of KV Heads, and it must be divisible by KV_HEADS.
KV_HEADS = 4  # Default 4; defines the KV Head count of GQA and after latent reconstruction.
HEAD_DIM = 64  # Default 64; the unit is the feature dimension per Head.
LATENT_DIM = 256  # Default 256; the latent content dimension saved per token; increasing it raises the state volume and the reconstruction compute.
ROPE_DIM = 64  # Default 64; the position component dimension kept separately per token.
DTYPE = 'bfloat16'  # Default bfloat16; legal values are bfloat16 / float32; after switching, results cannot be merged directly.
WARMUP = 10  # Default 10 iterations; used for warm-up only and excluded from the mean time.
REPEATS = 100  # Default 100 iterations; increasing it reduces timing jitter but lengthens the experiment.
# ====================================================

# Fixed identity and relative result path: do not modify while the protocol is unchanged.
PROFILE_ID = 'ARCH-CUDA-MECHANISM'  # Fixed environment identity; the Profile pre-check with the same name must pass first.
SEMANTIC_ID = 'ARCH-MLA-REPRESENTATION-MECHANISM'  # Fixed mechanism identity; does not change with re-measurement.
WORKLOAD_ID = 'arch-mla-representation-v2'  # v2 adds the absorbed path and the semantic consistency check.
RESULT_RELATIVE_PATH = f'benchmarks/results/arch_mla_representation_{RUN_LABEL}.json'  # Repository-relative result path.
print({
    'run_mode': RUN_MODE, 'profile': PROFILE_ID, 'workload': WORKLOAD_ID,
    'lengths': SEQUENCE_LENGTHS, 'query_heads': QUERY_HEADS,
    'kv_heads': KV_HEADS, 'latent_dim': LATENT_DIM, 'result': RESULT_RELATIVE_PATH,
})

```

#### 5.2 Execute and save JSON


```python
from tools.project_runtime import resolve_project_root

REPO_ROOT = resolve_project_root()
RUNNER_PATH = REPO_ROOT / 'tools' / 'run_architecture_mechanism_benchmark.py'
RESULT_PATH = REPO_ROOT / RESULT_RELATIVE_PATH

if RUN_MODE == 'real_gpu':
    expected_identity = ('ARCH-MLA-REPRESENTATION-MECHANISM', 'arch-mla-representation-v2', 'ARCH-CUDA-MECHANISM')
    actual_identity = (SEMANTIC_ID, WORKLOAD_ID, PROFILE_ID)
    expected_result_name = f'arch_mla_representation_{RUN_LABEL}.json'
    if actual_identity != expected_identity or RESULT_PATH.name != expected_result_name:
        raise RuntimeError('MLA 实验身份不一致；请先重新运行本 Notebook 的 5.1 配置单元。')
    import subprocess, sys
    command = [
        sys.executable, str(RUNNER_PATH),
        '--mode', 'kv_representation', '--output', str(RESULT_PATH),
        '--semantic-id', SEMANTIC_ID, '--workload-id', WORKLOAD_ID,
        '--run-label', RUN_LABEL, '--profile-id', PROFILE_ID,
        '--sequence-lengths', ','.join(map(str, SEQUENCE_LENGTHS)),
        '--query-heads', str(QUERY_HEADS), '--kv-heads', str(KV_HEADS),
        '--head-dim', str(HEAD_DIM), '--latent-dim', str(LATENT_DIM),
        '--rope-dim', str(ROPE_DIM), '--dtype', DTYPE,
        '--warmup', str(WARMUP), '--repeats', str(REPEATS),
    ]
    subprocess.run(command, check=True)
else:
    print('保持 dry_run；按 Quickstart 完成 Profile 预检后再设置 RUN_MODE=real_gpu。')

```

#### 5.3 Read the results

This cell only reads the result JSON and displays the state, materialized K/V, time, peak, and consistency evidence of MHA, GQA, latent state reconstruction, and the absorbed proxy across all length steps.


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
    print(f'尚无 MLA 表示结果：{result_path}；如需读取历史结果，请先在 5.1 设置对应 RUN_LABEL。')

```

#### 5.4 Result interpretation and next-step decision

Read the results in the order "identity and failure → state volume → consistency → time and peak → adoption decision". `rtx5070ti_mla_v3` demonstrated the memory path of the latent representation and algebraic absorption, but the current generic PyTorch composite operators did not produce an execution speedup.

| Observation | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Experiment identity and failure | `identity`, `failure` | Identity passes, no failure | Continue interpreting mechanism metrics |
| Historical state volume | `cache_bytes`, `materialized_kv_bytes` | GQA has 75% less than MHA; the latent state has 84.375% less than MHA; the absorbed path does not materialize K/V | Accept the capacity mechanism of the compact representation and the absorbed path |
| Output consistency | `cosine_similarity` | 0.999988–0.999993, all outputs finite | Pass the algebraic path consistency check |
| Execution time and peak | `mean_ms`, `peak_allocated_bytes` | The absorbed proxy is about 1.9–2.0× the reconstruction path; at 8192 tokens the peak is about 30.5% lower | Adopt only the capacity conclusion; speedup requires dedicated compute kernels and re-measurement on serving backends |
| Decision | `decision`, `evidence_level` | `accept_latent_representation_and_absorbed_path_mechanism` | Accept the representation and absorption mechanism; do not claim production speedup |

## Related Reading

- [DeepSeek-V2](https://arxiv.org/abs/2405.04434): the representative architecture of MLA.
- [04 Attention Evolution topic body](../topic_discussion/llm_architecture_evolution/04_attention_evolution.md)
- [71 MLA / KV Cache Architecture Benchmark](./71_MLA_KV_Cache_Architecture_Benchmark.md)
