# 78. Attention Access Pattern Benchmark | Attention 访问模式基准

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/78_Attention_Access_Pattern_Benchmark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


Local windows, block sparsity, and selective sparsity all answer the same question: how much history should the current token read, which long-distance information should be kept, and how much attention computation should be paid for it. Here the access rules are written as checkable masks, and a unified workload is then used to record the visible range, long-range retention, and cost evidence.

Keywords: `causal mask`, `sliding window`, `block sparse`, `selective sparse`, `long-range coverage`.
## Prerequisite Reading

- [04 Attention Core: MHA / GQA / KV Cache](04_Attention_MHA_GQA.md): Understand Q, K, V, causal constraints, and the KV state.
- [44 Local, Sliding-Window and Sparse Attention](44_Local_Sliding_and_Sparse_Attention.md): First understand what different access ranges change.
- [77 Long-Sequence Memory Architecture Benchmark](77_Long_Sequence_Memory_Architecture_Benchmark.md): Place the access range into the larger question of "how history is stored".

This section does not compare model capability leaderboards; the CPU experiment verifies only the access semantics and the ledger, and the GPU probe records only the runtime behavior of PyTorch SDPA on the same tensors.
### Step 1: Write the history access range as controlled candidates

Under the same sequence length, the same causal direction, and the same query position, the candidates change only "which history keys are visible". Global attention keeps the entire history; a sliding window keeps the nearest neighborhood; block sparsity opens connections by block; selective sparsity additionally keeps a few anchors. Only after fixing these conditions can visibility changes and cost changes be explained together.

| Candidate | History the current token can read | Main benefit | Main risk |
| --- | --- | --- | --- |
| `global` | All tokens that have appeared | Complete long-range dependencies | The number of connections grows quadratically with length |
| `sliding_window` | The most recent `window_size` tokens | The connection count is bounded by the window | Early information may be unreachable |
| `block_sparse` | Same-block history + global anchors | Structured sparsity, easy to implement | Cross-block information depends on anchors |
| `selective_sparse` | Recent window + selected anchors | Allocates the budget to important history | A wrong selection loses evidence |

![Four access candidates over the same history](../public/02_PyTorch_Algorithms/78_attention_access_overview.svg)
### Step 2: Access rules determine both coverage and the computation ledger

Every `True` in the mask is one allowed query→key read connection. It determines both whether a distant token is reachable and how many attention scores must be computed. `window_size` is the retention width of recent history; `block_size` is the block-sparse grouping granularity; `anchor_positions` are designated history positions that are not evicted with the window.

| Observation | How to obtain it from the mask | Question it answers |
| --- | --- | --- |
| `visible_keys` | Number of allowed keys in each query row | How much history the current token can read |
| `long_range_coverage` | Proportion of allowed connections beyond the local window | Whether distant clues are still reachable |
| `score_count` | Total number of allowed connections | Relative attention score computation volume |
| `density` | `score_count / causal_global_count` | How many connections are retained relative to global causal attention |

![From access rules to coverage and cost ledgers](../public/02_PyTorch_Algorithms/78_attention_access_metrics.svg)
### Step 3: Verify reachability first, then discuss runtime

Fewer theoretical connections do not necessarily mean task quality will drop; likewise, passing a sparse mask to PyTorch SDPA does not mean a dedicated sparse kernel is automatically invoked. The CPU part uses "whether a distant needle is still visible" to check the access semantics; the GPU part records runtime and peak memory under the same Q/K/V, length, and dtype, and marks the evidence level.

| Evidence | Conclusion it can support | Conclusion it cannot replace |
| --- | --- | --- |
| CPU mask and needle check | Access rules, causality, and long-distance reachability | Real model quality |
| Connection-count ledger | Relative computation scale | Actual kernel efficiency |
| GPU SDPA mask probe | Runtime behavior along the same PyTorch path | Performance of a dedicated sparse attention backend |
| Real backend benchmark | Deployment conclusion for a specific implementation, model, and workload | Generalization to other models or hardware |
### Step 4: Code design - mask contract, connection ledger, and adoption recommendation

The problem area is organized as "define the rules first, then count the consequences, and finally give a recommendation". `TODO 1` prevents illegal windows, blocks, or anchors from entering the comparison; `TODO 2` generates the causal access mask; `TODO 3` computes coverage and a cost proxy from the same mask; `TODO 4` uses the quality threshold, cost budget, and evidence level together for the decision. The tests check the contract, the causal mask, the ledger, and the decision separately, so a failure can be located to a specific mechanism.

| TODO | Mechanism the learner completes | Key invariant |
| --- | --- | --- |
| 1 | Validate the access candidate spec | The candidate is legal; anchors are inside the sequence; local parameters are positive |
| 2 | Build the four kinds of causal masks | Future tokens cannot be read; different modes change only the visible history set |
| 3 | Summarize the visible range and the connection ledger | `score_count` matches the number of connections in the mask |
| 4 | Form accept / tune / reject | Quality, cost, and evidence level are all required |

```python
from typing import Any, Dict, Iterable, List

import numpy as np
```


```python
# TODO 1: validate the access pattern spec.
def validate_access_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Return a ready flag for one attention access candidate.

    Variables to determine:
    # pattern = ???          # global / sliding_window / block_sparse / selective_sparse
    # seq_len = ???          # positive sequence length
    # issues = ???           # invalid window, block or anchor positions
    """
    raise NotImplementedError('请先完成 TODO 1')


# TODO 2: generate the causal access mask from the candidate spec.
def build_access_mask(spec: Dict[str, Any]) -> np.ndarray:
    """Return a bool mask shaped [query, key]; True means that key is visible.

    Variables to determine:
    # causal = ???           # key_index <= query_index
    # local_visible = ???    # retain the most recent window
    # anchor_visible = ???   # retain declared anchors when allowed by causality
    """
    raise NotImplementedError('请先完成 TODO 2')


# TODO 3: summarize the mask into coverage and a cost proxy.
def summarize_access_pattern(mask: np.ndarray, *, local_window: int) -> Dict[str, Any]:
    """Measure visible keys, long-range coverage and allowed score count.

    Variables to determine:
    # score_count = ???          # number of True entries
    # long_range_allowed = ???   # visible keys older than local_window
    # density = ???              # relative to the causal global mask
    """
    raise NotImplementedError('请先完成 TODO 3')


# TODO 4: recommend a candidate under quality, cost, and evidence level.
def decide_access_pattern(records: List[Dict[str, Any]], *, min_quality: float, max_density: float) -> Dict[str, Any]:
    """Return accept/tune/reject for comparable attention access evidence.

    Variables to determine:
    # feasible = ???         # quality >= min_quality and density <= max_density
    # evidence_level = ???   # cpu_mask / gpu_sdpa_mask_probe / sparse_backend_benchmark
    # decision = ???         # accept only for a real sparse backend benchmark
    """
    raise NotImplementedError('请先完成 TODO 4')
```


```python
# Tests are split by responsibility: spec contract, causal visibility, ledger, and decision.
def test_access_spec_contract():
    spec = {'name': 'window', 'pattern': 'sliding_window', 'seq_len': 8, 'window_size': 3, 'anchor_positions': []}
    assert validate_access_spec(spec)['ready']
    assert not validate_access_spec({**spec, 'window_size': 0})['ready']
    assert not validate_access_spec({**spec, 'anchor_positions': [9]})['ready']
    return spec


def test_causal_access_masks(spec):
    global_mask = build_access_mask({'name': 'global', 'pattern': 'global', 'seq_len': 8, 'window_size': 3, 'anchor_positions': []})
    window_mask = build_access_mask(spec)
    selective_mask = build_access_mask({'name': 'selective', 'pattern': 'selective_sparse', 'seq_len': 8, 'window_size': 2, 'anchor_positions': [0]})
    assert not np.triu(global_mask, k=1).any()
    assert window_mask[7, 5] and not window_mask[7, 4]
    assert selective_mask[7, 0] and selective_mask[7, 6]
    return global_mask, window_mask


def test_access_ledger(global_mask, window_mask):
    global_stats = summarize_access_pattern(global_mask, local_window=3)
    window_stats = summarize_access_pattern(window_mask, local_window=3)
    assert global_stats['score_count'] > window_stats['score_count']
    assert global_stats['long_range_coverage'] > window_stats['long_range_coverage']
    assert 0 < window_stats['density'] < 1
    return global_stats, window_stats


def test_access_decision(global_stats, window_stats):
    records = [
        {'name': 'global', 'quality': 0.92, **global_stats, 'evidence_level': 'cpu_mask'},
        {'name': 'window', 'quality': 0.90, **window_stats, 'evidence_level': 'sparse_backend_benchmark'},
    ]
    result = decide_access_pattern(records, min_quality=0.88, max_density=0.7)
    assert result['decision'] == 'accept' and result['recommended_name'] == 'window'
    observed = decide_access_pattern([{**records[1], 'evidence_level': 'gpu_sdpa_mask_probe'}], min_quality=0.88, max_density=0.7)
    assert observed['decision'] == 'tune'


_window = test_access_spec_contract()
_global_mask, _window_mask = test_causal_access_masks(_window)
_global_stats, _window_stats = test_access_ledger(_global_mask, _window_mask)
test_access_decision(_global_stats, _window_stats)
print('测试通过：访问规格、因果可见性、连接账本与证据决策一致。')
```

---

## Reference Code and Analysis

```python
from typing import Any, Dict, List

import numpy as np


def validate_access_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """TODO 1: validate the pattern, length, local parameters, and anchor positions."""
    pattern = str(spec.get('pattern', ''))
    seq_len = int(spec.get('seq_len', 0))
    window_size = int(spec.get('window_size', 0))
    block_size = int(spec.get('block_size', 0))
    anchors = list(spec.get('anchor_positions', []))
    issues = []
    if pattern not in {'global', 'sliding_window', 'block_sparse', 'selective_sparse'}:
        issues.append('unsupported pattern')
    if seq_len <= 0:
        issues.append('seq_len must be positive')
    if pattern in {'sliding_window', 'selective_sparse'} and window_size <= 0:
        issues.append('window_size must be positive for local patterns')
    if pattern == 'block_sparse' and block_size <= 0:
        issues.append('block_size must be positive for block_sparse')
    if any(not isinstance(index, int) or index < 0 or index >= seq_len for index in anchors):
        issues.append('anchor_positions must be integer positions inside the sequence')
    return {'ready': not issues, 'issues': issues}


def build_access_mask(spec: Dict[str, Any]) -> np.ndarray:
    """TODO 2: build the causal query→key visibility matrix of the four candidate classes."""
    contract = validate_access_spec(spec)
    if not contract['ready']:
        raise ValueError(f"非法访问规格：{contract['issues']}")
    pattern, seq_len = str(spec['pattern']), int(spec['seq_len'])
    window_size = int(spec.get('window_size', seq_len))
    block_size = int(spec.get('block_size', seq_len))
    anchors = set(spec.get('anchor_positions', []))
    mask = np.zeros((seq_len, seq_len), dtype=bool)
    for query_index in range(seq_len):
        for key_index in range(query_index + 1):
            local_visible = key_index >= max(0, query_index - window_size + 1)
            same_block = key_index // block_size == query_index // block_size
            anchor_visible = key_index in anchors
            if pattern == 'global':
                visible = True
            elif pattern == 'sliding_window':
                visible = local_visible
            elif pattern == 'block_sparse':
                visible = same_block or anchor_visible
            else:
                visible = local_visible or anchor_visible
            mask[query_index, key_index] = visible
    return mask


def summarize_access_pattern(mask: np.ndarray, *, local_window: int) -> Dict[str, Any]:
    """TODO 3: count connections, long-range connection retention, and relative density."""
    if mask.ndim != 2 or mask.shape[0] != mask.shape[1] or local_window <= 0:
        raise ValueError('mask must be square and local_window must be positive')
    seq_len = mask.shape[0]
    causal_global_count = seq_len * (seq_len + 1) // 2
    score_count = int(mask.sum())
    long_range_total = 0
    long_range_allowed = 0
    visible_per_query = []
    for query_index in range(seq_len):
        visible_per_query.append(int(mask[query_index].sum()))
        for key_index in range(query_index + 1):
            if key_index < query_index - local_window + 1:
                long_range_total += 1
                long_range_allowed += int(mask[query_index, key_index])
    return {
        'visible_keys_mean': float(np.mean(visible_per_query)),
        'score_count': score_count,
        'long_range_coverage': float(long_range_allowed / long_range_total) if long_range_total else 1.0,
        'density': float(score_count / causal_global_count),
        'evidence_level': 'cpu_mask',
    }


def decide_access_pattern(records: List[Dict[str, Any]], *, min_quality: float, max_density: float) -> Dict[str, Any]:
    """TODO 4: form an adoption recommendation from quality, the connection budget, and the evidence level."""
    feasible = [record for record in records if float(record.get('quality', -1)) >= min_quality and float(record.get('density', 2)) <= max_density]
    if not feasible:
        return {'decision': 'reject', 'recommended_name': None, 'reason': '没有候选同时满足质量与连接预算'}
    best = min(feasible, key=lambda record: (float(record['density']), -float(record['quality'])))
    evidence_level = str(best.get('evidence_level', ''))
    if evidence_level == 'sparse_backend_benchmark':
        decision = 'accept'
        reason = '候选在真实稀疏 backend 中满足质量与连接预算'
    else:
        decision = 'tune'
        reason = 'mask 或 SDPA 探针只说明访问语义与当前路径，仍需真实稀疏 backend 复测'
    return {'decision': decision, 'recommended_name': best.get('name'), 'reason': reason}
```

### Answer Analysis

- The global mask is constrained only by causality; the local and selective rules shrink the visible set to "the recent window + a few anchors"; block sparsity opens history by block and then uses anchors to retain cross-block channels.
- `score_count` is the number of allowed query-key pairs and is suitable for comparing theoretical scale; `long_range_coverage` shows how many long-distance connections are retained and cannot replace a real long-text task score.
- Only a record of a real sparse backend on comparable models, data, and workload is sufficient to give `accept`. Both the CPU mask and the GPU SDPA probe should enter the next round of re-measurement instead of directly extrapolating deployment benefits.
### Step 5: Optional GPU experiment - access mask probe along the same SDPA path

The GPU experiment reuses the four access rules from the CPU part and fixes Q/K/V, sequence length, dtype, and warmup. PyTorch SDPA is responsible for fixing the mask and the output semantics; to verify a dedicated sparse kernel or serving backend, a separate candidate must be built and the actual backend, kernel, fallback, version, and command must be saved, and ordinary SDPA mask results must not be written as benefits of a dedicated implementation. For the unified environment protocol, see the [model, execution stack, and environment asset table](../gpu_environment_assets.md).

```python
# Disabled by default: this probe requires CUDA PyTorch; it does not download models or start services automatically.
RUN_ACCESS_GPU_PROBE = False
ACCESS_GPU_CONFIG = {
    'backend': 'torch_sdpa_mask_probe',
    'batch_size': 1,
    'num_heads': 8,
    'seq_len': 512,
    'head_dim': 64,
    'dtype': 'float16',
    'warmup': 5,
    'repeats': 20,
    'window_size': 128,
    'block_size': 128,
    'anchor_positions': [0],
    'result_dir': 'benchmarks/results/78_attention_access_patterns',
}
print('GPU probe disabled. Set RUN_ACCESS_GPU_PROBE=True after checking CUDA and workload.')
```

#### 5.2 Environment and candidate pre-check

```python
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

if RUN_ACCESS_GPU_PROBE:
    if not torch.cuda.is_available():
        raise RuntimeError('需要 CUDA PyTorch；请保持 RUN_ACCESS_GPU_PROBE=False 或切换到可用 GPU。')
    device = torch.device('cuda')
    print({'device': torch.cuda.get_device_name(device), 'backend': ACCESS_GPU_CONFIG['backend']})
```

#### 5.3 Fixed workload and execution

```python
if RUN_ACCESS_GPU_PROBE:
    dtype = getattr(torch, ACCESS_GPU_CONFIG['dtype'])
    seq_len = ACCESS_GPU_CONFIG['seq_len']
    shape = (ACCESS_GPU_CONFIG['batch_size'], ACCESS_GPU_CONFIG['num_heads'], seq_len, ACCESS_GPU_CONFIG['head_dim'])
    torch.manual_seed(7)
    query = torch.randn(shape, device=device, dtype=dtype)
    key = torch.randn(shape, device=device, dtype=dtype)
    value = torch.randn(shape, device=device, dtype=dtype)
    candidates = [
        {'name': 'global', 'pattern': 'global', 'seq_len': seq_len, 'window_size': ACCESS_GPU_CONFIG['window_size'], 'anchor_positions': ACCESS_GPU_CONFIG['anchor_positions']},
        {'name': 'sliding_window', 'pattern': 'sliding_window', 'seq_len': seq_len, 'window_size': ACCESS_GPU_CONFIG['window_size'], 'anchor_positions': []},
        {'name': 'block_sparse', 'pattern': 'block_sparse', 'seq_len': seq_len, 'block_size': ACCESS_GPU_CONFIG['block_size'], 'anchor_positions': ACCESS_GPU_CONFIG['anchor_positions']},
        {'name': 'selective_sparse', 'pattern': 'selective_sparse', 'seq_len': seq_len, 'window_size': ACCESS_GPU_CONFIG['window_size'], 'anchor_positions': ACCESS_GPU_CONFIG['anchor_positions']},
    ]
    gpu_records = []
    for candidate in candidates:
        mask = torch.from_numpy(build_access_mask(candidate)).to(device=device)
        for _ in range(ACCESS_GPU_CONFIG['warmup']):
            F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(ACCESS_GPU_CONFIG['repeats']):
            F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000 / ACCESS_GPU_CONFIG['repeats']
        stats = summarize_access_pattern(mask.cpu().numpy(), local_window=ACCESS_GPU_CONFIG['window_size'])
        gpu_records.append({
            'name': candidate['name'],
            'pattern': candidate['pattern'],
            'latency_ms': elapsed_ms,
            'peak_memory_mb': torch.cuda.max_memory_allocated(device) / 1024**2,
            **stats,
            'quality': None,
            'evidence_level': 'gpu_sdpa_mask_probe',
            'failure': None,
        })
    result_dir = Path(ACCESS_GPU_CONFIG['result_dir'])
    result_dir.mkdir(parents=True, exist_ok=True)
    ACCESS_RESULT_PATH = result_dir / f"access_sdpa_seq{seq_len}_{ACCESS_GPU_CONFIG['dtype']}.json"
    ACCESS_RESULT_PATH.write_text(json.dumps({'config': ACCESS_GPU_CONFIG, 'records': gpu_records}, indent=2), encoding='utf-8')
    print(f'written: {ACCESS_RESULT_PATH}')
```

#### 5.4 Read the results and form the next-step recommendation

```python
result_path = globals().get('ACCESS_RESULT_PATH')
if result_path is None:
    print('尚未生成 GPU 结果。完成 5.2–5.3 后，此处会读取 JSON 并显示四种访问模式的可比字段。')
else:
    payload = json.loads(Path(result_path).read_text(encoding='utf-8'))
    for record in payload['records']:
        print({key: record[key] for key in ('name', 'latency_ms', 'peak_memory_mb', 'density', 'long_range_coverage', 'evidence_level')})

    # The SDPA mask only verifies the access rules along the same execution path and is not registered as a benefit of a dedicated sparse kernel.
    import sys
    repository_root = next(
        (path for path in (Path.cwd(), *Path.cwd().parents) if (path / 'tools' / 'architecture_result_schema.py').is_file()),
        None,
    )
    if repository_root is None:
        raise RuntimeError('未找到 tools/architecture_result_schema.py，请从教程仓库中运行本节。')
    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))

    from tools.architecture_result_schema import make_producer_record, save_record

    records_by_name = {item['name']: item for item in payload['records']}
    baseline_record = records_by_name['global']
    candidate_records = [item for item in payload['records'] if item['name'] != 'global']
    companion = make_producer_record(
        semantic_id='ARCH-ATTENTION-ACCESS',
        comparison_mode='controlled',
        source={
            'notebook': '02_PyTorch_Algorithms/78_Attention_Access_Pattern_Benchmark.ipynb',
            'raw_result_path': str(result_path),
        },
        runtime={
            'framework': 'pytorch',
            'backend': payload['config']['backend'],
            'device': 'cuda',
            'dtype': payload['config']['dtype'],
            'sparse_kernel_executed': False,
        },
        workload={
            key: payload['config'][key]
            for key in ('batch_size', 'num_heads', 'seq_len', 'head_dim', 'warmup', 'repeats')
        },
        baseline={'name': baseline_record['name'], 'pattern': baseline_record['pattern']},
        candidates=[{'name': item['name'], 'pattern': item['pattern']} for item in candidate_records],
        quality={
            'metric': None,
            'status': 'not_recorded',
            'reason': 'SDPA mask probe does not measure downstream model quality',
        },
        cost={
            item['name']: {
                'latency_ms': item['latency_ms'],
                'peak_memory_mb': item['peak_memory_mb'],
            }
            for item in payload['records']
        },
        mechanism={
            item['name']: {
                'pattern': item['pattern'],
                'density': item['density'],
                'long_range_coverage': item['long_range_coverage'],
                'score_count': item['score_count'],
            }
            for item in payload['records']
        },
        evidence_level='gpu_smoke',
        decision={
            'status': 'tune',
            'reason': 'quality and a dedicated sparse backend are not measured',
            'next_action': 'rerun the same workload with a supported sparse backend and quality set',
        },
    )
    companion_path = Path(result_path).with_name(Path(result_path).stem + '_architecture.json')
    if companion_path.exists():
        print(f'Companion already exists and was not overwritten: {companion_path}')
    else:
        save_record(companion_path, companion)
        print(f'Saved companion: {companion_path}')
    print('下一步：若需要部署结论，请在同一模型与 workload 上使用实际 sparse backend 重测质量与性能。')
```

## Related Reading

- [Longformer: The Long-Document Transformer](https://arxiv.org/abs/2004.05150): A classic design with a sliding window and global tokens.
- [Big Bird: Transformers for Longer Sequences](https://arxiv.org/abs/2007.14062): A block-sparse combination of random, window, and global connections.
- [PyTorch scaled_dot_product_attention](https://pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html): Understand the API semantics invoked by the GPU probe in this section.
- [FlashAttention](https://arxiv.org/abs/2205.14135): Unlike "changing the access set", FlashAttention mainly changes the computation and storage path of dense attention.