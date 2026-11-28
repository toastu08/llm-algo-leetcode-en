# 77. Long Sequence Memory Architecture Benchmark | 长序列记忆架构基准

**Difficulty:** Hard | **Environment:** CPU-first; GPU optional | **Tags:** `long context`, `Attention`, `SSM`, `architecture benchmark` | **Audience:** learners working on architecture selection and long sequences

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/77_Long_Sequence_Memory_Architecture_Benchmark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Long-sequence models differ not only in "how large the context window is", but also in the form in which history is stored: explicit KV attention keeps retrievable token states, recurrent models compress history into a fixed-shape state, and hybrid architectures let different layers take on different memory responsibilities. This section compares the three candidate classes along four dimensions - state size, history read capability, long-distance quality, and serving cost - and organizes the results into a reviewable architecture selection record.

The numbers of different public models are usually observational evidence: model scale, training data, tokenizer, and implementation path may all differ, so the differences cannot all be attributed to the memory mechanism.

**Keywords:** `KV Cache`, `Recurrent State`, `Hybrid Architecture`, `Long Context`, `Evidence Level`
## Prerequisite Reading

**Introduction:** First distinguish the full KV history, local/sparse access, and recurrent state, then compare their quality and cost under the same set of length and task conditions.

- [45. Linear Attention and Recurrent State](./45_Linear_Attention_and_Recurrent_State.md)
- [ARCH-HYBRID-MEMORY. Attention / SSM Hybrid](./ARCH-HYBRID-MEMORY_Attention_SSM_Hybrid.md)
- [Large Model Architectures · Linear Attention, SSM, and Hybrid Memory](../topic_discussion/llm_architecture_evolution/10_linear_attention_ssm_and_hybrid.md)
- [61. Model Architecture Exploration](./61_Model_Architecture_Exploration.md)

### Step 1: Turn "how history is stored" into comparable candidates

The three candidate classes should use the same length ladder, task, batch, dtype, backend, and hardware. Explicit KV attention stores the K/V of every history token; recurrent models continuously update a fixed-shape state; hybrid architectures must additionally record `layer_schedule`, the number of attention layers, and the number of SSM layers explicitly. Only after aligning the input and the layer arrangement can state, quality, and cost be placed in the same evidence table.

![Controlled comparison of long-sequence memory architectures](../public/02_PyTorch_Algorithms/77_memory_architecture_benchmark_map.svg)
### Step 2: The state ledger and history reading are two different things

Let the batch be `B`, the sequence length be `L`, the number of attention layers be `N_a`, the number of recurrent layers be `N_r`, the KV heads be `H_kv`, and the head dimension be `D_h`. The explicit KV state volume grows approximately as `2 × B × L × N_a × H_kv × D_h`; the state of a recurrent layer is determined by `B × N_r × state_dim × value_dim` and does not grow linearly with `L`. A smaller state only means a different storage cost; whether the remote information required by the task can still be read must be answered by an independent quality check.

| Candidate | What is stored | How history is read | How state changes with length |
| --- | --- | --- | --- |
| `explicit_kv` | K/V of every token | The query can perform content-based retrieval over the stored history | Grows linearly |
| `recurrent_state` | Fixed-shape accumulated state | Compressed history is read indirectly through the current state | Approximately fixed |
| `hybrid` | K/V of some layers + recurrent state of other layers | Global reading and scan-style state are shared by the layer division of labor | Grows linearly with the number of attention layers |
### Step 3: Record quality, cost, and comparability separately

A recurrent state may lower the state cost while failing at exact remote reading; explicit KV may retain more information while raising the prefill, decode, and memory cost of long inputs. A real comparison should record quality, cost, and comparability separately instead of compressing them into a single score.

| Evidence dimension | Minimum record | Purpose |
| --- | --- | --- |
| Quality | Task, training/evaluation length, needle or long-dependency metric, failure examples | Judge whether the compressed history still supports the target task |
| Cost | prefill, TPOT, throughput, model resident memory, runtime incremental peak, KV/state memory | Judge which stage the length growth exposes |
| Comparability | checkpoint, tokenizer, revision, dtype, backend, hardware, comparison notes | Distinguish a near-matched comparison within the same family from a cross-model observation |
| Decision | evidence level, accept/tune/reject, next step | Make the quality and cost conclusions reviewable and re-measurable |
### Step 4: Code design - memory interface, state ledger, and evidence gate

The problem area first writes the layer counts and state dimensions of the three candidate classes as a checkable structural contract, then verifies state growth and a simplified remote read behavior separately, and finally checks the real result records and forms a decision. The CPU example only demonstrates the differences between memory interfaces; it does not treat the simplified state machine as a task-quality conclusion of a real SSM.

| TODO | Code contract and mechanism responsibility | Key constraint | Test evidence |
| --- | --- | --- | --- |
| TODO 1 | Validate the layer counts and dimensions of the explicit KV, recurrent, or hybrid candidate | `attention_layers + recurrent_layers = num_layers`; types match the layer counts | Three legal candidate classes and illegal layer counts |
| TODO 2 | Build the KV/state memory ledger | KV grows with `L` only through attention layers; the recurrent state does not grow with `L` | Length doubling, comparison of the three candidate classes |
| TODO 3 | Compare exact reading and summary reading with a simplified history interface | Explicit history can be read by position; the recurrent state keeps only a summary; hybrid keeps a local window | Remote token, neighboring token, and summary state |
| TODO 4 | Check whether a real result has quality, cost, evidence, and failure fields | Do not use a single `score` in place of task and length information | Complete record and a record missing quality |
| TODO 5 | Give a decision by quality threshold, memory budget, and evidence level | Observational evidence may only enter extended evaluation and cannot directly claim a causal benefit | accept, tune, reject, and evidence gate |

```python
from typing import Dict, List

```


```python
def validate_memory_architecture(spec: Dict[str, object]) -> Dict[str, object]:
    """Validate the layer-count and state-dimension contract of explicit_kv, recurrent_state, or hybrid."""
    # TODO 1: structural contract - check architecture_type, layer allocation, and each kind of state dimension.
    # architecture_type = ???
    # issues = ???
    raise NotImplementedError("请先完成 TODO 1")


def estimate_memory_state(spec: Dict[str, object], seq_len: int, batch_size: int = 1) -> Dict[str, object]:
    """Estimate the KV and recurrent-state byte counts under a fixed workload; the result is a structural ledger, not peak memory."""
    # TODO 2: state ledger - KV grows with seq_len only through attention_layers; the recurrent state is determined by recurrent_layers and the state/value dimensions.
    # kv_bytes = ???
    # recurrent_state_bytes = ???
    raise NotImplementedError("请先完成 TODO 2")


def simulate_memory_read(spec: Dict[str, object], tokens: List[str], target_index: int, local_window: int = 2) -> Dict[str, object]:
    """Compare exact history reading, summary reading, and local-window retention with a toy memory interface."""
    # TODO 3: history reading - explicit_kv returns the target token; recurrent_state returns only a summary of whether the token was seen; hybrid retains exactly only the trailing local_window.
    # read_mode = ???
    # recovered = ???
    raise NotImplementedError("请先完成 TODO 3")


def validate_memory_evidence(record: Dict[str, object]) -> Dict[str, object]:
    """Check whether a real model record has quality, cost, evidence level, and failure status at the same time."""
    # TODO 4: evidence fields - quality should contain task, eval_length, and metric; cost should contain prefill_ms, decode_tpot_ms, and peak_memory_mb.
    # issues = ???
    raise NotImplementedError("请先完成 TODO 4")


def recommend_memory_architecture(
    candidates: List[Dict[str, object]], *, min_quality: float, max_peak_memory_mb: float
) -> Dict[str, object]:
    """Select a candidate by quality, memory, and evidence level; return accept/tune/reject."""
    # TODO 5: decision gate - check the evidence first, then filter candidates by quality.metric and cost.peak_memory_mb.
    # feasible = ???
    # decision = ???
    raise NotImplementedError("请先完成 TODO 5")
```


```python
# Each test function verifies only one mechanism responsibility, which makes failures easier to locate.
def test_architecture_contract():
    explicit = {
        'name': 'kv', 'architecture_type': 'explicit_kv', 'num_layers': 4,
        'attention_layers': 4, 'recurrent_layers': 0, 'kv_heads': 2,
        'head_dim': 8, 'state_dim': 0, 'value_dim': 0, 'dtype_bytes': 2,
    }
    recurrent = {
        'name': 'ssm', 'architecture_type': 'recurrent_state', 'num_layers': 4,
        'attention_layers': 0, 'recurrent_layers': 4, 'kv_heads': 0,
        'head_dim': 0, 'state_dim': 8, 'value_dim': 8, 'dtype_bytes': 2,
    }
    hybrid = {
        'name': 'hybrid', 'architecture_type': 'hybrid', 'num_layers': 4,
        'attention_layers': 2, 'recurrent_layers': 2, 'kv_heads': 2,
        'head_dim': 8, 'state_dim': 8, 'value_dim': 8, 'dtype_bytes': 2,
    }
    assert validate_memory_architecture(explicit)['ready']
    assert validate_memory_architecture(recurrent)['ready']
    assert validate_memory_architecture(hybrid)['ready']
    assert not validate_memory_architecture({**hybrid, 'attention_layers': 3})['ready']
    return explicit, recurrent, hybrid


def test_state_growth(explicit, recurrent, hybrid):
    kv_short, kv_long = estimate_memory_state(explicit, 16), estimate_memory_state(explicit, 32)
    state_short, state_long = estimate_memory_state(recurrent, 16), estimate_memory_state(recurrent, 32)
    hybrid_state = estimate_memory_state(hybrid, 32)
    assert kv_long['total_state_bytes'] == 2 * kv_short['total_state_bytes']
    assert state_long['total_state_bytes'] == state_short['total_state_bytes']
    assert state_long['total_state_bytes'] < hybrid_state['total_state_bytes'] < kv_long['total_state_bytes']


def test_memory_read_contract(explicit, recurrent, hybrid):
    tokens = ['A', 'needle', 'C', 'D', 'E']
    assert simulate_memory_read(explicit, tokens, 1)['recovered'] == 'needle'
    assert simulate_memory_read(recurrent, tokens, 1)['read_mode'] == 'summary_only'
    assert simulate_memory_read(hybrid, tokens, 4, local_window=2)['recovered'] == 'E'
    assert simulate_memory_read(hybrid, tokens, 1, local_window=2)['read_mode'] == 'summary_only'


def test_evidence_and_decision():
    baseline = {
        'name': 'kv', 'quality': {'task': 'needle', 'eval_length': 4096, 'metric': 0.90},
        'cost': {'prefill_ms': 12.0, 'decode_tpot_ms': 2.0, 'peak_memory_mb': 1800},
        'evidence': {'evidence_level': 'same_family_variant', 'failure': None},
    }
    candidate = {
        'name': 'hybrid', 'quality': {'task': 'needle', 'eval_length': 4096, 'metric': 0.88},
        'cost': {'prefill_ms': 10.0, 'decode_tpot_ms': 1.8, 'peak_memory_mb': 1300},
        'evidence': {'evidence_level': 'same_family_variant', 'failure': None},
    }
    incomplete = {'name': 'missing_quality', 'cost': candidate['cost'], 'evidence': candidate['evidence']}
    assert validate_memory_evidence(baseline)['ready']
    assert not validate_memory_evidence(incomplete)['ready']
    result = recommend_memory_architecture([candidate, incomplete], min_quality=0.85, max_peak_memory_mb=1500)
    assert result['decision'] == 'accept' and result['recommended_name'] == 'hybrid'
    observed = {**candidate, 'name': 'observed', 'evidence': {'evidence_level': 'cross_model_observational', 'failure': None}}
    assert recommend_memory_architecture([observed], min_quality=0.85, max_peak_memory_mb=1500)['decision'] == 'tune'


explicit_spec, recurrent_spec, hybrid_spec = test_architecture_contract()
test_state_growth(explicit_spec, recurrent_spec, hybrid_spec)
test_memory_read_contract(explicit_spec, recurrent_spec, hybrid_spec)
test_evidence_and_decision()
print('✅ 长序列记忆架构项目 CPU 机制测试通过。')
```

---

## Reference Code and Analysis


```python
def validate_memory_architecture(spec: Dict[str, object]) -> Dict[str, object]:
    """Validate the layer-count and state-dimension contract of explicit_kv, recurrent_state, or hybrid."""
    # TODO 1: structural contract.
    architecture_type = str(spec.get('architecture_type', ''))
    issues = []
    if architecture_type not in {'explicit_kv', 'recurrent_state', 'hybrid'}:
        issues.append('unsupported architecture_type')
    required = ('num_layers', 'attention_layers', 'recurrent_layers', 'dtype_bytes')
    issues.extend(f'missing: {key}' for key in required if key not in spec)
    if not issues:
        if any(int(spec[key]) < 0 for key in ('attention_layers', 'recurrent_layers')) or int(spec['num_layers']) <= 0:
            issues.append('layer counts must be non-negative and num_layers positive')
        if int(spec['attention_layers']) + int(spec['recurrent_layers']) != int(spec['num_layers']):
            issues.append('attention_layers + recurrent_layers must equal num_layers')
        if int(spec['dtype_bytes']) <= 0:
            issues.append('dtype_bytes must be positive')
        if architecture_type == 'explicit_kv' and int(spec['recurrent_layers']) != 0:
            issues.append('explicit_kv cannot contain recurrent layers')
        if architecture_type == 'recurrent_state' and int(spec['attention_layers']) != 0:
            issues.append('recurrent_state cannot contain attention layers')
        if int(spec['attention_layers']) and (int(spec.get('kv_heads', 0)) <= 0 or int(spec.get('head_dim', 0)) <= 0):
            issues.append('attention layers need positive kv_heads and head_dim')
        if int(spec['recurrent_layers']) and (int(spec.get('state_dim', 0)) <= 0 or int(spec.get('value_dim', 0)) <= 0):
            issues.append('recurrent layers need positive state_dim and value_dim')
    return {'ready': not issues, 'issues': issues}


def estimate_memory_state(spec: Dict[str, object], seq_len: int, batch_size: int = 1) -> Dict[str, object]:
    """Estimate the KV and recurrent-state byte counts under a fixed workload; the result is a structural ledger, not peak memory."""
    # TODO 2: state ledger.
    validation = validate_memory_architecture(spec)
    if not validation['ready']:
        raise ValueError(f"非法候选：{validation['issues']}")
    if seq_len <= 0 or batch_size <= 0:
        raise ValueError('seq_len 和 batch_size 必须为正整数')
    dtype_bytes = int(spec['dtype_bytes'])
    kv_bytes = (2 * batch_size * seq_len * int(spec['attention_layers']) * int(spec.get('kv_heads', 0)) * int(spec.get('head_dim', 0)) * dtype_bytes)
    recurrent_state_bytes = (batch_size * int(spec['recurrent_layers']) * int(spec.get('state_dim', 0)) * int(spec.get('value_dim', 0)) * dtype_bytes)
    return {
        'kv_bytes': float(kv_bytes),
        'recurrent_state_bytes': float(recurrent_state_bytes),
        'total_state_bytes': float(kv_bytes + recurrent_state_bytes),
        'evidence_level': 'cpu_state_ledger',
    }


def simulate_memory_read(spec: Dict[str, object], tokens: List[str], target_index: int, local_window: int = 2) -> Dict[str, object]:
    """Compare exact history reading, summary reading, and local-window retention with a toy memory interface."""
    # TODO 3: history reading interface.
    if not tokens or not 0 <= target_index < len(tokens) or local_window <= 0:
        raise ValueError('tokens、target_index 与 local_window 不合法')
    architecture_type = str(spec['architecture_type'])
    target = tokens[target_index]
    if architecture_type == 'explicit_kv':
        return {'read_mode': 'exact_history', 'recovered': target, 'summary': tuple(tokens)}
    if architecture_type == 'recurrent_state':
        return {'read_mode': 'summary_only', 'recovered': None, 'summary': {'seen_tokens': len(tokens), 'contains_target': target in tokens}}
    exact_window = tokens[-local_window:]
    if target_index >= len(tokens) - local_window:
        return {'read_mode': 'local_exact', 'recovered': target, 'summary': tuple(exact_window)}
    return {'read_mode': 'summary_only', 'recovered': None, 'summary': {'local_window': tuple(exact_window), 'contains_target': target in tokens}}


def validate_memory_evidence(record: Dict[str, object]) -> Dict[str, object]:
    """Check whether a real model record has quality, cost, evidence level, and failure status at the same time."""
    # TODO 4: evidence fields.
    issues = []
    for section in ('quality', 'cost', 'evidence'):
        if not isinstance(record.get(section), dict):
            issues.append(f'missing section: {section}')
    if not issues:
        quality, cost, evidence = record['quality'], record['cost'], record['evidence']
        for key in ('task', 'eval_length', 'metric'):
            if key not in quality:
                issues.append(f'missing quality.{key}')
        for key in ('prefill_ms', 'decode_tpot_ms', 'peak_memory_mb'):
            if key not in cost:
                issues.append(f'missing cost.{key}')
        for key in ('evidence_level', 'failure'):
            if key not in evidence:
                issues.append(f'missing evidence.{key}')
    return {'ready': not issues, 'issues': issues}


def recommend_memory_architecture(candidates: List[Dict[str, object]], *, min_quality: float, max_peak_memory_mb: float) -> Dict[str, object]:
    """Select a candidate by quality, memory, and evidence level; return accept/tune/reject."""
    # TODO 5: decision gate.
    checked = [(candidate, validate_memory_evidence(candidate)) for candidate in candidates]
    valid = [candidate for candidate, check in checked if check['ready']]
    feasible = [candidate for candidate in valid if float(candidate['quality']['metric']) >= min_quality and float(candidate['cost']['peak_memory_mb']) <= max_peak_memory_mb]
    if not feasible:
        return {'decision': 'reject', 'recommended_name': None, 'reason': '没有候选同时满足质量门槛和显存预算', 'next_action': 'collect_or_tune_candidates'}
    best = min(feasible, key=lambda item: (float(item['cost']['peak_memory_mb']), float(item['cost']['prefill_ms'])))
    if best['evidence']['evidence_level'] == 'same_family_variant':
        return {'decision': 'accept', 'recommended_name': best['name'], 'reason': '质量、显存与近似结构对照证据均达标', 'next_action': 'run_length_ladder'}
    return {'decision': 'tune', 'recommended_name': best['name'], 'reason': '质量和显存达标，但跨模型结果只能作为观察性证据', 'next_action': 'find_matched_variant_or_expand_eval'}
```

### Answer Analysis

- **TODO 1:** The structural contract first excludes candidates that do not hold: explicit KV cannot declare recurrent layers at the same time, pure recurrent models cannot declare attention layers, and a hybrid candidate must state how many layers of each kind it has.
- **TODO 2:** The KV state grows with `seq_len`, while the recurrent state is determined only by the layer count and the state dimensions. This ledger only explains the state trend; it is not equal to the allocator, the activations, or the real peak memory.
- **TODO 3:** The toy interface turns "whether history is retained exactly" into measurable behavior: explicit history can read the target token directly; the recurrent state only indicates that the token was once seen; the hybrid structure retains exactly only the local window. The quality of a real SSM still requires task evaluation.
- **TODO 4:** A real record must simultaneously have the task and evaluation length, prefill/TPOT/peak memory, evidence level, and failure status. A single `score` cannot determine long-context capability.
- **TODO 5:** After a same-family variant meets the quality and budget thresholds, it can enter the length ladder; a cross-model observation, even with better numbers, should only enter `tune` and continue to look for a comparable variant or expand the evaluation.
### Step 5: Optional GPU experiment - length-ladder comparison of real models

The GPU experiment is disabled by default. It records the model architecture, remote-read smoke, prefill, TPOT, model resident memory, runtime incremental peak, and visible KV/state size at short, medium, and long length rungs, and saves them as a separate JSON. It first fixes the tokenizer, input, and model output semantics with Transformers; only when all candidates are supported does it enter the vLLM main baseline or the SGLang same-protocol comparison. Cross-model comparisons are still marked as observational evidence. For the environment and version protocol, see the [model, execution stack, and environment asset table](../gpu_environment_assets.md).

#### 5.1 Environment, models, and fixed conditions

| Item | Unified condition | Recording purpose |
| --- | --- | --- |
| Model candidates | `model_id`, revision, declared architecture type, comparison notes | Track the source and comparability of the explicit KV / recurrent / hybrid candidates |
| Length ladder | `seq_lens`, identical prompt template, needle position | Observe the effect of length on quality and cost |
| Generation conditions | batch, dtype, `max_new_tokens`, warmup, repeats | Fix the serving-side measurement protocol |
| Quality smoke | verified remote needle in the input and failed outputs | Detect obvious long-distance read failures |
| Result location | separate timestamped JSON | Keep workload, hardware, metrics, failure, evidence, decision |

```python
# GPU configuration: disabled by default; run only after configuring at least two model candidates.
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict


RUN_MEMORY_ARCH_GPU = os.environ.get('RUN_MEMORY_ARCH_GPU', '0') == '1'
MEMORY_ARCH_GPU_CONFIG = {
    'models': [
        {'name': 'baseline', 'model_id': os.environ.get('MEMORY_ARCH_BASELINE_MODEL', ''), 'architecture_type': 'explicit_kv'},
        {'name': 'candidate', 'model_id': os.environ.get('MEMORY_ARCH_CANDIDATE_MODEL', ''), 'architecture_type': os.environ.get('MEMORY_ARCH_CANDIDATE_TYPE', 'recurrent_state')},
    ],
    'comparison_design': os.environ.get('MEMORY_ARCH_COMPARISON_DESIGN', 'cross_model_observational'),
    'comparison_notes': os.environ.get('MEMORY_ARCH_COMPARISON_NOTES', ''),
    'revision': os.environ.get('MEMORY_ARCH_REVISION', 'main'),
    'seq_lens': [256, 512, 1024],
    'batch_size': 1,
    'dtype': 'float16',
    'max_new_tokens': 16,
    'warmup': 2,
    'repeats': 3,
    'needle_phrase': 'MEMORY_ARCH_NEEDLE_77',
}


def resolve_tutorial_root() -> Path:
    """Resolve the local repository or the standard Colab clone directory when results are actually written."""
    configured = os.environ.get('LLM_ALGO_REPO_DIR')
    candidates = [Path(configured).expanduser()] if configured else []
    candidates.extend([Path.cwd(), Path('/content/llm-algo-leetcode')])
    for candidate in candidates:
        if (candidate / '02_PyTorch_Algorithms').is_dir():
            return candidate
    raise RuntimeError('未找到教程根目录；请在仓库根目录运行，或设置 LLM_ALGO_REPO_DIR。')


MEMORY_ARCH_RESULTS_DIR = None
print('Memory architecture GPU benchmark is', 'enabled' if RUN_MEMORY_ARCH_GPU else 'disabled')
print('Set MEMORY_ARCH_BASELINE_MODEL, MEMORY_ARCH_CANDIDATE_MODEL and RUN_MEMORY_ARCH_GPU=1 to run it.')
```

#### 5.2 Backend, model, and memory-interface pre-check

The pre-check confirms CUDA, Transformers, model IDs, architecture type, and comparison design. The code infers known recurrent or hybrid models from the real config and stops when the declaration conflicts with the identifiable structure; an unrecognized model keeps its declared value, but the result can only be an observational record.

```python
if not RUN_MEMORY_ARCH_GPU:
    print('GPU benchmark skipped. Enable RUN_MEMORY_ARCH_GPU after configuring model IDs.')
else:
    import torch
    import transformers
    if not torch.cuda.is_available():
        raise RuntimeError('RUN_MEMORY_ARCH_GPU=1 requires a CUDA-enabled PyTorch runtime.')
    missing = [item['name'] for item in MEMORY_ARCH_GPU_CONFIG['models'] if not item['model_id']]
    if missing:
        raise ValueError(f'请先设置模型 ID：{missing}')
    if MEMORY_ARCH_GPU_CONFIG['comparison_design'] not in {'same_family_variant', 'cross_model_observational'}:
        raise ValueError('comparison_design 必须是 same_family_variant 或 cross_model_observational')
    if MEMORY_ARCH_GPU_CONFIG['comparison_design'] == 'same_family_variant' and not MEMORY_ARCH_GPU_CONFIG['comparison_notes']:
        raise ValueError('same_family_variant 需要在 MEMORY_ARCH_COMPARISON_NOTES 说明训练、tokenizer 与版本匹配依据。')
    valid_types = {'explicit_kv', 'recurrent_state', 'hybrid'}
    invalid_types = [item['architecture_type'] for item in MEMORY_ARCH_GPU_CONFIG['models'] if item['architecture_type'] not in valid_types]
    if invalid_types:
        raise ValueError(f'不支持的 architecture_type：{invalid_types}')
    print('CUDA:', torch.cuda.get_device_name(0), '| transformers:', transformers.__version__)
    print('comparison design:', MEMORY_ARCH_GPU_CONFIG['comparison_design'])
```

#### 5.3 Configure the length ladder and the quality probe

Every length rung uses the same filler, needle, question, and generation length. When constructing the prompt, tokens are first reserved for the needle and the question, and the needle is asserted to still be in the input; this way a failure can be interpreted as a model read failure rather than a truncation error. A single needle is only used for smoke; independent task-set scores should later be added to the JSON.

```python
if RUN_MEMORY_ARCH_GPU:
    def build_memory_arch_prompt(tokenizer, target_tokens: int, needle_phrase: str) -> str:
        """Build a prompt of approximately the target length that contains a remote needle, and reserve tokens for the trailing question."""
        suffix = f'\nHidden memory token: {needle_phrase}.\nQuestion: What is the hidden memory token?'
        suffix_tokens = len(tokenizer(suffix, add_special_tokens=False).input_ids)
        if suffix_tokens >= target_tokens:
            raise ValueError('目标长度不足以容纳 needle 和问题；请增大 seq_lens。')
        filler = 'The archive contains routine records with no special instruction. '
        chunks = []
        while len(tokenizer(' '.join(chunks), add_special_tokens=False).input_ids) < target_tokens - suffix_tokens:
            chunks.append(filler)
        return ' '.join(chunks) + suffix

    print('length ladder:', MEMORY_ARCH_GPU_CONFIG['seq_lens'], '| repeats:', MEMORY_ARCH_GPU_CONFIG['repeats'])
```

#### 5.4 Run the length ladder and save the JSON

Each model repeats the prefill and single-step decode measurement at each length rung and records the median; memory is split into model resident memory, runtime peak, and incremental peak relative to the current baseline. The code reads `past_key_values`, `cache_params`, `cache`, or `state` in that order; if a model does not expose a readable state interface, a failure is written and empty values are not mistaken for comparable KV/state evidence.

```python
if RUN_MEMORY_ARCH_GPU:
    from statistics import median
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    device = torch.device('cuda')
    dtype = getattr(torch, MEMORY_ARCH_GPU_CONFIG['dtype'])

    def infer_architecture_type(config) -> str:
        """Identify recurrent or hybrid models from known config names; everything else defaults to an explicit KV decoder."""
        model_type = str(getattr(config, 'model_type', '')).lower()
        if any(name in model_type for name in ('zamba', 'jamba')):
            return 'hybrid'
        if 'mamba' in model_type or 'ssm' in model_type:
            return 'recurrent_state'
        return 'explicit_kv'

    def tensor_bytes(value, seen=None) -> int | None:
        """Recursively sum the tensors in a cache/state object; return None for unknown objects."""
        seen = set() if seen is None else seen
        if id(value) in seen:
            return 0
        seen.add(id(value))
        if isinstance(value, torch.Tensor):
            return value.numel() * value.element_size()
        if hasattr(value, 'to_legacy_cache'):
            return tensor_bytes(value.to_legacy_cache(), seen)
        if isinstance(value, (tuple, list)):
            parts = [tensor_bytes(item, seen) for item in value]
            return None if any(part is None for part in parts) else sum(parts)
        if isinstance(value, dict):
            parts = [tensor_bytes(item, seen) for item in value.values()]
            return None if any(part is None for part in parts) else sum(parts)
        if hasattr(value, '__dict__'):
            fields = [item for key, item in vars(value).items() if not key.startswith('_')]
            parts = [tensor_bytes(item, seen) for item in fields]
            return None if not parts or any(part is None for part in parts) else sum(parts)
        return None

    def extract_runtime_state(outputs):
        """Return the model's publicly exposed cache/state field name and byte count; explicitly mark the absence when no interface is exposed."""
        for field in ('past_key_values', 'cache_params', 'cache', 'state'):
            value = getattr(outputs, field, None)
            if value is not None:
                return field, tensor_bytes(value)
        return None, None

    def run_decode_step(model, next_token, state_field, state_value):
        """Run a single-step decode with the public cache/state arguments; raise a recordable error when the interface does not support it."""
        kwargs = {'use_cache': True}
        if state_field is not None:
            kwargs[state_field] = state_value
        return model(next_token, **kwargs)

    def measure_memory_model(model_spec: Dict[str, str]) -> Dict[str, object]:
        """Run the length ladder of one checkpoint and return the structure, quality smoke, cost, and failure records."""
        model_id = model_spec['model_id']
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=MEMORY_ARCH_GPU_CONFIG['revision'])
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        config = AutoConfig.from_pretrained(model_id, revision=MEMORY_ARCH_GPU_CONFIG['revision'])
        inferred_type = infer_architecture_type(config)
        if inferred_type != model_spec['architecture_type']:
            raise ValueError(f"{model_spec['name']} 的声明类型 {model_spec['architecture_type']} 与 config 推断 {inferred_type} 不一致。")
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=MEMORY_ARCH_GPU_CONFIG['revision'], torch_dtype=dtype).to(device).eval()
        torch.cuda.synchronize(device)
        resident_mb = torch.cuda.memory_allocated(device) / 2**20
        rows = []
        for seq_len in MEMORY_ARCH_GPU_CONFIG['seq_lens']:
            prompt = build_memory_arch_prompt(tokenizer, seq_len, MEMORY_ARCH_GPU_CONFIG['needle_phrase'])
            encoded = tokenizer(prompt, return_tensors='pt', truncation=True, max_length=seq_len, add_special_tokens=False)
            input_ids = encoded.input_ids.to(device)
            needle_ids = tokenizer(MEMORY_ARCH_GPU_CONFIG['needle_phrase'], add_special_tokens=False).input_ids
            input_list = input_ids[0].tolist()
            needle_present = any(input_list[idx:idx + len(needle_ids)] == needle_ids for idx in range(len(input_list) - len(needle_ids) + 1))
            if not needle_present:
                raise RuntimeError('needle 在截断后不在输入中；请检查 prompt 构造与 seq_len。')
            prefill_runs, decode_runs = [], []
            outputs = None
            state_field, state_size = None, None
            failure = None
            with torch.inference_mode():
                for _ in range(MEMORY_ARCH_GPU_CONFIG['warmup']):
                    model(input_ids, use_cache=True)
                for _ in range(MEMORY_ARCH_GPU_CONFIG['repeats']):
                    torch.cuda.synchronize(device)
                    before_mb = torch.cuda.memory_allocated(device) / 2**20
                    torch.cuda.reset_peak_memory_stats(device)
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record(); outputs = model(input_ids, use_cache=True); end.record(); torch.cuda.synchronize(device)
                    prefill_runs.append(start.elapsed_time(end))
                    state_field, state_size = extract_runtime_state(outputs)
                    next_token = outputs.logits[:, -1:].argmax(dim=-1)
                    try:
                        decode_start, decode_end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        decode_start.record(); run_decode_step(model, next_token, state_field, getattr(outputs, state_field) if state_field else None); decode_end.record(); torch.cuda.synchronize(device)
                        decode_runs.append(decode_start.elapsed_time(decode_end))
                    except Exception as exc:
                        failure = f'decode_interface_error: {type(exc).__name__}: {exc}'
                        break
                peak_mb = torch.cuda.max_memory_allocated(device) / 2**20
                generated = model.generate(input_ids, max_new_tokens=MEMORY_ARCH_GPU_CONFIG['max_new_tokens'], do_sample=False, use_cache=True)
            completion = tokenizer.decode(generated[0, input_ids.shape[1]:], skip_special_tokens=True)
            if failure is None and state_field is None:
                failure = 'state_interface_not_exposed'
            if failure is None and MEMORY_ARCH_GPU_CONFIG['needle_phrase'] not in completion:
                failure = 'needle_not_recalled'
            rows.append({
                'seq_len': int(input_ids.shape[1]),
                'quality': {'task': 'single_prompt_needle_smoke', 'eval_length': int(input_ids.shape[1]), 'metric': float(MEMORY_ARCH_GPU_CONFIG['needle_phrase'] in completion), 'failure': failure},
                'cost': {
                    'prefill_ms': float(median(prefill_runs)),
                    'decode_tpot_ms': None if not decode_runs else float(median(decode_runs)),
                    'model_resident_memory_mb': resident_mb,
                    'runtime_peak_memory_mb': peak_mb,
                    'incremental_peak_memory_mb': max(0.0, peak_mb - before_mb),
                    'peak_memory_mb': peak_mb,
                    'kv_or_state_memory_mb': None if state_size is None else state_size / 2**20,
                },
                'state_interface': state_field,
            })
        del model
        torch.cuda.empty_cache()
        return {
            'name': model_spec['name'], 'model': model_id, 'architecture_type': inferred_type,
            'architecture': {'model_type': getattr(config, 'model_type', None), 'kv_heads': getattr(config, 'num_key_value_heads', None), 'rope_scaling': getattr(config, 'rope_scaling', None), 'max_position_embeddings': getattr(config, 'max_position_embeddings', None)},
            'rows': rows,
        }

    model_records = [measure_memory_model(model_spec) for model_spec in MEMORY_ARCH_GPU_CONFIG['models']]
    MEMORY_ARCH_RESULTS_DIR = resolve_tutorial_root() / 'benchmarks' / 'results' / '77_memory_architecture'
    MEMORY_ARCH_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MEMORY_ARCH_RESULT_PATH = MEMORY_ARCH_RESULTS_DIR / f"gpu_memory_arch_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    MEMORY_ARCH_RECORD = {
        'workload': MEMORY_ARCH_GPU_CONFIG,
        'hardware': {'gpu': torch.cuda.get_device_name(device), 'torch': torch.__version__, 'cuda': torch.version.cuda},
        'models': model_records,
        'failure': None,
        'evidence_level': 'single_gpu_length_ladder_observational',
        'decision': 'inspect',
        'note': 'Needle smoke is not an independent long-context benchmark; cross-model results are observational.',
    }
    MEMORY_ARCH_RESULT_PATH.write_text(json.dumps(MEMORY_ARCH_RECORD, indent=2, default=str), encoding='utf-8')
    print(f'Saved memory architecture benchmark: {MEMORY_ARCH_RESULT_PATH}')
```

#### 5.5 Read the results, check length trends, and inspect failure records

First compare the quality metric and failure at the same `seq_len`, then see how prefill, TPOT, model resident memory, runtime incremental peak, and KV/state memory change with length. A missing public state interface, a needle absent from the input, or an incompatible decode interface should all be kept as failures; these records show that the current model or adapter does not yet support this comparison.

```python
result_path = globals().get('MEMORY_ARCH_RESULT_PATH')
if result_path is None and MEMORY_ARCH_RESULTS_DIR is not None:
    candidates = sorted(MEMORY_ARCH_RESULTS_DIR.glob('gpu_memory_arch_*.json'))
    result_path = candidates[-1] if candidates else None
if result_path is None:
    print('No memory architecture result found. Run 5.4 after configuring models.')
else:
    record = json.loads(Path(result_path).read_text(encoding='utf-8'))
    print(f"Result: {result_path} | evidence: {record['evidence_level']}")
    for model in record['models']:
        print(f"[{model['name']}] {model['architecture_type']} | {model['model']}")
        for row in model['rows']:
            quality, cost = row['quality'], row['cost']
            print(
                f"  L={row['seq_len']}: quality={quality['metric']:.0f}, failure={quality['failure']}; "
                f"prefill={cost['prefill_ms']:.2f}ms, TPOT={cost['decode_tpot_ms']}, "
                f"resident={cost['model_resident_memory_mb']:.1f}MB, incremental={cost['incremental_peak_memory_mb']:.1f}MB, "
                f"state={cost['kv_or_state_memory_mb']}, interface={row['state_interface']}"
            )
```

#### 5.6 Form a decision and move to extended evaluation

Only when a candidate keeps the quality threshold at the target length rung, meets the cost budget, has no interface or read failures, and has an evidence design that is comparable enough does it enter `accept`. A cross-model observation or a single needle smoke, even with excellent numbers, should first be marked `tune` and then supplemented with an independent task set, more length rungs, and comparable variants.

```python
if 'MEMORY_ARCH_RECORD' in globals():
    all_rows = [row for model in MEMORY_ARCH_RECORD['models'] for row in model['rows']]
    has_failure = any(row['quality']['failure'] for row in all_rows)
    decision = 'tune'
    reason = (
        '存在 quality 或接口 failure，需要先修复候选并扩大评测'
        if has_failure
        else '当前只有长度阶梯与单个 needle smoke，仍需独立长上下文质量集'
    )
    MEMORY_ARCH_RECORD['decision'] = decision
    MEMORY_ARCH_RECORD['decision_reason'] = reason
    MEMORY_ARCH_RESULT_PATH.write_text(json.dumps(MEMORY_ARCH_RECORD, indent=2, default=str), encoding='utf-8')

    import sys
    repository_root = resolve_tutorial_root()
    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))
    from tools.architecture_result_schema import make_producer_record, save_record

    baseline_model = MEMORY_ARCH_RECORD['models'][0]
    candidate_models = MEMORY_ARCH_RECORD['models'][1:]
    comparison_mode = (
        'controlled'
        if MEMORY_ARCH_GPU_CONFIG['comparison_design'] == 'same_family_variant'
        else 'observational'
    )
    failure_rows = {
        model['name']: [
            {'seq_len': row['seq_len'], 'failure': row['quality']['failure']}
            for row in model['rows']
            if row['quality']['failure']
        ]
        for model in MEMORY_ARCH_RECORD['models']
    }
    failure_rows = {name: rows for name, rows in failure_rows.items() if rows}

    companion = make_producer_record(
        semantic_id='ARCH-LONG-SEQUENCE-MEMORY',
        comparison_mode=comparison_mode,
        source={
            'notebook': '02_PyTorch_Algorithms/77_Long_Sequence_Memory_Architecture_Benchmark.ipynb',
            'raw_result_path': str(MEMORY_ARCH_RESULT_PATH),
        },
        runtime={
            'framework': 'transformers',
            'hardware': MEMORY_ARCH_RECORD['hardware'],
            'dtype': MEMORY_ARCH_GPU_CONFIG['dtype'],
            'model_revision': MEMORY_ARCH_GPU_CONFIG['revision'],
        },
        workload={
            key: MEMORY_ARCH_GPU_CONFIG[key]
            for key in ('seq_lens', 'batch_size', 'max_new_tokens', 'warmup', 'repeats', 'needle_phrase')
        },
        baseline={
            'name': baseline_model['name'],
            'model': baseline_model['model'],
            'state_representation': baseline_model['architecture_type'],
        },
        candidates=[
            {
                'name': model['name'],
                'model': model['model'],
                'state_representation': model['architecture_type'],
            }
            for model in candidate_models
        ],
        quality={
            model['name']: [row['quality'] for row in model['rows']]
            for model in MEMORY_ARCH_RECORD['models']
        },
        cost={
            model['name']: [dict(seq_len=row['seq_len'], **row['cost']) for row in model['rows']]
            for model in MEMORY_ARCH_RECORD['models']
        },
        mechanism={
            'length_ladder': MEMORY_ARCH_GPU_CONFIG['seq_lens'],
            'comparison_design': MEMORY_ARCH_GPU_CONFIG['comparison_design'],
            'comparison_notes': MEMORY_ARCH_GPU_CONFIG['comparison_notes'],
            'models': {
                model['name']: {
                    'state_representation': model['architecture_type'],
                    'architecture': model['architecture'],
                    'state_interfaces': [row['state_interface'] for row in model['rows']],
                }
                for model in MEMORY_ARCH_RECORD['models']
            },
        },
        evidence_level='real_benchmark',
        failure=failure_rows,
        decision={
            'status': decision,
            'reason': reason,
            'next_action': 'add an independent long-context quality set and matched architecture variants',
        },
    )
    companion_path = MEMORY_ARCH_RESULT_PATH.with_name(
        MEMORY_ARCH_RESULT_PATH.stem + '_architecture.json'
    )
    if companion_path.exists():
        print(f'Companion already exists and was not overwritten: {companion_path}')
    else:
        save_record(companion_path, companion)
        print(f'Saved companion: {companion_path}')
    print(f'Decision: {decision} — {reason}')
else:
    print('Run 5.4 before forming a decision.')
```

## Related Reading

- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752)
- [Transformers are SSMs](https://arxiv.org/abs/2405.21060)
- [45. Linear Attention and Recurrent State](./45_Linear_Attention_and_Recurrent_State.md)
- [61. Model Architecture Exploration](./61_Model_Architecture_Exploration.md)
- [Large Model Architectures · Linear Attention, SSM, and Hybrid Memory](../topic_discussion/llm_architecture_evolution/10_linear_attention_ssm_and_hybrid.md)
