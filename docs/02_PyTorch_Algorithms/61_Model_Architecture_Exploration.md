# 61. Model Architecture Exploration | 模型架构审计

**Difficulty:** Hard | **Environment:** CPU-first; real checkpoint config audit optional | **Tags:** `model structure`, `architecture audit`, `selection decision` | **Audience:** learners who want to turn a model config into structural judgments

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/61_Model_Architecture_Exploration.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

When you look at a model config, the real question is not "which terms does it use," but: which structural variable did it change, how does that variable change the parameter and state ledger, and which real evidence is still missing before it can enter training or deployment. This section organizes the baseline and single-variable candidates into architecture audit cards: first check the structural difference and the theoretical ledger, then decide whether to continue with a real checkpoint audit, a dedicated benchmark, or stop the current hypothesis.

The quality and cost of long-sequence memory are not measured directly in this section; when a candidate involves explicit KV, recurrent state, or a hybrid architecture, use [77. Long-Sequence Memory Architecture Benchmark](./77_Long_Sequence_Memory_Architecture_Benchmark.md) to run the length-ladder comparison.

**Keywords:** `baseline`, `candidate`, `architecture profile`, `single-variable change`, `evidence level`
## Prerequisite Reading

**Introduction:** First be able to read out the composition and config fields of a Decoder Block, then write a structural change as a comparable candidate instead of merging differences across multiple models into one conclusion.

- [05. LLaMA3 Block Tutorial](./05_LLaMA3_Block_Tutorial.md)
- [08. Architecture Tricks](./08_Architecture_Tricks.md)
- [ARCH-MLA. Multi-head Latent Attention](./ARCH-MLA_Multihead_Latent_Attention.md)
- [ARCH-HYBRID-MEMORY. Attention / SSM Hybrid](./ARCH-HYBRID-MEMORY_Attention_SSM_Hybrid.md)
- [Large Model Architectures · Representative Models and Structure Comparison](../topic_discussion/llm_architecture_evolution/08_representative_models.md)
### Step 1: Pose a testable structural question from the model config

An architecture audit starts from an explicit baseline and one candidate change. For example, when changing MHA to GQA, the study variable is `num_key_value_heads`; when changing FFN capacity, the study variable is `intermediate_size`. The model name, training data, tokenizer, dtype, workload, and evaluation protocol should be fixed first, to avoid miswriting multiple changes as a single structural benefit.

| Audit element | What must be specified | Role |
| --- | --- | --- |
| baseline | Model version and full profile | Gives every difference a reference |
| Single-variable candidate | Changed field, values before and after, design motivation | States what this round is actually testing |
| Fixed conditions | Data, tokenizer, dtype, workload, and evaluation protocol | Keeps results comparable |
| Evidence exit | Config audit, dedicated benchmark, training or serving evaluation | Makes clear which evidence the next step needs |

![Controlled comparison of architecture candidates](../public/02_PyTorch_Algorithms/61_architecture_experiment_flow.svg)
### Step 2: Ground structural differences in parameters, state, and access interfaces

Decoder structural differences usually show up first in three ledgers: parameter count, historical state representation, and access interface. MHA/GQA/MQA mainly change the KV projection and inference state; FFN width mainly changes parameters and computation; window, sparse access, or recurrent state change how history is stored and read. The ledger is used to raise hypotheses; it cannot replace running a real model.

| Structural variable | Direct change | Audit ledger | Subsequent evidence entry |
| --- | --- | --- | --- |
| `num_key_value_heads` / `latent_dim` | K/V sharing or latent representation | Attention parameters, KV/latent bytes per token | [71. MLA / KV Cache Architecture Benchmark](./71_MLA_KV_Cache_Architecture_Benchmark.md) |
| `intermediate_size` | FFN width | MLP parameters and weight bytes | Training or inference workload re-measurement |
| `attention_pattern` / `window_size` | Visible range of history | Connection range and propagation path | [78. Attention Access Pattern Benchmark](./78_Attention_Access_Pattern_Benchmark.md) |
| `state_representation` / `layer_schedule` | Explicit KV, recurrent, or hybrid state | State growth and the split between Attention/SSM layers | [77. Long-Sequence Memory Architecture Benchmark](./77_Long_Sequence_Memory_Architecture_Benchmark.md) |
### Step 3: Distinguish structural hypotheses, real configs, and dedicated performance evidence

The structural ledger can only say "what might change." A config audit of a real checkpoint can confirm whether the candidate really adopts that structure; only a benchmark under a fixed workload can say whether quality, latency, or memory changes. Even when different models have different numbers, those numbers may be affected by scale, training data, tokenizer, and implementation path.

| Evidence level | Questions it can answer | Conclusions it cannot directly support | Next step |
| --- | --- | --- | --- |
| `cpu_structure_ledger` | Whether parameters, state, and interfaces are self-consistent | Real speed or task quality | Read the checkpoint config |
| `checkpoint_config_audit` | Which structural fields the candidate actually uses | That the structure necessarily brings quality gains | Select the corresponding dedicated benchmark |
| `same_family_benchmark` | Quality / cost difference under approximately same-family conditions | General conclusions for other model families | Extend the length or task set |
| `cross_model_observational` | Deployment-candidate differences across models | That the difference is entirely caused by one structural variable | Find a matching variant or keep it as an observational record |
### Step 4: Code design — generate architecture audit cards

The problem area connects the config, single-variable candidate, theoretical ledger, dedicated evidence, and recommended action into one audit card. The structural ledger states what the candidate changed; quality, cost, failure status, and evidence level state whether that change has already been verified under the same workload.

| TODO | Code contract and mechanism responsibility | Key constraint | Test evidence |
| --- | --- | --- | --- |
| TODO 1 | Extract and validate the Decoder profile | hidden/head/KV head and layer count are legal | MHA, GQA, MQA, and illegal dimensions |
| TODO 2 | Check whether the candidate is a single-variable structural change | `changed_field` matches the real difference | Legal single-variable and multi-variable candidates |
| TODO 3 | Build the parameter and state ledger | Q/K/V, FFN, and state representation are recorded separately | KV ledger difference between GQA and MHA |
| TODO 4 | Generate an audit card with dedicated evidence fields | Record workload, quality, cost, failure, and evidence level | KV head change points to 71; empty evidence stays pending |
| TODO 5 | Give the next step based on budget and evidence status | `accept` requires comparable quality and cost records | Structural ledger, failure record, and complete benchmark lead to different outcomes |

```python
from typing import Dict, List
```


```python
def extract_architecture_profile(config: Dict[str, object]) -> Dict[str, object]:
    """TODO 1: Extract and validate the core structural fields of the Decoder."""
    # hidden_size = ???
    # attention_type = ???
    raise NotImplementedError('请先完成 TODO 1')


def validate_single_variable_candidate(baseline: Dict[str, object], candidate: Dict[str, object]) -> Dict[str, object]:
    """TODO 2: Check whether the candidate's declared changed_field matches the real structural difference."""
    # changed_fields = ???
    # ready = ???
    raise NotImplementedError('请先完成 TODO 2')


def build_architecture_ledger(profile: Dict[str, object], dtype_bytes: int = 2, seq_len: int = 1024) -> Dict[str, object]:
    """TODO 3: Build the parameter, theoretical weight, and per-token KV / state ledger."""
    # attention_params = ???
    # kv_bytes_per_token = ???
    raise NotImplementedError('请先完成 TODO 3')


def build_architecture_audit_card(
    baseline: Dict[str, object], candidate: Dict[str, object], evidence: Dict[str, object] | None = None
) -> Dict[str, object]:
    """TODO 4: Write the structural difference, ledger, and corresponding evidence entry as an audit card."""
    # comparison = ???
    # evidence_record = ???  # workload / quality / cost / failure / evidence_level
    # required_evidence = ???
    raise NotImplementedError('请先完成 TODO 4')


def recommend_audit_action(card: Dict[str, object], *, max_param_delta: int) -> Dict[str, object]:
    """TODO 5: Return accept, tune, or reject according to the parameter budget and evidence status."""
    # decision = ???
    # next_action = ???
    raise NotImplementedError('请先完成 TODO 5')
```


```python
# Each test verifies only one audit mechanism, making it easier to locate TODO responsibility.
def test_profile_contract():
    mha = extract_architecture_profile({'hidden_size': 16, 'num_hidden_layers': 2, 'num_attention_heads': 4, 'num_key_value_heads': 4, 'intermediate_size': 32, 'vocab_size': 100})
    gqa = extract_architecture_profile({**mha, 'num_key_value_heads': 2})
    mqa = extract_architecture_profile({**mha, 'num_key_value_heads': 1})
    assert mha['attention_type'] == 'MHA'
    assert gqa['attention_type'] == 'GQA'
    assert mqa['attention_type'] == 'MQA'
    assert not extract_architecture_profile({**mha, 'num_key_value_heads': 3})['ready']
    return mha, gqa


def test_single_variable_change(mha, gqa):
    candidate = {**gqa, 'changed_field': 'num_key_value_heads'}
    assert validate_single_variable_candidate(mha, candidate)['ready']
    assert not validate_single_variable_candidate(mha, {**candidate, 'intermediate_size': 48})['ready']


def test_architecture_ledger(mha, gqa):
    mha_ledger = build_architecture_ledger(mha, seq_len=64)
    gqa_ledger = build_architecture_ledger(gqa, seq_len=64)
    assert gqa_ledger['kv_bytes_per_token'] < mha_ledger['kv_bytes_per_token']
    assert gqa_ledger['attention_params'] < mha_ledger['attention_params']


def test_audit_card_evidence_contract(mha, gqa):
    card = build_architecture_audit_card(mha, {**gqa, 'changed_field': 'num_key_value_heads'})
    assert card['required_evidence']['primary_project'] == '71_MLA_KV_Cache_Architecture_Benchmark'
    assert set(card['required_evidence']['fields']) == {'workload', 'quality', 'cost', 'failure', 'evidence_level'}
    assert card['evidence']['evidence_level'] == 'cpu_structure_ledger'
    block_card = build_architecture_audit_card(mha, {**mha, 'intermediate_size': 48, 'changed_field': 'intermediate_size'})
    assert block_card['required_evidence']['primary_project'] == '60_Decoder_Block_Stability_Benchmark'
    moe_candidate = {**mha, 'num_local_experts': 8, 'changed_field': 'num_local_experts'}
    moe_card = build_architecture_audit_card(mha, moe_candidate)
    assert moe_card['required_evidence']['primary_project'] == '80_MoE_Expert_Parallel_Benchmark'
    assert recommend_audit_action(card, max_param_delta=0)['decision'] == 'tune'


def test_audit_decision(mha, gqa):
    candidate = {**gqa, 'changed_field': 'num_key_value_heads'}
    evidence = {
        'workload': {'context_length': 4096, 'prompt_template': 'fixed'},
        'quality': {'metric': 'retrieval_accuracy', 'value': 0.92, 'threshold': 0.90, 'passed': True},
        'cost': {'prefill_ms': 12.0, 'tpot_ms': 1.1, 'peak_memory_mb': 512.0, 'passed': True},
        'failure': None,
        'evidence_level': 'same_family_benchmark',
    }
    accepted = build_architecture_audit_card(mha, candidate, evidence)
    assert recommend_audit_action(accepted, max_param_delta=0)['decision'] == 'accept'
    failed = build_architecture_audit_card(mha, candidate, {**evidence, 'failure': 'cache interface unavailable'})
    assert recommend_audit_action(failed, max_param_delta=0)['decision'] == 'tune'


mha_profile, gqa_profile = test_profile_contract()
test_single_variable_change(mha_profile, gqa_profile)
test_architecture_ledger(mha_profile, gqa_profile)
test_audit_card_evidence_contract(mha_profile, gqa_profile)
test_audit_decision(mha_profile, gqa_profile)
print('✅ 模型架构审计项目：结构、账本、专项证据与决策测试通过。')
```

---

## Reference Code and Analysis

```python
def extract_architecture_profile(config: Dict[str, object]) -> Dict[str, object]:
    """TODO 1: Extract and validate the core structural fields of the Decoder."""
    required = ('hidden_size', 'num_hidden_layers', 'num_attention_heads', 'intermediate_size', 'vocab_size')
    missing = [key for key in required if key not in config]
    if missing:
        return {'ready': False, 'issues': [f'missing: {key}' for key in missing]}
    hidden_size = int(config['hidden_size'])
    attention_heads = int(config['num_attention_heads'])
    kv_heads = int(config.get('num_key_value_heads', attention_heads))
    issues = []
    if min(hidden_size, attention_heads, kv_heads, int(config['num_hidden_layers']), int(config['intermediate_size']), int(config['vocab_size'])) <= 0:
        issues.append('all dimensions must be positive')
    if not issues and hidden_size % attention_heads:
        issues.append('hidden_size must divide num_attention_heads')
    if not issues and attention_heads % kv_heads:
        issues.append('num_attention_heads must divide num_key_value_heads')
    attention_type = 'MHA' if kv_heads == attention_heads else ('MQA' if kv_heads == 1 else 'GQA')
    return {
        'ready': not issues, 'issues': issues, 'hidden_size': hidden_size,
        'num_hidden_layers': int(config['num_hidden_layers']), 'num_attention_heads': attention_heads,
        'num_key_value_heads': kv_heads, 'intermediate_size': int(config['intermediate_size']),
        'vocab_size': int(config['vocab_size']), 'head_dim': hidden_size // attention_heads if attention_heads else 0,
        'attention_type': attention_type, 'attention_pattern': str(config.get('attention_pattern', 'dense')),
        'state_representation': str(config.get('state_representation', 'kv_cache')),
        'num_local_experts': int(config.get('num_local_experts', config.get('num_experts', 0)) or 0),
        'num_experts_per_tok': int(config.get('num_experts_per_tok', config.get('top_k', 0)) or 0),
        'capacity_factor': float(config.get('capacity_factor', 0.0) or 0.0),
    }


def validate_single_variable_candidate(baseline: Dict[str, object], candidate: Dict[str, object]) -> Dict[str, object]:
    """TODO 2: Check whether the candidate's declared changed_field matches the real structural difference."""
    fields = ('num_key_value_heads', 'intermediate_size', 'num_hidden_layers', 'attention_pattern', 'state_representation', 'num_local_experts', 'num_experts_per_tok', 'capacity_factor')
    changes = [field for field in fields if baseline.get(field) != candidate.get(field)]
    declared = str(candidate.get('changed_field', ''))
    issues = []
    if not candidate.get('ready', False):
        issues.append('candidate profile is invalid')
    if len(changes) != 1:
        issues.append(f'expected exactly one structural change, got: {changes}')
    elif declared != changes[0]:
        issues.append(f'changed_field should be {changes[0]}')
    return {'ready': not issues, 'issues': issues, 'changed_fields': changes}


def build_architecture_ledger(profile: Dict[str, object], dtype_bytes: int = 2, seq_len: int = 1024) -> Dict[str, object]:
    """TODO 3: Build the parameter, theoretical weight, and per-token KV / state ledger."""
    if not profile.get('ready', False) or dtype_bytes <= 0 or seq_len <= 0:
        raise ValueError('profile、dtype_bytes 或 seq_len 不合法')
    h, layers, heads, kv_heads = (int(profile[key]) for key in ('hidden_size', 'num_hidden_layers', 'num_attention_heads', 'num_key_value_heads'))
    head_dim, intermediate, vocab = int(profile['head_dim']), int(profile['intermediate_size']), int(profile['vocab_size'])
    attention_per_layer = h * h + 2 * h * kv_heads * head_dim + h * h
    attention_params = layers * attention_per_layer
    mlp_params = layers * 3 * h * intermediate
    embedding_params = vocab * h
    norm_params = layers * 2 * h
    total_params = attention_params + mlp_params + embedding_params + norm_params
    kv_bytes_per_token = 2 * layers * kv_heads * head_dim * dtype_bytes if profile['state_representation'] == 'kv_cache' else 0
    return {'attention_params': attention_params, 'mlp_params': mlp_params, 'embedding_params': embedding_params, 'norm_params': norm_params, 'total_params': total_params, 'weight_bytes': total_params * dtype_bytes, 'kv_bytes_per_token': kv_bytes_per_token, 'state_bytes_at_seq_len': kv_bytes_per_token * seq_len, 'evidence_level': 'cpu_structure_ledger'}


def build_architecture_audit_card(
    baseline: Dict[str, object], candidate: Dict[str, object], evidence: Dict[str, object] | None = None
) -> Dict[str, object]:
    """TODO 4: Write the structural difference, ledger, and dedicated evidence as an audit card."""
    comparison = validate_single_variable_candidate(baseline, candidate)
    if not comparison['ready']:
        return {'ready': False, 'issues': comparison['issues']}
    baseline_ledger = build_architecture_ledger(baseline)
    candidate_ledger = build_architecture_ledger(candidate)
    changed_field = comparison['changed_fields'][0]
    primary_project = {
        'intermediate_size': '60_Decoder_Block_Stability_Benchmark',
        'num_hidden_layers': '60_Decoder_Block_Stability_Benchmark',
        'num_key_value_heads': '71_MLA_KV_Cache_Architecture_Benchmark',
        'attention_pattern': '78_Attention_Access_Pattern_Benchmark',
        'state_representation': '77_Long_Sequence_Memory_Architecture_Benchmark',
        'num_local_experts': '80_MoE_Expert_Parallel_Benchmark',
        'num_experts_per_tok': '80_MoE_Expert_Parallel_Benchmark',
        'capacity_factor': '80_MoE_Expert_Parallel_Benchmark',
    }.get(changed_field, 'workload_specific_training_or_inference_benchmark')
    evidence = dict(evidence or {})
    evidence_record = {
        'workload': dict(evidence.get('workload', {})),
        'quality': dict(evidence.get('quality', {})),
        'cost': dict(evidence.get('cost', {})),
        'failure': evidence.get('failure'),
        'evidence_level': str(evidence.get('evidence_level', 'cpu_structure_ledger')),
    }
    return {
        'ready': True,
        'changed_field': changed_field,
        'baseline_ledger': baseline_ledger,
        'candidate_ledger': candidate_ledger,
        'param_delta': candidate_ledger['total_params'] - baseline_ledger['total_params'],
        'required_evidence': {
            'primary_project': primary_project,
            'fields': ('workload', 'quality', 'cost', 'failure', 'evidence_level'),
        },
        'evidence': evidence_record,
    }


def recommend_audit_action(card: Dict[str, object], *, max_param_delta: int) -> Dict[str, object]:
    """TODO 5: Return accept, tune, or reject according to the parameter budget and dedicated evidence."""
    if not card.get('ready', False):
        return {'decision': 'reject', 'reason': '候选结构契约不成立', 'next_action': 'repair_candidate'}
    if int(card['param_delta']) > max_param_delta:
        return {'decision': 'reject', 'reason': '参数增量超过预算', 'next_action': 'reduce_structure_change'}
    evidence = card.get('evidence', {})
    if evidence.get('failure'):
        return {'decision': 'tune', 'reason': f"专项证据存在失败：{evidence['failure']}", 'next_action': card['required_evidence']['primary_project']}
    if evidence.get('evidence_level') != 'same_family_benchmark':
        return {'decision': 'tune', 'reason': '尚缺同家族、同 workload 的 benchmark 证据', 'next_action': card['required_evidence']['primary_project']}
    if not evidence.get('quality', {}).get('passed') or not evidence.get('cost', {}).get('passed'):
        return {'decision': 'tune', 'reason': '质量与成本尚未同时满足目标', 'next_action': 'expand_or_remeasure'}
    return {'decision': 'accept', 'reason': '结构差分、预算与可比质量/成本证据一致', 'next_action': 'document_adoption'}
```

### Analysis

The audit card first confirms whether the structural difference can be attributed, then plugs the evidence returned by the dedicated projects into the judgment through uniform fields.

**TODO 1: Structural profile**: hidden size, Attention heads, KV heads, and layer count form the minimal structural record; the relation between heads and KV heads distinguishes MHA, GQA, and MQA.

**TODO 2: Single-variable candidate**: only when the candidate changes one structural field at a time can later quality or cost changes be matched to that change.

**TODO 3: Structural ledger**: the parameter and per-token KV state ledger gives the candidate's resource trend, but cannot replace real measurement.

**TODO 4: Dedicated evidence**: the audit card uniformly accepts `workload`, `quality`, `cost`, `failure`, and `evidence_level`. KV head comparisons go to 71, access range to 78, and recurrent state to 77; only after the results of these projects are filled back can a comparable conclusion be formed.

**TODO 5: Project decision**: reject when the structure is illegal or over budget; continue tuning when a same-family benchmark is missing, quality/cost does not meet the target, or a failure record exists; adopt only when the structural difference, budget, and comparable evidence are consistent.
### Step 5: Optional real checkpoint config audit

This group of cells only reads the configs of two checkpoints and generates structural profiles and audit cards; it does not load weights, measure throughput, or write config differences as performance conclusions. Block width or depth changes go to 60; KV heads go to 71; MoE expert capacity, overflow, or dispatch goes to 80; Attention access range goes to 78; long-sequence memory goes to 77.

#### 5.1 Configure the model candidates and audit scope

| Item | Configuration content | Recording purpose |
| --- | --- | --- |
| baseline / candidate | Two checkpoint IDs and revisions | Trace the config source |
| `changed_field` | The structural field expected to be the only change | Check whether it really is a single-variable candidate |
| Audit output | profile, ledger, audit card, and decision | Preserve a reviewable structural judgment |

```python
# Disabled by default; only reads the checkpoint config, without downloading or loading model weights.
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

RUN_ARCH_CONFIG_AUDIT = os.environ.get('RUN_ARCH_CONFIG_AUDIT', '0') == '1'
ARCH_CONFIG_AUDIT = {
    'baseline_model': os.environ.get('ARCH_AUDIT_BASELINE_MODEL', ''),
    'candidate_model': os.environ.get('ARCH_AUDIT_CANDIDATE_MODEL', ''),
    'revision': os.environ.get('ARCH_AUDIT_REVISION', 'main'),
    'changed_field': os.environ.get('ARCH_AUDIT_CHANGED_FIELD', 'num_key_value_heads'),
    'existing_config_result': os.environ.get('ARCH_AUDIT_CONFIG_RESULT', ''),
    'producer_results': {
        'ARCH-BLOCK-STABILITY': os.environ.get('ARCH_EVIDENCE_BLOCK', ''),
        'ARCH-ATTENTION-ACCESS': os.environ.get('ARCH_EVIDENCE_ACCESS', ''),
        'ARCH-MLA-KV': os.environ.get('ARCH_EVIDENCE_MLA', ''),
        'ARCH-LONG-SEQUENCE-MEMORY': os.environ.get('ARCH_EVIDENCE_MEMORY', ''),
    },
}
print('Architecture config audit is', 'enabled' if RUN_ARCH_CONFIG_AUDIT else 'disabled')
print('Set two checkpoint IDs and RUN_ARCH_CONFIG_AUDIT=1 to read their configs.')
```

#### 5.2 Read the config, generate an audit card, and save JSON

The config read in is mapped to the profile of this section. If the real difference involves more than one field, the audit card returns `reject`; this means the candidate should be split, not that the model is unusable.

```python
if not RUN_ARCH_CONFIG_AUDIT:
    print('Config audit skipped. Enable RUN_ARCH_CONFIG_AUDIT after configuring model IDs.')
else:
    from transformers import AutoConfig
    missing = [key for key in ('baseline_model', 'candidate_model') if not ARCH_CONFIG_AUDIT[key]]
    if missing:
        raise ValueError(f'请先配置 checkpoint：{missing}')

    def profile_from_hf_config(model_id: str) -> Dict[str, object]:
        """Read common Decoder config fields; missing fields are exposed by the profile contract."""
        config = AutoConfig.from_pretrained(model_id, revision=ARCH_CONFIG_AUDIT['revision'])
        raw = {
            'hidden_size': getattr(config, 'hidden_size', None),
            'num_hidden_layers': getattr(config, 'num_hidden_layers', None),
            'num_attention_heads': getattr(config, 'num_attention_heads', None),
            'num_key_value_heads': getattr(config, 'num_key_value_heads', getattr(config, 'num_attention_heads', None)),
            'intermediate_size': getattr(config, 'intermediate_size', None),
            'vocab_size': getattr(config, 'vocab_size', None),
            'attention_pattern': getattr(config, 'attention_pattern', 'dense'),
            'state_representation': 'recurrent_state' if 'mamba' in str(getattr(config, 'model_type', '')).lower() else 'kv_cache',
            'num_local_experts': getattr(config, 'num_local_experts', getattr(config, 'num_experts', 0)),
            'num_experts_per_tok': getattr(config, 'num_experts_per_tok', getattr(config, 'top_k', 0)),
            'capacity_factor': getattr(config, 'capacity_factor', 0.0),
        }
        profile = extract_architecture_profile(raw)
        profile['model_id'] = model_id
        profile['model_type'] = getattr(config, 'model_type', None)
        return profile

    baseline_profile = profile_from_hf_config(ARCH_CONFIG_AUDIT['baseline_model'])
    candidate_profile = profile_from_hf_config(ARCH_CONFIG_AUDIT['candidate_model'])
    candidate_profile['changed_field'] = ARCH_CONFIG_AUDIT['changed_field']
    card = build_architecture_audit_card(
        baseline_profile, candidate_profile,
        evidence={'workload': {'model_revision': ARCH_CONFIG_AUDIT['revision']}, 'evidence_level': 'checkpoint_config_audit'}
    )
    result = {
        'provenance': {'revision': ARCH_CONFIG_AUDIT['revision'], 'mode': 'checkpoint_config_audit'},
        'baseline': baseline_profile,
        'candidate': candidate_profile,
        'audit_card': card,
        'decision': recommend_audit_action(card, max_param_delta=0),
    }
    root = Path(os.environ.get('LLM_ALGO_REPO_DIR', Path.cwd()))
    result_dir = root / 'benchmarks' / 'results' / '61_architecture_exploration'
    result_dir.mkdir(parents=True, exist_ok=True)
    ARCH_CONFIG_AUDIT_PATH = result_dir / f"config_audit_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    ARCH_CONFIG_AUDIT_PATH.write_text(json.dumps(result, indent=2, default=str), encoding='utf-8')
    print(f'Saved config audit: {ARCH_CONFIG_AUDIT_PATH}')
```

#### 5.3 Read the audit result and move on to dedicated evidence

The config audit only determines "which kind of evidence needs to be added." `60` compares Block variants, `71` compares KV representations, `77` compares long-sequence memory, and `80` provides cross evidence on MoE capacity, overflow, and dispatch. These projects each store workload, quality, cost, failure, and evidence level; 61 only aggregates the returned records into a selection conclusion.

```python
result_path = globals().get('ARCH_CONFIG_AUDIT_PATH')
if result_path is None and ARCH_CONFIG_AUDIT['existing_config_result']:
    result_path = Path(ARCH_CONFIG_AUDIT['existing_config_result'])
if result_path is None:
    print('No config audit result found. Run 5.2 after configuring model IDs.')
else:
    record = json.loads(Path(result_path).read_text(encoding='utf-8'))
    card, decision = record['audit_card'], record['decision']
    print('changed field:', card.get('changed_field'))
    print('evidence project:', card.get('required_evidence', {}).get('primary_project'))
    print(f"decision: {decision['decision']} — {decision['reason']}")
```

#### 5.4 Register the dedicated producer results

Fill the `producer_results` in 5.1 with the architecture companions that have already been generated. 61 does not copy their quality or performance metrics; it only registers the semantic ID, file path, and hash. The MoE 80 still belongs to the communication and parallelism contract and is not mixed into the architecture producer list.

```python
import sys

ARCH_REPOSITORY_ROOT = next(
    (path for path in (Path.cwd(), *Path.cwd().parents) if (path / 'tools' / 'architecture_result_schema.py').is_file()),
    None,
)
if ARCH_REPOSITORY_ROOT is None:
    raise RuntimeError('未找到 tools/architecture_result_schema.py，请从教程仓库中运行本节。')
if str(ARCH_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(ARCH_REPOSITORY_ROOT))

from tools.architecture_result_schema import (
    decide_audit, make_audit_record, make_evidence_reference, save_record, validate_record,
    verify_evidence_reference,
)

ARCH_PROJECT_TO_SEMANTIC_ID = {
    '60_Decoder_Block_Stability_Benchmark': 'ARCH-BLOCK-STABILITY',
    '71_MLA_KV_Cache_Architecture_Benchmark': 'ARCH-MLA-KV',
    '77_Long_Sequence_Memory_Architecture_Benchmark': 'ARCH-LONG-SEQUENCE-MEMORY',
    '78_Attention_Access_Pattern_Benchmark': 'ARCH-ATTENTION-ACCESS',
}

```

#### 5.5 Verify sources, hashes, and evidence status

Each source must be a valid producer companion, and the semantic ID must match the registered item. Missing files, field errors, or hash changes all enter the issue list; a failed source can be kept for explanation, but cannot support `accept`.

```python
ARCH_PRODUCER_REFERENCES = []
ARCH_PRODUCER_RECORDS = {}
ARCH_REFERENCE_ISSUES = []
for semantic_id, configured_path in ARCH_CONFIG_AUDIT['producer_results'].items():
    if not configured_path:
        continue
    producer_path = Path(configured_path)
    try:
        producer_record = json.loads(producer_path.read_text(encoding='utf-8'))
    except (OSError, json.JSONDecodeError) as exc:
        ARCH_REFERENCE_ISSUES.append(f'{semantic_id}: unreadable result: {exc}')
        continue
    record_errors = validate_record(producer_record)
    if producer_record.get('semantic_id') != semantic_id:
        record_errors.append('configured semantic_id does not match producer record')
    if producer_record.get('role') != 'producer':
        record_errors.append('record role is not producer')
    if record_errors:
        ARCH_REFERENCE_ISSUES.extend(f'{semantic_id}: {error}' for error in record_errors)
        continue
    reference = make_evidence_reference(semantic_id=semantic_id, result_path=producer_path)
    reference_errors = verify_evidence_reference(reference)
    if reference_errors:
        ARCH_REFERENCE_ISSUES.extend(f'{semantic_id}: {error}' for error in reference_errors)
        continue
    ARCH_PRODUCER_REFERENCES.append(reference)
    ARCH_PRODUCER_RECORDS[semantic_id] = producer_record

print({'valid_references': [item['semantic_id'] for item in ARCH_PRODUCER_REFERENCES]})
if ARCH_REFERENCE_ISSUES:
    print({'reference_issues': ARCH_REFERENCE_ISSUES})

```

#### 5.6 Generate the architecture audit record

The final judgment checks both the config difference and the required dedicated evidence. When sources are missing, a producer fails, a producer is still `tune/reject`, or the current change can only be explained by a cross project such as 80, 61 will not give `accept`.

```python
if result_path is None:
    print('No config audit result; architecture audit record was not created.')
else:
    config_record = json.loads(Path(result_path).read_text(encoding='utf-8'))
    config_card = config_record['audit_card']
    config_decision = config_record['decision']
    required_project = config_card.get('required_evidence', {}).get('primary_project')
    required_semantic_id = ARCH_PROJECT_TO_SEMANTIC_ID.get(required_project)
    external_required = required_project is not None and required_semantic_id is None
    producer_decisions = {
        semantic_id: record.get('decision', {}).get('status', 'pending')
        for semantic_id, record in ARCH_PRODUCER_RECORDS.items()
    }
    audit_gate = decide_audit(
        config_decision=config_decision,
        required_semantic_id=required_semantic_id,
        producer_records=ARCH_PRODUCER_RECORDS,
        reference_issues=ARCH_REFERENCE_ISSUES,
        external_required=external_required,
    )
    final_decision, final_reason = audit_gate['status'], audit_gate['reason']

    if not ARCH_PRODUCER_REFERENCES:
        print({'decision': 'tune', 'reason': '尚未登记有效的架构 producer companion'})
    else:
        audit_record = make_audit_record(
            source={
                'notebook': '02_PyTorch_Algorithms/61_Model_Architecture_Exploration.ipynb',
                'config_audit_path': str(result_path),
            },
            runtime={'mode': 'offline_architecture_audit'},
            workload=config_card.get('evidence', {}).get('workload') or {'model_revision': ARCH_CONFIG_AUDIT['revision']},
            baseline=config_record['baseline'],
            candidates=[config_record['candidate']],
            quality={'producer_decisions': producer_decisions},
            cost={'referenced_producer_count': len(ARCH_PRODUCER_REFERENCES)},
            references=ARCH_PRODUCER_REFERENCES,
            audit={
                'changed_field': config_card.get('changed_field'),
                'required_project': required_project,
                'required_semantic_id': required_semantic_id,
                'reference_issues': ARCH_REFERENCE_ISSUES,
                'config_decision': config_decision,
            },
            evidence_level='real_benchmark',
            decision={
                'status': final_decision,
                'reason': final_reason,
                'next_action': required_project if final_decision != 'accept' else 'register architecture decision',
            },
        )
        audit_path = Path(result_path).with_name(Path(result_path).stem + '_architecture.json')
        if audit_path.exists():
            print(f'Audit companion already exists and was not overwritten: {audit_path}')
        else:
            save_record(audit_path, audit_record)
            print(f'Saved architecture audit: {audit_path}')
        print({'decision': final_decision, 'reason': final_reason})

```

## Related Reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762): The foundational structure of the Transformer.
- [LLaMA](https://arxiv.org/abs/2302.13971): The combination of RMSNorm, SwiGLU, and RoPE in the modern Decoder.
- [Hugging Face Transformers AutoConfig](https://huggingface.co/docs/transformers/main_classes/configuration): The official interface for reading checkpoint structural fields.
- [60. Decoder Block Stability Benchmark](./60_Decoder_Block_Stability_Benchmark.md): Dedicated comparison of stability, quality, and cost across Block variants.
- [71. MLA / KV Cache Architecture Benchmark](./71_MLA_KV_Cache_Architecture_Benchmark.md): Dedicated comparison of KV representations and capacity.
- [77. Long-Sequence Memory Architecture Benchmark](./77_Long_Sequence_Memory_Architecture_Benchmark.md): Length-ladder comparison of explicit KV, recurrent state, and hybrid memory.
- [78. Attention Access Pattern Benchmark](./78_Attention_Access_Pattern_Benchmark.md): Dedicated evidence for global, windowed, block-sparse, and selectively sparse access.
- [80. MoE Expert Parallel Benchmark](./80_MoE_Expert_Parallel_Benchmark.md): Evidence on MoE capacity, overflow, dispatch, and cross-GPU communication; this section only cites its conclusions.