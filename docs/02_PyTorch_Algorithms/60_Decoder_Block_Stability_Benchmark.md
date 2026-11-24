# 60. Decoder Block Stability Benchmark | Decoder Block 稳定性基准

**Difficulty:** Hard  

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/60_Decoder_Block_Stability_Benchmark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*

**Environment:** CPU-first; GPU optional  
**Tags:** `model architecture`, `Decoder Block`, `Pre-Norm`, `RMSNorm`, `SwiGLU`, `Benchmark`  
**Audience:** learners who already understand Decoder Block components and are ready to compare structural variants

---

## Section Guide

A modern Decoder Block usually consists of Norm, Attention, FFN, and two residual paths. Sharing component names does not mean sharing training behavior: Norm placement, Norm type, and FFN activation all change the gradient path, the activation scale, and the parameter cost. This section writes these choices as single-variable candidates, first running a CPU stability check under fixed inputs and depth; when matched checkpoints are available, it then uses the GPU to record quality, step time, and peak memory.
## Prerequisite Reading

**Introduction:** First understand how the hidden state passes through Norm, Attention, FFN, and residual to form one Decoder Block, then compare what changes when one structural choice in the same skeleton is altered.

- [01. RMSNorm Tutorial](./01_RMSNorm_Tutorial.md)
- [02. SwiGLU Activation](./02_SwiGLU_Activation.md)
- [05. LLaMA3 Block Tutorial](./05_LLaMA3_Block_Tutorial.md)
- [LLM Architecture Evolution · Block and Residual Backbone](../topic_discussion/llm_architecture_evolution/06_block_residual_path.md)
### Step 1: Write Block Variants as Controlled Candidates

This section takes `Pre-Norm + RMSNorm + SwiGLU` as the baseline. Each candidate changes only one structural field: Norm placement, Norm type, or FFN activation; the model width, number of layers, inputs, random seed, and training budget stay the same. Only then can a change in gradients or cost be attributed to that field.

| Candidate dimension | Baseline | Single-variable candidate | What to observe first |
| --- | --- | --- | --- |
| Norm placement | Pre-Norm | Post-Norm | Deep residual paths and gradient scale |
| Norm type | RMSNorm | LayerNorm | Activation scale, parameters, and the stability proxy |
| FFN activation | SwiGLU | GELU | FFN parameter count and output changes |
| Fixed conditions | `d_model`, `d_ff`, number of layers, inputs, seed | Unchanged | Keeps the candidates comparable |

![Controlled comparison of Decoder Block variants: replacing only one structural choice in the same residual backbone](../public/02_PyTorch_Algorithms/60_decoder_block_stability_map.svg)
### Step 2: Stability Comes from the Residual Path and Scale Control

Pre-Norm first adjusts the hidden state to a controllable scale and then feeds it into Attention or the FFN, with the sublayer output returning to the backbone through the residual; Post-Norm instead normalizes after the residual sum. RMSNorm and LayerNorm both control scale, but LayerNorm also re-centers. They are not a conclusion about "which one is necessarily better", but candidates that need re-measurement under different depths, learning rates, and data conditions.

| Mechanism | Directly changes | CPU proxy evidence | Evidence the GPU must add |
| --- | --- | --- | --- |
| Norm placement | The order of the sublayer input and the residual | Whether the output is finite, the input gradient norm | The loss curve, gradient anomalies, convergence stability |
| Norm type | Whether the mean is subtracted and how scaling is done | Activation standard deviation, parameter count | step time, validation-set quality |
| FFN activation | Channel gating and nonlinearity | Parameter count, output scale | Quality and throughput under the same budget |

![Residual paths of Pre-Norm and Post-Norm](../public/02_PyTorch_Algorithms/60_norm_residual_paths.svg)
### Step 3: Record Quality, Stability, and Cost Separately

One Block benchmark keeps at least three kinds of evidence. The CPU can only check whether the structure, the numerical values, and the gradients are reachable; only the GPU can measure the real step time, peak memory, and validation quality. If quality improves while cost exceeds the budget, or cost drops while quality fails, the candidate cannot be adopted directly.

| Evidence layer | Minimum fields | The question it answers |
| --- | --- | --- |
| Structural contract | baseline, candidate, the single changed field, fixed conditions | Whether the comparison really changed only one design |
| CPU stability proxy | finite, loss, input grad norm, activation std, parameter count | Whether the structure runs and the gradients are reachable |
| GPU measurement | checkpoint, eval metric, step time, peak memory, failure record | Whether the candidate can be retained in real training |
| Decision | quality gate, cost budget, evidence level, `accept / tune / reject` | Whether it is worth expanding the experiment next |
### Step 4: Code Design — Block Contract, Stability Probe, and Decision

The problem area first validates whether a Block specification holds, then ensures that a candidate changes only one field. It then uses small multi-layer Blocks to check the forward values, the input gradient, the activation scale, and the parameter count, and finally places the baseline and the candidate into a quality–cost decision. This CPU probe does not replace real training, but it can stop invalid or incomparable candidates from entering the GPU experiment.

| TODO | Mechanism responsibility | Variable-level hint | Test focus |
| --- | --- | --- | --- |
| TODO 1 | Validate the Block specification | `norm_position`, `norm_kind`, `activation`, dimensions | Valid structure and FFN width |
| TODO 2 | Identify the single structural difference | `changed_fields`, `declared_field` | Only one candidate variable is allowed |
| TODO 3 | Run the stability probe | `loss`, `input_grad_norm`, `activation_std`, `finite` | Both forward and backward are reachable |
| TODO 4 | Summarize the quality–cost decision | `quality_ok`, `cost_ok`, `decision` | Evidence level and reject branches |

```python
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import torch
from torch import nn
import torch.nn.functional as F

```


```python
@dataclass(frozen=True)
class BlockSpec:
    """A single Decoder Block design under a fixed width and FFN budget."""

    norm_position: str
    norm_kind: str
    activation: str
    d_model: int = 16
    d_ff: int = 32


# TODO 1: Validate the Block specification.
def validate_block_spec(spec: BlockSpec) -> Dict[str, Any]:
    """Return a ready flag and issues for one Block candidate.

    Variables to determine:
    # norm_position = ???  # pre_norm / post_norm
    # norm_kind = ???      # rmsnorm / layernorm
    # activation = ???     # swiglu / gelu
    # issues = ???         # include invalid dimensions or incompatible FFN width
    """
    raise NotImplementedError('请先完成 TODO 1')


# TODO 2: Confirm that the baseline and the candidate change only one structural field.
def validate_single_block_change(baseline: BlockSpec, candidate: BlockSpec, declared_field: str) -> Dict[str, Any]:
    """Return the changed field only when the comparison is controlled.

    Variables to determine:
    # changed_fields = ???  # compare norm_position / norm_kind / activation
    # ready = ???           # exactly one changed field and it equals declared_field
    # return {'ready': ready, 'changed_fields': changed_fields, 'issues': issues}
    """
    raise NotImplementedError('请先完成 TODO 2')


class _RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * scale * self.weight


class _ToyDecoderBlock(nn.Module):
    """Small attention-like Block for a deterministic stability probe, not a pretrained LLM."""

    def __init__(self, spec: BlockSpec):
        super().__init__()
        norm = _RMSNorm if spec.norm_kind == 'rmsnorm' else nn.LayerNorm
        self.spec = spec
        self.norm1, self.norm2 = norm(spec.d_model), norm(spec.d_model)
        self.token_mixer = nn.Linear(spec.d_model, spec.d_model, bias=False)
        if spec.activation == 'swiglu':
            self.ff_in = nn.Linear(spec.d_model, 2 * spec.d_ff, bias=False)
            self.ff_out = nn.Linear(spec.d_ff, spec.d_model, bias=False)
        else:
            self.ff_in = nn.Linear(spec.d_model, spec.d_ff, bias=False)
            self.ff_out = nn.Linear(spec.d_ff, spec.d_model, bias=False)

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ff_in(x)
        if self.spec.activation == 'swiglu':
            gate, value = h.chunk(2, dim=-1)
            h = F.silu(gate) * value
        else:
            h = F.gelu(h)
        return self.ff_out(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.spec.norm_position == 'pre_norm':
            x = x + self.token_mixer(self.norm1(x))
            return x + self._ffn(self.norm2(x))
        x = self.norm1(x + self.token_mixer(x))
        return self.norm2(x + self._ffn(x))


# TODO 3: Run multi-layer Blocks on fixed inputs and return the stability proxy.
def run_block_stability_probe(spec: BlockSpec, *, depth: int = 4, seed: int = 0) -> Dict[str, Any]:
    """Measure a CPU-only forward/backward probe for one valid Block spec.

    Variables to determine:
    # blocks = ???          # repeat _ToyDecoderBlock(spec) depth times
    # loss = ???            # scalar objective from final hidden states
    # input_grad_norm = ??? # gradient norm of the original input
    # activation_std = ???  # output standard deviation
    # finite = ???          # forward and backward values are finite
    """
    raise NotImplementedError('请先完成 TODO 3')


# TODO 4: Form the next-step recommendation under quality, cost, and evidence level.
def decide_block_candidate(baseline: Dict[str, Any], candidate: Dict[str, Any], *, max_param_ratio: float = 1.25) -> Dict[str, str]:
    """Return accept/tune/reject for one controlled candidate.

    Variables to determine:
    # quality_ok = ???  # both probes are finite and candidate gradient is finite
    # cost_ok = ???     # candidate parameter ratio is within max_param_ratio
    # decision = ???    # reject invalid probes; tune CPU-only evidence; accept real matched evidence
    """
    raise NotImplementedError('请先完成 TODO 4')

```


```python
# Tests are split by responsibility: contract, controlled change, probe, and decision.
def test_block_spec_contract():
    baseline = BlockSpec('pre_norm', 'rmsnorm', 'swiglu')
    assert validate_block_spec(baseline)['ready']
    assert not validate_block_spec(BlockSpec('unknown', 'rmsnorm', 'swiglu'))['ready']
    assert not validate_block_spec(BlockSpec('pre_norm', 'rmsnorm', 'swiglu', d_model=16, d_ff=31))['ready']
    return baseline


def test_single_change_contract(baseline):
    candidate = BlockSpec('post_norm', 'rmsnorm', 'swiglu')
    result = validate_single_block_change(baseline, candidate, 'norm_position')
    assert result['ready'] and result['changed_fields'] == ['norm_position']
    invalid = validate_single_block_change(baseline, BlockSpec('post_norm', 'layernorm', 'swiglu'), 'norm_position')
    assert not invalid['ready']
    return candidate


def test_stability_probe(baseline):
    record = run_block_stability_probe(baseline, depth=3, seed=7)
    assert record['finite']
    assert record['input_grad_norm'] > 0
    assert record['param_count'] > 0
    return record


def test_block_decision(baseline_record):
    cpu_only = {**baseline_record, 'evidence_level': 'cpu_stability_probe'}
    result = decide_block_candidate(baseline_record, cpu_only)
    assert result['decision'] == 'tune'
    reject = decide_block_candidate(baseline_record, {**cpu_only, 'finite': False})
    assert reject['decision'] == 'reject'


_base = test_block_spec_contract()
_candidate = test_single_change_contract(_base)
_probe = test_stability_probe(_base)
test_block_decision(_probe)
print('测试通过：Block 契约、单变量比较、稳定性探针与决策口径一致。')

```

---

🛑 **STOP HERE**

Complete the problem area and run the tests first, then view the reference implementation.

---
## Reference Code and Analysis

### Code

```python
from dataclasses import dataclass
from typing import Any, Dict

import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class BlockSpec:
    """A single Decoder Block design under a fixed width and FFN budget."""

    norm_position: str
    norm_kind: str
    activation: str
    d_model: int = 16
    d_ff: int = 32


class _RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * scale * self.weight


class _ToyDecoderBlock(nn.Module):
    """Small attention-like Block for a deterministic stability probe, not a pretrained LLM."""

    def __init__(self, spec: BlockSpec):
        super().__init__()
        norm = _RMSNorm if spec.norm_kind == 'rmsnorm' else nn.LayerNorm
        self.spec = spec
        self.norm1, self.norm2 = norm(spec.d_model), norm(spec.d_model)
        self.token_mixer = nn.Linear(spec.d_model, spec.d_model, bias=False)
        if spec.activation == 'swiglu':
            self.ff_in = nn.Linear(spec.d_model, 2 * spec.d_ff, bias=False)
            self.ff_out = nn.Linear(spec.d_ff, spec.d_model, bias=False)
        else:
            self.ff_in = nn.Linear(spec.d_model, spec.d_ff, bias=False)
            self.ff_out = nn.Linear(spec.d_ff, spec.d_model, bias=False)

    def _ffn(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ff_in(x)
        if self.spec.activation == 'swiglu':
            gate, value = h.chunk(2, dim=-1)
            h = F.silu(gate) * value
        else:
            h = F.gelu(h)
        return self.ff_out(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.spec.norm_position == 'pre_norm':
            x = x + self.token_mixer(self.norm1(x))
            return x + self._ffn(self.norm2(x))
        x = self.norm1(x + self.token_mixer(x))
        return self.norm2(x + self._ffn(x))


def validate_block_spec(spec: BlockSpec) -> Dict[str, Any]:
    """TODO 1: Validate the structural fields and FFN width contract of the Block."""
    issues = []
    if spec.norm_position not in {'pre_norm', 'post_norm'}:
        issues.append('norm_position must be pre_norm or post_norm')
    if spec.norm_kind not in {'rmsnorm', 'layernorm'}:
        issues.append('norm_kind must be rmsnorm or layernorm')
    if spec.activation not in {'swiglu', 'gelu'}:
        issues.append('activation must be swiglu or gelu')
    if min(spec.d_model, spec.d_ff) <= 0:
        issues.append('d_model and d_ff must be positive')
    if spec.activation == 'swiglu' and spec.d_ff % 2:
        issues.append('swiglu d_ff must be even for a balanced gate/value split')
    return {'ready': not issues, 'issues': issues}


def validate_single_block_change(baseline: BlockSpec, candidate: BlockSpec, declared_field: str) -> Dict[str, Any]:
    """TODO 2: Accept only candidates whose real difference matches one declared field."""
    fields = ('norm_position', 'norm_kind', 'activation')
    changed_fields = [field for field in fields if getattr(baseline, field) != getattr(candidate, field)]
    issues = []
    if not validate_block_spec(baseline)['ready'] or not validate_block_spec(candidate)['ready']:
        issues.append('baseline or candidate spec is invalid')
    if baseline.d_model != candidate.d_model or baseline.d_ff != candidate.d_ff:
        issues.append('width and FFN budget must stay fixed')
    if len(changed_fields) != 1:
        issues.append(f'expected one structure change, got: {changed_fields}')
    elif declared_field != changed_fields[0]:
        issues.append(f'declared_field should be {changed_fields[0]}')
    return {'ready': not issues, 'changed_fields': changed_fields, 'issues': issues}


def run_block_stability_probe(spec: BlockSpec, *, depth: int = 4, seed: int = 0) -> Dict[str, Any]:
    """TODO 3: Measure numerical and gradient proxies of the toy Block under fixed inputs and seed."""
    contract = validate_block_spec(spec)
    if not contract['ready']:
        return {'finite': False, 'issues': contract['issues']}
    torch.manual_seed(seed)
    blocks = nn.Sequential(*[_ToyDecoderBlock(spec) for _ in range(depth)])
    inputs = torch.randn(2, 5, spec.d_model, requires_grad=True)
    outputs = blocks(inputs)
    loss = outputs.pow(2).mean()
    loss.backward()
    input_grad_norm = float(inputs.grad.norm().item()) if inputs.grad is not None else 0.0
    activation_std = float(outputs.detach().std().item())
    finite = bool(torch.isfinite(outputs).all() and torch.isfinite(loss) and torch.isfinite(inputs.grad).all())
    return {
        'finite': finite,
        'loss': float(loss.detach().item()),
        'input_grad_norm': input_grad_norm,
        'activation_std': activation_std,
        'param_count': sum(parameter.numel() for parameter in blocks.parameters()),
        'depth': depth,
        'evidence_level': 'cpu_stability_probe',
    }


def decide_block_candidate(baseline: Dict[str, Any], candidate: Dict[str, Any], *, max_param_ratio: float = 1.25) -> Dict[str, str]:
    """TODO 4: Condense stability, the parameter budget, and the evidence level into the next action."""
    quality_ok = bool(baseline.get('finite') and candidate.get('finite') and candidate.get('input_grad_norm', 0.0) > 0.0)
    baseline_params = max(int(baseline.get('param_count', 0)), 1)
    cost_ok = int(candidate.get('param_count', 0)) / baseline_params <= max_param_ratio
    if not quality_ok:
        return {'decision': 'reject', 'reason': 'forward or backward stability probe failed', 'next_action': 'repair the Block contract before GPU replay'}
    if not cost_ok:
        return {'decision': 'reject', 'reason': 'candidate exceeds the parameter budget', 'next_action': 'adjust the FFN budget before comparison'}
    if candidate.get('evidence_level') != 'gpu_matched_checkpoint':
        return {'decision': 'tune', 'reason': 'CPU stability evidence does not establish training quality', 'next_action': 'run matched checkpoint replay with validation metrics'}
    return {'decision': 'accept', 'reason': 'matched quality and cost evidence passed', 'next_action': 'record the candidate in the architecture audit'}

```

### Analysis

- **TODO 1** First exclude specifications that cannot be compared fairly: the gate and value of SwiGLU must have equal width, and a candidate must not secretly change the model width or the FFN budget.
- **TODO 2** Write "change only one structural choice" as a verifiable contract; if the Norm placement and type are replaced at the same time, the result cannot be attributed.
- **TODO 3** Use fixed random inputs to check that the forward pass is finite, the backward pass is reachable, and the activation scale and parameter count are recorded. It is a stability proxy, not language-task quality.
- **TODO 4** Keep the CPU record as `tune`: only when a matched checkpoint, an independent validation metric, and real cost are all available can it become `accept`.
### Step 5: Optional GPU Experiment — Block Re-measurement with Matched Checkpoints

The GPU experiment only accepts baseline / candidate checkpoints that were produced with the same data, budget, and training procedure. It records the validation loss, step time, peak memory, gradient norm, and failure reasons separately and outputs an independent JSON; without this pair of checkpoints, keeping the CPU mechanism conclusion is enough. Block stability uses PyTorch / Transformers training semantics and does not introduce a Serving backend; versions, capability profiles, and pre-check methods are described together in the [GPU environment asset table](../gpu_environment_assets.md).

#### 5.1 Environment, Candidates, and Fixed Conditions

| Item | Fixed or input content | Purpose of the record |
| --- | --- | --- |
| checkpoint | baseline / candidate paths and revision | Trace the actual Block variant |
| workload | eval batch, seq_len, dtype, repeat count, seed | Keep the results comparable |
| Metrics | validation loss, step time, peak memory, grad norm | Observe quality, stability, and cost together |
| Output | `benchmarks/results/60_decoder_block_stability/` | Save independent evidence |

```python
# Off by default: fill in two checkpoints that have been trained and differ in exactly one Block structural field before enabling.
import json
import os
from datetime import datetime, timezone
from pathlib import Path

RUN_BLOCK_GPU_BENCHMARK = False
BLOCK_BASELINE_MODEL = ''
BLOCK_CANDIDATE_MODEL = ''
BLOCK_REVISION = 'main'
BLOCK_DTYPE = 'float16'
BLOCK_BATCH_SIZE = 1
BLOCK_SEQ_LEN = 128
BLOCK_REPEATS = 3
BLOCK_SEED = 7
BLOCK_CHANGED_FIELD = 'norm_kind'  # norm_position / norm_kind / activation
BLOCK_RESULT_DIR = Path('benchmarks/results/60_decoder_block_stability')

```

#### 5.2 Environment and Candidate Pre-check

The pre-check confirms CUDA, Transformers, the two checkpoints, and the structural difference. Stop when the conditions are not met; do not download a model or write a single-model smoke test as a structural comparison.

```python
if RUN_BLOCK_GPU_BENCHMARK:
    if not torch.cuda.is_available():
        raise RuntimeError('需要 CUDA GPU；保持 RUN_BLOCK_GPU_BENCHMARK=False 可只运行 CPU 部分。')
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError as exc:
        raise RuntimeError('GPU 复测需要 transformers。') from exc
    if not BLOCK_BASELINE_MODEL or not BLOCK_CANDIDATE_MODEL:
        raise ValueError('请同时配置 BLOCK_BASELINE_MODEL 与 BLOCK_CANDIDATE_MODEL。')
    print('GPU preflight passed; matched checkpoints will be loaded in 5.4.')
else:
    print('GPU benchmark skipped. Configure two matched checkpoints to enable it.')

```

#### 5.3 Fixed Workload and Evaluation Protocol

Both candidates use the same token inputs, dtype, batch, length, and repeat count. The random token loss here only checks runtime numerics and cost; a formal quality conclusion must write independent validation-set metrics into the JSON.

```python
GPU_WORKLOAD = {
    'batch_size': BLOCK_BATCH_SIZE,
    'seq_len': BLOCK_SEQ_LEN,
    'dtype': BLOCK_DTYPE,
    'repeats': BLOCK_REPEATS,
    'seed': BLOCK_SEED,
    'quality_metric': 'validation_loss_from_matched_eval',
}
print(GPU_WORKLOAD)

```

#### 5.4 Execute Matched Replay and Save JSON

Each checkpoint is loaded independently, and the same forward/backward probe is repeated after warmup. The output record is runtime evidence; when no validation-set quality is provided, it is marked as `runtime_probe_only`.

```python
if RUN_BLOCK_GPU_BENCHMARK:
    import time

    def _dtype_from_name(name: str) -> torch.dtype:
        return {'float16': torch.float16, 'bfloat16': torch.bfloat16, 'float32': torch.float32}[name]

    def _run_checkpoint_probe(model_id: str) -> dict:
        torch.manual_seed(BLOCK_SEED)
        dtype = _dtype_from_name(BLOCK_DTYPE)
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=BLOCK_REVISION, torch_dtype=dtype).cuda().train()
        vocab_size = int(getattr(model.config, 'vocab_size', 32000))
        inputs = torch.randint(0, vocab_size, (BLOCK_BATCH_SIZE, BLOCK_SEQ_LEN), device='cuda')
        torch.cuda.reset_peak_memory_stats()
        for _ in range(1):
            model.zero_grad(set_to_none=True)
            model(input_ids=inputs, labels=inputs).loss.backward()
        torch.cuda.synchronize()
        elapsed_ms = []
        grad_norm = 0.0
        for _ in range(BLOCK_REPEATS):
            model.zero_grad(set_to_none=True)
            started = time.perf_counter()
            loss = model(input_ids=inputs, labels=inputs).loss
            loss.backward()
            torch.cuda.synchronize()
            elapsed_ms.append((time.perf_counter() - started) * 1000)
            grad_norm = float(next(parameter.grad.norm() for parameter in model.parameters() if parameter.grad is not None).item())
        result = {
            'checkpoint': model_id,
            'runtime_loss': float(loss.detach().item()),
            'step_time_ms_median': sorted(elapsed_ms)[len(elapsed_ms) // 2],
            'peak_memory_mb': round(torch.cuda.max_memory_allocated() / 1024**2, 2),
            'grad_norm_first_parameter': grad_norm,
            'quality': {'validation_loss': None, 'status': 'runtime_probe_only'},
        }
        del model
        torch.cuda.empty_cache()
        return result

    baseline_result = _run_checkpoint_probe(BLOCK_BASELINE_MODEL)
    candidate_result = _run_checkpoint_probe(BLOCK_CANDIDATE_MODEL)
    BLOCK_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    BLOCK_RESULT_PATH = BLOCK_RESULT_DIR / f"60_decoder_block_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
    BLOCK_RESULT_PATH.write_text(json.dumps({
        'project': '60_decoder_block_stability',
        'changed_field': BLOCK_CHANGED_FIELD,
        'workload': GPU_WORKLOAD,
        'baseline': baseline_result,
        'candidate': candidate_result,
        'evidence_level': 'gpu_runtime_probe',
    }, indent=2), encoding='utf-8')
    print(f'Saved: {BLOCK_RESULT_PATH}')

```

#### 5.5 Read the Results and Complete the Quality Evidence

First confirm that the two records share the same workload, then compare the runtime loss, step time, peak memory, and gradient norm. The formal validation-set loss or task score should be appended to the same JSON; when it is missing, model quality cannot be derived directly from the runtime probe.

```python
result_path = globals().get('BLOCK_RESULT_PATH')
if result_path is None:
    print('No GPU result found. Run 5.4 after completing the preflight.')
else:
    record = json.loads(Path(result_path).read_text(encoding='utf-8'))
    for role in ('baseline', 'candidate'):
        item = record[role]
        print(role, {key: item[key] for key in ('checkpoint', 'runtime_loss', 'step_time_ms_median', 'peak_memory_mb')})
    print('quality status:', record['candidate']['quality']['status'])

```

#### 5.6 Form the Structural Adoption Recommendation

Only when the candidate passes the independent validation-set quality gate, meets the cost budget, has a traceable structural difference, and has no runtime failure should the evidence be submitted to the architecture audit in 61. Otherwise keep `tune` or `reject` together with the failure reason.

```python
if result_path is not None:
    record = json.loads(Path(result_path).read_text(encoding='utf-8'))
    quality_ready = record['candidate']['quality'].get('validation_loss') is not None
    runtime_ok = all(record[role]['peak_memory_mb'] > 0 for role in ('baseline', 'candidate'))
    decision = 'tune' if runtime_ok and not quality_ready else ('accept' if runtime_ok else 'reject')
    next_action = 'append matched validation metrics before architecture adoption'

    # Locate the repository tools; this works whether the Notebook is started from the repository root or a chapter directory.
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

    companion = make_producer_record(
        semantic_id='ARCH-BLOCK-STABILITY',
        comparison_mode='controlled',
        source={
            'notebook': '02_PyTorch_Algorithms/60_Decoder_Block_Stability_Benchmark.ipynb',
            'raw_result_path': str(result_path),
        },
        runtime={
            'framework': 'transformers',
            'device': 'cuda',
            'dtype': BLOCK_DTYPE,
            'model_revision': BLOCK_REVISION,
        },
        workload=record['workload'],
        baseline={'name': 'baseline', 'checkpoint': record['baseline']['checkpoint']},
        candidates=[{'name': 'candidate', 'checkpoint': record['candidate']['checkpoint']}],
        quality={
            'metric': 'validation_loss',
            'baseline': record['baseline']['quality'].get('validation_loss'),
            'candidate': record['candidate']['quality'].get('validation_loss'),
            'status': record['candidate']['quality']['status'],
        },
        cost={
            role: {
                'step_time_ms_median': record[role]['step_time_ms_median'],
                'peak_memory_mb': record[role]['peak_memory_mb'],
            }
            for role in ('baseline', 'candidate')
        },
        mechanism={
            'changed_field': record['changed_field'],
            'runtime_loss': {role: record[role]['runtime_loss'] for role in ('baseline', 'candidate')},
            'gradient_norm_first_parameter': {
                role: record[role]['grad_norm_first_parameter'] for role in ('baseline', 'candidate')
            },
        },
        evidence_level='gpu_smoke' if not quality_ready else 'real_benchmark',
        decision={'status': decision, 'reason': 'matched quality evidence is required before adoption', 'next_action': next_action},
    )
    companion_path = Path(result_path).with_name(Path(result_path).stem + '_architecture.json')
    if companion_path.exists():
        print(f'Companion already exists and was not overwritten: {companion_path}')
    else:
        save_record(companion_path, companion)
        print(f'Saved companion: {companion_path}')
    print({'decision': decision, 'next_action': next_action})

```

## Related Reading

- [On Layer Normalization in the Transformer Architecture](https://arxiv.org/abs/2002.04745)
- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- [LLM Architecture Evolution · Normalization Evolution](../topic_discussion/llm_architecture_evolution/03_norm_evolution.md)
- [LLM Architecture Evolution · Block and Residual Backbone](../topic_discussion/llm_architecture_evolution/06_block_residual_path.md)
- [61. Model Architecture Exploration](./61_Model_Architecture_Exploration.md): feed this section's dedicated evidence into the architecture audit.