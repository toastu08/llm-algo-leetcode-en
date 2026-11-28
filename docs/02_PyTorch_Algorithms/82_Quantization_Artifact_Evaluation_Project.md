# 82. Quantization Artifact Evaluation Project | 量化产物评估项目

**Difficulty:** Hard | **Environment:** [CPU exercise, NVIDIA GPU experiment](#runtime-environment) | **Tags:** `quantized artifact`, `load gate`, `deployment admission` | **Audience:** readers who understand quantized artifacts and quality metrics

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/82_Quantization_Artifact_Evaluation_Project.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

The fact that quantized weights, configuration, and tokenizer files can be saved does not mean they have become deployable artifacts. The files may be incomplete, the calibration and evaluation data may overlap, the quality record may point in the wrong direction, and the target execution backend may be unable to load the format.

This project organizes these risks into an artifact admission chain: first verify the identity, files, and independent evaluation evidence of the candidate bundle, then complete the execution evidence with a real load result. Candidates that pass are handed to 67 for floating-point/quantized paired deployment; after the real load passes, the deployment cost and serving load benefit are compared.

**Keywords:** `candidate bundle`, `artifact manifest`, `independent evaluation`, `load gate`, `evidence level`

---

<a id="runtime-environment"></a>

## Runtime Environment

- **CPU exercise:** use [`BASE-CPU`](../guide.md#base-cpu) to verify the candidate declarations, quality direction, and admission status.
- **Real loading:** use [`INF-VLLM-011-CU128`](../topic_discussion/quantization_compression/quickstart.md#q-vllm-quickstart); this requires a single compatible NVIDIA GPU, and the input is the local candidate bundle generated in section 40.
- **Results and handoff:** [Step 5](#gpu-experiment) runs as prepare, measure, close; prepare does not start the model or backend by default.

## Prerequisite Reading

First understand how a quantization candidate is generated, then check whether it has the evidence to enter a deployment comparison.

- [40. GPTQ / AWQ Weight Quantization](40_GPTQ_and_AWQ_Weight_Quantization.md): generates the standard quantized candidate bundle read by this project and records the model, data, quality, and file identity.

## Step 1: How a quantized candidate bundle describes an auditable artifact

A quantized candidate bundle binds the base model, quantization method, data source, candidate evaluation results, and actual files to the same stable identity. The audit starts from this candidate bundle, not from a directory name or from inferring the artifact contents from some weight file.

| Candidate bundle section | Information that must be retained | Problem the gate must exclude |
| --- | --- | --- |
| Artifact identity | Unique artifact identity, base model, and immutable revision | Artifact and base provenance cannot be traced |
| Quantization configuration | Method, format, bit width, group size, tool version | The loader cannot determine the format or the configuration is incomplete |
| Data evidence | Versions, splits, and sample hashes of the calibration and evaluation sets | Data leakage or drift in the quality basis |
| File manifest | Weights, configuration, tokenizer, file sizes, and hashes | Files are missing, replaced, or corrupted |
| Quality result | Metric, direction, baseline, candidate value, and threshold | A lower-is-better metric is judged in the opposite direction |

![Project chain from quantized candidate bundle to deployment evidence](../public/02_PyTorch_Algorithms/82_quant_artifact_evidence_flow.svg)

## Step 2: What the static contract, candidate quality, and real loading each prove

Artifact admission needs three kinds of evidence. The static contract confirms that the candidate bundle and files are traceable; the quality record confirms the candidate's performance under the declared evaluation and thresholds; real loading confirms that the target backend can read the same artifact and complete a minimal round-trip generation. The data split names and sample digests serve to trace sampling: different digests only show that the records differ and cannot prove that the sets are disjoint; here the registered same data snapshot with different splits is rechecked, and duplicate content across splits still needs a separate check.

The validation set from upstream section 40 has already been used to select the candidate, so this project rechecks the candidate-selection evidence, not the quality of a new independent test set. Quality values must be finite, and the ratio is recomputed according to the metric direction; a non-empty generation only shows that the round-trip call succeeded and cannot replace task quality or quantized-kernel forensics.

| Evidence layer | Input | Pass condition | Meaning of failure |
| --- | --- | --- | --- |
| Static contract | Identity, quantization configuration, file manifest, and hashes | Required identity is complete, files exist, and hashes match | The artifact cannot be rechecked or is already corrupted |
| Data and quality | Calibration/evaluation identity, metric direction, baseline and candidate values | The registered snapshot and splits are traceable, values are finite, and the recomputed threshold passes | The quality conclusion has leakage or degradation over the limit |
| Real loading | Execution backend version, load status, round-trip generation, and GPU memory | Loading succeeds, generation is non-empty, and there is no run failure | The format or runtime environment is incompatible with the target execution backend |

![Three-layer admission evidence for a quantized artifact](../public/02_PyTorch_Algorithms/82_quant_artifact_evidence_layers.svg)

## Step 3: How the gate status determines the candidate's next step

The gate consumes the three evidence layers in order. When the static contract or candidate quality fails, the candidate is rejected directly; when real loading has not been executed, it stays pending; when a budget is enabled but a valid measurement is missing, it continues to wait for evidence, and when a recorded value exceeds the budget, it is tuned; only after all three evidence layers pass does the candidate gain the right to enter a deployment benchmark experiment.

| Current status | Project judgment | Next action |
| --- | --- | --- |
| Contract, hash, or quality evidence fails | `reject` | Repair the artifact or re-quantize and re-evaluate |
| The CPU gate passes, with no real-loading record yet | `pending` | Run the loader adapter in the registered environment |
| A budget is enabled but a valid GPU memory record is missing | `pending` | Add a record that fits the budget measurement scope |
| Loading succeeds, but the valid record exceeds the budget | `tune` | Adjust the artifact, loading parameters, or budget and re-measure |
| Contract, quality, loading, and budget all pass | `accept` | Enter the floating-point/quantized deployment comparison under the same workload |

## Step 4: Implement the candidate contract, evidence isolation, and admission decision

This exercise reproduces the project gate with a simplified candidate bundle and a loader result. The skeleton handles field reading, atomic checks, and the issue list; you need to combine the candidate contract, independent evidence, real loading, and the GPU memory budget into a staged admission status.

| Task and purpose | Known conditions | Completion criterion | Test verification |
| --- | --- | --- | --- |
| TODO 1: Combine the candidate contract gate | The computed identity, quantization configuration, and file integrity | The three conditions form the overall status through conjunction | A missing tokenizer or a missing file hash both fail |
| TODO 2: Combine the independent evidence gate | The computed data splits, sample identity, and quality status | The three conditions form the overall status through conjunction | Overlapping data and quality failure are each identified |
| TODO 3: Real loading and budget decision. Upgrade the CPU gate status to a project adoption recommendation | The two CPU checks, the loader result, and an optional GPU memory limit | Output `pending / reject / tune / accept` and the reason | The four paths: not executed, loading failed, over budget, and passed |


```python
from typing import Any, Dict
from tools.quantization_project_runtime import (
    candidate_contract_facts, candidate_evidence_facts, artifact_loader_facts,
)

```


```python
def validate_candidate_contract(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """TODO 1: Combine the identity, quantization configuration, and file role gates; do not access real files."""
    facts = candidate_contract_facts(candidate)
    identity_ready, quantization_ready, files_ready = (facts[key] for key in ('identity_ready', 'quantization_ready', 'files_ready'))
    # TODO 1: Combine the static gates.
    # contract_ready = ???  # All three declarations are satisfied; they cannot substitute for one another.
    raise NotImplementedError('请完成 TODO 1：contract_ready')
    return {'ready': contract_ready, **facts}


def evaluate_candidate_evidence(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """TODO 2: Recompute quality by metric direction and verify the registered data splits."""
    facts = candidate_evidence_facts(candidate)
    split_isolated = facts['split_isolated']
    sample_hashes_distinct = facts['sample_hashes_distinct']
    direction, ratio, limit = facts['direction'], facts['observed_ratio'], facts['quality_limit']
    # TODO 2: First pass the quality value through finiteness and consistency checks, then compare by metric direction.
    # quality_ready = ???   # The declaration passes, the value is valid, and the ratio meets the threshold in the declared direction.
    # evidence_ready = ???  # The registered split, sample digests, and quality judgment all hold at the same time.
    raise NotImplementedError('请完成 TODO 2：quality_ready、evidence_ready')
    issues = [name for name, ready in (('split_overlap', split_isolated), ('sample_identity_missing_or_equal', sample_hashes_distinct), ('quality', quality_ready)) if not ready]
    return {'ready': evidence_ready, **facts, 'quality_ready': quality_ready, 'issues': issues}


def decide_artifact_adoption(contract_check: Dict[str, Any], evidence_check: Dict[str, Any], loader_result: Dict[str, Any] | None, *, max_memory_mb: float = 0.0) -> Dict[str, str]:
    """TODO 3: Combine real loading and the budget; a missing measurement and an over-budget result form different statuses."""
    if contract_check.get('ready') is not True or evidence_check.get('ready') is not True:
        issues = [*contract_check.get('issues', []), *evidence_check.get('issues', [])]
        return {'decision': 'reject', 'reason': '; '.join(issues) or '静态或质量门禁未通过'}
    if loader_result is None:
        return {'decision': 'pending', 'reason': 'CPU 门禁已通过，尚未执行真实加载'}
    facts = artifact_loader_facts(loader_result, max_memory_mb)
    # TODO 3: Combine the loading and resource judgments; the skeleton keeps the missing-measurement branch as pending.
    # loader_ready = ???  # Loading is complete, and all fixed prompts return non-empty generations.
    # memory_ready = ???  # The budget is valid, and either no limit is enabled or the valid record is within budget.
    raise NotImplementedError('请完成 TODO 3：loader_ready、memory_ready')
    if not loader_ready:
        return {'decision': 'reject', 'reason': '真实加载与往返生成未完成'}
    if not facts['budget_valid'] or (not facts['memory_missing'] and not facts['memory_valid']):
        return {'decision': 'reject', 'reason': '显存预算或测量数值无效'}
    if max_memory_mb > 0 and facts['memory_missing']:
        return {'decision': 'pending', 'reason': '已启用预算但尚无有效显存证据'}
    if not memory_ready:
        return {'decision': 'tune', 'reason': '加载成功，但显存记录超过预算'}
    return {'decision': 'accept', 'reason': '候选可进入浮点—量化部署基准实验'}

```


```python
def _candidate_fixture() -> Dict[str, Any]:
    """Construct the complete candidate bundle shared by the three tests."""
    return {
        "schema_version": "quantization-artifact-candidate/v1",
        "artifact_id": "toy-gptq-v1",
        "model": {"id": "toy/base", "revision": "abc123"},
        "quantization": {"method": "gptq", "format": "pack-quantized", "bits": 4, "group_size": 128},
        "calibration": {"dataset": "toy/data", "revision": "data-v1", "split": "train", "sample_ids_hash": "cal-hash"},
        "evaluation": {
            "dataset": "toy/data", "revision": "data-v1",
            "split": "validation",
            "sample_ids_hash": "eval-hash",
            "direction": "lower_is_better",
            "baseline_value": 10.0,
            "candidate_value": 10.5,
            "max_degradation_ratio": 1.10,
            "passed": True,
        },
        "files": {"weights": ["model.safetensors"], "config": "config.json", "tokenizer": ["tokenizer.json"], "inventory": [{"path": name, "sha256": "a" * 64} for name in ("model.safetensors", "config.json", "tokenizer.json")]},
    }


def test_candidate_contract() -> None:
    """Verify TODO 1: a complete identity and file roles pass, and a missing tokenizer fails."""
    candidate = _candidate_fixture()
    assert validate_candidate_contract(candidate)["ready"]
    incomplete = {**candidate, "files": {**candidate["files"], "tokenizer": []}}
    result = validate_candidate_contract(incomplete)
    assert not result["ready"] and "files" in result["issues"]
    bad_inventory = {**candidate, "files": {**candidate["files"], "inventory": [{"path": "model.safetensors"}]}}
    assert not validate_candidate_contract(bad_inventory)["ready"]


def test_candidate_evidence() -> None:
    """Verify TODO 2: data isolation and direction-aware quality evidence must both hold."""
    candidate = _candidate_fixture()
    assert evaluate_candidate_evidence(candidate)["ready"]
    overlapping = {**candidate, "evaluation": {**candidate["evaluation"], "split": "train", "sample_ids_hash": "cal-hash"}}
    assert not evaluate_candidate_evidence(overlapping)["ready"]
    failed_quality = {
        **candidate,
        "evaluation": {**candidate["evaluation"], "candidate_value": 12.0},
    }
    assert not evaluate_candidate_evidence(failed_quality)["ready"]
    higher_is_better = {
        **candidate,
        "evaluation": {
            **candidate["evaluation"],
            "direction": "higher_is_better",
            "candidate_value": 9.6,
            "min_retention_ratio": 0.95,
        },
    }
    assert evaluate_candidate_evidence(higher_is_better)["ready"]


def test_adoption_decision() -> None:
    """Verify TODO 3: not executed, loading failed, over budget, and passed form different statuses."""
    ready = {"ready": True, "issues": []}
    loader = {
        "load_status": "loaded",
        "roundtrip_quality": {"non_empty_generations": 2, "prompt_count": 2},
        "peak_memory_mb": 1200.0,
        "failure": None,
    }
    assert decide_artifact_adoption(ready, ready, None)["decision"] == "pending"
    assert decide_artifact_adoption(ready, ready, {**loader, "load_status": "failed"})["decision"] == "reject"
    assert decide_artifact_adoption(ready, ready, loader, max_memory_mb=1000)["decision"] == "tune"
    assert decide_artifact_adoption(ready, ready, loader, max_memory_mb=1500)["decision"] == "accept"
    assert decide_artifact_adoption(ready, ready, loader, max_memory_mb=0)["decision"] == "accept"


def test_invalid_numbers_roles_and_evidence_scope() -> None:
    """A missing role manifest, a non-integer configuration, and non-finite quality cannot enter real loading."""
    candidate = _candidate_fixture()
    for bad_bits in (True, 4.5, '4'):
        assert not validate_candidate_contract({**candidate, 'quantization': {**candidate['quantization'], 'bits': bad_bits}})['ready']
    missing = {**candidate, 'files': {**candidate['files'], 'inventory': candidate['files']['inventory'][:1]}}
    assert not validate_candidate_contract(missing)['ready']
    for value in (float('nan'), float('inf'), True):
        evidence = {**candidate, 'evaluation': {**candidate['evaluation'], 'direction': 'higher_is_better', 'candidate_value': value, 'min_retention_ratio': .95}}
        assert not evaluate_candidate_evidence(evidence)['ready']
    zero = {**candidate, 'evaluation': {**candidate['evaluation'], 'candidate_value': 0.0}}
    assert evaluate_candidate_evidence(zero)['ready']
    stale_ratio = {**candidate, 'evaluation': {**candidate['evaluation'], 'ratio_vs_baseline': .5}}
    assert not evaluate_candidate_evidence(stale_ratio)['ready']
    checked = evaluate_candidate_evidence(candidate)
    assert checked['sample_hashes_distinct'] and checked['sample_disjointness_proven'] is False
    foreign = {**candidate, 'evaluation': {**candidate['evaluation'], 'revision': 'other'}}
    assert not evaluate_candidate_evidence(foreign)['ready']


def test_missing_memory_and_invalid_roundtrip() -> None:
    """A missing measurement is not disguised as over budget; boolean counts and a non-finite budget cannot pass."""
    ready = {'ready': True, 'issues': []}
    loader = {'load_status': 'loaded', 'roundtrip_quality': {'prompt_count': 2, 'non_empty_generations': 2}, 'peak_memory_mb': None, 'failure': None}
    assert decide_artifact_adoption(ready, ready, loader, max_memory_mb=1000)['decision'] == 'pending'
    assert decide_artifact_adoption(ready, ready, loader, max_memory_mb=float('nan'))['decision'] == 'reject'
    invalid = {**loader, 'roundtrip_quality': {'prompt_count': True, 'non_empty_generations': True}}
    assert decide_artifact_adoption(ready, ready, invalid)['decision'] == 'reject'


test_candidate_contract()
test_candidate_evidence()
test_adoption_decision()
test_invalid_numbers_roles_and_evidence_scope()
test_missing_memory_and_invalid_roundtrip()
print("测试通过：候选契约、数据与质量证据、真实加载决策相互一致。")

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please first try to complete the code yourself and get the tests passing.<br>
> If you get stuck, you can continue scrolling down to view the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Analysis

### Reference Code


```python
def validate_candidate_contract(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """TODO 1: Combine the identity, quantization configuration, and file role gates; do not access real files."""
    facts = candidate_contract_facts(candidate)
    identity_ready, quantization_ready, files_ready = (facts[key] for key in ('identity_ready', 'quantization_ready', 'files_ready'))
    contract_ready = identity_ready and quantization_ready and files_ready
    return {'ready': contract_ready, **facts}


def evaluate_candidate_evidence(candidate: Dict[str, Any]) -> Dict[str, Any]:
    """TODO 2: Recompute quality by metric direction and verify the registered data splits."""
    facts = candidate_evidence_facts(candidate)
    split_isolated = facts['split_isolated']
    sample_hashes_distinct = facts['sample_hashes_distinct']
    direction, ratio, limit = facts['direction'], facts['observed_ratio'], facts['quality_limit']
    quality_ready = bool(facts['quality_inputs_ready'] and (
        (direction == 'lower_is_better' and ratio <= limit)
        or (direction == 'higher_is_better' and ratio >= limit)
    ))
    evidence_ready = split_isolated and sample_hashes_distinct and quality_ready
    issues = [name for name, ready in (('split_overlap', split_isolated), ('sample_identity_missing_or_equal', sample_hashes_distinct), ('quality', quality_ready)) if not ready]
    return {'ready': evidence_ready, **facts, 'quality_ready': quality_ready, 'issues': issues}


def decide_artifact_adoption(contract_check: Dict[str, Any], evidence_check: Dict[str, Any], loader_result: Dict[str, Any] | None, *, max_memory_mb: float = 0.0) -> Dict[str, str]:
    """TODO 3: Combine real loading and the budget; a missing measurement and an over-budget result form different statuses."""
    if contract_check.get('ready') is not True or evidence_check.get('ready') is not True:
        issues = [*contract_check.get('issues', []), *evidence_check.get('issues', [])]
        return {'decision': 'reject', 'reason': '; '.join(issues) or '静态或质量门禁未通过'}
    if loader_result is None:
        return {'decision': 'pending', 'reason': 'CPU 门禁已通过，尚未执行真实加载'}
    facts = artifact_loader_facts(loader_result, max_memory_mb)
    loader_ready = facts['load_complete'] and facts['roundtrip_complete']
    memory_ready = facts['budget_valid'] and (max_memory_mb == 0 or facts['memory_within_budget'])
    if not loader_ready:
        return {'decision': 'reject', 'reason': '真实加载与往返生成未完成'}
    if not facts['budget_valid'] or (not facts['memory_missing'] and not facts['memory_valid']):
        return {'decision': 'reject', 'reason': '显存预算或测量数值无效'}
    if max_memory_mb > 0 and facts['memory_missing']:
        return {'decision': 'pending', 'reason': '已启用预算但尚无有效显存证据'}
    if not memory_ready:
        return {'decision': 'tune', 'reason': '加载成功，但显存记录超过预算'}
    return {'decision': 'accept', 'reason': '候选可进入浮点—量化部署基准实验'}

```

### Analysis

This exercise completes candidate contract admission, isolation of data and quality evidence, and the project decision after real loading in turn. Declaration checks and on-disk file verification are performed separately; the existence of a manifest must not be taken to mean that the content hashes have been verified.

#### TODO 1: Determine whether the candidate contract is complete

- The skeleton already provides the three atomic statuses of identity, quantization configuration, and file integrity; the implementation only needs to form the overall candidate gate with conjunction.
- `test_candidate_contract` separately breaks the tokenizer role and the file hash, verifying that the absence of any static evidence blocks admission.

#### TODO 2: Isolate calibration data from independent evaluation evidence

- The registered snapshot, different splits, and sample digests are traceable, and the quality value is finite and passes according to direction; TODO only combines the gate and does not require reassembling the issue list.
- `test_candidate_evidence` uses data overlap and quality failure to verify that the overall status does not mask the two kinds of problems.

#### TODO 3: Upgrade the CPU gate with the real loading result

- When the CPU check passes but there is no loader record, only `pending` can be obtained; a loading failure should be rejected, an enabled budget with a missing measurement should stay pending, and only a valid record over budget is tune.
- The answer checks the load status, non-empty round-trip generation, failure record, and optional GPU memory budget at the same time; `test_adoption_decision` covers the four project status paths.

<a id="gpu-experiment"></a>

## Step 5: Verify the quantized artifact and generate the deployment admission record

Use the same files and quality records of the candidate selected in section 40, first check the content identity, then execute the minimal vLLM round-trip generation. `prepare` performs a read-only preflight, `measure` saves the loading and raw admission evidence, and `close` re-reads the evidence and generates the report and registration receipt; only accepted reports are handed to the deployment comparison.

| CPU exercise | Real-environment supplement | Project output |
|---|---|---|
| Combine the candidate declarations, quality direction, and admission status | On-disk content hashes, fixed vLLM calls, and non-empty generation | Raw loading record, admission report, and registration receipt; a stable reference is generated when accepted |

### 5.1 Run configuration for this round

Real loading uses [`INF-VLLM-011-CU128`](../topic_discussion/quantization_compression/quickstart.md#q-vllm-quickstart). Prepare the candidate selected in section 40 and the corresponding results, then fill in a unique upstream label and run this section in the staged order `prepare → measure → close`; `close` does not need to restart the GPU or the backend.


```python
RUN_LABEL = 'replace_with_unique_label'  # Label for this section 82 run; fill in before measure/close, and do not overwrite when different content already exists.
RUN_STAGE = 'prepare'  # prepare is read-only; measure executes or resumes collection; close verifies and completes the report and handoff.
UPSTREAM_RUN_LABEL = 'replace_with_upstream_label'  # The RUN_LABEL of the section 40 run that has completed real_gpu and accepted the candidate; configure only this direct source.

```

### 5.2 Fixed contract, source, and environment preflight

Resolve the paths and fixed loading parameters from the public run contract, and check the selected identity, data and quality declarations, candidate bundle, and actual file hashes from section 40. When the source is missing or the JSON is corrupted, output the specific reason. Only a new `measure` executes the environment GPU preflight; `prepare` and `close` do not initialize the device.


```python
import importlib
import json
import subprocess
import sys

from tools.project_runtime import resolve_project_root
import tools.quantization_project_runtime as quantization_project

# Refresh the shared module centrally; take functions from the module object afterwards so the hot kernel does not keep using the old bindings.
quantization_project = importlib.reload(quantization_project)
plan = quantization_project.artifact_gate_plan(
    resolve_project_root(), RUN_LABEL, UPSTREAM_RUN_LABEL, RUN_STAGE,
)
prepared = quantization_project.prepare_artifact_gate(plan)
profile_report = {'status': 'not_requested', 'ready': None}
gpu_preflight_executed = False
preflight_issues = list(prepared['issues'])
if RUN_STAGE == 'measure' and prepared['ready'] and not plan['loader_path'].exists():
    gpu_preflight_executed = True
    try:
        process = subprocess.run(
            [sys.executable, str(plan['root'] / 'tools/environment_preflight.py'),
             '--profile', plan['contract']['environment_profile']],
            cwd=plan['root'], capture_output=True, text=True, timeout=60,
        )
        profile_report = json.loads(process.stdout)
        if not isinstance(profile_report, dict):
            raise ValueError('环境预检输出必须是JSON对象')
        if process.returncode != 0 or profile_report.get('ready') is not True:
            preflight_issues.extend(profile_report.get('reasons') or ['环境Profile未通过'])
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        preflight_issues.append(f'环境预检失败：{error}')
preflight = {'ready': not preflight_issues, 'issues': preflight_issues,
             'profile': plan['contract']['environment_profile'],
             'gpu_preflight_executed': gpu_preflight_executed,
             'inputs': prepared['snapshot']}
print(json.dumps(preflight, ensure_ascii=False, indent=2))

```

### 5.3 Candidate and quality gates

Recheck the registered data snapshot, different splits, and sample digests, then recompute quality according to the metric direction. The validation set of section 40 has participated in candidate selection, so it is not treated here as a new independent task test; the judgment before real loading remains `pending`.


```python
if prepared['ready']:
    candidate_contract = quantization_project.validate_candidate_contract(prepared['bundle'])
    candidate_evidence = quantization_project.evaluate_candidate_evidence(prepared['bundle'])
    cpu_decision = quantization_project.decide_artifact_adoption(candidate_contract, candidate_evidence, None)
else:
    candidate_contract = {'ready': False, 'issues': prepared['issues']}
    candidate_evidence = {'ready': False, 'issues': prepared['issues']}
    cpu_decision = {'decision': 'pending', 'reason': '先按5.2的问题修复来源'}
print({'contract': candidate_contract, 'evidence': candidate_evidence, 'decision': cpu_decision})

```

### 5.4 Execute or resume loading collection

`measure` executes the fixed vLLM calls and saves only the loading record and raw admission evidence. When a loading record with the same identity already exists, it is reused without starting the backend again; if the run is interrupted before the raw admission record is generated, it can continue with the same configuration. The compatibility field `peak_memory_mb` is the device free-memory difference, not the process peak, and the current contract does not enable a peak budget.


```python
if RUN_STAGE == 'measure':
    if not preflight['ready']:
        raise RuntimeError('预检未通过：' + '; '.join(preflight['issues']))
    if plan['loader_path'].exists():
        loader_result = json.loads(plan['loader_path'].read_text(encoding='utf-8'))
    else:
        invocation = quantization_project.artifact_loader_invocation(plan, prepared)
        command = [
            sys.executable, str(plan['root'] / 'tools/validate_quantized_artifact.py'),
            '--artifact', prepared['snapshot']['artifact_path'], '--output', str(plan['loader_path']),
            '--invocation-json', json.dumps(invocation, ensure_ascii=False),
            '--max-model-len', str(plan['contract']['max_model_len']),
            '--max-tokens', str(plan['contract']['max_tokens']),
            '--gpu-memory-utilization', str(plan['contract']['gpu_memory_utilization']),
        ]
        completed = subprocess.run(command, cwd=plan['root'], capture_output=True, text=True)
        if plan['loader_path'].is_file():
            loader_result = json.loads(plan['loader_path'].read_text(encoding='utf-8'))
        else:
            loader_result = {
                'schema_version': 'quantization-artifact-loader/v2', 'backend': 'vllm',
                'invocation': invocation, 'status': 'failed', 'load_status': 'failed',
                'failure': {'stage': 'loader_process', 'returncode': completed.returncode,
                            'reason': completed.stderr[-2000:] or '后端未生成完整加载记录'},
            }
    measurement = quantization_project.save_artifact_gate_measurement(plan, prepared, loader_result)
    print(measurement)
else:
    print({'status': 'skipped', 'stage': RUN_STAGE, 'reason': '本阶段不执行真实加载'})

```

### 5.5 Read-only verification of the saved evidence

Relocate the records by the current label and verify the upstream and candidate bundle SHA256, the actual files, the fixed invocation, the loading record, the quality judgment, and the admission conclusion; existing reports, handoffs, and receipts must also be consistent. Reading does not rebuild the candidate or rewrite files; a missing measurement is shown as pending collection, and an identity conflict stops the process.


```python
if prepared['ready']:
    checked = quantization_project.read_artifact_gate(plan)
else:
    checked = {'status': 'blocked', 'decision': {'decision': 'pending'}, 'issues': prepared['issues']}
print({'status': checked['status'], 'decision': checked['decision'],
       'evidence': checked.get('summary'), 'issues': checked.get('issues', []),
       'next_action': checked.get('next_action')})

```

### 5.6 Form the conclusion, registration, and handoff

`close` re-verifies the on-disk evidence, then generates the admission report and registration receipt; only `accept` generates a stable reference for 67 to consume. When the content under the same label is consistent, it is reused read-only, and missing assets are filled in after an interruption; when the existing content is inconsistent, the process stops and does not overwrite historical records.

| Checked evidence | Decision | Next action |
|---|---|---|
| No complete measurement yet | pending | Run measure; if a loading record already exists, reuse and resume it |
| The contract, quality, or real loading did not pass | reject | Keep the failure report and receipt, and use a new label after repair |
| Loading is complete but the valid resource record exceeds the threshold | tune | Check the resource conditions; the current contract does not enable a peak budget |
| The contract, quality, and real loading all pass | accept | Generate a stable reference and enter the floating-point/quantized deployment comparison |

**Current registration result**: there are no real loading results for this project yet; this round only completes the documentation, CPU, and run-flow tests in a temporary directory and does not register a GPU label or adoption conclusion. For the official status see the [experiment asset table](../topic_discussion/quantization_compression/experiment_assets.md#项目验证顺序).


```python
if RUN_STAGE == 'close':
    registration = quantization_project.close_artifact_gate(plan)
    print(registration)
else:
    print({'status': 'skipped', 'stage': RUN_STAGE, 'reason': '只有close生成最终报告、交接和登记回执'})

```

## Related Reading

- [vLLM Quantization](https://docs.vllm.ai/en/latest/features/quantization/): check the quantization formats and restrictions supported by the target version.
- [Compressed Tensors](https://github.com/vllm-project/compressed-tensors): understand the compression configuration and serialization format in the candidate artifact.
- [Safetensors](https://huggingface.co/docs/safetensors/index): learn about the weight files and their metadata format.
