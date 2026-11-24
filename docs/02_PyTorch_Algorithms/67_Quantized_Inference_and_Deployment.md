# 67. Quantized Inference and Deployment | 量化推理与部署

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `quantization compression`, `deployment` | **Audience:** readers who understand inference metrics and quantization fundamentals

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/67_Quantized_Inference_and_Deployment.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

After a quantized artifact passes the file, quality, and loading gates, it still cannot go directly into the service configuration. It must complete a paired run with the floating-point baseline of the same model using the same requests, backend, and hardware before you can judge whether the low-precision path holds under the target workload.

This section first practices the pairing contract, the metric directions, and the deployment state with CPU records, then uses vLLM to run the floating-point baseline and the quantized candidate in order. Finally, the pairing results and the quantized execution evidence are handed to the deployment gate; after it passes, 83 then checks whether the service target can be met under different request pressures.

**Keywords:** `quantized artifact`, `paired benchmark`, `execution path`, `deployment decision`

---

## Runtime Environment

- **CPU exercise:** [BASE-CPU](../topic_discussion/inference_optimization/quickstart.md), verifying the pairing identity, the metric directions, and the deployment judgment.
- **Real experiment:** [INF-VLLM-011-CU128](../topic_discussion/inference_optimization/quickstart.md), requiring an NVIDIA GPU and a prepared quantized artifact; see the Quickstart for creation and check commands.
- **Result entry:** Step 5 runs as `prepare → measure → close`; prepare/close only check on-disk evidence and do not start the backend.

## Prerequisite Reading

- [82. Quantization Artifact Evaluation Project](./82_Quantization_Artifact_Evaluation_Project.md): provides the only required qualified-artifact reference for this section.
- [66. Inference Performance Comparison Experiment](./66_Inference_Performance_Comparison.md): read optionally when you need to reuse existing floating-point results; this section can also run a matching floating-point baseline itself.

## Step 1: Move from a qualified artifact into paired deployment

The deployment comparison starts from a candidate that has already passed the artifact gate. The floating-point baseline and the quantized candidate run one after the other, avoiding two models residing on a single GPU at the same time; both groups fix the model version, the tokenizer, the request workload, the backend, and the hardware, changing only the loaded weight artifact and the quantized startup path.

| Stage | Input | Key action | Stage evidence |
|:---|:---|:---|:---|
| Artifact admission | The stable reference from 82 | Read the artifact identity, quality, and loading conclusion | The qualified candidate and its lineage |
| Floating-point baseline G0 | The original model version | Run the fixed request workload | Floating-point latency, throughput, and failure records |
| Quantized candidate G1 | The quantized artifact of the same model | Run the same requests using the target quantization path | Quantized latency, throughput, and execution path |
| Deployment judgment | The G0/G1 pairing results | Check quality, compatibility, and resource changes | The deployment companion and the stable reference |

![Quantized inference deployment decision flow](../public/02_PyTorch_Algorithms/67_quantized_deployment_flow.svg)

## Step 2: Fix the comparable conditions of the paired experiment

A paired experiment can explain a gain only when the model semantics, the request pressure, and the runtime environment are consistent. The floating-point baseline and the quantized candidate fix the model and tokenizer versions, the request workload, the execution backend, the hardware, and the cache policy, changing only the weight artifact and the corresponding low-precision execution path.

| Comparable condition | G0 floating-point baseline | G1 quantized candidate | How it is judged |
|:---|:---|:---|:---|
| Model identity | The base model and an immutable version | Comes from the same base model | The model version and tokenizer version match |
| Text processing | A fixed tokenizer version | The same as G0 | The encoding rules and special tokens match |
| Request workload | Fixed prompts, request count, concurrency, and generation cap | The same as G0 | Use the same versioned request set |
| Runtime environment | A fixed backend, GPU, and cache policy | The same as G0 | The environment snapshot matches |
| Execution object | The floating-point model | The quantized artifact admitted by 82 | Only the artifact and the quantized startup path change |

## Step 3: Convert execution evidence into a deployment judgment

A successful load only shows that the artifact can enter the backend. A deployment judgment also needs candidate evaluation quality evidence, the actual low-precision execution path, and the latency, throughput, or capacity changes under the current workload. Since the metric directions differ, they cannot be handled with the same "greater than" or "less than" rule.

| Evidence | Comparison direction | Meaning when it does not pass |
|:---|:---|:---|
| Candidate evaluation quality | The candidate degradation ratio must not exceed the upper limit | `reject`: return to the quantization mechanism or regenerate the artifact |
| TPOT | The candidate/baseline ratio must not exceed the upper limit | `tune`: the current generation stage has not reached the target |
| Output throughput | The candidate/baseline ratio must not fall below the lower limit | `tune`: the current batch or backend configuration is unsuitable |
| Peak memory | The larger the reduction of the candidate relative to the baseline, the better | Treated as a capacity gain; when missing it must not be faked as zero |
| Execution path | The quantized load parameters, backend logs, and fallback must be traceable | `pending` or `tune`: low-precision execution cannot be claimed from the format name alone |

![Quantized deployment evidence chain](../public/02_PyTorch_Algorithms/67_quantization_evidence_flow.svg)

## Step 4: Implement the pairing contract, the metric ledger, and the deployment state machine

The problem area uses simplified records to reproduce the three judgment actions of a real project. The pairing contract decides whether the two sets of results can be compared, the metric ledger unifies the dimensions of different directions, and the deployment state machine then distinguishes missing evidence, quality rejection, configuration tuning, and candidate acceptance.

| Task and purpose | Known conditions | Completion standard | Test verification |
|:---|:---|:---|:---|
| TODO 1 (project mechanism): combine the pairing contract | The extracted gate, artifact lineage, and fixed-field drift | The lineage gate holds and the fixed fields have no drift | Hardware drift and model revision drift |
| TODO 2 (project mechanism): summarize the paired metrics | TPOT, throughput, memory, and quality of G0/G1 | Ratios and reductions with explicit directions, with missing memory kept empty | Numeric directions and missing values |
| TODO 3 (project mechanism): form the deployment state | The extracted execution path, quality, and three resource targets | Correct combination of evidence, quality, and at least one resource gain | The four state paths |


```python
from typing import Any, Dict

from tools.quantization_project_runtime import _finite_number, _positive_int, _text

```


```python
FIXED_PAIR_FIELDS = (
    "model_revision", "tokenizer_revision", "workload_id",
    "backend", "hardware_id", "cache_policy",
)


def _positive_ratio(candidate_value: float, baseline_value: float) -> float:
    """Compute the candidate/baseline ratio of a positive metric."""
    if not _finite_number(baseline_value, positive=True) or not _finite_number(candidate_value) or candidate_value < 0:
        raise ValueError("指标必须满足 baseline > 0 且 candidate >= 0")
    return candidate_value / baseline_value


def validate_deployment_pair(
    gate: Dict[str, Any], baseline: Dict[str, Any], candidate: Dict[str, Any]
) -> Dict[str, Any]:
    """Check whether the artifact gate and G0/G1 form a comparable deployment pairing."""
    # Given implementation: extract atomic facts such as the gate, the artifact lineage, and fixed-field drift.
    gate_ready = gate.get("decision") == "accept"
    artifact_matches = _text(candidate.get("artifact_id")) and candidate.get("artifact_id") == gate.get("artifact_id")
    model_revision_matches = _text(candidate.get("model_revision")) and candidate.get("model_revision") == gate.get("model_revision")
    fixed_mismatches = [
        field for field in FIXED_PAIR_FIELDS if not _text(baseline.get(field)) or baseline.get(field) != candidate.get(field)
    ]
    # TODO 1 (project mechanism: pairing contract): combine the lineage gate and the fixed conditions.
    # lineage_ready = ???  # 82 has accepted, and the artifact ID and model revision match G1.
    # fixed_fields_ready = ???  # The fixed fields of G0/G1 must not drift.
    if not all(name in locals() for name in ("lineage_ready", "fixed_fields_ready")):
        raise NotImplementedError("TODO 1：请完成血缘门禁与固定条件判断")
    issues = []
    if not gate_ready:
        issues.append("artifact_gate_not_accepted")
    if not artifact_matches:
        issues.append("artifact_id_mismatch")
    if not model_revision_matches:
        issues.append("model_revision_mismatch")
    issues.extend(f"fixed_field_mismatch:{field}" for field in fixed_mismatches)
    return {
        "ready": lineage_ready and fixed_fields_ready,
        "issues": issues,
        "fixed_mismatches": fixed_mismatches,
    }


def summarize_deployment_pair(
    baseline: Dict[str, Any], candidate: Dict[str, Any]
) -> Dict[str, Any]:
    """Convert latency, throughput, memory, and quality into paired metrics with explicit directions."""
    # TODO 2 (project mechanism: metric ledger): a TPOT ratio below 1 is better, and a throughput ratio above 1 is better.
    # tpot_ratio = ???  # candidate tpot / baseline tpot.
    # throughput_ratio = ???  # candidate throughput / baseline throughput.
    # memory_reduction_ratio = ???  # Kept as None when memory is missing.
    # quality_ratio = ???  # candidate quality / baseline quality.
    if not all(name in locals() for name in ("tpot_ratio", "throughput_ratio", "memory_reduction_ratio", "quality_ratio")):
        raise NotImplementedError("TODO 2：请完成四项配对指标")
    return {
        "tpot_ratio": round(tpot_ratio, 6),
        "throughput_ratio": round(throughput_ratio, 6),
        "memory_reduction_ratio": None if memory_reduction_ratio is None else round(memory_reduction_ratio, 6),
        "quality_ratio": round(quality_ratio, 6),
    }


def decide_quantized_deployment(
    contract: Dict[str, Any], comparison: Dict[str, Any], evidence: Dict[str, Any],
    *, max_tpot_ratio: float = 1.20, min_throughput_ratio: float = 0.90,
    min_memory_reduction_ratio: float = 0.20, max_quality_ratio: float = 1.10,
) -> Dict[str, str]:
    """Form a staged deployment decision from the pairing results and the real execution evidence."""
    if not all(_finite_number(v) and v >= 0 for v in (max_tpot_ratio, min_throughput_ratio, min_memory_reduction_ratio, max_quality_ratio)):
        raise ValueError('部署门槛必须是有限非负数')
    if any(not _finite_number(comparison.get(k)) or comparison[k] < 0 for k in ('tpot_ratio', 'throughput_ratio', 'quality_ratio')):
        return {'decision': 'pending', 'reason': '部署比较缺少有效数值'}
    memory_gain = comparison.get("memory_reduction_ratio")
    # Given implementation: extract the execution path and the three resource targets from the real records.
    backend_observed = evidence.get("real_backend") is True
    quantized_path_observed = evidence.get("quantized_path") is True
    no_fallback = evidence.get("fallback") is False
    latency_ready = comparison.get("tpot_ratio", float("inf")) <= max_tpot_ratio
    throughput_ready = comparison.get("throughput_ratio", 0.0) >= min_throughput_ratio
    memory_ready = memory_gain is not None and memory_gain >= min_memory_reduction_ratio
    # TODO 3 (project mechanism: deployment state machine): combine the execution, quality, and resource thresholds.
    # evidence_ready = ???  # The backend, quantized path, and no-fallback evidence must all hold at the same time.
    # quality_ready = ???  # The quality ratio must not exceed the current budget.
    # resource_ready = ???  # At least one of the latency, throughput, and memory targets must be met.
    if not all(name in locals() for name in ("evidence_ready", "quality_ready", "resource_ready")):
        raise NotImplementedError("TODO 3：请完成三个部署状态判断")
    if not contract.get("ready"):
        return {"decision": "reject", "reason": "配对契约不一致"}
    if not evidence_ready:
        return {"decision": "pending", "reason": "真实量化执行证据尚未完整"}
    if not quality_ready:
        return {"decision": "reject", "reason": "候选评测质量退化超过预算"}
    if not resource_ready:
        return {"decision": "tune", "reason": "当前工作负载尚未达到资源或性能门槛"}
    return {"decision": "accept", "reason": "固定工作负载下质量、执行路径和资源门槛均成立"}

```

### Tests


```python
def _pair_records():
    """Build gate, G0, and G1 records with the same model, workload, and environment."""
    gate = {
        "decision": "accept",
        "artifact_id": "qwen-awq-r1",
        "model_revision": "abc123",
    }
    fixed = {
        "model_revision": "abc123", "tokenizer_revision": "abc123",
        "workload_id": "fixed-chat-v1", "backend": "vllm-0.11",
        "hardware_id": "gpu-a", "cache_policy": "default",
    }
    baseline = {
        **fixed, "artifact_id": "qwen-float-r1", "tpot_ms": 20.0,
        "throughput_tps": 50.0, "peak_memory_mb": 8000.0, "quality": 10.0,
    }
    candidate = {
        **fixed, "artifact_id": "qwen-awq-r1", "tpot_ms": 18.0,
        "throughput_tps": 56.0, "peak_memory_mb": 5600.0, "quality": 10.4,
    }
    return gate, baseline, candidate


def test_deployment_pair_contract():
    """Verify that the gate, the artifact identity, and fixed-field drift are identified separately."""
    gate, baseline, candidate = _pair_records()
    assert validate_deployment_pair(gate, baseline, candidate)["ready"]
    drifted = {**candidate, "hardware_id": "gpu-b"}
    result = validate_deployment_pair(gate, baseline, drifted)
    assert not result["ready"] and result["fixed_mismatches"] == ["hardware_id"]
    wrong_lineage = {**gate, "model_revision": "other-revision"}
    result = validate_deployment_pair(wrong_lineage, baseline, candidate)
    assert not result["ready"] and "model_revision_mismatch" in result["issues"]
    missing = {**baseline, 'workload_id': None}
    assert not validate_deployment_pair(gate, missing, {**candidate, 'workload_id': None})['ready']


def test_paired_metric_ledger():
    """Verify that latency, throughput, memory, and quality use the correct directions, and that missing memory stays empty."""
    _, baseline, candidate = _pair_records()
    summary = summarize_deployment_pair(baseline, candidate)
    assert summary == {
        "tpot_ratio": 0.9, "throughput_ratio": 1.12,
        "memory_reduction_ratio": 0.3, "quality_ratio": 1.04,
    }
    assert summarize_deployment_pair(baseline, {**candidate, "peak_memory_mb": None})["memory_reduction_ratio"] is None
    for value in (float('nan'), float('inf'), True):
        try:
            _positive_ratio(value, 1.0)
        except ValueError:
            continue
        raise AssertionError('非法指标不应进入部署比值')


def test_deployment_state_machine():
    """Verify the four project paths: missing evidence, quality failure, pending tuning, and acceptance."""
    gate, baseline, candidate = _pair_records()
    contract = validate_deployment_pair(gate, baseline, candidate)
    comparison = summarize_deployment_pair(baseline, candidate)
    real_evidence = {"real_backend": True, "quantized_path": True, "fallback": False}
    assert decide_quantized_deployment(contract, comparison, real_evidence)["decision"] == "accept"
    assert decide_quantized_deployment(contract, comparison, {**real_evidence, "real_backend": False})["decision"] == "pending"
    assert decide_quantized_deployment(contract, {**comparison, "quality_ratio": 1.3}, real_evidence)["decision"] == "reject"
    weak = {**comparison, "tpot_ratio": 1.4, "throughput_ratio": 0.7, "memory_reduction_ratio": 0.05}
    assert decide_quantized_deployment(contract, weak, real_evidence)["decision"] == "tune"


def run_quantized_deployment_tests():
    """Run the pairing contract, metric ledger, and state machine tests in project execution order."""
    test_deployment_pair_contract()
    test_paired_metric_ledger()
    test_deployment_state_machine()
    print("✅ 配对契约、指标方向和部署状态机均已验证。")


run_quantized_deployment_tests()

```

---

## Reference Code and Analysis

### Code


```python
FIXED_PAIR_FIELDS = (
    "model_revision", "tokenizer_revision", "workload_id",
    "backend", "hardware_id", "cache_policy",
)


def _positive_ratio(candidate_value: float, baseline_value: float) -> float:
    """Compute the candidate/baseline ratio of a positive metric."""
    if not _finite_number(baseline_value, positive=True) or not _finite_number(candidate_value) or candidate_value < 0:
        raise ValueError("指标必须满足 baseline > 0 且 candidate >= 0")
    return candidate_value / baseline_value


def validate_deployment_pair(
    gate: Dict[str, Any], baseline: Dict[str, Any], candidate: Dict[str, Any]
) -> Dict[str, Any]:
    """Check whether the artifact gate and G0/G1 form a comparable deployment pairing."""
    # Given implementation: extract atomic facts such as the gate, the artifact lineage, and fixed-field drift.
    gate_ready = gate.get("decision") == "accept"
    artifact_matches = _text(candidate.get("artifact_id")) and candidate.get("artifact_id") == gate.get("artifact_id")
    model_revision_matches = _text(candidate.get("model_revision")) and candidate.get("model_revision") == gate.get("model_revision")
    fixed_mismatches = [
        field for field in FIXED_PAIR_FIELDS if not _text(baseline.get(field)) or baseline.get(field) != candidate.get(field)
    ]
    # TODO 1 (project mechanism: pairing contract): combine the lineage gate and the fixed conditions.
    lineage_ready = gate_ready and artifact_matches and model_revision_matches
    fixed_fields_ready = not fixed_mismatches
    issues = []
    if not gate_ready:
        issues.append("artifact_gate_not_accepted")
    if not artifact_matches:
        issues.append("artifact_id_mismatch")
    if not model_revision_matches:
        issues.append("model_revision_mismatch")
    issues.extend(f"fixed_field_mismatch:{field}" for field in fixed_mismatches)
    return {
        "ready": lineage_ready and fixed_fields_ready,
        "issues": issues,
        "fixed_mismatches": fixed_mismatches,
    }


def summarize_deployment_pair(
    baseline: Dict[str, Any], candidate: Dict[str, Any]
) -> Dict[str, Any]:
    """Convert latency, throughput, memory, and quality into paired metrics with explicit directions."""
    # TODO 2 (project mechanism: metric ledger): a TPOT ratio below 1 is better, and a throughput ratio above 1 is better.
    tpot_ratio = _positive_ratio(float(candidate["tpot_ms"]), float(baseline["tpot_ms"]))
    throughput_ratio = _positive_ratio(float(candidate["throughput_tps"]), float(baseline["throughput_tps"]))
    if baseline.get("peak_memory_mb") is None or candidate.get("peak_memory_mb") is None:
        memory_reduction_ratio = None
    else:
        memory_reduction_ratio = 1.0 - _positive_ratio(float(candidate["peak_memory_mb"]), float(baseline["peak_memory_mb"]))
    quality_ratio = _positive_ratio(float(candidate["quality"]), float(baseline["quality"]))
    return {
        "tpot_ratio": round(tpot_ratio, 6),
        "throughput_ratio": round(throughput_ratio, 6),
        "memory_reduction_ratio": None if memory_reduction_ratio is None else round(memory_reduction_ratio, 6),
        "quality_ratio": round(quality_ratio, 6),
    }


def decide_quantized_deployment(
    contract: Dict[str, Any], comparison: Dict[str, Any], evidence: Dict[str, Any],
    *, max_tpot_ratio: float = 1.20, min_throughput_ratio: float = 0.90,
    min_memory_reduction_ratio: float = 0.20, max_quality_ratio: float = 1.10,
) -> Dict[str, str]:
    """Form a staged deployment decision from the pairing results and the real execution evidence."""
    if not all(_finite_number(v) and v >= 0 for v in (max_tpot_ratio, min_throughput_ratio, min_memory_reduction_ratio, max_quality_ratio)):
        raise ValueError('部署门槛必须是有限非负数')
    if any(not _finite_number(comparison.get(k)) or comparison[k] < 0 for k in ('tpot_ratio', 'throughput_ratio', 'quality_ratio')):
        return {'decision': 'pending', 'reason': '部署比较缺少有效数值'}
    memory_gain = comparison.get("memory_reduction_ratio")
    # Given implementation: extract the execution path and the three resource targets from the real records.
    backend_observed = evidence.get("real_backend") is True
    quantized_path_observed = evidence.get("quantized_path") is True
    no_fallback = evidence.get("fallback") is False
    latency_ready = comparison.get("tpot_ratio", float("inf")) <= max_tpot_ratio
    throughput_ready = comparison.get("throughput_ratio", 0.0) >= min_throughput_ratio
    memory_ready = memory_gain is not None and memory_gain >= min_memory_reduction_ratio
    # TODO 3 (project mechanism: deployment state machine): combine the execution, quality, and resource thresholds.
    evidence_ready = backend_observed and quantized_path_observed and no_fallback
    quality_ready = comparison.get("quality_ratio", float("inf")) <= max_quality_ratio
    resource_ready = latency_ready or throughput_ready or memory_ready
    if not contract.get("ready"):
        return {"decision": "reject", "reason": "配对契约不一致"}
    if not evidence_ready:
        return {"decision": "pending", "reason": "真实量化执行证据尚未完整"}
    if not quality_ready:
        return {"decision": "reject", "reason": "候选评测质量退化超过预算"}
    if not resource_ready:
        return {"decision": "tune", "reason": "当前工作负载尚未达到资源或性能门槛"}
    return {"decision": "accept", "reason": "固定工作负载下质量、执行路径和资源门槛均成立"}

```

### Analysis

The pairing conditions decide whether the metrics are comparable; the metric directions and the execution evidence together decide the deployment state.

#### TODO 1: Check the deployment pairing contract

- The skeleton first extracts the accept state of 82, the artifact ID, the model revision, and the G0/G1 fixed-field drift; the TODO only combines the lineage gate and the fixed conditions.
- `test_deployment_pair_contract` injects hardware drift and model revision drift respectively, verifying that an environment change or wrong lineage is not treated as a quantization gain.

#### TODO 2: Build a metric ledger with explicit directions

- TPOT and quality use the candidate/baseline ratio, where smaller is better; the throughput ratio is larger-better; memory uses the relative reduction.
- `test_paired_metric_ledger` also checks that missing memory is not incorrectly written as a zero gain.

#### TODO 3: Form a staged deployment state

- The backend, the quantized path, and no fallback must all hold at the same time; of the three resource targets of latency, throughput, and memory, at least one must be met.
- `test_deployment_state_machine` covers the four paths `pending / reject / tune / accept`.

## Step 5: Compare floating-point and quantized deployment

| Path | Object verified | Output |
|---|---|---|
| CPU | Fixed identity, metric directions, and admission state | Decision rules and boundary tests |
| GPU / real backend | Same-version floating-point and quantized artifacts, three paired rounds in alternating order | Raw request results, backend logs, and run identity |
| Registration and handoff | Re-read sources, hashes, fixed calls, and completeness | Report and receipt; only accept produces a reference consumable by 83 |

The quantized startup parameters and a successful load are not forensic proof of an actual quantized kernel. The default adapter saves complete logs and paired request results; while the execution path has not been verified it stays pending and does not automatically claim a speedup or hand off.

Use **INF-VLLM-011-CU128**; for environment creation and checks see the [inference optimization Quickstart](../topic_discussion/inference_optimization/quickstart.md). The default is prepare; the model, requests, and thresholds are loaded from the fixed contract in 5.2.

### 5.1 Run configuration for this session

Fill in the unique label for this run, the stage, and the result label of 82; the fixed model version must already be prepared in the local cache, since the preflight does not download models.


```python
RUN_LABEL = 'replace_with_unique_label'  # Unique label for this run; existing results are not overwritten.
RUN_STAGE = 'prepare'  # prepare / measure / close; the default is a read-only preflight.
UPSTREAM_RUN_LABEL = 'replace_with_upstream_label'  # Unique label of the accepted 82 admission result.

```

### 5.2 Environment and unique-upstream preflight

Read the source from the 82 admission reference and check the SHA256, the accept state, the embedded candidate manifest, the actual artifact files, and the fixed request set. Only the first measure checks the GPU environment; prepare, close, and reading existing measurements do not initialize the GPU.


```python
import importlib
import json

from tools.project_runtime import resolve_project_root
import tools.quantized_deployment_runtime as deployment_runtime

deployment_runtime = importlib.reload(deployment_runtime)
plan = deployment_runtime.project_plan(resolve_project_root(), '67', RUN_LABEL, UPSTREAM_RUN_LABEL, RUN_STAGE)
prepared = deployment_runtime.preflight_project(plan)
print({'ready': prepared['ready'], 'issues': prepared['issues'],
       'profile': plan['contract']['environment_profile'], 'inputs': prepared.get('snapshot')})

```

### 5.3 Check the pairing contract and thresholds

Fix the tokenizer and model versions, the backend, the precision, the requests, the cache, and the hardware; change only the floating-point/quantized artifact. The three rounds run in the order G0→G1, G1→G0, G0→G1, and the median of the paired ratios is compared. Quality reuses the upstream candidate-selection evaluation and is not a new independent test.


```python
print({'fixed_contract': plan['contract'],
       'artifact': prepared.get('artifact'),
       'quality_source': '82_candidate_selection_evaluation'})

```

### 5.4 Execute for real and save the raw evidence

measure executes according to the fixed matrix, saving for each item the source identity, the raw request results, the complete logs, and the failures. Complete members can be reused after an interruption; if backend output already exists but the member record is incomplete, keep the scene and use a new label to avoid overwriting. No stable reference is generated here.


```python
if RUN_STAGE == 'measure':
    if not prepared['ready']:
        raise RuntimeError('预检未通过：' + '; '.join(prepared['issues']))
    measured = deployment_runtime.measure_project(plan)
    print({'status': measured['status'], 'decision': measured['decision']})
else:
    print({'status': 'skipped', 'stage': RUN_STAGE})

```

### 5.5 Read-only check of the saved evidence

Relocate the records of this label and check item by item the source, the fixed contract, the member count, the identity, the actual request count, and the file hashes, then recompute the decision. Existing reports, handoffs, and receipts must be consistent with the raw evidence; reading does not start the backend or fill in results.


```python
if prepared['ready']:
    checked = deployment_runtime.read_project(plan)
else:
    checked = {'status': 'blocked', 'decision': {'decision': 'pending'}, 'issues': prepared['issues']}
print({'status': checked['status'], 'decision': checked['decision'],
       'profiles': checked.get('report', {}).get('profile_decisions'),
       'issues': checked.get('issues', [])})

```

### 5.6 Form the decision, registration, and handoff

close consumes only the saved evidence and generates the report and the SHA256 receipt; it reuses them when the content is consistent, fills in the missing assets after an interruption, and stops on a conflict. Only accept generates the 67 deployment reference, which is handed to 83.

| Checked evidence | Decision | Next action |
|---|---|---|
| Missing measurement, failed requests, or unverified quantized execution | pending | Complete the evidence; re-measure failures with a new label |
| Inconsistent pairing identity or candidate quality degradation over the limit | reject | Keep the report and fix the comparison conditions |
| Valid quality and execution but the current performance thresholds are not met | tune | Re-measure with a new label after tuning |
| Quality, actual execution, and at least one resource threshold pass | accept | Generate the reference and proceed to the 83 stress experiment |

**Current registration result**: there are no real GPU results for the new protocol of this page yet; CPU tests in a temporary directory are not registered as measurements. For progress see the [experiment asset table](../topic_discussion/quantization_compression/experiment_assets.md).


```python
if RUN_STAGE == 'close':
    closed = deployment_runtime.close_project(plan) if prepared['ready'] else checked
    print(closed)
else:
    print({'status': 'skipped', 'stage': RUN_STAGE})

```

## Related Reading

- [vLLM Quantization](https://docs.vllm.ai/en/latest/features/quantization/): confirm the support for the quantization format, the hardware, and the execution backend.
- [vLLM Benchmarking](https://docs.vllm.ai/en/latest/contributing/benchmarks.html): check the measurement entry points for service requests and performance metrics.
- [GPTQ](https://arxiv.org/abs/2210.17323) and [AWQ](https://arxiv.org/abs/2306.00978): understand the algorithmic origin of the artifacts consumed in this section.
