# 72. Multi Model Deployment Comparison | Single-GPU Deployment and Backend Comparison

**Difficulty:** Hard | **Environment:** CPU for the candidate audit and decision; a single NVIDIA GPU for the optional backend benchmark | **Tags:** `inference optimization`, `single-GPU deployment`, `vLLM`, `SGLang`, `deployment handoff` | **Audience:** project decision-making practitioners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/72_Multi_Model_Deployment_Comparison.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Whether the same model can be deployed stably depends on whether the model artifact, tokenizer, GPU memory budget, serving backend, and request load form one re-measurable configuration. This project reads the shared inference baseline and the specialized strategy evidence, executes candidate services under a single-GPU capacity constraint, and summarizes request results, quality, resources, and failure states into a deployment judgment.

In the learning process, you first fix the model artifact and the workload, then check whether the candidate fits into the target GPU and whether the backend executed the declared policy, and finally form a handoff manifest with a rollback baseline. vLLM is the current default runnable backend; SGLang serves as an optional comparison once an isolated environment and a stable profile are ready.

**Keywords:** `single-GPU deployment`, `model artifact`, `capacity admission`, `serving metrics`, `rollback baseline`, `deployment handoff`

---
## Prerequisite Reading

First understand how the shared inference metrics, the quantized artifact, and the three specialized strategies form independent evidence, then move on to this section's composed deployment candidate. While reading, focus on confirming the model identity, workload, decision status, and applicable scope of each upstream result.

- [66. Inference Performance Comparison](./66_Inference_Performance_Comparison.md)
- [67. Quantized Inference and Deployment](./67_Quantized_Inference_and_Deployment.md)
- [68. Speculative Decoding Benchmark](./68_Speculative_Decoding_Benchmark.md)
- [69. Prefix Caching Benchmark](./69_Prefix_Caching_Benchmark.md)
- [70. Serving Scheduler Benchmark](./70_Serving_Scheduler_Benchmark.md)
- [83. Quantized Serving Profile Benchmark](./83_Quantized_Serving_Profile_Benchmark.md)
### Step 1: Turn input assets into an executable single-GPU deployment candidate

The project starts from a traceable model artifact and binds the model identity, request load, single-GPU capacity, and candidate backend into a deployment configuration. The shared baseline provides reference metrics; the quantization, speculative decoding, prefix caching, and scheduling results enter the candidate only when they are actually enabled. The project output is not a "fastest backend" label but a handoff asset that can state the adoption conditions, the missing evidence, and the rollback entry point.

| Project stage | Input | Operation | Output |
|:---|:---|:---|:---|
| Asset fixation | Model version, tokenizer, weights or quantized artifact | Verify identity, format, and loader | Immutable asset manifest |
| Capacity admission | GPU capacity, context, concurrency, and runtime headroom | Check the resident weights, KV Cache, and workspace | `ready / over_budget` |
| Candidate execution | Fixed workload, candidate backend, and enabled strategies | Send real requests and save the raw results | Service metrics, output, and failure evidence |
| Evidence aggregation | Shared baseline, specialized results, and quality records | Check pairing, evidence completeness, and SLOs | `accept / tune / reject` |
| Project handoff | Adopted candidate and reference baseline | Register artifacts, configuration, risks, and rollback paths | Single-GPU deployment handoff manifest |

![Single-GPU deployment project: from input assets to the handoff manifest](../public/02_PyTorch_Algorithms/72_single_gpu_deployment_flow.svg)
### Step 2: Establish admission conditions with the capacity ledger and execution identity

A model name cannot represent the actual deployment object. The candidate must fix the model revision, tokenizer, chat template, artifact digest, and data type, and split GPU memory into the resident artifact, KV Cache, runtime workspace, and safety headroom. A backend name also cannot prove that a strategy took effect; only when the load record, launch configuration, and run metrics match the declaration may the candidate enter the service comparison.

| Check object | Evidence used | Pass condition | Failure action |
|:---|:---|:---|:---|
| Model identity | Revision, tokenizer, and template digest | Baseline and candidate point to the expected model semantics | Fix the identity and reload |
| Serving artifact | Artifact path, format, digest, and loader | The actually loaded artifact matches the registered asset | Replace the artifact or use a compatible backend |
| Capacity ledger | Weights, KV Cache, workspace, peak memory, and headroom | The peak stays within bounds and keeps a safety headroom | Reduce context or concurrency, or change hardware |
| Execution path | Backend version, launch configuration, and strategy metrics | The declared caching, speculation, or scheduling path actually takes effect | Investigate the fallback instead of explaining the performance gain |
| workload | Request set, generation length, sampling, concurrency, and repeat count | Comparison groups use the same request semantics and measurement process | Rebuild the paired results |
### Step 3: Turn specialized evidence into adoption, more measurement, or rejection

The deployment candidate handles hard failures first, then evidence gaps, and finally judges quality, service targets, capacity, and rollback conditions. When a strategy is enabled but has no corresponding result, the candidate can only enter `tune`; when the upstream result is already `reject`, the artifact cannot be loaded, or request execution fails, it enters `reject`; only when the evidence is complete and all thresholds pass does it enter `accept`.

| Evidence layer | Question to answer | `tune` condition | `reject` condition |
|:---|:---|:---|:---|
| Shared baseline | Whether the reference metrics for the current workload are complete | Missing model snapshot, quality, or resource fields | The baseline execution failed and cannot be re-measured |
| Quantized configuration | Whether the artifact is consumed by the target loader and the quality is acceptable | Missing loader, kernel, or quality evidence | The artifact is incompatible or the quality is out of bounds |
| Speculative decoding | Whether the propose-verify path takes effect and the output is consistent | Missing acceptance statistics or unstable gains | Inconsistent output or failed execution |
| Prefix cache | Whether the namespace and the real hits hold | Missing hit, capacity, or eviction evidence | Incorrect reuse or obvious performance regression |
| Serving scheduling | Whether the same-workload policy comparison meets latency and fairness | Only a load sweep, no real candidate | Lost or duplicate requests, or SLO violations |
| Overall adoption | Whether quality, success rate, TTFT, TPOT, throughput, memory, and rollback are all complete | Any key evidence still to be supplied | A hard failure or an unrecoverable threshold breach |

![Single-GPU deployment adoption gate: evidence completeness, service targets, and rollback](../public/02_PyTorch_Algorithms/72_deployment_evidence_gate.svg)
### Step 4: Implement deployment pairing, evidence aggregation, and the handoff decision

The exercises use simplified baseline, candidate, and upstream project records. The skeleton already provides field reading, issue lists, and result assembly; learners need to complete the pairing conditions, the upstream evidence status, the deployment thresholds, and the final status order. The tests cover an adoptable candidate, an undeclared change, missing evidence, an upstream rejection, a missed SLO, and a backend failure.

| Task and purpose | Given conditions | Completion criterion | Test verification |
|:---|:---|:---|:---|
| TODO 1: Verify the deployment pairing | Baseline, candidate, fixed identity, and declared changes | The fixed assets and the workload match, all actual changes are declared, and the capacity status is usable | Valid candidate, artifact mismatch, and undeclared change |
| TODO 2: Aggregate the specialized evidence | Enabled strategies and the quantization, speculation, caching, and scheduling records | Missing records, pending results, and upstream rejections are kept separately | Complete evidence, missing records, `tune`, and `reject` |
| TODO 3: Check the deployment thresholds | Quality, success rate, TTFT, TPOT, throughput, memory, and rollback | The metric directions are correct and all satisfy the current service targets | Latency out of bounds, insufficient throughput, and capacity out of bounds |
| TODO 4: Form the deployment status | Hard failures, evidence gaps, and threshold results | Hard failures are rejected, missing evidence or missed thresholds are tuned, and only a full pass is adopted | `accept`, `tune`, `reject` |

```python
from typing import Any, Dict, List

```


```python
# The problem area blanks out only the pairing, evidence, thresholds, and status judgments that change the deployment conclusion.

def compare_deployment_pair(baseline, candidate):
    """Check the fixed assets, workload, declared changes, and candidate capacity."""
    fixed_fields = ('model_id', 'revision', 'tokenizer_revision', 'artifact_digest', 'dtype', 'workload_key')
    controlled_fields = ('backend', 'enabled_strategies', 'max_model_len', 'concurrency')
    mismatches = [field for field in fixed_fields if baseline.get(field) != candidate.get(field)]
    changed_fields = [field for field in controlled_fields if baseline.get(field) != candidate.get(field)]
    declared_changes = sorted(candidate.get('declared_changes', []))
    # ==========================================
    # TODO 1: Verify the deployment pairing
    # ==========================================
    # identity_ok = ???  # All fixed identity fields must match
    # changes_ok = ???  # The actual change set must exactly match the declared change set and be non-empty
    # capacity_ok = ???  # The candidate capacity status must be ready
    raise NotImplementedError('TODO 1：请核对部署配对')
    issues = [f'fixed.{field}' for field in mismatches]
    if not changes_ok:
        issues.append('undeclared_or_empty_change')
    if not capacity_ok:
        issues.append('capacity')
    return {'comparable': identity_ok and changes_ok and capacity_ok,
            'issues': issues, 'changed_fields': changed_fields}


def summarize_strategy_evidence(enabled_strategies, evidence_by_strategy):
    """Distinguish missing, pending, and rejected upstream evidence."""
    supported = {'quantized_profile', 'speculative', 'prefix_cache', 'scheduler'}
    unknown = sorted(set(enabled_strategies) - supported)
    records = {name: evidence_by_strategy.get(name) for name in enabled_strategies if name in supported}
    missing = sorted(name for name, record in records.items() if record is None)
    statuses = {name: (record or {}).get('decision') for name, record in records.items() if record is not None}
    # ==========================================
    # TODO 2: Aggregate the specialized evidence
    # ==========================================
    # rejected = ???  # Enabled strategies whose decision is reject
    # incomplete = ???  # Enabled strategies whose decision is not accept/reject or that are still pending
    raise NotImplementedError('TODO 2：请汇总专项证据')
    return {'unknown_strategies': unknown, 'missing_evidence': missing,
            'incomplete_evidence': incomplete, 'hard_failures': rejected,
            'records': records}


def evaluate_deployment_gates(candidate, limits):
    """Check the quality, service-metric, capacity, and rollback thresholds."""
    # ==========================================
    # TODO 3: Check the deployment thresholds
    # ==========================================
    # quality_ok = ???  # The quality status passes and the success rate is not below the lower bound
    # service_ok = ???  # TTFT/TPOT are within bounds and throughput is not below the lower bound
    # capacity_ok = ???  # Peak memory is within bounds and leaves positive headroom
    # rollback_ok = ???  # A recoverable reference baseline has been registered
    raise NotImplementedError('TODO 3：请检查部署门槛')
    return {'quality_ok': quality_ok, 'service_ok': service_ok,
            'capacity_ok': capacity_ok, 'rollback_ok': rollback_ok}


def decide_single_gpu_deployment(comparison, strategy_summary, gates, candidate):
    """Form the status in the order of hard failures, missing evidence, and deployment thresholds."""
    hard_failures = list(strategy_summary['hard_failures'])
    if candidate.get('failure'):
        hard_failures.append('backend')
    if not comparison.get('comparable'):
        hard_failures.append('deployment_pair')
    evidence_gaps = (list(strategy_summary['unknown_strategies'])
                     + list(strategy_summary['missing_evidence'])
                     + list(strategy_summary['incomplete_evidence']))
    all_gates_passed = all(gates.values())
    # ==========================================
    # TODO 4: Form the deployment status
    # ==========================================
    # decision = ???  # hard failure -> reject; missing evidence or a failed threshold -> tune; otherwise accept
    # next_action = ???  # The repair, re-measurement, or handoff action corresponding to decision
    raise NotImplementedError('TODO 4：请形成部署状态')
    return {'decision': decision, 'next_action': next_action,
            'hard_failures': hard_failures, 'evidence_gaps': evidence_gaps,
            'gates': gates}

```

### Test

The tests separately verify the undeclared change in the pairing, the four upstream evidence states, the metric direction, the capacity boundary, and the decision priority. The CPU results only prove that the project gates are correct and do not replace the real service evidence in Step 5.

```python
def _deployment_pair():
    """Construct a valid deployment pair with matching fixed assets that changes only the backend."""
    baseline = {
        'model_id': 'model', 'revision': 'commit', 'tokenizer_revision': 'tokenizer-commit',
        'artifact_digest': 'sha256:a', 'dtype': 'bf16', 'workload_key': 'fixed-v1',
        'backend': 'vllm', 'enabled_strategies': (), 'max_model_len': 2048,
        'concurrency': 1, 'capacity_status': 'ready',
    }
    candidate = {**baseline, 'backend': 'sglang', 'declared_changes': ['backend']}
    return baseline, candidate


def _ready_candidate(**updates):
    """Construct a candidate record that satisfies the quality, service, capacity, and rollback thresholds."""
    record = {
        'quality_status': 'passed', 'success_rate': 1.0,
        'ttft_p95_ms': 90.0, 'tpot_p95_ms': 12.0,
        'throughput_tokens_per_s': 120.0, 'peak_memory_gb': 9.5,
        'memory_headroom_gb': 1.5, 'rollback_ready': True, 'failure': None,
    }
    record.update(updates)
    return record


def _limits():
    """Return the deployment service targets used by the tests."""
    return {'min_success_rate': 0.99, 'max_ttft_p95_ms': 120.0,
            'max_tpot_p95_ms': 15.0, 'min_throughput_tokens_per_s': 100.0,
            'max_peak_memory_gb': 11.0}


def test_deployment_pair_contract():
    """Verify a valid backend change as well as artifact mismatch and undeclared change."""
    baseline, candidate = _deployment_pair()
    assert compare_deployment_pair(baseline, candidate)['comparable']
    assert not compare_deployment_pair(baseline, {**candidate, 'artifact_digest': 'sha256:b'})['comparable']
    assert not compare_deployment_pair(baseline, {**candidate, 'concurrency': 4})['comparable']


def test_strategy_evidence_states():
    """Verify that missing, pending, and upstream-rejected states are not treated as complete evidence."""
    complete = summarize_strategy_evidence(
        ['quantized_profile', 'prefix_cache'],
        {'quantized_profile': {'decision': 'accept'}, 'prefix_cache': {'decision': 'accept'}},
    )
    assert not complete['missing_evidence'] and not complete['incomplete_evidence'] and not complete['hard_failures']
    missing = summarize_strategy_evidence(['scheduler'], {})
    assert missing['missing_evidence'] == ['scheduler']
    mixed = summarize_strategy_evidence(
        ['speculative', 'prefix_cache'],
        {'speculative': {'decision': 'tune'}, 'prefix_cache': {'decision': 'reject'}},
    )
    assert mixed['incomplete_evidence'] == ['speculative']
    assert mixed['hard_failures'] == ['prefix_cache']


def test_deployment_gate_directions():
    """Verify that latency and memory use upper bounds while throughput and success rate use lower bounds."""
    assert all(evaluate_deployment_gates(_ready_candidate(), _limits()).values())
    assert not evaluate_deployment_gates(_ready_candidate(ttft_p95_ms=130.0), _limits())['service_ok']
    assert not evaluate_deployment_gates(_ready_candidate(throughput_tokens_per_s=90.0), _limits())['service_ok']
    assert not evaluate_deployment_gates(_ready_candidate(peak_memory_gb=11.5), _limits())['capacity_ok']


def test_deployment_decision_priority():
    """Verify that hard failures precede missing evidence and that adoption requires complete evidence and all thresholds passing."""
    baseline, candidate_config = _deployment_pair()
    comparison = compare_deployment_pair(baseline, candidate_config)
    summary = summarize_strategy_evidence(['prefix_cache'], {'prefix_cache': {'decision': 'accept'}})
    candidate = _ready_candidate()
    gates = evaluate_deployment_gates(candidate, _limits())
    assert decide_single_gpu_deployment(comparison, summary, gates, candidate)['decision'] == 'accept'
    incomplete = summarize_strategy_evidence(['prefix_cache'], {'prefix_cache': {'decision': 'tune'}})
    assert decide_single_gpu_deployment(comparison, incomplete, gates, candidate)['decision'] == 'tune'
    failed = {**candidate, 'failure': 'backend_start_failed'}
    assert decide_single_gpu_deployment(comparison, summary, gates, failed)['decision'] == 'reject'


def run_deployment_project_tests():
    """Run the single-GPU deployment project tests in a fixed order."""
    for test in (test_deployment_pair_contract, test_strategy_evidence_states,
                 test_deployment_gate_directions, test_deployment_decision_priority):
        test()
    print('✅ 72：部署配对、专项证据、服务门槛与采用状态均已验证。')


try:
    run_deployment_project_tests()
except NotImplementedError:
    print('请先完成 TODO 部分的代码！')

```

---

## Reference Code and Analysis

### Code

```python
# The problem area blanks out only the pairing, evidence, thresholds, and status judgments that change the deployment conclusion.

def compare_deployment_pair(baseline, candidate):
    """Check the fixed assets, workload, declared changes, and candidate capacity."""
    fixed_fields = ('model_id', 'revision', 'tokenizer_revision', 'artifact_digest', 'dtype', 'workload_key')
    controlled_fields = ('backend', 'enabled_strategies', 'max_model_len', 'concurrency')
    mismatches = [field for field in fixed_fields if baseline.get(field) != candidate.get(field)]
    changed_fields = [field for field in controlled_fields if baseline.get(field) != candidate.get(field)]
    declared_changes = sorted(candidate.get('declared_changes', []))
    # ==========================================
    # TODO 1: Verify the deployment pairing
    # ==========================================
    identity_ok = not mismatches
    changes_ok = bool(changed_fields) and sorted(changed_fields) == declared_changes
    capacity_ok = candidate.get('capacity_status') == 'ready'
    issues = [f'fixed.{field}' for field in mismatches]
    if not changes_ok:
        issues.append('undeclared_or_empty_change')
    if not capacity_ok:
        issues.append('capacity')
    return {'comparable': identity_ok and changes_ok and capacity_ok,
            'issues': issues, 'changed_fields': changed_fields}


def summarize_strategy_evidence(enabled_strategies, evidence_by_strategy):
    """Distinguish missing, pending, and rejected upstream evidence."""
    supported = {'quantized_profile', 'speculative', 'prefix_cache', 'scheduler'}
    unknown = sorted(set(enabled_strategies) - supported)
    records = {name: evidence_by_strategy.get(name) for name in enabled_strategies if name in supported}
    missing = sorted(name for name, record in records.items() if record is None)
    statuses = {name: (record or {}).get('decision') for name, record in records.items() if record is not None}
    # ==========================================
    # TODO 2: Aggregate the specialized evidence
    # ==========================================
    rejected = sorted(name for name, status in statuses.items() if status == 'reject')
    incomplete = sorted(name for name, status in statuses.items() if status not in {'accept', 'reject'})
    return {'unknown_strategies': unknown, 'missing_evidence': missing,
            'incomplete_evidence': incomplete, 'hard_failures': rejected,
            'records': records}


def evaluate_deployment_gates(candidate, limits):
    """Check the quality, service-metric, capacity, and rollback thresholds."""
    # ==========================================
    # TODO 3: Check the deployment thresholds
    # ==========================================
    quality_ok = (candidate.get('quality_status') == 'passed'
                  and candidate.get('success_rate', 0.0) >= limits['min_success_rate'])
    service_ok = (candidate.get('ttft_p95_ms', float('inf')) <= limits['max_ttft_p95_ms']
                  and candidate.get('tpot_p95_ms', float('inf')) <= limits['max_tpot_p95_ms']
                  and candidate.get('throughput_tokens_per_s', 0.0) >= limits['min_throughput_tokens_per_s'])
    capacity_ok = (candidate.get('peak_memory_gb', float('inf')) <= limits['max_peak_memory_gb']
                   and candidate.get('memory_headroom_gb', 0.0) > 0.0)
    rollback_ok = candidate.get('rollback_ready') is True
    return {'quality_ok': quality_ok, 'service_ok': service_ok,
            'capacity_ok': capacity_ok, 'rollback_ok': rollback_ok}


def decide_single_gpu_deployment(comparison, strategy_summary, gates, candidate):
    """Form the status in the order of hard failures, missing evidence, and deployment thresholds."""
    hard_failures = list(strategy_summary['hard_failures'])
    if candidate.get('failure'):
        hard_failures.append('backend')
    if not comparison.get('comparable'):
        hard_failures.append('deployment_pair')
    evidence_gaps = (list(strategy_summary['unknown_strategies'])
                     + list(strategy_summary['missing_evidence'])
                     + list(strategy_summary['incomplete_evidence']))
    all_gates_passed = all(gates.values())
    # ==========================================
    # TODO 4: Form the deployment status
    # ==========================================
    if hard_failures:
        decision, next_action = 'reject', 'repair_failed_candidate'
    elif evidence_gaps or not all_gates_passed:
        decision, next_action = 'tune', 'collect_evidence_or_adjust_candidate'
    else:
        decision, next_action = 'accept', 'write_deployment_handoff'
    return {'decision': decision, 'next_action': next_action,
            'hard_failures': hard_failures, 'evidence_gaps': evidence_gaps,
            'gates': gates}

```

### Analysis

#### TODO 1: Verify the deployment pairing

- The fixed identity and the workload decide whether two runs belong to the same deployment problem; the actual changes must exactly match the declared set.
- The tests separately change the artifact digest and an undeclared concurrency, proving that similar fields are not enough to form a pairing.

#### TODO 2: Aggregate the specialized evidence

- A missing record means it has not been measured yet, `tune` means the evidence is still incomplete, and `reject` means a hard failure has been confirmed; the three cannot be merged.
- The tests construct complete, missing, and mixed states at the same time, checking that each state enters the correct list.

#### TODO 3: Check the deployment thresholds

- Latency and peak memory use upper bounds, while throughput, success rate, and memory headroom use lower bounds; the quality status and the rollback entry point must explicitly pass.
- The tests push TTFT, throughput, and peak memory out of bounds separately, preventing the metric directions from being reversed.

#### TODO 4: Form the deployment status

- Backend failures, upstream rejections, or incomparable candidates enter `reject` first; candidates with missing evidence or missed thresholds enter `tune`.
- Only when the pairing, the specialized evidence, and all deployment thresholds pass at the same time do the tests allow `accept` to be output.
### Step 5: Single-GPU deployment evidence aggregation and optional fresh re-measurement

The default path directly reuses the registered real vLLM baseline from 66 and automatically reads the specialized evidence from 68, 69, and 70; it does not occupy the GPU again, nor does it splice results from different models or different workloads into one controlled comparison. Only when environment drift needs to be confirmed do you change `RUN_FRESH_BENCHMARK` to `True`, and the notebook automatically starts, measures, and cleans up vLLM with the same frozen workload.

| Completable by default | Optional GPU re-measurement | Output of this page |
|:---|:---|:---|
| Model snapshot, workload, capacity, upstream strategy, and rollback baseline audit | A fresh vLLM run with the same model and the same workload | The evaluation record is always saved; the deployment handoff is saved only when all thresholds pass |

#### 5.1 Minimal configuration

A routine run only needs to decide whether to re-measure freshly and to change `RUN_LABEL` for a formal re-measurement. The model, dtype, request count, generation length, concurrency, warmup, and repeat count are all read from the shared baseline in 66; the specialized evidence uses the stable paths already registered for this round.


```python
# 5.1: The only editable configuration. By default it only performs a read-only summary and does not restart the model.
RUN_FRESH_BENCHMARK = False  # Change to True only after the environment or software stack changes.
RUN_LABEL = 'rtx5070ti_single_gpu_delivery_v1'  # Use a new label for a formal re-measurement and keep the historical results.
SEMANTIC_ID = 'INF-SINGLE-GPU-DEPLOY'
SCHEMA_VERSION = 'inference-deployment-evaluation/v1'
QUALITY_EVIDENCE_PATH = None  # Independent task quality JSON; when it is missing, an evaluation is possible but no accept handoff can be formed.

PROFILE_ID = 'INF-VLLM-011-CU128'
BASELINE_RESULT_PATH = 'benchmarks/results/66_g0_vllm_baseline.json'
RESULT_DIR = 'benchmarks/results/72_single_gpu_deployment'
EVALUATION_PATH = f'{RESULT_DIR}/72_evaluation_{RUN_LABEL}.json'
HANDOFF_PATH = f'{RESULT_DIR}/inference_deployment_handoff_{RUN_LABEL}.json'
UPSTREAM_EVIDENCE_PATHS = {
    'speculative': 'benchmarks/results/68_evidence_record_rtx5070ti_speculative_ngram_smoke_v3.json',
    'prefix_cache': 'benchmarks/results/69_evidence_record_rtx5070ti_prefix_cache_v4.json',
    'scheduler': 'benchmarks/results/70_serving_scheduler/70_evidence_record_rtx5070ti_scheduler_priority_v4.json',
}
LIMITS = {
    'min_success_rate': 1.0,
    'max_ttft_p95_ms': 300.0,
    'max_tpot_p95_ms': 40.0,
    'min_throughput_tokens_per_s': 1.0,
    'max_peak_memory_gib': 11.0,
}

```

#### 5.2 Automatically resolve the shared baseline, model snapshot, and upstream evidence

This cell only reads stable JSON and local caches and does not access the network. A 12 GB graphics card usually shows about 11.4 GiB in the system, so the capacity threshold uses GiB and the real peak directly and no longer wrongly rejects this machine with "at least 12 GiB".


```python
# 5.2: Automatic resolution; do not fill in the revision, digest, memory headroom, or service address.
from pathlib import Path
import json
import torch

from tools.inference_project_runtime import locate_repo_root
from tools.model_runtime import find_cached_snapshot

REPO_ROOT = locate_repo_root()


def read_json(path_value, *, required=False):
    """Read a repository-relative JSON; return None when optional evidence does not exist."""
    if not path_value:
        return None
    path = Path(path_value)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.is_file():
        if required:
            raise FileNotFoundError(f'缺少必需记录：{path}')
        return None
    payload = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(payload, dict):
        raise ValueError(f'记录必须是 JSON object：{path}')
    return payload


baseline_record = read_json(BASELINE_RESULT_PATH, required=True)
baseline_contract = baseline_record.get('baseline_contract') or {}
model_identity = baseline_record.get('model_identity') or {}
model_id = baseline_contract.get('model_id') or baseline_record.get('model')
resolved_revision = model_identity.get('resolved_snapshot')
local_snapshot = find_cached_snapshot(model_id, 'auto') if model_id else None
quality_record = read_json(QUALITY_EVIDENCE_PATH)
upstream_records = {
    name: read_json(path) for name, path in UPSTREAM_EVIDENCE_PATHS.items()
}

workload_path = baseline_contract.get('workload_path')
workload_file = REPO_ROOT / workload_path if workload_path else None
visible_gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
gpu_total_gib = (
    torch.cuda.get_device_properties(0).total_memory / 1024**3
    if visible_gpu_count == 1 else None
)

baseline_metrics = baseline_record.get('metrics') or {}
required_metric_paths = {
    'successful_requests': baseline_metrics.get('successful_requests'),
    'failed_requests': baseline_metrics.get('failed_requests'),
    'ttft_p95_ms': (baseline_metrics.get('ttft_ms') or {}).get('p95'),
    'tpot_p95_ms': (baseline_metrics.get('tpot_ms') or {}).get('p95'),
    'throughput_tokens_per_s': baseline_metrics.get('output_token_throughput_per_s'),
    'peak_memory_mb': baseline_metrics.get('peak_memory_mb'),
}
preflight_issues = []
if baseline_contract.get('schema_version') != 'inference-baseline/v2':
    preflight_issues.append('baseline_contract_invalid')
if not workload_file or not workload_file.is_file():
    preflight_issues.append('workload_missing')
if local_snapshot is None:
    preflight_issues.append('model_snapshot_missing')
elif resolved_revision and local_snapshot.name != resolved_revision:
    preflight_issues.append('model_revision_mismatch')
if any(value is None for value in required_metric_paths.values()):
    preflight_issues.append('baseline_metrics_incomplete')
if baseline_record.get('quality', {}).get('status') != 'passed':
    preflight_issues.append('baseline_operational_quality_failed')

preflight = {
    'status': 'ready' if not preflight_issues else 'blocked',
    'issues': preflight_issues,
    'profile_id': PROFILE_ID,
    'model_id': model_id,
    'resolved_revision': resolved_revision,
    'local_snapshot': str(local_snapshot) if local_snapshot else None,
    'workload_path': workload_path,
    'gpu': {
        'cuda_available': torch.cuda.is_available(),
        'visible_count': visible_gpu_count,
        'total_gib': round(gpu_total_gib, 3) if gpu_total_gib is not None else None,
    },
    'baseline_metrics': required_metric_paths,
}
print(json.dumps(preflight, ensure_ascii=False, indent=2))
if RUN_FRESH_BENCHMARK and preflight_issues:
    raise RuntimeError(f'新鲜复测未通过预检：{preflight_issues}')
if RUN_FRESH_BENCHMARK and visible_gpu_count != 1:
    raise RuntimeError('新鲜复测要求恰好一张可见 NVIDIA GPU')

```

#### 5.3 Automatically form the strategy portfolio boundary

An upstream `accept` only means that the strategy passed the thresholds in its own workload and does not mean it can be spliced directly into the current single-concurrency deployment configuration. Evidence with a different model or workload is kept as a specialized profile; `tune`, `reject`, and missing evidence do not enter the primary candidate.


```python
# 5.3: Extract the upstream decisions and distinguish "eligible", "specialized profile", and "not adopted for now".
def decision_value(record):
    if not isinstance(record, dict):
        return 'missing'
    decision = record.get('decision')
    if isinstance(decision, dict):
        return decision.get('decision') or decision.get('status') or 'not_evaluated'
    return decision or record.get('status') or 'not_evaluated'


def record_model(record):
    config = (record or {}).get('config') or {}
    return config.get('model') or config.get('target_model')


def record_workload(record):
    workload = (record or {}).get('workload') or {}
    return workload.get('source') or workload.get('path')


strategy_portfolio = {}
for name, record in upstream_records.items():
    decision = decision_value(record)
    same_model = record_model(record) == model_id
    source_workload = record_workload(record)
    same_workload = bool(source_workload and Path(source_workload).name == Path(workload_path).name)
    if decision == 'accept' and same_model and same_workload:
        disposition = 'eligible_for_primary_candidate'
    elif decision == 'accept' and same_model:
        disposition = 'retain_as_specialized_profile'
    elif decision == 'reject':
        disposition = 'exclude_rejected'
    else:
        disposition = 'hold_for_more_evidence'
    strategy_portfolio[name] = {
        'decision': decision,
        'same_model': same_model,
        'same_workload': same_workload,
        'source_workload': source_workload,
        'disposition': disposition,
        'source': UPSTREAM_EVIDENCE_PATHS[name],
    }

primary_strategies = sorted(
    name for name, item in strategy_portfolio.items()
    if item['disposition'] == 'eligible_for_primary_candidate'
)
candidate_identity = {
    'group': 'G0_vllm_default',
    'role': 'single_gpu_reference',
    'backend': baseline_contract.get('backend'),
    'model_id': model_id,
    'revision': resolved_revision,
    'dtype': baseline_contract.get('dtype'),
    'workload_path': workload_path,
    'enabled_strategies': primary_strategies,
}
print(json.dumps({
    'candidate': candidate_identity,
    'strategy_portfolio': strategy_portfolio,
}, ensure_ascii=False, indent=2))

```

#### 5.4 Reuse the real baseline or run a fresh re-measurement

By default it directly references the real results from 66. After a fresh re-measurement is enabled, the notebook starts the same vLLM configuration as 66 from the local cache and cleans up the whole service process group in `finally` after the measurement; there is no need to open another terminal or fill in the port manually.


```python
# 5.4: Zero repeated GPU cost by default; when explicitly enabled, automatically start, measure, and clean up the service.
from tools.inference_project_runtime import (
    run_backend_benchmark,
    start_optional_vllm,
    stop_optional_vllm,
)
from tools.project_runtime import save_json_record_once

RESULT_ROOT = REPO_ROOT / RESULT_DIR
RESULT_ROOT.mkdir(parents=True, exist_ok=True)
fresh_raw_result_path = RESULT_ROOT / f'g0_vllm_default_raw_{RUN_LABEL}.json'
fresh_result_path = RESULT_ROOT / f'g0_vllm_default_{RUN_LABEL}.json'

if RUN_FRESH_BENCHMARK:
    collisions = [path for path in (fresh_raw_result_path, fresh_result_path) if path.exists()]
    if collisions:
        raise FileExistsError(f'当前 RUN_LABEL 已有结果，请更换标签：{collisions}')
    server = log_handle = None
    try:
        server, log_handle, port, selected_dtype, model_path = start_optional_vllm(
            model_id=model_id,
            model_source='local',
            cache_dir='auto',
            dtype=baseline_contract['dtype'],
            max_model_len=2048,
            gpu_memory_utilization=0.80,
            enforce_eager=True,
            served_model_name=model_id,
            enable_prefix_caching=False,
            scheduling_policy='fcfs',
            log_path=RESULT_ROOT / f'g0_vllm_default_{RUN_LABEL}.log',
        )
        candidate_result = run_backend_benchmark(
            project='72',
            base_url=f'http://127.0.0.1:{port}',
            model=model_id,
            label='G0_vllm_default',
            output=fresh_raw_result_path,
            workload=workload_path,
            num_prompts=baseline_contract['num_prompts'],
            max_tokens=baseline_contract['max_tokens'],
            concurrency=baseline_contract['concurrency'],
            warmup=baseline_contract['warmup'],
            repeats=baseline_contract['repeats'],
            backend='vllm',
            dtype=selected_dtype,
            batch=baseline_contract['batch'],
            role='single_gpu_reference',
            measure_device_peak_memory=True,
            include_requests=True,
        )
        candidate_result.update({'semantic_id': SEMANTIC_ID, 'run_label': RUN_LABEL, 'run_mode': 'fresh_backend', 'raw_result_path': str(fresh_raw_result_path)})
        candidate_result['deployment_identity'] = candidate_identity
        save_json_record_once(fresh_result_path, candidate_result)
        result_source = str(fresh_result_path.relative_to(REPO_ROOT))
    finally:
        if server is not None:
            stop_optional_vllm(server, log_handle)
else:
    candidate_result = baseline_record
    result_source = BASELINE_RESULT_PATH
    print('复用 66 真实基线；未重复启动 GPU 服务。')

```

#### 5.5 Check the service, capacity, and quality evidence

Complete requests and non-empty output belong to runtime correctness and are not equal to task semantic quality. When an independent quality record is missing, the local results can prove that the service runs and meets the resource thresholds, but the project status must remain `tune`.


```python
# 5.5: Missing values stay None; do not fill "has output" in as passing task quality.
def p95(metrics, key):
    value = (metrics or {}).get(key)
    return value.get('p95') if isinstance(value, dict) else value


def independent_quality_passed(record):
    if not isinstance(record, dict):
        return False
    decision = record.get('decision')
    if isinstance(decision, dict):
        decision = decision.get('decision') or decision.get('status')
    status = record.get('status') or (record.get('quality') or {}).get('status')
    return decision == 'accept' or status in {'passed', 'accept'}


metrics = candidate_result.get('metrics') or {}
successful = metrics.get('successful_requests')
failed = metrics.get('failed_requests')
total = successful + failed if isinstance(successful, int) and isinstance(failed, int) else None
success_rate = successful / total if total else None
peak_memory_mb = metrics.get('peak_memory_mb')
peak_memory_gib = peak_memory_mb / 1024 if isinstance(peak_memory_mb, (int, float)) else None
observed = {
    'success_rate': success_rate,
    'ttft_p95_ms': p95(metrics, 'ttft_ms'),
    'tpot_p95_ms': p95(metrics, 'tpot_ms'),
    'throughput_tokens_per_s': metrics.get('output_token_throughput_per_s'),
    'peak_memory_gib': peak_memory_gib,
    'headroom_to_limit_gib': (
        LIMITS['max_peak_memory_gib'] - peak_memory_gib
        if peak_memory_gib is not None else None
    ),
}
operational_quality_ok = (
    success_rate == 1.0
    and baseline_record.get('quality', {}).get('status') == 'passed'
)
service_gates = {
    'success_rate': success_rate is not None and success_rate >= LIMITS['min_success_rate'],
    'ttft_p95': observed['ttft_p95_ms'] is not None
    and observed['ttft_p95_ms'] <= LIMITS['max_ttft_p95_ms'],
    'tpot_p95': observed['tpot_p95_ms'] is not None
    and observed['tpot_p95_ms'] <= LIMITS['max_tpot_p95_ms'],
    'throughput': observed['throughput_tokens_per_s'] is not None
    and observed['throughput_tokens_per_s'] >= LIMITS['min_throughput_tokens_per_s'],
    'peak_memory': peak_memory_gib is not None
    and peak_memory_gib <= LIMITS['max_peak_memory_gib'],
    'operational_quality': operational_quality_ok,
    'independent_task_quality': independent_quality_passed(quality_record),
}
print(json.dumps({'observed': observed, 'gates': service_gates}, ensure_ascii=False, indent=2))

```

#### 5.6 Save the evaluation record; generate the handoff only when all thresholds pass

The evaluation record is always saved, which makes it easy to distinguish "service verified" from "independent quality still missing". `inference-deployment-handoff/v1` is generated only when all thresholds pass, preventing downstream integrated projects from misusing an unfinished candidate.


```python
# 5.6: Save the stage evaluation; only accept produces a stable handoff for Part 05 to consume.
from tools.project_runtime import save_json_record_once
hard_failures = list(preflight_issues)
if candidate_result.get('status') == 'failed' or candidate_result.get('failure'):
    hard_failures.append('backend_failure')
failed_gates = [name for name, passed in service_gates.items() if not passed]

if hard_failures:
    project_decision = 'reject'
    next_action = 'repair_baseline_or_backend_failure'
elif failed_gates:
    project_decision = 'tune'
    next_action = (
        'provide_independent_task_quality_evidence'
        if failed_gates == ['independent_task_quality']
        else 'repair_failed_service_or_quality_gates'
    )
else:
    project_decision = 'accept'
    next_action = 'handoff_to_integrated_delivery'

candidate_record = {
    **candidate_identity,
    'result_source': result_source,
    'observed': observed,
    'gates': service_gates,
    'decision': project_decision,
    'handoff_status': (
        'ready_for_integrated_evaluation'
        if project_decision == 'accept' else 'not_ready'
    ),
}
evaluation = {
    'schema_version': SCHEMA_VERSION,
    'semantic_id': SEMANTIC_ID,
    'run_label': RUN_LABEL,
    'run_mode': 'fresh_backend' if RUN_FRESH_BENCHMARK else 'read_only',
    'profile_id': PROFILE_ID,
    'workload': {
        'path': workload_path,
        'num_prompts': baseline_contract.get('num_prompts'),
        'max_tokens': baseline_contract.get('max_tokens'),
        'batch': baseline_contract.get('batch'),
        'concurrency': baseline_contract.get('concurrency'),
        'warmup': baseline_contract.get('warmup'),
        'repeats': baseline_contract.get('repeats'),
    },
    'candidate_records': [candidate_record],
    'strategy_portfolio': strategy_portfolio,
    'quality_evidence': QUALITY_EVIDENCE_PATH,
    'decision': {
        'decision': project_decision,
        'reason': next_action,
        'hard_failures': hard_failures,
        'failed_gates': failed_gates,
    },
    'rollback': {
        'ready': preflight['status'] == 'ready',
        'baseline_result': BASELINE_RESULT_PATH,
        'model_revision': resolved_revision,
    },
    'evidence_level': (
        'reused_real_backend_with_deployment_audit'
        if not RUN_FRESH_BENCHMARK else 'fresh_real_backend_deployment_audit'
    ),
}
evaluation_path = REPO_ROOT / EVALUATION_PATH
save_json_record_once(evaluation_path, evaluation)

saved = {'evaluation': str(evaluation_path), 'handoff': None}
if project_decision == 'accept':
    handoff = {
        'schema_version': 'inference-deployment-handoff/v1',
        'semantic_id': SEMANTIC_ID,
        'run_label': RUN_LABEL,
        'run_mode': evaluation['run_mode'],
        'workload': evaluation['workload'],
        'candidate_records': [candidate_record],
        'decision': 'accept',
        'rollback': evaluation['rollback'],
        'strategy_portfolio': strategy_portfolio,
        'quality_evidence': QUALITY_EVIDENCE_PATH,
    }
    handoff_path = REPO_ROOT / HANDOFF_PATH
    save_json_record_once(handoff_path, handoff)
    saved['handoff'] = str(handoff_path)

print(json.dumps({
    'decision': evaluation['decision'],
    'saved': saved,
}, ensure_ascii=False, indent=2))

```

## Related Reading

- [Part 05 · Inference Service Delivery Project](../05_Integrated_Projects_and_Decisions/01_Inference_Service_Integrated_Project.md)
- [81. Distributed Inference Project](./81_Distributed_Inference_Project.md)
- [vLLM Official Documentation](https://docs.vllm.ai/)
- [SGLang Official Documentation](https://docs.sglang.ai/)