# 68. Speculative Decoding Benchmark | 投机解码机制选型基准

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `inference optimization`, `speculative decoding`, `mechanism selection` | **Audience:** learners who understand speculative verification and need to compare backend options

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/68_Speculative_Decoding_Benchmark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

The same speculative strategy may reduce generation time on repetitive text while losing out on ordinary question answering; some methods also depend on a specific model architecture or paired draft weights. Selection first has to confirm that a candidate can run, then answer whether it is faster than the same target model generating alone and whether the output meets requirements.

This project fixes the target model, prompt set, generation parameters, and hardware, and checks candidate capability, real execution, quality, and performance separately. The result is an adoptable candidate or a clear failure reason, for the deployment combination to continue comparing.

**Keywords:** candidate family, asset compatibility, paired benchmark, acceptance statistics, adoption decision

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** use [BASE-CPU](../guide.md#base-cpu) to verify candidate admission, pairing, and decisions.
- **GPU experiments:** use the [speculative candidate selection environment](../topic_discussion/inference_optimization/quickstart.md#inf-vllm-spec025-quickstart); see 5.1 for the profiles used by historical reproductions and new candidates.

## Prerequisite Reading

First understand continuous acceptance and rejection correction, then become familiar with how to fix requests and the measurement basis.

- [Speculative Decoding](./23_Speculative_Decoding.md): acceptance probability, rejection correction, and appended tokens.
- [Inference Performance Comparison](./66_Inference_Performance_Comparison.md): latency, throughput, and output checks under the same request set.

## Step 1: From candidate sources to a paired comparison under the same target

A candidate generator (proposer) proposes possible subsequent tokens, the target model (target) performs verification, and the execution backend (backend) determines which implementations can run. The first difference among families is where candidates come from: retrieving existing fragments, using a prediction layer built into the model, or loading draft weights paired with the target model. They share the outer loop of "propose → verify → commit", but the verification protocol must still match the specific candidate structure.

When comparing, record the fixed versions (snapshots) of the target and draft weights, the candidate length, and the input set (workload). For example, only by pairing repetitive text and ordinary question answering separately can you know which kind of input the retrieval candidate's benefit comes from; the same switch name cannot replace these identities and conditions. G0 denotes the target-only baseline, and G1–G5 correspond in order to the five candidate types in the table below.

| Family | Candidate source | Required model assets | Main checks |
| --- | --- | --- | --- |
| N-gram | Repeated fragments in the prompt or historical output | No additional draft weights required | Whether repeated input can cover retrieval and verification costs |
| Native multi-token prediction (MTP) | Prediction layer inside the target model | Weight file containing the corresponding structure | Whether the model actually has the prediction layer and the backend supports execution |
| EAGLE | Target model hidden representations and a feature drafter | EAGLE weights matching the target version | Whether the feature interface, vocabulary, and weight identity match |
| DFlash | Block diffusion drafter | Matching draft weights | Whether block candidates can pass backend verification |
| DSpark | Parallel backbone with lightweight sequential and confidence modules | Matching draft weights | Whether intra-block dependencies and candidate length control are enabled |

![Speculative candidates enter the deployment combination after admission, paired comparison, and decision](../public/02_PyTorch_Algorithms/68_speculative_benchmark_flow.svg)

## Step 2: Capability and asset checks determine which candidates can start

The existence of a general speculative interface does not mean the backend supports every candidate family. Model structure or draft assets, tokenizer compatibility, and memory conditions must also be checked. Passing static checks only permits an attempt to start; after startup, requests and native statistics are still needed to confirm that the candidate path has not silently fallen back. The figure below collects time to first token (TTFT), time per output token estimate (TPOT), throughput, and memory at the same time; both baseline and candidate must be checked for path, output, and resources.

| Run state | Basis for determination | Next step |
| --- | --- | --- |
| Runnable (runnable) | Current static conditions pass | Start the service and check the actual path |
| Not enabled (skipped) | The current plan disables the candidate | Keep the reason for disabling and do not compare performance |
| Unsupported (unsupported) | The current backend or version lacks the required method | Recheck after choosing a supported implementation |
| Missing assets (asset_missing) | Missing target-native structure or matching draft weights | Prepare the assets and check again |
| Incompatible (incompatible) | Model, vocabulary, or interface cannot be paired | Switch to a matching combination |
| Capacity blocked (capacity_blocked) | The known capacity estimate exceeds the device budget | Reduce the configuration or change the device |
| Execution failed (failed) | Startup or a real request reports an error | Check the logs and do not fill in performance results |

![Runnable candidates start in sequence, then path, output, performance, and resource evidence is collected](../public/02_PyTorch_Algorithms/68_speculative_gpu_flow.svg)

## Step 3: Turn run results into adoption, further measurement, or rejection

Running successfully, evidence being comparable, and the candidate being worth adopting are three different judgments. Two paths with the same target, same requests, and same sampling configuration first check the output and real speculative activity, then compare TTFT, end-to-end latency (E2E), output throughput, and peak memory. The historical TPOT field divides the duration from the first token to request completion by the number of output token intervals, including streaming finalization, and cannot be treated as the interval between adjacent content arrivals. P95 is the 95th percentile among samples; the acceptance rate comes from native backend statistics and is used only to explain cost, not to prove speedup on its own.

Deterministic generation checks output per request; stochastic generation additionally requires distribution and task-quality evidence, and different execution paths cannot be required to match token by token under the same seed. If a candidate can only be paired with another target model, build a separate baseline for that target and interpret only the ratios within each group, without mixing raw latencies.

| Evidence and conditions | Decision | How the current candidate is handled |
| --- | --- | --- |
| Not run, missing a complete pair, or different fixed conditions | Not evaluated (not_evaluated) | Keep the reason and judge again after completing the pair |
| The pair ran, but key metrics or speculative path evidence are incomplete | Further measurement (tune) | Do not promote to adoption; collect the missing evidence |
| Comparison conditions are complete, but output quality fails | Reject (reject) | Save the failure evidence and retest separately after locating the difference |
| Quality passes, but throughput, tail latency, or capacity gates are not all met | Adjust (tune) | Retest after adjusting the candidate, budget, or load |
| Quality, path, performance, and capacity all pass in the same scenario | Adopt (accept) | Hand only that scenario's candidate and evidence to the deployment comparison |

## Step 4: Implement candidate admission, pairing, and adoption decisions

The exercise provides a candidate family table, simulated run records, and adoption thresholds. You will complete family classification, static admission, paired evidence, and adoption decisions; tests use unsupported, quality failure, missing metrics, and threshold boundaries to distinguish each path. These records are for CPU rule verification, not real backend measurement.

| Task and purpose | Known conditions | Completion criteria | Test verification |
| --- | --- | --- | --- |
| TODO 1 · Classify candidate families | Family names and the asset dependency table | Recognize aliases and reject unknown families without modifying the original table | The built-in assets of MTP and an unknown family |
| TODO 2 · Decide whether a candidate can start | Backend support, asset, compatibility, and capacity facts | Return the first blocking reason in order | A single failure, a disabled candidate, and multiple simultaneous failures |
| TODO 3 · Check pairing under the same target | Baseline, candidate, fixed conditions, and metrics | First distinguish incomplete, incomparable, and missing evidence, then compute ratios | Different targets, path fallback, missing metrics, and a valid pair |
| TODO 4 · Form the adoption decision | Paired evidence and each threshold | Quality takes priority; throughput uses a lower bound; latency and capacity use upper bounds | Quality rejection, missing evidence for further measurement, threshold equality, and a single item failing |


```python
from collections import Counter
from typing import Any, Dict, Iterable, Mapping

```


```python
PROPOSER_FAMILIES = {
    'ngram': {'asset_kind': 'none', 'dependency': 'retrieval', 'telemetry': ('proposed_tokens', 'accepted_tokens')},
    'mtp': {'asset_kind': 'target_native', 'dependency': 'model_native', 'telemetry': ('proposed_tokens', 'accepted_tokens')},
    'eagle': {'asset_kind': 'paired_checkpoint', 'dependency': 'feature_autoregressive', 'telemetry': ('proposed_tokens', 'accepted_tokens')},
    'dflash': {'asset_kind': 'paired_checkpoint', 'dependency': 'parallel_block', 'telemetry': ('proposed_tokens', 'accepted_tokens')},
    'dspark': {'asset_kind': 'paired_checkpoint', 'dependency': 'semi_autoregressive', 'telemetry': ('proposed_tokens', 'accepted_tokens', 'verified_tokens')},
}


def classify_speculative_strategy(family: str) -> Dict[str, Any]:
    '''Return the asset, dependency, and telemetry contract of the proposer family.'''
    # TODO 1: Normalize family, reject unknown families, and return a copy that cannot modify the original table.
    raise NotImplementedError('TODO 1：请分类 proposer 家族')


def admit_speculative_candidate(candidate: Mapping[str, Any]) -> Dict[str, Any]:
    '''Form the admission state in the order of enabled, backend, assets, compatibility, and capacity.'''
    # TODO 2: The status may only come from skipped / unsupported / asset_missing /
    # incompatible / capacity_blocked / runnable, and preserve the specific reason.
    raise NotImplementedError('TODO 2：请形成候选准入状态')


def build_speculative_pair_evidence(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> Dict[str, Any]:
    '''Check pairing under the same target and compute the end-to-end change.'''
    # TODO 3: Record incomplete runs, inconsistent fixed fields, ineffective paths, and missing key metrics separately.
    raise NotImplementedError('TODO 3：请建立投机配对证据')


def decide_speculative_candidate(
    evidence: Mapping[str, Any], thresholds: Mapping[str, float]
) -> Dict[str, str]:
    '''Form the adoption decision according to comparability, quality, benefit, tail latency, and capacity.'''
    # TODO 4: Return not_evaluated for incomplete or incomparable evidence; reject for quality failure;
    # tune when net benefit or part of the gates fails; accept only when everything passes.
    raise NotImplementedError('TODO 4：请形成候选决策')

```

## Test

Check the candidate category, the first admission failure, fixed condition matching, and the direction of the quality and performance thresholds separately.

```python
def _candidate(**updates):
    base = {
        'enabled': True, 'family': 'ngram', 'backend_supported': True,
        'asset_ready': True, 'compatible': True,
        'estimated_memory_gb': 6.0, 'memory_limit_gb': 10.5,
    }
    return {**base, **updates}


def _run(role, **updates):
    base = {
        'run_status': 'completed', 'role': role,
        'target_snapshot': 'target-rev-a', 'workload_key': 'general-c1',
        'sampling_key': 't0-max128', 'execution_path': 'target_only' if role == 'baseline' else 'speculative',
        'throughput_tokens_per_s': 100.0, 'ttft_p95_ms': 50.0,
        'e2e_p95_ms': 900.0, 'peak_memory_mb': 6000.0,
        'quality_ok': True,
        'mechanism_active': True if role == 'candidate' else None,
    }
    return {**base, **updates}


def test_family_classification():
    """Family names map to the correct asset kind, and unknown families fail explicitly."""
    assert classify_speculative_strategy('N-Gram')['asset_kind'] == 'none'
    assert classify_speculative_strategy('MTP')['asset_kind'] == 'target_native'
    assert classify_speculative_strategy('DSpark')['dependency'] == 'semi_autoregressive'
    try:
        classify_speculative_strategy('unknown')
    except ValueError:
        pass
    else:
        raise AssertionError('未知 proposer 家族必须被拒绝')


def test_admission_states():
    """Both single failures and multiple failures preserve the established check order."""
    assert admit_speculative_candidate(_candidate())['run_status'] == 'runnable'
    assert admit_speculative_candidate(_candidate(backend_supported=False))['run_status'] == 'unsupported'
    assert admit_speculative_candidate(_candidate(asset_ready=False))['run_status'] == 'asset_missing'
    assert admit_speculative_candidate(_candidate(compatible=False))['run_status'] == 'incompatible'
    assert admit_speculative_candidate(_candidate(estimated_memory_gb=12.0))['run_status'] == 'capacity_blocked'
    assert admit_speculative_candidate(_candidate(enabled=False))['run_status'] == 'skipped'
    assert admit_speculative_candidate(_candidate(backend_supported=False, asset_ready=False))['run_status'] == 'unsupported'


def test_pair_evidence_and_decision():
    """The benefit of a valid pair must not override a quality failure or a missing complete run."""
    baseline = _run('baseline')
    candidate = _run(
        'candidate', throughput_tokens_per_s=125.0, ttft_p95_ms=52.0,
        e2e_p95_ms=850.0, peak_memory_mb=7000.0,
    )
    evidence = build_speculative_pair_evidence(baseline, candidate)
    assert evidence['evidence_status'] == 'comparable'
    assert round(evidence['throughput_speedup'], 2) == 1.25
    thresholds = {
        'min_throughput_speedup': 1.10,
        'max_ttft_regression_ratio': 1.10,
        'max_e2e_p95_regression_ratio': 1.05,
        'max_peak_memory_mb': 10500.0,
    }
    assert decide_speculative_candidate(evidence, thresholds)['decision'] == 'accept'
    failed_quality = build_speculative_pair_evidence(baseline, {**candidate, 'quality_ok': False})
    assert decide_speculative_candidate(failed_quality, thresholds)['decision'] == 'reject'
    unsupported = build_speculative_pair_evidence(baseline, {**candidate, 'run_status': 'unsupported'})
    assert decide_speculative_candidate(unsupported, thresholds)['decision'] == 'not_evaluated'


def test_pair_boundaries_and_missing_evidence():
    """Fixed conditions, the actual path, and key metrics each constrain the pair."""
    baseline, candidate = _run('baseline'), _run('candidate')
    for key in ('target_snapshot', 'workload_key', 'sampling_key'):
        evidence = build_speculative_pair_evidence(baseline, {**candidate, key: 'different'})
        assert evidence['evidence_status'] == 'incomparable'
    for update in ({'execution_path': 'target_only'}, {'mechanism_active': False}, {'ttft_p95_ms': None}):
        evidence = build_speculative_pair_evidence(baseline, {**candidate, **update})
        assert evidence['evidence_status'] == 'incomplete'


def test_adoption_threshold_directions():
    """Exact thresholds can pass, and any single item out of bounds cannot be accepted."""
    thresholds = {'min_throughput_speedup': 1.1, 'max_ttft_regression_ratio': 1.1,
                  'max_e2e_p95_regression_ratio': 1.05, 'max_peak_memory_mb': 10500.0}
    evidence = {'evidence_status': 'comparable', 'quality_ok': True, 'mechanism_active': True,
                'throughput_speedup': 1.1, 'ttft_ratio': 1.1, 'e2e_p95_ratio': 1.05,
                'candidate_peak_memory_mb': 10500.0}
    assert decide_speculative_candidate(evidence, thresholds)['decision'] == 'accept'
    for key, value in (('throughput_speedup', 1.09), ('ttft_ratio', 1.11),
                       ('e2e_p95_ratio', 1.06), ('candidate_peak_memory_mb', 10501.0)):
        assert decide_speculative_candidate({**evidence, key: value}, thresholds)['decision'] == 'tune'
    assert decide_speculative_candidate({'evidence_status': 'incomplete'}, thresholds)['decision'] == 'tune'


def test_speculative_selection_template():
    """CPU contract tests for candidate admission, comparison, and decision."""
    test_family_classification()
    test_admission_states()
    test_pair_evidence_and_decision()
    test_pair_boundaries_and_missing_evidence()
    test_adoption_threshold_directions()
    print('测试通过：proposer 分类、准入状态、配对证据和采用决策均符合契约。')


try:
    test_speculative_selection_template()
except NotImplementedError:
    print('请先完成 TODO 部分的代码！')
    raise

```

---

🛑 **STOP HERE**

Complete the exercise and run the tests first, then expand the reference code.

<br><br><br><br><br><br><br><br><br><br>
## Reference Code and Explanation

### Code


```python
PROPOSER_FAMILIES = {
    'ngram': {'asset_kind': 'none', 'dependency': 'retrieval', 'telemetry': ('proposed_tokens', 'accepted_tokens')},
    'mtp': {'asset_kind': 'target_native', 'dependency': 'model_native', 'telemetry': ('proposed_tokens', 'accepted_tokens')},
    'eagle': {'asset_kind': 'paired_checkpoint', 'dependency': 'feature_autoregressive', 'telemetry': ('proposed_tokens', 'accepted_tokens')},
    'dflash': {'asset_kind': 'paired_checkpoint', 'dependency': 'parallel_block', 'telemetry': ('proposed_tokens', 'accepted_tokens')},
    'dspark': {'asset_kind': 'paired_checkpoint', 'dependency': 'semi_autoregressive', 'telemetry': ('proposed_tokens', 'accepted_tokens', 'verified_tokens')},
}


def _normalize_family(family):
    return str(family).strip().lower().replace('-', '').replace('_', '')


def classify_speculative_strategy(family: str) -> Dict[str, Any]:
    aliases = {'ngram': 'ngram', 'mtp': 'mtp', 'eagle': 'eagle', 'eagle3': 'eagle',
               'dflash': 'dflash', 'dspark': 'dspark'}
    normalized = _normalize_family(family)
    if normalized not in aliases:
        raise ValueError(f'未知 speculative family：{family}')
    canonical = aliases[normalized]
    return {'family': canonical, **PROPOSER_FAMILIES[canonical]}


def admit_speculative_candidate(candidate: Mapping[str, Any]) -> Dict[str, Any]:
    if not candidate.get('enabled', False):
        return {'run_status': 'skipped', 'reason': 'candidate_disabled'}
    if not candidate.get('backend_supported', False):
        return {'run_status': 'unsupported', 'reason': 'backend_method_unavailable'}
    if not candidate.get('asset_ready', False):
        return {'run_status': 'asset_missing', 'reason': 'required_model_asset_unavailable'}
    if not candidate.get('compatible', False):
        return {'run_status': 'incompatible', 'reason': 'target_proposer_contract_failed'}
    estimated = candidate.get('estimated_memory_gb')
    limit = candidate.get('memory_limit_gb')
    if estimated is not None and limit is not None and estimated > limit:
        return {'run_status': 'capacity_blocked', 'reason': 'estimated_memory_exceeds_limit'}
    return {'run_status': 'runnable', 'reason': 'static_admission_passed'}


def build_speculative_pair_evidence(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> Dict[str, Any]:
    completed = baseline.get('run_status') == candidate.get('run_status') == 'completed'
    if not completed:
        return {
            'evidence_status': 'not_evaluated',
            'missing_evidence': ['completed_pair'],
            'candidate_run_status': str(candidate.get('run_status', 'unknown')),
        }
    fixed_fields = ('target_snapshot', 'workload_key', 'sampling_key')
    mismatches = [name for name in fixed_fields if baseline.get(name) != candidate.get(name)]
    required = ('throughput_tokens_per_s', 'ttft_p95_ms', 'e2e_p95_ms', 'peak_memory_mb', 'quality_ok')
    missing = [name for name in required if candidate.get(name) is None or baseline.get(name) is None]
    path_ok = baseline.get('execution_path') == 'target_only' and candidate.get('execution_path') == 'speculative'
    if not path_ok:
        missing.append('speculative_execution_path')
    if candidate.get('mechanism_active') is not True:
        missing.append('observed_speculative_proposals')
    if mismatches:
        return {'evidence_status': 'incomparable', 'mismatches': mismatches, 'missing_evidence': missing}
    if missing:
        return {'evidence_status': 'incomplete', 'mismatches': [], 'missing_evidence': missing}
    throughput_speedup = candidate['throughput_tokens_per_s'] / baseline['throughput_tokens_per_s']
    return {
        'evidence_status': 'comparable', 'mismatches': [], 'missing_evidence': [],
        'throughput_speedup': throughput_speedup,
        'ttft_ratio': candidate['ttft_p95_ms'] / baseline['ttft_p95_ms'],
        'e2e_p95_ratio': candidate['e2e_p95_ms'] / baseline['e2e_p95_ms'],
        'candidate_peak_memory_mb': candidate['peak_memory_mb'],
        'quality_ok': bool(candidate['quality_ok']),
        'mechanism_active': True,
    }


def decide_speculative_candidate(
    evidence: Mapping[str, Any], thresholds: Mapping[str, float]
) -> Dict[str, str]:
    status = evidence.get('evidence_status')
    if status not in ('comparable', 'incomplete'):
        return {'decision': 'not_evaluated', 'reason': f'evidence_{status}'}
    if status == 'incomplete':
        return {'decision': 'tune', 'reason': 'collect_missing_evidence'}
    if not evidence.get('quality_ok', False):
        return {'decision': 'reject', 'reason': 'quality_gate_failed'}
    gates = {
        'throughput': evidence['throughput_speedup'] >= thresholds['min_throughput_speedup'],
        'ttft': evidence['ttft_ratio'] <= thresholds['max_ttft_regression_ratio'],
        'e2e_p95': evidence['e2e_p95_ratio'] <= thresholds['max_e2e_p95_regression_ratio'],
        'memory': evidence['candidate_peak_memory_mb'] <= thresholds['max_peak_memory_mb'],
    }
    if all(gates.values()):
        return {'decision': 'accept', 'reason': 'quality_and_net_benefit_passed'}
    return {'decision': 'tune', 'reason': 'one_or_more_performance_gates_failed'}

```

### Explanation

#### TODO 1: Distinguish asset requirements across candidate families

- MTP depends on structure built into the target model, while EAGLE and others depend on matching weights; after normalizing the name, return a copy of the family information.
- The family tests separately check retrieval, built-in, and intra-block-dependency candidates, and reject unknown names, avoiding conflating different asset requirements into one class.

#### TODO 2: Preserve the first blocking reason

- Check whether the candidate is enabled first, then judge in the order of backend, assets, compatibility, and capacity; a statically runnable state is not a performance decision.
- The tests break conditions one at a time, then break the backend and assets at the same time, checking that backend unsupported is returned first rather than losing the failure reason.

#### TODO 3: Compute ratios under the same comparison conditions

- The target version, request set, and sampling configuration must be identical, and both paths must have completed with real speculative activity in the candidate; only then does the ratio have a corresponding comparison object.
- The pairing tests separately change fixed conditions, remove metrics, and simulate path fallback; only a successful pair computes the throughput speedup and latency ratios.

#### TODO 4: Jointly judge quality and resource performance

- The throughput speedup must reach its lower bound, and the latency ratio and peak memory must not exceed their upper bounds; a quality failure cannot be offset by better performance.
- The tests cover exact thresholds, a single gate failing, quality failure, and missing evidence, confirming that the acceptance rate does not participate in the adoption condition.

## Step 5 (Optional): GPU and backend experiments — multi-proposer admission and pairing

| CPU verified | Supplemented by the real environment | Output of this page |
|:---|:---|:---|
| Proposer classification, state machine, and pairing rules | Backend method, model assets, real execution path, end-to-end and resource metrics | G0–G5 status JSON, executed raw JSON, logs, and manifest |

The experiment is divided into two tracks: under the same target, absolute metrics can be compared directly; if a proposer can only work with another target, a separate target-only baseline must be built, comparing only in-group speedup and not raw latency across groups.

### 5.1 Environment, candidates, and fixed workload

The historical baseline uses [INF-VLLM-011-CU128](../topic_discussion/inference_optimization/quickstart.md#inf-vllm-quickstart), and new candidate selection uses the separate [INF-VLLM-SPEC025](../topic_discussion/inference_optimization/quickstart.md#inf-vllm-spec025-quickstart). Environment installation and driver requirements are maintained by Quickstart; see the [experiment asset table](../topic_discussion/inference_optimization/experiment_assets.md) for current evidence. Each result keeps the actual runtime version, and new environment information must not be written back into historical records.

Real execution is disabled by default; retesting requires a unique label. The candidate plan includes N-gram, which needs no additional weights, and extensions that depend on the model structure or draft assets; when assets or capabilities are missing, preserve the status without starting a service.


```python
# 5.1: During the experiment, modify only the two user inputs below; the remaining fields are the frozen comparison contract.
RUN_REAL_EXPERIMENT = False  # False performs preflight only; True allows 5.4 to start a real service.
RUN_LABEL = 'replace_with_unique_label'  # Use a new label for a formal retest; do not reuse v3, v4, or v5.
SEMANTIC_ID = 'INF-SPECULATIVE-BENCH'
RESULT_SCHEMA = 'inference-benchmark/v1'

# Environment identity: keep the current reproduction environment; upgrade experiments use a Profile already registered in the repository and do not overwrite in place.
VLLM_ENV = 'llm_vllm_cu128'
PROFILE_ID = 'INF-VLLM-011-CU128'
UPGRADE_ENV = 'llm_vllm_spec025_cu129'
UPGRADE_PROFILE_ID = 'INF-VLLM-SPEC025'
UPGRADE_VLLM_VERSION = '0.25.1+cu129'
OPTIONAL_RETEST_PROFILE_ID = 'INF-VLLM-MTP'  # vLLM 0.31, for later retesting only.
UPGRADE_MIN_DRIVER = '575.57'  # Minimum driver for the CUDA 12.9 Profile; preflight still has to be completed before creating the environment.
HARDWARE_PROFILE = 'H0_12GB_5070Ti_Laptop'
BACKEND = 'vllm'

# Fixed target and runtime parameters.
TARGET_MODEL_ID = 'Qwen/Qwen2.5-1.5B-Instruct'
MODEL_SOURCE = 'auto'  # auto / local / huggingface / modelscope.
MODEL_CACHE = 'auto'  # Automatically reuse the repository cache, HF_HUB_CACHE, or ~/.cache/huggingface/hub.
DTYPE = 'bfloat16'
MAX_MODEL_LEN = 2048
GPU_MEMORY_UTILIZATION = 0.80
ENFORCE_EAGER = True

# Two workload types: general checks general generation, and repetition exposes the applicable boundary of N-gram.
WORKLOADS = {
    'general': 'benchmarks/workloads/speculative_general.jsonl',
    'repetition': 'benchmarks/workloads/speculative_repetition.jsonl',
}
CONCURRENCY_LEVELS = [1]  # The first smoke round fixes single concurrency; after it passes, establish a separate full label.
NUM_PROMPTS = 8  # One-to-one with the 8 lines of each frozen workload; request_id is not cycled.
WARMUP = 2
REPEATS = 1
MAX_TOKENS = 64
TEMPERATURE = 0.0
REQUEST_TIMEOUT_S = 180.0
COMMON_SPECULATIVE_TOKENS = 5

# Candidate configuration: asset=None means no external weights or not yet provided; method=None lets newer vLLM identify automatically from model assets.
STRATEGIES = {
    'g0_target_only': {'enabled': True, 'family': 'baseline', 'method': None, 'asset': None},
    'g1_ngram': {
        'enabled': True, 'family': 'ngram', 'method': 'ngram', 'asset': None,
        'options': {'prompt_lookup_min': 3, 'prompt_lookup_max': 5},
    },
    'g2_mtp': {'enabled': True, 'family': 'mtp', 'method': 'mtp', 'asset': None},
    'g3_eagle': {'enabled': True, 'family': 'eagle', 'method': 'eagle3', 'asset': None},
    'g4_dflash': {'enabled': True, 'family': 'dflash', 'method': None, 'asset': None, 'min_vllm': '0.25.1'},
    'g5_dspark': {'enabled': True, 'family': 'dspark', 'method': None, 'asset': None, 'min_vllm': '0.25.1'},
}

# Adoption thresholds. The acceptance rate is a diagnostic item, not an independent adoption threshold.
MIN_THROUGHPUT_SPEEDUP = 1.10
MAX_TTFT_REGRESSION_RATIO = 1.10
MAX_E2E_P95_REGRESSION_RATIO = 1.05
MAX_PEAK_MEMORY_MB = 10500.0
REQUIRE_EXACT_MATCH_AT_T0 = True

# Derived paths: do not hardcode result file names one by one.
RESULT_DIR = 'benchmarks/results'
MANIFEST_PATH = f'{RESULT_DIR}/68_manifest_{RUN_LABEL}.json'

```

### 5.2 Environment and input preflight

Read-only checks of the repository, Kernel, CUDA, vLLM, workload, and cache directory; do not download models or start services. This displays both the current experiment environment and the recommended upgrade environment; actual results are determined by the current Kernel and the resolved vLLM executable.


```python
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from tools.backend_runtime import probe_vllm_speculative_support, resolve_vllm_command
from tools.model_runtime import find_cached_snapshot, model_cache_candidates
from tools.inference_project_runtime import (
    admit_speculative_candidate, build_speculative_pair_evidence,
    decide_speculative_candidate, locate_repo_root, runtime_snapshot,
)

repo_root = locate_repo_root()
result_dir = repo_root / RESULT_DIR
result_dir.mkdir(parents=True, exist_ok=True)
workload_paths = {name: repo_root / path for name, path in WORKLOADS.items()}
missing_workloads = [str(path) for path in workload_paths.values() if not path.is_file()]
if missing_workloads:
    raise FileNotFoundError(f'缺少 speculative workload：{missing_workloads}')
if set(STRATEGIES) != {'g0_target_only', 'g1_ngram', 'g2_mtp', 'g3_eagle', 'g4_dflash', 'g5_dspark'}:
    raise ValueError('68 必须保留 G0–G5 的固定候选身份')
if TEMPERATURE != 0.0 and REQUIRE_EXACT_MATCH_AT_T0:
    raise ValueError('逐请求精确输出核对仅适用于 TEMPERATURE=0')

vllm_command = resolve_vllm_command(environment=VLLM_ENV)
capability = probe_vllm_speculative_support(environment=VLLM_ENV)
try:
    driver_version = subprocess.run(
        ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
        capture_output=True, text=True, check=True, timeout=5,
    ).stdout.strip().splitlines()[0]
except (OSError, IndexError, subprocess.SubprocessError):
    driver_version = None
try:
    import torch
    gpu_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if gpu_available else None
    gpu_total_gb = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2) if gpu_available else 0.0
except ImportError:
    torch = None
    gpu_available = False
    gpu_name = None
    gpu_total_gb = 0.0

target_snapshot_preflight = find_cached_snapshot(TARGET_MODEL_ID, MODEL_CACHE)
result_collisions = sorted(path.name for path in result_dir.glob(f'68_*{RUN_LABEL}*'))
audit_errors = []
if not re.fullmatch(r'[A-Za-z0-9._-]+', RUN_LABEL):
    audit_errors.append('RUN_LABEL 只能包含字母、数字、点、下划线和连字符')
if not 0 < GPU_MEMORY_UTILIZATION < 1:
    audit_errors.append('GPU_MEMORY_UTILIZATION 必须位于 (0, 1)')
if any(value <= 0 for value in (*CONCURRENCY_LEVELS, NUM_PROMPTS, REPEATS, MAX_TOKENS, COMMON_SPECULATIVE_TOKENS)) or WARMUP < 0:
    audit_errors.append('并发、请求数、重复次数、生成长度和 proposal length 必须为正；预热不能为负')
ngram_options = STRATEGIES['g1_ngram'].get('options', {})
if not 1 <= ngram_options.get('prompt_lookup_min', 0) <= ngram_options.get('prompt_lookup_max', 0):
    audit_errors.append('N-gram prompt_lookup_min/max 配置无效')
if RUN_REAL_EXPERIMENT and target_snapshot_preflight is None:
    audit_errors.append(f'未在自动缓存路径中找到 target：{TARGET_MODEL_ID}')
if RUN_REAL_EXPERIMENT and not gpu_available:
    audit_errors.append('当前 Kernel 无法访问 CUDA GPU')
if RUN_REAL_EXPERIMENT and capability.get('status') != 'supported':
    audit_errors.append('当前 vLLM 未暴露可识别的 speculative 接口')
if RUN_REAL_EXPERIMENT and result_collisions:
    audit_errors.append(f'RUN_LABEL 已存在结果文件：{result_collisions}')

preflight = {
    'repo_root': str(repo_root), 'kernel_python': sys.executable,
    'configured_env': VLLM_ENV, 'profile_id': PROFILE_ID,
    'upgrade_env': UPGRADE_ENV, 'upgrade_profile_id': UPGRADE_PROFILE_ID,
    'upgrade_vllm_version': UPGRADE_VLLM_VERSION,
    'optional_retest_profile_id': OPTIONAL_RETEST_PROFILE_ID,
    'upgrade_min_driver': UPGRADE_MIN_DRIVER, 'detected_driver': driver_version,
    'vllm_command': vllm_command, 'vllm_version': capability.get('version'),
    'speculative_interface': capability.get('mode'),
    'declared_methods': capability.get('methods', []),
    'gpu_available': gpu_available, 'gpu_name': gpu_name, 'gpu_total_gb': gpu_total_gb,
    'model_cache_mode': MODEL_CACHE,
    'model_cache_candidates': [str(path) for path in model_cache_candidates(MODEL_CACHE)],
    'resolved_target_snapshot': str(target_snapshot_preflight) if target_snapshot_preflight else None,
    'result_collisions': result_collisions, 'audit_errors': audit_errors,
    'workloads': {name: str(path) for name, path in workload_paths.items()},
    'runtime': runtime_snapshot(torch),
}
print(json.dumps(preflight, ensure_ascii=False, indent=2))
if audit_errors:
    raise RuntimeError('实验前配置审计未通过：' + '；'.join(audit_errors))

```

### 5.3 Candidate capability, asset, and capacity checks

This cell performs an initial screening of candidates based on the local cache, model configuration, and backend method declarations, without starting a service. A general speculative interface, the existence of an asset directory, or a version reaching the lower bound cannot alone confirm weight pairing and real execution; the target structure, matching version, and startup records must also be checked. When a capacity estimate is not provided, static checks also cannot prove that memory is sufficient.


```python
def _version_tuple(value):
    numbers = re.findall(r'\d+', str(value or '0'))
    return tuple(int(item) for item in numbers[:3]) + (0,) * max(0, 3 - len(numbers[:3]))


def _cached_snapshot(model_id):
    candidate = Path(str(model_id)).expanduser()
    if candidate.is_dir():
        return candidate.resolve()
    return find_cached_snapshot(str(model_id), MODEL_CACHE)


def _read_hf_config(snapshot):
    config_path = snapshot / 'config.json' if snapshot else None
    if not config_path or not config_path.is_file():
        return {}
    return json.loads(config_path.read_text(encoding='utf-8'))


target_snapshot = _cached_snapshot(TARGET_MODEL_ID)
target_config = _read_hf_config(target_snapshot)
target_model_type = str(target_config.get('model_type', '')).lower()
native_mtp = any((
    target_model_type.endswith('_mtp'),
    bool(target_config.get('num_nextn_predict_layers')),
    bool(target_config.get('num_mtp_modules')),
))
declared_methods = set(capability.get('methods') or ())
backend_version = capability.get('version')
memory_limit_gb = MAX_PEAK_MEMORY_MB / 1024

admission = {}
for group_name, strategy in STRATEGIES.items():
    if group_name == 'g0_target_only':
        admission[group_name] = {
            'run_status': 'runnable' if target_snapshot and gpu_available else 'asset_missing',
            'reason': 'baseline_ready' if target_snapshot and gpu_available else 'target_or_gpu_missing',
            'resolved_asset': str(target_snapshot) if target_snapshot else None,
        }
        continue
    family = strategy['family']
    method = strategy.get('method')
    min_version_ok = _version_tuple(backend_version) >= _version_tuple(strategy.get('min_vllm', '0'))
    interface_ok = capability.get('status') == 'supported'
    method_ok = method in declared_methods if method else min_version_ok
    if family == 'ngram':
        asset_ready = True
        asset_path = None
    elif family == 'mtp':
        asset_ready = native_mtp
        asset_path = str(target_snapshot) if native_mtp and target_snapshot else None
    else:
        asset_path_obj = _cached_snapshot(strategy.get('asset')) if strategy.get('asset') else None
        asset_ready = asset_path_obj is not None
        asset_path = str(asset_path_obj) if asset_path_obj else None
    candidate = {
        **strategy,
        'backend_supported': interface_ok and method_ok and min_version_ok,
        'asset_ready': asset_ready,
        'compatible': bool(target_snapshot),
        'estimated_memory_gb': None,
        'memory_limit_gb': memory_limit_gb,
    }
    admission[group_name] = {
        **admit_speculative_candidate(candidate),
        'family': family, 'backend_method': method,
        'resolved_asset': asset_path, 'min_version_ok': min_version_ok,
    }

print(json.dumps({
    'target_snapshot': str(target_snapshot) if target_snapshot else None,
    'target_model_type': target_model_type, 'native_mtp_detected': native_mtp,
    'backend_version': backend_version, 'declared_methods': sorted(declared_methods),
    'admission': admission,
}, ensure_ascii=False, indent=2))

```

### 5.4 Run candidates sequentially and save raw evidence

For statically runnable candidates, complete startup, readiness, warmup, measurement, saving, and stopping in sequence, avoiding multiple services occupying memory at the same time. Disabled, blocked, and failed candidates also keep status records; when the target baseline is not complete, no candidate performance conclusion is formed.


```python
import os
import urllib.request

# vLLM 0.11 refreshes EngineCore statistics to Prometheus at a fixed interval; shorten the interval to avoid false zero values in short tests.
os.environ.setdefault('VLLM_LOG_STATS_INTERVAL', '0.5')

from tools.project_runtime import save_json_record_once

from tools.inference_project_runtime import (
    run_backend_benchmark,
    start_optional_vllm,
    start_speculative_strategy_vllm,
    stop_optional_vllm,
)


def _group_path(group_name, suffix='summary'):
    return result_dir / f'68_{group_name}_{suffix}_{RUN_LABEL}.json'


def _write_json(path, payload):
    save_json_record_once(path, payload)


def _scenario_key(workload_name, concurrency):
    return f'{workload_name}-c{concurrency}'


def _prometheus_sum(text, names):
    values = []
    for line in text.splitlines():
        if not line or line.startswith('#'):
            continue
        metric_name = line.split('{', 1)[0].split(None, 1)[0]
        if metric_name not in names:
            continue
        try:
            values.append(float(line.rsplit(None, 1)[-1]))
        except ValueError:
            continue
    return sum(values) if values else None


def _read_speculative_counters(base_url):
    try:
        with urllib.request.urlopen(base_url.rstrip('/') + '/metrics', timeout=5) as response:
            text = response.read().decode('utf-8', errors='replace')
    except Exception:
        return {'drafts': None, 'proposed_tokens': None, 'accepted_tokens': None}
    return {
        'drafts': _prometheus_sum(text, {
            'vllm:spec_decode_num_drafts', 'vllm:spec_decode_num_drafts_total',
        }),
        'proposed_tokens': _prometheus_sum(text, {
            'vllm:spec_decode_num_draft_tokens', 'vllm:spec_decode_num_draft_tokens_total',
        }),
        'accepted_tokens': _prometheus_sum(text, {
            'vllm:spec_decode_num_accepted_tokens', 'vllm:spec_decode_num_accepted_tokens_total',
        }),
    }


def _counter_delta(before, after, name):
    left, right = before.get(name), after.get(name)
    return right - left if isinstance(left, (int, float)) and isinstance(right, (int, float)) else None


def _measure_server(base_url, group_name, role, selected_dtype):
    scenarios = {}
    for workload_name, workload in WORKLOADS.items():
        for concurrency in CONCURRENCY_LEVELS:
            key = _scenario_key(workload_name, concurrency)
            backend_path = result_dir / f'68_{group_name}_{key}_backend_raw_{RUN_LABEL}.json'
            raw_path = result_dir / f'68_{group_name}_{key}_raw_{RUN_LABEL}.json'
            counters_before = _read_speculative_counters(base_url)
            report = run_backend_benchmark(
                project='68', base_url=base_url, model=TARGET_MODEL_ID,
                label=group_name, output=backend_path, workload=workload,
                num_prompts=NUM_PROMPTS, max_tokens=MAX_TOKENS,
                concurrency=concurrency, warmup=WARMUP, repeats=REPEATS,
                temperature=TEMPERATURE, timeout_s=REQUEST_TIMEOUT_S,
                backend=BACKEND, dtype=selected_dtype, role=role,
                include_requests=True, measure_device_peak_memory=True,
                quiet=True,
            )
            counters_after = _read_speculative_counters(base_url)
            proposed = _counter_delta(counters_before, counters_after, 'proposed_tokens')
            accepted = _counter_delta(counters_before, counters_after, 'accepted_tokens')
            drafts = _counter_delta(counters_before, counters_after, 'drafts')
            mechanism_metrics = {
                'draft_rounds': drafts,
                'proposed_tokens': proposed,
                'accepted_tokens': accepted,
                'acceptance_rate': accepted / proposed if proposed else None,
                'mean_accepted_length': 1 + accepted / drafts if drafts else None,
                'mechanism_active': proposed > 0 if proposed is not None else None,
                'source': 'vllm_prometheus_counter_delta' if proposed is not None else 'not_exported',
            }
            report.setdefault('metrics', {}).update(mechanism_metrics)
            report['mechanism_metrics'] = mechanism_metrics
            _write_json(raw_path, report)
            scenarios[key] = {'raw_path': str(raw_path.relative_to(repo_root)), 'report': report}
    return scenarios


def _compact_scenario(item):
    report = item['report']
    return {
        'raw_path': item['raw_path'],
        'workload': report.get('workload', {}),
        'metrics': report.get('metrics', {}),
        'resource_measurement': report.get('resource_measurement', {}),
    }


group_reports = {}
baseline_scenarios = None
for group_name, strategy in STRATEGIES.items():
    gate = admission[group_name]
    summary_path = _group_path(group_name)
    base_record = {
        'schema_version': 'speculative-selection/v1', 'project': '68',
        'semantic_id': SEMANTIC_ID, 'benchmark_schema': RESULT_SCHEMA,
        'run_label': RUN_LABEL, 'group': group_name, 'strategy': strategy,
        'admission': gate, 'environment': preflight,
        'run_status': gate['run_status'], 'evidence_status': 'not_evaluated',
        'decision': {'decision': 'not_evaluated', 'reason': 'not_executed'},
    }
    if not RUN_REAL_EXPERIMENT or gate['run_status'] != 'runnable':
        if not RUN_REAL_EXPERIMENT and gate['run_status'] == 'runnable':
            base_record['run_status'] = 'skipped'
            base_record['admission'] = {**gate, 'reason': 'RUN_REAL_EXPERIMENT=False'}
        if RUN_REAL_EXPERIMENT:
            _write_json(summary_path, base_record)
        group_reports[group_name] = base_record
        continue

    server = log_handle = None
    log_path = result_dir / f'68_{group_name}_backend_{RUN_LABEL}.log'
    try:
        if group_name == 'g0_target_only':
            server, log_handle, port, selected_dtype, resolved_target = start_optional_vllm(
                model_id=TARGET_MODEL_ID, model_source=MODEL_SOURCE, cache_dir=MODEL_CACHE,
                dtype=DTYPE, vllm_environment=VLLM_ENV, max_model_len=MAX_MODEL_LEN,
                gpu_memory_utilization=GPU_MEMORY_UTILIZATION, enforce_eager=ENFORCE_EAGER,
                served_model_name=TARGET_MODEL_ID, generation_config='vllm', log_path=log_path,
            )
            capability_snapshot = {'resolved_target_snapshot': Path(resolved_target).name}
            role = 'baseline'
        else:
            server, log_handle, port, selected_dtype, resolved_target, capability_snapshot = start_speculative_strategy_vllm(
                target_model_id=TARGET_MODEL_ID, method=strategy.get('method'),
                proposal_length=COMMON_SPECULATIVE_TOKENS,
                proposer_model_id=strategy.get('asset'), method_options=strategy.get('options'),
                model_source=MODEL_SOURCE, cache_dir=MODEL_CACHE, dtype=DTYPE,
                vllm_environment=VLLM_ENV, max_model_len=MAX_MODEL_LEN,
                gpu_memory_utilization=GPU_MEMORY_UTILIZATION, enforce_eager=ENFORCE_EAGER,
                served_model_name=TARGET_MODEL_ID, generation_config='vllm', log_path=log_path,
            )
            role = 'candidate'
        scenarios = _measure_server(f'http://127.0.0.1:{port}', group_name, role, selected_dtype)
        record = {
            **base_record, 'run_status': 'completed',
            'execution_path': 'target_only' if role == 'baseline' else 'speculative',
            'capability': capability_snapshot,
            'backend_log': str(log_path.relative_to(repo_root)),
            'scenarios': {key: _compact_scenario(value) for key, value in scenarios.items()},
        }
        if role == 'baseline':
            baseline_scenarios = scenarios
    except Exception as error:
        record = {
            **base_record, 'run_status': 'failed',
            'failure': {'failure_reason': str(error), 'retest_path': 'inspect_backend_log_and_asset_contract'},
            'backend_log': str(log_path.relative_to(repo_root)),
        }
    finally:
        if server is not None:
            stop_optional_vllm(server, log_handle)
    _write_json(summary_path, record)
    group_reports[group_name] = record

manifest = {
    'schema_version': 'speculative-selection-manifest/v1', 'project': '68',
    'semantic_id': SEMANTIC_ID, 'benchmark_schema': RESULT_SCHEMA,
    'run_label': RUN_LABEL, 'config': {
        'target_model': TARGET_MODEL_ID, 'workloads': WORKLOADS,
        'concurrency_levels': CONCURRENCY_LEVELS, 'num_prompts': NUM_PROMPTS,
        'warmup': WARMUP, 'repeats': REPEATS, 'max_tokens': MAX_TOKENS,
        'temperature': TEMPERATURE, 'common_speculative_tokens': COMMON_SPECULATIVE_TOKENS,
    },
    'groups': [
        {'group': name, 'summary_path': str(_group_path(name).relative_to(repo_root)),
         'run_status': report['run_status'], 'admission': report['admission']}
        for name, report in group_reports.items()
    ],
}
if RUN_REAL_EXPERIMENT:
    _write_json(repo_root / MANIFEST_PATH, manifest)
print(json.dumps({'manifest': MANIFEST_PATH if RUN_REAL_EXPERIMENT else None, 'groups': manifest['groups']}, ensure_ascii=False, indent=2))

```

### 5.5 Read results and check evidence

This cell displays only a bounded summary and does not print raw requests. When `temperature=0`, check consistency by the multiset of per-request outputs; acceptance statistics read only native backend fields and remain empty when missing, and cannot be inferred backward from TPOT or speedup.


```python
from collections import Counter


def _metric(report, section, key='p95'):
    value = report.get('metrics', {}).get(section)
    return value.get(key) if isinstance(value, dict) else value


def _output_multiset(report):
    return Counter(
        (item.get('prompt'), item.get('output_text'))
        for item in (report.get('results') or []) if item.get('ok')
    )


manifest_file = repo_root / MANIFEST_PATH
if not manifest_file.is_file():
    raise FileNotFoundError(f'请先运行 5.4：{manifest_file}')
loaded_groups = {
    item['group']: json.loads((repo_root / item['summary_path']).read_text(encoding='utf-8'))
    for item in json.loads(manifest_file.read_text(encoding='utf-8'))['groups']
}
baseline_record = loaded_groups['g0_target_only']
summary_rows = []
for group_name, record in loaded_groups.items():
    if record.get('run_status') != 'completed':
        summary_rows.append({'group': group_name, 'run_status': record.get('run_status'),
                             'scenario': None, 'evidence_status': 'not_evaluated',
                             'reason': (record.get('failure') or record.get('admission') or {}).get('failure_reason')
                                       or (record.get('admission') or {}).get('reason')})
        continue
    for scenario_key, scenario in record.get('scenarios', {}).items():
        report = json.loads((repo_root / scenario['raw_path']).read_text(encoding='utf-8'))
        baseline_scenario = baseline_record.get('scenarios', {}).get(scenario_key)
        baseline_report = json.loads((repo_root / baseline_scenario['raw_path']).read_text(encoding='utf-8')) if baseline_scenario else None
        quality_ok = True if group_name == 'g0_target_only' else (
            _output_multiset(report) == _output_multiset(baseline_report)
            if REQUIRE_EXACT_MATCH_AT_T0 and baseline_report else None
        )
        metrics = report.get('metrics', {})
        summary_rows.append({
            'group': group_name, 'run_status': 'completed', 'scenario': scenario_key,
            'ttft_p95_ms': _metric(report, 'ttft_ms'),
            'tpot_p95_ms': _metric(report, 'tpot_ms'),
            'e2e_p95_ms': _metric(report, 'e2e_ms'),
            'throughput_tokens_per_s': metrics.get('output_token_throughput_per_s'),
            'peak_memory_mb': metrics.get('peak_memory_mb'),
            'quality_ok': quality_ok,
            'accepted_tokens': metrics.get('accepted_tokens'),
            'proposed_tokens': metrics.get('proposed_tokens'),
            'mechanism_active': metrics.get('mechanism_active'),
        })

for row in summary_rows:
    print(json.dumps(row, ensure_ascii=False))

```

### 5.6 Form candidate decisions and the section 72 handoff

Form paired evidence scenario by scenario, then aggregate it into a candidate conclusion. A candidate must complete a comparable experiment in at least one declared scenario; general and repetition workload results are kept separately, avoiding extrapolating the specialized advantage of N-gram to all requests.

**Current registered results**

| Field | Registered content |
| --- | --- |
| Project and label | Section 68 N-gram candidate; `rtx5070ti_speculative_ngram_smoke_v3` |
| Run conditions | RTX 5070 Ti Laptop GPU; Qwen2.5-1.5B-Instruct; target-only paired with N-gram |
| Raw evidence | [G0 log](../../benchmarks/results/68_g0_target_only_backend_rtx5070ti_speculative_ngram_smoke_v3.log), [G1 log](../../benchmarks/results/68_g1_ngram_backend_rtx5070ti_speculative_ngram_smoke_v3.log) |
| Formal evidence | [Evidence record](../../benchmarks/results/68_evidence_record_rtx5070ti_speculative_ngram_smoke_v3.json) |
| Manifest and handoff | [Result manifest](../../benchmarks/results/68_manifest_rtx5070ti_speculative_ngram_smoke_v3.json); the quality gate did not pass, so no section 72 handoff was generated |
| Conclusion | `reject`: N-gram shows a performance signal, but output consistency did not pass; other proposer families do not yet have same-level measured evidence |

**Follow-up attempt (not a performance conclusion):** the G0 baseline of `rtx5070ti_speculative_project_v5` succeeded, while the G1 speculative backend failed to become ready and timed out; this attempt has no candidate performance data and does not replace the formal conclusion of v3. See the [v5 manifest](../../benchmarks/results/68_manifest_rtx5070ti_speculative_project_v5.json), [G0](../../benchmarks/results/68_g0_target_baseline_vllm_rtx5070ti_speculative_project_v5.json), and [G1 failure record](../../benchmarks/results/68_g1_speculative_vllm_rtx5070ti_speculative_project_v5.json).

```python
thresholds = {
    'min_throughput_speedup': MIN_THROUGHPUT_SPEEDUP,
    'max_ttft_regression_ratio': MAX_TTFT_REGRESSION_RATIO,
    'max_e2e_p95_regression_ratio': MAX_E2E_P95_REGRESSION_RATIO,
    'max_peak_memory_mb': MAX_PEAK_MEMORY_MB,
}
rows_by_group = {}
for row in summary_rows:
    rows_by_group.setdefault(row['group'], {})[row.get('scenario')] = row

decisions = {}
for group_name in STRATEGIES:
    if group_name == 'g0_target_only':
        continue
    candidate_record = loaded_groups[group_name]
    scenario_decisions = {}
    if candidate_record.get('run_status') == 'completed':
        for scenario_key, candidate_row in rows_by_group.get(group_name, {}).items():
            baseline_row = rows_by_group.get('g0_target_only', {}).get(scenario_key)
            baseline_input = {
                'run_status': 'completed', 'role': 'baseline',
                'target_snapshot': baseline_record.get('capability', {}).get('resolved_target_snapshot'),
                'workload_key': scenario_key, 'sampling_key': f't{TEMPERATURE}-max{MAX_TOKENS}',
                'execution_path': 'target_only',
                'throughput_tokens_per_s': baseline_row.get('throughput_tokens_per_s') if baseline_row else None,
                'ttft_p95_ms': baseline_row.get('ttft_p95_ms') if baseline_row else None,
                'e2e_p95_ms': baseline_row.get('e2e_p95_ms') if baseline_row else None,
                'peak_memory_mb': baseline_row.get('peak_memory_mb') if baseline_row else None,
                'quality_ok': True,
            }
            candidate_input = {
                'run_status': 'completed', 'role': 'candidate',
                'target_snapshot': candidate_record.get('capability', {}).get('resolved_target_snapshot'),
                'workload_key': scenario_key, 'sampling_key': f't{TEMPERATURE}-max{MAX_TOKENS}',
                'execution_path': candidate_record.get('execution_path'),
                'throughput_tokens_per_s': candidate_row.get('throughput_tokens_per_s'),
                'ttft_p95_ms': candidate_row.get('ttft_p95_ms'),
                'e2e_p95_ms': candidate_row.get('e2e_p95_ms'),
                'peak_memory_mb': candidate_row.get('peak_memory_mb'),
                'quality_ok': candidate_row.get('quality_ok'),
                'mechanism_active': candidate_row.get('mechanism_active'),
            }
            evidence = build_speculative_pair_evidence(baseline_input, candidate_input)
            if candidate_row.get('mechanism_active') is not True:
                evidence = {
                    'evidence_status': 'incomplete', 'mismatches': [],
                    'missing_evidence': ['observed_speculative_proposals'],
                }
            scenario_decisions[scenario_key] = {
                'evidence': evidence,
                'decision': decide_speculative_candidate(evidence, thresholds),
            }
    else:
        evidence = build_speculative_pair_evidence(
            {'run_status': baseline_record.get('run_status')},
            {'run_status': candidate_record.get('run_status')},
        )
        scenario_decisions['not_run'] = {
            'evidence': evidence,
            'decision': decide_speculative_candidate(evidence, thresholds),
        }
    decisions[group_name] = scenario_decisions

handoff = {
    'schema_version': 'speculative-selection-handoff/v1', 'project': '68',
    'run_label': RUN_LABEL, 'target_model': TARGET_MODEL_ID,
    'decisions': {
        group: {scenario: item for scenario, item in scenarios.items()
                if item['decision']['decision'] == 'accept'}
        for group, scenarios in decisions.items()
        if any(item['decision']['decision'] == 'accept' for item in scenarios.values())
    },
    'next_project': '72',
    'rule': '仅交接已完成、可比较且 decision=accept 的具体场景；跨 target 只比较组内 speedup。',
}
handoff_path = result_dir / f'68_handoff_to_72_{RUN_LABEL}.json'
handoff_written = RUN_REAL_EXPERIMENT and bool(handoff['decisions'])
if handoff_written:
    _write_json(handoff_path, handoff)
print(json.dumps({'handoff_path': str(handoff_path.relative_to(repo_root)) if handoff_written else None,
                  'decisions': decisions,
                  'handoff_status': 'saved' if handoff_written else 'not_written'}, ensure_ascii=False, indent=2))

```

## Related Reading

Continue tracing the candidate's model structure, or place a passing local solution into deployment constraints for comparison.

- [Native Multi-Token Prediction](./35_Multi_Token_Decoding.md): built-in model candidates and verification.
- [Dynamic Proposal and Verification Budget](./INF-PROPOSAL_Dynamic_Proposal_and_Verification_Budget.md): acceptance, candidate length, and additional cost.
- [Model Architecture Exploration](./61_Model_Architecture_Exploration.md): check the native structures contained in the weights.
- [Single-GPU Deployment and Backend Comparison](./72_Multi_Model_Deployment_Comparison.md): place candidates into capacity, quality, and performance constraints.
- [Speculative Sampling paper](https://arxiv.org/abs/2211.17192): derivation of acceptance and rejection correction.
