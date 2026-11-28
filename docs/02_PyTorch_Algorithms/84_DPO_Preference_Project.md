# 84. DPO Preference Project | DPO 偏好优化项目

**Difficulty:** Hard | **Environment:** CPU + single GPU | **Tags:** `offline preference`, `DPO`, `independent evaluation` | **Audience:** project decision-making practitioners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/84_DPO_Preference_Project.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

This section starts from the SFT baseline delivered in section 62 and trains a DPO candidate under fixed preference data, a frozen reference model, a fixed `beta`, and a fixed update budget. The project conclusion checks training–evaluation isolation, independent preference accuracy, marginal improvement, resource limits, and the adapter artifact at the same time.

**Keywords:** `DPO`, `preference pair`, `reference model`, `independent evaluation`, `adapter`

---
## Prerequisite Reading

- [Part 02 · 17 DPO Loss and Fixed Reference](./17_DPO_Loss_Tutorial.md)
- [Part 02 · 50 Preference Data and Evaluation](./50_Preference_Data_and_Evaluation.md)
- [Part 02 · 62 SFT Training Delivery Project](./62_Instruction_Fine_Tuning_Project.md)

---
## Step 1: Complete an auditable DPO delivery from the SFT baseline

The project starts from a delivered SFT baseline and two mutually isolated sets of preference data. The training branch copies the baseline to obtain an updatable policy and also freezes a reference model; the evaluation branch keeps questions that did not participate in the update. After training, the project does not directly adopt the checkpoint with the lowest loss; instead, it compares the preference performance before and after the update on the same independent evaluation pairs, and then delivers the adapter, model lineage, and evaluation results together.

| Stage | Input | Key action | Output or failure handling |
|:---|:---|:---|:---|
| Input admission | SFT delivery manifest, training preference pairs, independent evaluation pairs | Verify the baseline identity, preference pair validity, and data isolation | Fix the data identity after passing; on failure, `reject` |
| Candidate training | Same-source policy, frozen reference model, fixed training budget | Execute the DPO update and record the reference model identity | Output the candidate and training record; on execution failure, `reject` |
| Independent re-evaluation | Pre-update policy, candidate, and fixed evaluation pairs | Compare preference accuracy, margin, and truncation in pairs | Output the quality change; below threshold, `tune` |
| Artifact delivery | Candidate, resource record, and evaluation results | Verify the adapter path, hash, and resource limits | Output the DPO candidate manifest; on a missing artifact, `reject` |

![Objects and data flow of offline preference optimization](../public/02_PyTorch_Algorithms/84_dpo_project_flow.svg)

## Step 2: Fix the evaluation workload and compare independent performance before and after the update

The pre-update policy and the post-update candidate must use the same model starting point, tokenizer, evaluation pairs, maximum length, and scoring method. During training, only the policy parameters are allowed to change; the reference model, data version, preference constraint strength, update steps, and random seed are all written into the run record. Only in this way can the preference accuracy and margin change be attributed to this round's candidate rather than to a change in the evaluation workload.

| Comparison item | Fixed condition or change | Project judgment |
|:---|:---|:---|
| Evaluation workload | Same questions, preference responses, tokenizer, and sequence limit | Stop the comparison when inconsistent |
| Preference accuracy change | Candidate minus pre-update baseline | Judge whether more evaluation pairs shift to the preferred response |
| Mean margin change | Candidate minus pre-update baseline | Judge whether the mean log-probability margin of response tokens improves; do not compare directly with a sequence-sum basis |
| Worst margin change | Candidate minus pre-update baseline | Bound the tail degradation that can still occur while the mean improves; the real experiment tolerates a worst-margin drop of no more than 0.05 |
| Question and response truncation rate | Both evaluations use the same length limit | When truncation exceeds the limit, do not use the quality change as a delivery basis |
| Training resources | Update time and peak GPU memory | When quality passes but the budget is exceeded, enter tuning |

## Step 3: Form the candidate status by evidence priority

The delivery judgment is not a weighted total score of metrics but a check in dependency order. Data leakage, execution failure, or a missing adapter makes the candidate unreproducible and should be rejected directly; when the independent quality, truncation, or resource thresholds are not met, the existing training evidence can still be used for tuning, so it enters `tune`; only when data, update, independent quality, resources, and artifact all hold does the candidate enter the lifecycle handoff of 86, and the final adoption judgment is left to Part 05.

| Evidence layer | Fact that must be confirmed | Status after failure |
|:---|:---|:---|
| Data | Preference pairs are valid, with no cross-set leakage of questions or samples | `reject` |
| Execution and artifact | The update succeeded and the adapter and identity hash are complete | `reject` |
| Independent quality | Accuracy, mean margin, and worst margin pass | `tune` |
| Sequence and resources | Truncation rate, peak GPU memory, and update time pass | `tune` |
| All evidence | The above checks all hold at the same time | `accept` |

![DPO candidate delivery evidence chain](../public/02_PyTorch_Algorithms/84_dpo_delivery_gate.svg)

## Step 4: Implement data isolation, candidate gates, and the delivery decision

The exercise skeleton already provides field reading, named atomic checks, and failure-reason assembly; you will complete the admission conjunction, candidate eligibility or valid update statistics, and the status selection for reject, tune, and deliver. The tests use manual CPU evidence to check the boundaries and do not produce real quality conclusions.

| Task and purpose | Known conditions | Completion criterion | Test verification |
|:---|:---|:---|:---|
| TODO 1: Check sample and task input isolation | Preference pairs and task input identities for training/evaluation | Neither layer has overlap, and the preference pairs themselves are valid | Leakage of the same preference pair, leakage from the same question with a changed response, and invalid pairs |
| TODO 2: Form the candidate gate from the pre- and post-update evaluations | Pre- and post-update win rate, mean/worst margin, truncation, and resource records | After the given gain and named checks, form eligibility by combining all gates; quality gains cannot offset a resource overrun | Mean improvement but tail degradation, excessive truncation, and GPU memory overrun |
| TODO 3: Distinguish reject, tune, and deliver | Data, candidate, and artifact checks | Reject when data or artifact fails, tune when the candidate is below standard | Missing artifact, data leakage, and insufficient candidate quality |

```python
from typing import Any, Dict, List
```


```python
# TODO 1: Check training–evaluation isolation and preference data admission
def check_preference_partition(train_pair_ids: List[str], evaluation_pair_ids: List[str], train_prompt_ids: List[str], evaluation_prompt_ids: List[str], audit: Dict[str, Any], minimum_valid_ratio: float) -> Dict[str, Any]:
    """Check whether the preference pairs, task inputs, and sample content support independent evaluation."""
    pair_overlap = sorted(set(train_pair_ids) & set(evaluation_pair_ids))
    prompt_overlap = sorted(set(train_prompt_ids) & set(evaluation_prompt_ids))
    checks = {
        "pair_isolation": not pair_overlap,
        "prompt_isolation": not prompt_overlap,
        "valid_ratio": audit["valid_ratio"] >= minimum_valid_ratio,
        "distinct_responses": audit["identical_response_count"] == 0,
    }
    # admitted = ???  # Preference pair isolation, task isolation, valid ratio, and response distinctness must all pass at the same time
    raise NotImplementedError("TODO 1：请完成当前机制判据或公式")
    return {"admitted": admitted, "pair_overlap": pair_overlap, "prompt_overlap": prompt_overlap, "failed_checks": [name for name, passed in checks.items() if not passed]}


# TODO 2: Check the quality and resource gates of the DPO candidate
def evaluate_dpo_candidate(evidence: Dict[str, Any], gates: Dict[str, float]) -> Dict[str, Any]:
    """Check the independent quality, truncation, and resource evidence."""
    baseline_margins = evidence["baseline_margins"]
    candidate_margins = evidence["candidate_margins"]
    if not baseline_margins or len(baseline_margins) != len(candidate_margins):
        raise ValueError("更新前后必须使用同一组非空偏好对")
    def summarize(margins: List[float]) -> Dict[str, float]:
        return {
            "preference_accuracy": sum(margin > 0 for margin in margins) / len(margins),
            "margin_mean": sum(margins) / len(margins),
            "margin_min": min(margins),
        }
    baseline = summarize(baseline_margins)
    candidate = summarize(candidate_margins)
    comparison = {
        "preference_accuracy_gain": candidate["preference_accuracy"] - baseline["preference_accuracy"],
        "margin_mean_gain": candidate["margin_mean"] - baseline["margin_mean"],
        "margin_floor_gain": candidate["margin_min"] - baseline["margin_min"],
    }
    checks = {
        "execution": evidence["status"] == "ok",
        "accuracy_gain": comparison["preference_accuracy_gain"] >= gates["minimum_accuracy_gain"],
        "margin_gain": comparison["margin_mean_gain"] >= gates["minimum_margin_gain"],
        "margin_floor": comparison["margin_floor_gain"] >= gates["minimum_margin_floor_gain"],
        "truncation": evidence["evaluation"]["truncation_ratio"] <= gates["maximum_truncation_ratio"],
        "memory": evidence["resources"]["peak_allocated_bytes"] <= gates["maximum_peak_allocated_bytes"],
    }
    # eligible = ???  # Execution, independent quality, truncation, and GPU memory gates must all pass at the same time
    raise NotImplementedError("TODO 2：请完成当前机制判据或公式")
    return {"eligible": eligible, "execution_ok": checks["execution"], "comparison": comparison, "failed_checks": [name for name, passed in checks.items() if not passed]}


# TODO 3: Form the DPO project delivery decision
def decide_dpo_delivery(partition: Dict[str, Any], candidate: Dict[str, Any], artifact: Dict[str, Any]) -> Dict[str, Any]:
    """Distinguish the three statuses of not deliverable, needs tuning, and deliverable."""
    checks = {
        "partition": partition["admitted"],
        "candidate": candidate["eligible"],
        "artifact": bool(artifact.get("path")) and bool(artifact.get("sha256")),
    }
    # decision = ???  # Reject when data/trajectory, execution, or artifact fails; the rest that fall short are tuned, and all passing is delivered
    raise NotImplementedError("TODO 3：请完成当前机制判据或公式")
    return {"decision": decision, "failed_checks": [name for name, passed in checks.items() if not passed]}
```


```python
def test_preference_partition_contract():
    """Verify training–evaluation isolation at the two levels of preference pairs and task inputs."""
    audit = {"valid_ratio": 1.0, "identical_response_count": 0}
    partition = check_preference_partition(["a", "b"], ["c"], ["p1", "p2"], ["p3"], audit, 0.95)
    assert partition["admitted"]
    assert not check_preference_partition(["a"], ["a"], ["p1"], ["p2"], audit, 0.95)["admitted"]
    assert not check_preference_partition(["a"], ["b"], ["p1"], ["p1"], audit, 0.95)["admitted"]
    assert not check_preference_partition(["a"], ["b"], ["p1"], ["p2"], {**audit, "identical_response_count": 1}, 0.95)["admitted"]


def _dpo_candidate_fixture():
    """Construct candidate evidence that satisfies the independent quality, truncation, and resource gates."""
    gates = {
        "minimum_accuracy_gain": 0.05,
        "minimum_margin_gain": 0.02,
        "minimum_margin_floor_gain": 0.0,
        "maximum_peak_allocated_bytes": 10_000,
        "maximum_truncation_ratio": 0.05,
    }
    evidence = {
        "status": "ok",
        "baseline_margins": [-0.20, 0.00, 0.20, 0.40],
        "candidate_margins": [-0.19, 0.05, 0.25, 0.45],
        "evaluation": {"truncation_ratio": 0.01},
        "resources": {"peak_allocated_bytes": 8_000},
    }
    return evidence, gates


def test_dpo_candidate_gates():
    """Verify that tail margin degradation cannot be offset by the mean gain."""
    evidence, gates = _dpo_candidate_fixture()
    candidate = evaluate_dpo_candidate(evidence, gates)
    assert candidate["eligible"]
    assert not evaluate_dpo_candidate({**evidence, "resources": {"peak_allocated_bytes": 10_001}}, gates)["eligible"]
    assert evaluate_dpo_candidate({**evidence, "resources": {"peak_allocated_bytes": 10_000}}, gates)["eligible"]
    tail_regression = {**evidence, "candidate_margins": [-0.21, 0.05, 0.25, 0.47]}
    assert not evaluate_dpo_candidate(tail_regression, gates)["eligible"]
    assert not evaluate_dpo_candidate({**evidence, "evaluation": {"truncation_ratio": 0.20}}, gates)["eligible"]
    try:
        evaluate_dpo_candidate({**evidence, "candidate_margins": [0.10]}, gates)
    except ValueError:
        pass
    else:
        raise AssertionError("未拒绝无法配对的评测边际")


def test_dpo_delivery_decision():
    """Verify the different effects of data, candidate, and artifact on the three-state delivery decision."""
    audit = {"valid_ratio": 1.0, "identical_response_count": 0}
    partition = check_preference_partition(["a"], ["b"], ["p1"], ["p2"], audit, 0.95)
    evidence, gates = _dpo_candidate_fixture()
    candidate = evaluate_dpo_candidate(evidence, gates)
    assert decide_dpo_delivery(partition, candidate, {"path": "adapter", "sha256": "abc"})["decision"] == "accept"
    assert decide_dpo_delivery(partition, candidate, {})["decision"] == "reject"
    assert decide_dpo_delivery(partition, {"eligible": False}, {"path": "adapter", "sha256": "abc"})["decision"] == "tune"


def test_dpo_execution_failure_rejected():
    """An execution failure cannot be classified as a candidate that only needs parameter tuning."""
    evidence, gates = _dpo_candidate_fixture()
    candidate = evaluate_dpo_candidate({**evidence, "status": "failed"}, gates)
    assert decide_dpo_delivery({"admitted": True}, candidate, {"path": "adapter", "sha256": "abc"})["decision"] == "reject"


test_preference_partition_contract()
test_dpo_candidate_gates()
test_dpo_delivery_decision()
print("所有测试通过！")
test_dpo_execution_failure_rejected()

```

🛑 **STOP HERE** 🛑
## Reference Code and Analysis

### Code

```python
# TODO 1: Check training–evaluation isolation and preference data admission
def check_preference_partition(train_pair_ids: List[str], evaluation_pair_ids: List[str], train_prompt_ids: List[str], evaluation_prompt_ids: List[str], audit: Dict[str, Any], minimum_valid_ratio: float) -> Dict[str, Any]:
    """Check whether the preference pairs, task inputs, and sample content support independent evaluation."""
    pair_overlap = sorted(set(train_pair_ids) & set(evaluation_pair_ids))
    prompt_overlap = sorted(set(train_prompt_ids) & set(evaluation_prompt_ids))
    checks = {
        "pair_isolation": not pair_overlap,
        "prompt_isolation": not prompt_overlap,
        "valid_ratio": audit["valid_ratio"] >= minimum_valid_ratio,
        "distinct_responses": audit["identical_response_count"] == 0,
    }
    admitted = all(checks.values())
    return {"admitted": admitted, "pair_overlap": pair_overlap, "prompt_overlap": prompt_overlap, "failed_checks": [name for name, passed in checks.items() if not passed]}


# TODO 2: Check the quality and resource gates of the DPO candidate
def evaluate_dpo_candidate(evidence: Dict[str, Any], gates: Dict[str, float]) -> Dict[str, Any]:
    """Check the independent quality, truncation, and resource evidence."""
    baseline_margins = evidence["baseline_margins"]
    candidate_margins = evidence["candidate_margins"]
    if not baseline_margins or len(baseline_margins) != len(candidate_margins):
        raise ValueError("更新前后必须使用同一组非空偏好对")
    def summarize(margins: List[float]) -> Dict[str, float]:
        return {
            "preference_accuracy": sum(margin > 0 for margin in margins) / len(margins),
            "margin_mean": sum(margins) / len(margins),
            "margin_min": min(margins),
        }
    baseline = summarize(baseline_margins)
    candidate = summarize(candidate_margins)
    comparison = {
        "preference_accuracy_gain": candidate["preference_accuracy"] - baseline["preference_accuracy"],
        "margin_mean_gain": candidate["margin_mean"] - baseline["margin_mean"],
        "margin_floor_gain": candidate["margin_min"] - baseline["margin_min"],
    }
    checks = {
        "execution": evidence["status"] == "ok",
        "accuracy_gain": comparison["preference_accuracy_gain"] >= gates["minimum_accuracy_gain"],
        "margin_gain": comparison["margin_mean_gain"] >= gates["minimum_margin_gain"],
        "margin_floor": comparison["margin_floor_gain"] >= gates["minimum_margin_floor_gain"],
        "truncation": evidence["evaluation"]["truncation_ratio"] <= gates["maximum_truncation_ratio"],
        "memory": evidence["resources"]["peak_allocated_bytes"] <= gates["maximum_peak_allocated_bytes"],
    }
    eligible = all(checks.values())
    return {"eligible": eligible, "execution_ok": checks["execution"], "comparison": comparison, "failed_checks": [name for name, passed in checks.items() if not passed]}


# TODO 3: Form the DPO project delivery decision
def decide_dpo_delivery(partition: Dict[str, Any], candidate: Dict[str, Any], artifact: Dict[str, Any]) -> Dict[str, Any]:
    """Distinguish the three statuses of not deliverable, needs tuning, and deliverable."""
    checks = {
        "partition": partition["admitted"],
        "candidate": candidate["eligible"],
        "artifact": bool(artifact.get("path")) and bool(artifact.get("sha256")),
    }
    if not checks["partition"] or not checks["artifact"] or not candidate.get("execution_ok", True):
        decision = "reject"
    elif not checks["candidate"]:
        decision = "tune"
    else:
        decision = "accept"
    return {"decision": decision, "failed_checks": [name for name, passed in checks.items() if not passed]}
```

### Analysis

#### TODO 1: Check preference data isolation

- **Rationale**: A preference pair or a task input appearing across sets contaminates the independent evaluation; identical responses make the preference relation invalid.
- **Implementation**: Read the named checks already provided by the skeleton from preference pair overlap, task input overlap, valid ratio, and response distinctness, then aggregate the admission conclusion.
- **Test evidence**: The tests separately cover preference pair overlap and the hidden leakage after the same question is given a different response.

#### TODO 2: Check candidate gates

- **Rationale**: A mean margin improvement cannot mask worst-margin degradation, and a quality gain cannot offset a GPU memory overrun.
- **Implementation**: The skeleton summarizes accuracy, mean, and worst margin from the per-sample margins and computes the changes and named checks; the TODO forms candidate eligibility from execution, quality, truncation, and GPU memory checks by conjunction.
- **Test evidence**: The tests cover three failures: samples that cannot be paired, mean improvement with tail degradation, and truncation over the limit.

#### TODO 3: Form the delivery decision

- **Rationale**: Data, training evidence, and a traceable adapter are three independent hard gates.
- **Implementation**: `reject` when data, execution, or the artifact fails, `tune` when the candidate gate does not pass, and `accept` when the three kinds of evidence are complete.
- **Test evidence**: The tests cover the two paths of a missing artifact and a candidate that still needs tuning.
## Step 5: Real DPO candidate training and delivery

The CPU exercise area verifies preference pair isolation, sequence coverage, and the three-level decision; the real experiment starts from a fixed SFT baseline, executes a limited number of DPO updates, and saves independent preference evaluation, resource, and adapter evidence.

| Comparison layer | Input | Main evidence | Output and evidence boundary |
|:---|:---|:---|:---|
| CPU preference gate | Manually constructed preference pairs and metrics | Preference pair and task input isolation, truncation, three-level decision | Confirms only the gate logic, not a real DPO update |
| Real DPO candidate | Fixed SFT adapter, preference data snapshot, and training budget | Independent preference margin, sequence coverage, resources, and adapter | Outputs the candidate manifest; safety and general capabilities still need independent evaluation |

### 5.1 Environment, input assets, and fixed conditions

Prepare the `PT-RL-CUDA` environment according to the [post-training optimization Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-rl-cuda-quickstart). The 12 GB single GPU uses the SFT adapter, policy model, and reference model of Qwen2.5-0.5B; v5 sets the unified sequence limit to 1024, and the training pairs, evaluation pairs, update steps, and thresholds remain unchanged. v4 at the 768 limit had a peak allocated GPU memory of about 5.48 GiB and a peak reserved GPU memory of about 6.62 GiB, so this round re-records sequence coverage and the actual peak.

```python
from pathlib import Path
import json

from tools.project_runtime import resolve_project_root

RUN_MODE = "dry_run"  # Only checks the configuration by default; change to real_gpu to execute a new real DPO update.
RUN_LABEL = "replace_with_unique_label"  # Use a unique label for a new run; the historical v5 results are registered in 5.6.
if RUN_MODE not in {"dry_run", "real_gpu"}:
    raise ValueError("运行模式必须为dry_run或real_gpu")
if RUN_MODE == "real_gpu" and RUN_LABEL == "replace_with_unique_label":
    raise ValueError("真实运行前请设置唯一RUN_LABEL")
PROFILE_ID = "PT-RL-CUDA"
SEMANTIC_ID = "PT-DPO-OFFLINE"
SCHEMA_VERSION = "model-evaluation/v1"

PROJECT_ROOT = resolve_project_root()
SFT_MANIFEST = PROJECT_ROOT / "benchmarks/results/62_sft_delivery/sft_delivery_manifest_sft_delivery_v2_1.json"
PREFERENCE_DATASET_ID = "trl-lib/ultrafeedback_binarized"
PREFERENCE_DATASET_REVISION = "main"
TRAIN_PAIRS = 24
EVALUATION_PAIRS = 16
TRAIN_POOL_SIZE = 256  # Selected by seed from a fixed training pool; does not depend on the first N entries in the dataset's current order.
EVALUATION_POOL_SIZE = 128  # The evaluation pool comes from an independent split.
MAX_LENGTH = 1024  # v4 had an input truncation rate of 27.5% at 768 tokens; this round only expands sequence coverage.
UPDATE_STEPS = 12
BETA = 0.1
LEARNING_RATE = 1e-5
DTYPE = "bfloat16"
SEED = 42
EVIDENCE_WINDOW_INDEX = 0  # Current preference data window index; increment as the window advances.
GATES = {
    "minimum_valid_ratio": 0.95,
    "minimum_accuracy_gain": 0.0,
    "minimum_margin_gain": 0.0,
    "minimum_margin_floor_gain": -0.05,
    "maximum_prompt_truncation_ratio": 0.25,
    "maximum_response_truncation_ratio": 0.10,
    "maximum_peak_allocated_bytes": 10 * 1024**3,
}

RESULTS_DIR = PROJECT_ROOT / "benchmarks/results/84_dpo_preference"
EVIDENCE_PATH = RESULTS_DIR / f"dpo_evidence_{RUN_LABEL}.json"
MANIFEST_PATH = RESULTS_DIR / f"dpo_manifest_{RUN_LABEL}.json"
ARTIFACT_DIR = RESULTS_DIR / f"adapter_{RUN_LABEL}"
print({"run_mode": RUN_MODE, "evidence_path": str(EVIDENCE_PATH), "beta": BETA})
```

### 5.2 Preflight the SFT baseline, environment, and output paths

```python
import torch
from tools.project_runtime import environment_preflight, require_input_file
from tools.post_training_project_runtime import audit_preference_records, preference_record_to_text, run_dpo_delivery, save_json_record, stable_text_hash

preflight = environment_preflight(
    torch, required_packages=("transformers", "peft", "datasets", "huggingface_hub"),
    require_gpu=RUN_MODE == "real_gpu", output_path=EVIDENCE_PATH,
    environment_profile=PROFILE_ID,
)
if not preflight["ready"]:
    raise RuntimeError(preflight["reasons"])
sft_path = require_input_file(SFT_MANIFEST, "62 节 SFT manifest")
sft_manifest = json.loads(sft_path.read_text(encoding="utf-8"))
if sft_manifest["decision"] != "accept":
    raise RuntimeError("SFT baseline 未通过交付")
for path in (EVIDENCE_PATH, MANIFEST_PATH, ARTIFACT_DIR):
    if RUN_MODE == "real_gpu" and path.exists():
        raise FileExistsError(f"输出已存在，请修改 RUN_LABEL：{path}")
print({"preflight": preflight["status"], "sft_artifact": sft_manifest["artifacts"]["adapter"]["path"]})
```

### 5.3 Fix the preference data and independent evaluation

Training uses the dataset's `train` split, and evaluation uses the `test` split; the shared task inputs of the preferred/rejected responses, the field valid ratio, and the preference pair IDs are all saved before training starts.

```python
def check_preference_partition_for_run(train_pair_ids, evaluation_pair_ids, train_prompt_ids, evaluation_prompt_ids, audit, minimum_valid_ratio):
    """Check cross-split isolation of complete preference pairs and shared prompts at the same time."""
    pair_overlap = sorted(set(train_pair_ids) & set(evaluation_pair_ids))
    prompt_overlap = sorted(set(train_prompt_ids) & set(evaluation_prompt_ids))
    checks = {"no_pair_overlap": not pair_overlap, "no_prompt_overlap": not prompt_overlap, "valid_ratio": audit["valid_ratio"] >= minimum_valid_ratio, "distinct_responses": audit["identical_response_count"] == 0}
    return {"admitted": all(checks.values()), "pair_overlap": pair_overlap, "prompt_overlap": prompt_overlap, "train_pair_ids": train_pair_ids, "evaluation_pair_ids": evaluation_pair_ids, "train_prompt_ids": train_prompt_ids, "evaluation_prompt_ids": evaluation_prompt_ids, "failed_checks": [name for name, passed in checks.items() if not passed]}

if RUN_MODE == "real_gpu":
    from datasets import load_dataset
    from huggingface_hub import HfApi

    import random

    dataset_commit = HfApi().dataset_info(PREFERENCE_DATASET_ID, revision=PREFERENCE_DATASET_REVISION).sha
    train_pool = load_dataset(PREFERENCE_DATASET_ID, split=f"train[:{TRAIN_POOL_SIZE}]", revision=dataset_commit)
    evaluation_pool = load_dataset(PREFERENCE_DATASET_ID, split=f"test[:{EVALUATION_POOL_SIZE}]", revision=dataset_commit)
    selector = random.Random(SEED)
    train_indices = sorted(selector.sample(range(len(train_pool)), TRAIN_PAIRS))
    evaluation_indices = sorted(selector.sample(range(len(evaluation_pool)), EVALUATION_PAIRS))
    train_records = [dict(train_pool[index]) for index in train_indices]
    evaluation_records = [dict(evaluation_pool[index]) for index in evaluation_indices]
    all_audit = audit_preference_records(train_records + evaluation_records)
    train_pair_ids = [stable_text_hash(preference_record_to_text(row)) for row in train_records]
    evaluation_pair_ids = [stable_text_hash(preference_record_to_text(row)) for row in evaluation_records]
    train_prompt_ids = [stable_text_hash((preference_record_to_text(row)[0],)) for row in train_records]
    evaluation_prompt_ids = [stable_text_hash((preference_record_to_text(row)[0],)) for row in evaluation_records]
    partition = check_preference_partition_for_run(train_pair_ids, evaluation_pair_ids, train_prompt_ids, evaluation_prompt_ids, all_audit, GATES["minimum_valid_ratio"])
    if not partition["admitted"]:
        raise RuntimeError(f"偏好数据未通过准入：{partition['failed_checks']}")
    print({"dataset_commit": dataset_commit, "audit": all_audit, "partition": partition})
```

### 5.4 Execute the fixed DPO candidate and save complete evidence

The policy model and the reference model are initialized from the same SFT adapter; the reference model is frozen, and the policy model is updated under a fixed `beta` and number of steps.

```python
if RUN_MODE == "real_gpu":
    from transformers import AutoTokenizer

    model_id = sft_manifest["model"]["id"]
    model_commit = sft_manifest["model"]["resolved_commit"]
    sft_adapter = sft_manifest["artifacts"]["adapter"]["path"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=model_commit)
    run_evidence = run_dpo_delivery(
        model_id=model_id, revision=model_commit, sft_adapter_path=sft_adapter,
        tokenizer=tokenizer, train_records=train_records, evaluation_records=evaluation_records,
        max_length=MAX_LENGTH, update_steps=UPDATE_STEPS, beta=BETA,
        learning_rate=LEARNING_RATE, seed=SEED, dtype_name=DTYPE,
        artifact_directory=ARTIFACT_DIR,
    )
    record = {
        "schema_version": SCHEMA_VERSION, "semantic_id": SEMANTIC_ID,
        "environment_profile": PROFILE_ID, "run_mode": RUN_MODE, "run_label": RUN_LABEL,
        "sft_manifest": str(SFT_MANIFEST),
        "dataset": {"id": PREFERENCE_DATASET_ID, "requested_revision": PREFERENCE_DATASET_REVISION, "resolved_commit": dataset_commit},
        "partition": partition, "audit": all_audit,
        "workload": {"train_pairs": TRAIN_PAIRS, "evaluation_pairs": EVALUATION_PAIRS, "train_pool_size": TRAIN_POOL_SIZE, "evaluation_pool_size": EVALUATION_POOL_SIZE, "train_indices": train_indices, "evaluation_indices": evaluation_indices, "max_length": MAX_LENGTH, "update_steps": UPDATE_STEPS, "beta": BETA, "seed": SEED},
        "gates": GATES, "evidence": run_evidence,
    }
    save_json_record(EVIDENCE_PATH, record)
    print({"evidence_path": str(EVIDENCE_PATH), "comparison": run_evidence["comparison"]})
else:
    print({"run_mode": RUN_MODE, "next_action": "确认数据和门槛后改为 real_gpu"})
```

### 5.5 Read the results independently and judge the candidate

```python
def decide_dpo_candidate_for_run(evidence, gates, partition):
    comparison = evidence["comparison"]
    sequence_contract = evidence["sequence_contract"]
    checks = {
        "partition": partition["admitted"],
        "execution": evidence["status"] == "ok",
        "accuracy_gain": comparison["preference_accuracy_gain"] >= gates["minimum_accuracy_gain"],
        "margin_gain": comparison["margin_mean_gain"] >= gates["minimum_margin_gain"],
        "margin_floor": comparison["margin_floor_gain"] >= gates["minimum_margin_floor_gain"],
        "prompt_coverage": sequence_contract["prompt_truncation_ratio"] <= gates["maximum_prompt_truncation_ratio"],
        "response_coverage": sequence_contract["response_truncation_ratio"] <= gates["maximum_response_truncation_ratio"],
        "memory": evidence["resources"]["peak_allocated_bytes"] <= gates["maximum_peak_allocated_bytes"],
        "artifact": bool(evidence.get("artifact", {}).get("path")) and bool(evidence.get("artifact", {}).get("sha256")),
    }
    if not checks["partition"] or not checks["execution"] or not checks["artifact"]:
        decision = "reject"
    elif not all(checks.values()):
        decision = "tune"
    else:
        decision = "accept"
    return {"decision": decision, "failed_checks": [name for name, passed in checks.items() if not passed]}

if EVIDENCE_PATH.exists():
    record = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    decision = decide_dpo_candidate_for_run(record["evidence"], record["gates"], record["partition"])
    print({"decision": decision, "baseline": record["evidence"]["baseline"], "candidate": record["evidence"]["candidate"], "resources": record["evidence"]["resources"]})
```

### 5.6 Form the offline DPO candidate manifest

84 and 85 are parallel candidate branches. This candidate manifest is handed to 86 to verify the lifecycle, recovery, and handoff status, and is not a prerequisite input for 85; the final adoption judgment is completed by Part 05 after unified quality, safety, robustness, and cost evaluation.

| Decision item | Measured evidence | Result | Next action |
|:---|:---|:---|:---|
| Data and isolation | All 40 preference pairs are valid; training and evaluation task inputs do not overlap | Pass | Keep the current snapshot identity |
| Preference quality | Preference accuracy stays at 0.5625; mean margin +0.0022, worst margin -0.0036 | Passes the quality lower bound | Do not adopt automatically on this basis |
| Sequence coverage | At the 1024 limit, the task input truncation rate is 5% and the response truncation rate is 0 | Pass | Fix the current length and data snapshot |
| Project decision | The adapter, resources, and independent preference evidence are complete | `accept` | Hand to 86 for lifecycle handoff |

`dpo_offline_len1024_v5` completed 12 updates. Preference accuracy stays at 0.5625, the mean preference margin increases by 0.0022, and the worst margin decreases by 0.0036; peak allocated GPU memory is about 6.49 GiB and peak reserved GPU memory is about 10.13 GiB. Training–evaluation isolation remains passing, the task input truncation rate drops from 27.5% in v4 to 5%, and the response truncation rate is 0, so all candidate gates pass and the conclusion is `accept`. This conclusion applies only to the current SFT baseline, preference snapshot, 12 updates, and 1024 sequence limit.

**Current registration result**

| Field | Registered content |
| --- | --- |
| Project and label | Section 84 offline DPO; `dpo_offline_len1024_v5` |
| Run conditions | Current SFT baseline; 40 preference pairs; 12 updates; sequence limit 1024 |
| Raw evidence | [DPO evidence](../../benchmarks/results/84_dpo_preference/dpo_evidence_dpo_offline_len1024_v5.json) |
| Official evidence | The DPO evidence stores the preference quality, resources, isolation, and truncation metrics |
| Manifest and handoff | [Candidate manifest](../../benchmarks/results/84_dpo_preference/dpo_manifest_dpo_offline_len1024_v5.json); the local adapter is recorded by the manifest |
| Conclusion | `accept`: the candidate is handed to section 86 to verify the lifecycle and does not mean the final algorithm adoption is complete |

```python
if RUN_MODE == "real_gpu":
    record = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
    decision = decide_dpo_candidate_for_run(record["evidence"], record["gates"], record["partition"])
    manifest = {
        "schema_version": SCHEMA_VERSION, "semantic_id": SEMANTIC_ID,
        "run_label": RUN_LABEL, "decision": decision["decision"],
        "decision_details": decision,
        "source_evidence": str(EVIDENCE_PATH), "sft_manifest": str(SFT_MANIFEST),
        "evidence_window_index": EVIDENCE_WINDOW_INDEX,
        "source_policy_version": sft_manifest["artifacts"]["adapter"]["sha256"],
        "evaluation_version": record["dataset"]["resolved_commit"],
        "policy_version": record["evidence"]["artifact"]["sha256"],
        "quality": {"baseline": record["evidence"]["baseline"], "candidate": record["evidence"]["candidate"], "comparison": record["evidence"]["comparison"]},
        "resources": record["evidence"]["resources"],
        "artifacts": {"adapter": record["evidence"]["artifact"]},
        "next_consumer": "PT-POST-TRAINING-LIFECYCLE",
    }
    save_json_record(MANIFEST_PATH, manifest)
    print({"manifest_path": str(MANIFEST_PATH), "decision": decision["decision"]})
```

## Related Reading

- [DPO original paper](https://arxiv.org/abs/2305.18290)
- [TRL DPO Trainer documentation](https://huggingface.co/docs/trl/dpo_trainer)
- [UltraFeedback Binarized dataset card](https://huggingface.co/datasets/trl-lib/ultrafeedback_binarized)
- [Part 02 · 86 Online Post-Training Lifecycle and Recovery](./86_DPO_Online_Benchmark.md)