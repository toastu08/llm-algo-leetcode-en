# 64. SFT Data Quality Project | SFT 数据质量项目

**Difficulty:** Hard | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `supervised fine-tuning`, `data admission`, `independent evaluation` | **Audience:** post-training project learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/64_SFT_Data_Quality_Project.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

A batch of demonstrations loading successfully does not mean it can be used for training: an empty response may leave only the end marker to participate in supervision, duplicate records change sample weights, and training and evaluation containing the same task makes the score lose independence. Data admission needs to consider these risks together, rather than relying on average length or a single overall quality score.

This section fixes the dataset version, tokenizer, template, and training/evaluation split, counts empty responses, duplicates, truncation, and evaluation-task overlap, and then decides whether this batch of data can be used for training. After it passes, the specific samples and processing configuration are saved, and later LoRA or QLoRA selection can read the same batch of data.

**Keywords:** `SFT`, `data admission`, `split leakage`, `valid supervised tokens`, `data admission manifest`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **CPU exercise:** use [BASE-CPU](../guide.md#base-cpu) to run Step 4 and the tests.
- **Real data audit:** reuse the data and tokenization dependencies of [PT-SFT-CUDA](../topic_discussion/post_training_optimization/quickstart.md#pt-sft-cuda-quickstart); this experiment does not load model weights or call the GPU. See Step 5 for the environment and input configuration.

---

## Prerequisite Reading

First determine the supervision targets, window handling, and record identity, then audit the complete data version.

- [Part 02 · 13 SFT Supervision and Loss](./13_SFT_Training_Loop.md)
- [Part 02 · 30 Long-Context Fine-Tuning Mechanism](./30_Long_Context_Fine_Tuning.md)
- [Part 02 · 32 SFT Data Contract and Leakage Audit](./32_Data_Engineering_for_SFT.md)

---
## Step 1: From candidate data to a trainable snapshot

When checking a batch of data, first record the dataset version and sample indices, then count how many tokens in the responses still participate in the loss under the fixed template, tokenizer, and maximum length. Then check duplicate records and training/evaluation task overlap to decide whether training is allowed. The sample set frozen after the checks pass is called the training snapshot; the data manifest records the source commit, tokenizer, length, split members, and their hashes, so that later experiments can find the same set.

The audit of the raw candidates and the audit of the cleaned snapshot are kept separately. Even if the final set passes, the original empty responses, the number removed, and the cleaning rules still help explain how the data changed.

| Stage | Input | Question to answer | Output |
|:---|:---|:---|:---|
| Record source | Fixed source, raw samples, and source indices | Which batch of records this corresponds to | Data version, sample indices, and source indices |
| Supervision audit | Fixed template, tokenizer, and maximum length | Whether responses are complete and valid targets are retained | Facts about empty supervision, duplicates, and truncation |
| Cleaning and splitting | Retained records and a fixed random seed | Whether training and evaluation are reproducible and task-isolated | Two member sets and their hashes |
| Trainability decision | Audit metrics and preset gates | Whether to allow training or keep repairing | Decision, failure reasons, and data manifest |

![SFT data quality project relationship diagram](../public/02_PyTorch_Algorithms/64_sft_data_quality_flow.svg)

## Step 2: Fix tokenization and truncation, and count duplicates and supervision

The sequences registered in this project use a manual instruction template: the prompt and response are tokenized separately, the response has an end marker appended, and then they are concatenated and truncated by maximum length. The audit and later training use the same construction, so the supervision count can correspond to the training labels. This differs from "using the model chat template, tokenizing the whole sequence, and then locating the response"; when switching the construction, the length and supervision must be re-audited rather than reusing the old counts.

The original order is also part of the selected source version: first fix the commit and source indices, then split the sets with a fixed seed after cleaning. A hash is a stable digest of the content or member manifest, used to check identity; the task-input hash contains only the instruction and context, while the full-sample hash also contains the response. For example, changing only the response to the same question does not count as a full-sample duplicate, but it may still leak across splits.

| Audit metric | Computation object | Effect on admission |
|:---|:---|:---|
| Empty instruction, empty response | Normalized text fields | Blocks directly; having only the end marker does not equal a valid demonstration response |
| Zero supervised tokens | The response and end marker retained after concatenation and truncation | Blocks when there is no learnable target |
| Training/evaluation task overlap | The joint identity of instruction and context | Blocks independent evaluation when there is overlap |
| Full-sample duplicate ratio | The joint identity of instruction, context, and response | Clean and re-audit when it exceeds the limit |
| Truncation ratio | Complete sequences under the same tokenizer and length protocol | Check the demonstration length and window policy when it exceeds the limit |
| Evaluation sample count | Evaluation members after the fixed split | Fill in when below the lower bound; the count alone does not mean the task-type coverage is complete |

## Step 3: Decide whether the data can train and whether a cleaned version can replace the old one

An empty instruction, an empty response, zero supervision, split leakage, or missing evaluation blocks training, and the status is reject (`reject`); only when the duplicate ratio or truncation ratio exceeds the limit is the status tune (`tune`). Only when all gates pass is the snapshot accepted (`accept`) and frozen. The status decides whether work can continue, and all failure items decide what to fix first; an improvement in one risk cannot offset another risk.

Forming a qualified snapshot for the first time and replacing an existing version are two different judgments. When replacing, the data source, processing rules, tokenizer version, and maximum length must be identical; the evaluation sample count must not decrease, the ratio of samples retained after cleaning must reach the lower bound, and the original problems must also be resolved. The same evaluation count does not mean the same members: if the members are re-split, a new manifest should be registered, and it cannot be claimed that later quality comparisons use the same frozen evaluation set.

| Status or judgment | Trigger condition | Can enter training | Next action |
|:---|:---|:---|:---|
| Reject | A supervision, leakage, or evaluation blocker exists | No | Repair the blockers and re-audit |
| Tune | No blockers, but duplicates or truncation exceed the limit | No | Clean or adjust the policy, then re-audit |
| Accept | All gates pass | Yes | Freeze the members and sequence protocol, and deliver the data manifest |
| Cleaned-version replacement | Same source and processing configuration, evaluation sample count not reduced, retention ratio meets the limit, original problems resolved, and the new version passes all checks | Usable when the new version passes | Adopt the new version only when all replacement conditions hold; otherwise keep the old version's original status |
| No deliverable snapshot | No candidate is simultaneously accepted, has a complete manifest, and has no failure items | No | Fill in the evidence or repair and re-audit |

![SFT data quality admission decision](../public/02_PyTorch_Algorithms/64_sft_data_quality_decision.svg)

## Step 4: Implement data admission and version handoff

This problem provides data check results, pre- and post-cleaning versions, and candidate sample sets. The skeleton provides input validation, failure reasons, and sorting; you will decide whether training is possible when multiple problems occur together, whether a cleaned version can replace the old version, and which candidates can be used for training. The tests cover threshold equality, invalid ratios, resolving only the duplicate problem, tokenizer configuration changes, and a missing manifest.

| Task and purpose | Known conditions | Completion criterion | Test verification |
|:---|:---|:---|:---|
| TODO 1: Decide the data admission status | The complete list of blockers and repairable items | Blockers take priority; accept only when all pass | Combined risks, threshold equality, and invalid facts |
| TODO 2: Decide whether the cleaned version can replace the old one | Source, rules, tokenizer, length, retention, and risk changes | Same source and processing configuration, original problems resolved, evaluation sample count not reduced, and retention ratio meets the limit | Resolving only the duplicate problem can still replace; source or tokenizer configuration changes, new problems, and insufficient sample retention block replacement |
| TODO 3: Select data versions usable for training | Admission status, manifest completeness, and failure items | All three agree before entering the sorting provided by the skeleton | A large sample does not hide risk, a missing manifest is excluded, and a duplicate version is rejected |


```python
import math
from typing import Any, Dict, List

```


```python
def _validate_admission_inputs(audit: Dict[str, Any], limits: Dict[str, float]) -> None:
    """Reject invalid counts, non-finite ratios, and invalid thresholds before comparing gates."""
    for name in ("empty_instruction_count", "empty_response_count", "zero_supervision_count", "split_leakage_count", "evaluation_count"):
        if type(audit[name]) is not int or audit[name] < 0:
            raise ValueError(f"{name} 必须为非负整数")
    for name in ("duplicate_ratio", "truncation_ratio"):
        if not math.isfinite(audit[name]) or not 0 <= audit[name] <= 1:
            raise ValueError(f"{name} 必须为[0, 1]内的有限比例")
    count = limits["minimum_evaluation_count"]
    if type(count) is not int or count <= 0:
        raise ValueError("最低评测样本数必须为正整数")
    for name in ("maximum_duplicate_ratio", "maximum_truncation_ratio"):
        if not math.isfinite(limits[name]) or not 0 <= limits[name] <= 1:
            raise ValueError(f"{name} 必须为[0, 1]内的有限比例")


def decide_data_admission(audit: Dict[str, Any], limits: Dict[str, float]) -> Dict[str, Any]:
    """Decide from the audit facts whether the training snapshot can be frozen, and keep all failure reasons."""
    _validate_admission_inputs(audit, limits)
    hard_failures = {
        "empty_instruction": audit["empty_instruction_count"] > 0,
        "empty_response": audit["empty_response_count"] > 0,
        "zero_supervision": audit["zero_supervision_count"] > 0,
        "split_leakage": audit["split_leakage_count"] > 0,
        "missing_evaluation": audit["evaluation_count"] < limits["minimum_evaluation_count"],
    }
    soft_failures = {
        "duplicate_ratio": audit["duplicate_ratio"] > limits["maximum_duplicate_ratio"],
        "truncation_ratio": audit["truncation_ratio"] > limits["maximum_truncation_ratio"],
    }
    hard_failure_names = [name for name, failed in hard_failures.items() if failed]
    soft_failure_names = [name for name, failed in soft_failures.items() if failed]
    # ==========================================
    # TODO 1: Decide the data admission status
    # ==========================================
    # decision = ???  # reject/tune/accept; blockers take priority, and training is allowed only after all failures are cleared.
    raise NotImplementedError("TODO 1：判断数据准入状态")
    actions = {
        "reject": "repair_blockers_and_reaudit",
        "tune": "clean_and_reaudit",
        "accept": "freeze_training_snapshot",
    }
    return {
        "decision": decision, "next_action": actions[decision],
        "hard_failures": hard_failure_names, "soft_failures": soft_failure_names,
    }


def check_cleaned_snapshot_transition(
    before: Dict[str, Any], after: Dict[str, Any], minimum_retained_ratio: float,
) -> Dict[str, Any]:
    """Check whether the risks are resolved and enough data is retained under the same source and sequence protocol."""
    if not math.isfinite(minimum_retained_ratio) or not 0 <= minimum_retained_ratio <= 1:
        raise ValueError("最低保留率必须为[0, 1]内的有限数")
    for snapshot in (before, after):
        for name in ("sample_count", "evaluation_count", "max_length"):
            if type(snapshot[name]) is not int or snapshot[name] < 0:
                raise ValueError(f"{name} 必须为非负整数")
        if snapshot["sample_count"] == 0 or snapshot["max_length"] == 0:
            raise ValueError("样本总数与最大长度必须大于零")
        if snapshot["evaluation_count"] > snapshot["sample_count"]:
            raise ValueError("评测样本数不能大于总样本数")
        if snapshot["decision"] not in {"reject", "tune", "accept"}:
            raise ValueError("未知准入状态")
        if any(not snapshot[name] for name in ("source_revision", "rule_version", "tokenizer_revision")):
            raise ValueError("数据来源、规则与分词器版本必须完整")
    if after["sample_count"] > before["sample_count"]:
        raise ValueError("清洗不能增加来源样本，扩充数据应另建版本")
    same_lineage = before["source_revision"] == after["source_revision"]
    same_rules = (
        before["rule_version"] == after["rule_version"]
        and before["tokenizer_revision"] == after["tokenizer_revision"]
        and before["max_length"] == after["max_length"]
    )
    evaluation_preserved = after["evaluation_count"] >= before["evaluation_count"]
    retained_ratio = after["sample_count"] / before["sample_count"]
    before_failures = set(before.get("hard_failures", [])) | set(before.get("soft_failures", []))
    after_failures = set(after.get("hard_failures", [])) | set(after.get("soft_failures", []))
    resolved_failures = before_failures - after_failures
    introduced_failures = after_failures - before_failures
    stage_transition = before["decision"] != "accept" and after["decision"] == "accept"
    # ==========================================
    # TODO 2: Decide whether the cleaned version can replace the old one
    # ==========================================
    # identity_compatible = ???  # bool; the data source, processing rules, tokenizer version, and maximum length are identical.
    # risks_repaired = ???  # bool; the old risks are actually resolved and the new version has no remaining risks.
    # eligible = ???  # bool; the source and tokenizer configuration are the same, the old problems are resolved, the evaluation sample count is not reduced, the retention ratio meets the limit, and the new version passes the checks.
    raise NotImplementedError("TODO 2：判断清洗版本能否替换")
    return {
        "eligible": eligible, "same_lineage": same_lineage, "same_rules": same_rules,
        "evaluation_preserved": evaluation_preserved, "retained_ratio": retained_ratio,
        "resolved_failures": sorted(resolved_failures),
        "introduced_failures": sorted(introduced_failures),
    }


def select_training_snapshot(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Filter versions with a complete manifest and no failure items, then select by sample count and version stability."""
    eligible = []
    seen_revisions = set()
    for candidate in candidates:
        if not isinstance(candidate["revision"], str) or not candidate["revision"].strip():
            raise ValueError("快照版本标识必须非空")
        if candidate["revision"] in seen_revisions:
            raise ValueError("候选版本标识重复，无法唯一交接")
        seen_revisions.add(candidate["revision"])
        if type(candidate["manifest_complete"]) is not bool:
            raise ValueError("清单完整性必须为布尔值")
        if type(candidate["sample_count"]) is not int or candidate["sample_count"] <= 0:
            raise ValueError("快照样本数必须为正整数")
        failures = candidate.get("hard_failures", []) + candidate.get("soft_failures", [])
        # ==========================================
        # TODO 3: Select data versions usable for training
        # ==========================================
        # handoff_allowed = ???  # bool; the admission status, manifest completeness, and failure list agree.
        raise NotImplementedError("TODO 3：筛选可用于训练的数据版本")
        if handoff_allowed:
            eligible.append(candidate)
    if not eligible:
        raise ValueError("没有通过准入且清单完整的数据版本")
    return sorted(eligible, key=lambda item: (-item["sample_count"], item["revision"]))[0]

```

## Test

Check admission priority, cleaning-risk resolution, identity comparability, and handoff eligibility; also cover invalid facts and boundary values.


```python
def _data_admission_fixture():
    """Construct a data audit with no blockers and fixed gates."""
    limits = {
        "minimum_evaluation_count": 2,
        "maximum_duplicate_ratio": 0.02,
        "maximum_truncation_ratio": 0.10,
    }
    clean = {
        "empty_instruction_count": 0,
        "empty_response_count": 0,
        "zero_supervision_count": 0,
        "split_leakage_count": 0,
        "evaluation_count": 16,
        "duplicate_ratio": 0.01,
        "truncation_ratio": 0.05,
    }
    return clean, limits


def test_data_admission_priority():
    """Verify the priority of hard failures, soft failures, and the pass status."""
    clean, limits = _data_admission_fixture()
    clean_result = decide_data_admission(clean, limits)
    assert (clean_result["decision"], clean_result["next_action"]) == ("accept", "freeze_training_snapshot")

    duplicate_risk = {**clean, "duplicate_ratio": 0.03}
    assert decide_data_admission(duplicate_risk, limits)["next_action"] == "clean_and_reaudit"
    assert decide_data_admission({**clean, "zero_supervision_count": 1}, limits)["decision"] == "reject"
    assert decide_data_admission({**clean, "split_leakage_count": 1}, limits)["decision"] == "reject"



def test_cleaned_snapshot_transition():
    """Verify that the source is the same before and after cleaning, the evaluation sample count does not decrease, and the sample retention ratio meets the limit."""
    before = {
        "source_revision": "source-a",
        "rule_version": "rules-v1",
        "decision": "reject",
        "tokenizer_revision": "tokenizer-a",
        "max_length": 256,
        "sample_count": 100,
        "evaluation_count": 20,
        "hard_failures": ["split_leakage"],
    }
    after = {**before, "decision": "accept", "sample_count": 92, "hard_failures": []}
    assert check_cleaned_snapshot_transition(before, after, 0.90)["eligible"]
    assert not check_cleaned_snapshot_transition(before, {**after, "source_revision": "source-b"}, 0.90)["eligible"]
    assert not check_cleaned_snapshot_transition(before, {**after, "evaluation_count": 19}, 0.90)["eligible"]
    assert not check_cleaned_snapshot_transition(before, {**after, "sample_count": 89}, 0.90)["eligible"]
    assert not check_cleaned_snapshot_transition(before, {**after, "hard_failures": ["zero_supervision"]}, 0.90)["eligible"]



def test_training_snapshot_selection():
    """Verify selection only from complete admitted versions and stable handling of ties."""
    selected = select_training_snapshot([
        {"revision": "v2", "decision": "accept", "manifest_complete": True, "sample_count": 90},
        {"revision": "v1", "decision": "accept", "manifest_complete": True, "sample_count": 90},
        {"revision": "v3", "decision": "tune", "manifest_complete": True, "sample_count": 120},
    ])
    assert selected["revision"] == "v1"

    try:
        select_training_snapshot([{"revision": "v0", "decision": "reject", "manifest_complete": True, "sample_count": 100}])
    except ValueError:
        pass
    else:
        raise AssertionError("无 accept 候选时必须失败")



test_data_admission_priority()
test_cleaned_snapshot_transition()
test_training_snapshot_selection()
print("所有测试通过！")

def _assert_value_error(callback):
    """Confirm that invalid facts or undeliverable versions are explicitly rejected."""
    try:
        callback()
    except ValueError:
        return
    raise AssertionError("预期ValueError")


def test_soft_only_cleaning_can_advance():
    """A version can advance after duplicate or truncation risks are resolved; the old version need not have had blockers."""
    before = {
        "source_revision": "source-a", "rule_version": "rules-v1",
        "tokenizer_revision": "tokenizer-a", "max_length": 256,
        "decision": "tune", "sample_count": 100, "evaluation_count": 20,
        "hard_failures": [], "soft_failures": ["duplicate_ratio"],
    }
    after = {**before, "decision": "accept", "sample_count": 90, "soft_failures": []}
    assert check_cleaned_snapshot_transition(before, after, 0.9)["eligible"]
    assert not check_cleaned_snapshot_transition(before, {**after, "tokenizer_revision": "tokenizer-b"}, 0.9)["eligible"]
    assert not check_cleaned_snapshot_transition(before, {**after, "max_length": 512}, 0.9)["eligible"]
    assert not check_cleaned_snapshot_transition(before, {**after, "soft_failures": ["truncation_ratio"]}, 0.9)["eligible"]
    _assert_value_error(lambda: check_cleaned_snapshot_transition({**before, "sample_count": 0}, after, 0.9))
    _assert_value_error(lambda: check_cleaned_snapshot_transition(before, after, float("nan")))


def test_all_failures_and_threshold_boundaries():
    """Threshold equality passes, and both kinds of reasons are kept when blockers and repairable risks occur together."""
    clean, limits = _data_admission_fixture()
    boundary = {**clean, "evaluation_count": 2, "duplicate_ratio": 0.02, "truncation_ratio": 0.10}
    assert decide_data_admission(boundary, limits)["decision"] == "accept"
    result = decide_data_admission({**clean, "empty_response_count": 1, "duplicate_ratio": 0.03}, limits)
    assert result["decision"] == "reject"
    assert result["hard_failures"] == ["empty_response"]
    assert result["soft_failures"] == ["duplicate_ratio"]
    for ratio in (float("nan"), float("inf"), -0.1, 1.1):
        _assert_value_error(lambda: decide_data_admission({**clean, "duplicate_ratio": ratio}, limits))
    _assert_value_error(lambda: decide_data_admission({**clean, "evaluation_count": 1.5}, limits))


def test_handoff_excludes_inconsistent_and_incomplete_candidates():
    """A larger candidate cannot use its sample count to offset failure items or a missing manifest."""
    valid = {"revision": "v1", "decision": "accept", "manifest_complete": True, "sample_count": 90}
    bad = {**valid, "revision": "v2", "sample_count": 120, "soft_failures": ["duplicate_ratio"]}
    incomplete = {**valid, "revision": "v3", "sample_count": 130, "manifest_complete": False}
    for pool in ([valid, bad, incomplete], [incomplete, bad, valid]):
        assert select_training_snapshot(pool)["revision"] == "v1"
    _assert_value_error(lambda: select_training_snapshot([bad, incomplete]))
    _assert_value_error(lambda: select_training_snapshot([valid, dict(valid)]))


test_soft_only_cleaning_can_advance()
test_all_failures_and_threshold_boundaries()
test_handoff_excludes_inconsistent_and_incomplete_candidates()

```

🛑 **STOP HERE** 🛑

## Reference Code and Analysis

### Code


```python
def _validate_admission_inputs(audit: Dict[str, Any], limits: Dict[str, float]) -> None:
    """Reject invalid counts, non-finite ratios, and invalid thresholds before comparing gates."""
    for name in ("empty_instruction_count", "empty_response_count", "zero_supervision_count", "split_leakage_count", "evaluation_count"):
        if type(audit[name]) is not int or audit[name] < 0:
            raise ValueError(f"{name} 必须为非负整数")
    for name in ("duplicate_ratio", "truncation_ratio"):
        if not math.isfinite(audit[name]) or not 0 <= audit[name] <= 1:
            raise ValueError(f"{name} 必须为[0, 1]内的有限比例")
    count = limits["minimum_evaluation_count"]
    if type(count) is not int or count <= 0:
        raise ValueError("最低评测样本数必须为正整数")
    for name in ("maximum_duplicate_ratio", "maximum_truncation_ratio"):
        if not math.isfinite(limits[name]) or not 0 <= limits[name] <= 1:
            raise ValueError(f"{name} 必须为[0, 1]内的有限比例")


def decide_data_admission(audit: Dict[str, Any], limits: Dict[str, float]) -> Dict[str, Any]:
    """Decide from the audit facts whether the training snapshot can be frozen, and keep all failure reasons."""
    _validate_admission_inputs(audit, limits)
    hard_failures = {
        "empty_instruction": audit["empty_instruction_count"] > 0,
        "empty_response": audit["empty_response_count"] > 0,
        "zero_supervision": audit["zero_supervision_count"] > 0,
        "split_leakage": audit["split_leakage_count"] > 0,
        "missing_evaluation": audit["evaluation_count"] < limits["minimum_evaluation_count"],
    }
    soft_failures = {
        "duplicate_ratio": audit["duplicate_ratio"] > limits["maximum_duplicate_ratio"],
        "truncation_ratio": audit["truncation_ratio"] > limits["maximum_truncation_ratio"],
    }
    hard_failure_names = [name for name, failed in hard_failures.items() if failed]
    soft_failure_names = [name for name, failed in soft_failures.items() if failed]
    # TODO 1: Decide the data admission status
    decision = "reject" if hard_failure_names else "tune" if soft_failure_names else "accept"
    actions = {
        "reject": "repair_blockers_and_reaudit",
        "tune": "clean_and_reaudit",
        "accept": "freeze_training_snapshot",
    }
    return {
        "decision": decision, "next_action": actions[decision],
        "hard_failures": hard_failure_names, "soft_failures": soft_failure_names,
    }


def check_cleaned_snapshot_transition(
    before: Dict[str, Any], after: Dict[str, Any], minimum_retained_ratio: float,
) -> Dict[str, Any]:
    """Check whether the risks are resolved and enough data is retained under the same source and sequence protocol."""
    if not math.isfinite(minimum_retained_ratio) or not 0 <= minimum_retained_ratio <= 1:
        raise ValueError("最低保留率必须为[0, 1]内的有限数")
    for snapshot in (before, after):
        for name in ("sample_count", "evaluation_count", "max_length"):
            if type(snapshot[name]) is not int or snapshot[name] < 0:
                raise ValueError(f"{name} 必须为非负整数")
        if snapshot["sample_count"] == 0 or snapshot["max_length"] == 0:
            raise ValueError("样本总数与最大长度必须大于零")
        if snapshot["evaluation_count"] > snapshot["sample_count"]:
            raise ValueError("评测样本数不能大于总样本数")
        if snapshot["decision"] not in {"reject", "tune", "accept"}:
            raise ValueError("未知准入状态")
        if any(not snapshot[name] for name in ("source_revision", "rule_version", "tokenizer_revision")):
            raise ValueError("数据来源、规则与分词器版本必须完整")
    if after["sample_count"] > before["sample_count"]:
        raise ValueError("清洗不能增加来源样本，扩充数据应另建版本")
    same_lineage = before["source_revision"] == after["source_revision"]
    same_rules = (
        before["rule_version"] == after["rule_version"]
        and before["tokenizer_revision"] == after["tokenizer_revision"]
        and before["max_length"] == after["max_length"]
    )
    evaluation_preserved = after["evaluation_count"] >= before["evaluation_count"]
    retained_ratio = after["sample_count"] / before["sample_count"]
    before_failures = set(before.get("hard_failures", [])) | set(before.get("soft_failures", []))
    after_failures = set(after.get("hard_failures", [])) | set(after.get("soft_failures", []))
    resolved_failures = before_failures - after_failures
    introduced_failures = after_failures - before_failures
    stage_transition = before["decision"] != "accept" and after["decision"] == "accept"
    # TODO 2: Decide whether the cleaned version can replace the old one
    identity_compatible = same_lineage and same_rules
    risks_repaired = bool(resolved_failures) and not after_failures
    eligible = (
        identity_compatible and risks_repaired and evaluation_preserved
        and retained_ratio >= minimum_retained_ratio and stage_transition
    )
    return {
        "eligible": eligible, "same_lineage": same_lineage, "same_rules": same_rules,
        "evaluation_preserved": evaluation_preserved, "retained_ratio": retained_ratio,
        "resolved_failures": sorted(resolved_failures),
        "introduced_failures": sorted(introduced_failures),
    }


def select_training_snapshot(candidates: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Filter versions with a complete manifest and no failure items, then select by sample count and version stability."""
    eligible = []
    seen_revisions = set()
    for candidate in candidates:
        if not isinstance(candidate["revision"], str) or not candidate["revision"].strip():
            raise ValueError("快照版本标识必须非空")
        if candidate["revision"] in seen_revisions:
            raise ValueError("候选版本标识重复，无法唯一交接")
        seen_revisions.add(candidate["revision"])
        if type(candidate["manifest_complete"]) is not bool:
            raise ValueError("清单完整性必须为布尔值")
        if type(candidate["sample_count"]) is not int or candidate["sample_count"] <= 0:
            raise ValueError("快照样本数必须为正整数")
        failures = candidate.get("hard_failures", []) + candidate.get("soft_failures", [])
        # TODO 3: Select data versions usable for training
        handoff_allowed = candidate["decision"] == "accept" and candidate["manifest_complete"] and not failures
        if handoff_allowed:
            eligible.append(candidate)
    if not eligible:
        raise ValueError("没有通过准入且清单完整的数据版本")
    return sorted(eligible, key=lambda item: (-item["sample_count"], item["revision"]))[0]

```

### Analysis

#### TODO 1: Decide the data admission status

- Empty supervision, split leakage, or missing evaluation blocks training; duplicates or truncation above the limit require cleaning and re-auditing. When both kinds of risk occur together, the status is reject, but the reasons must not keep only one kind.
- The answer chooses the status by the priority of blockers, repairable items, and no failures; the action is bound by the skeleton. The priority and threshold tests cover combined risks, equality boundaries, and non-finite facts.

#### TODO 2: Decide whether the cleaned version can replace the old one

- The source, processing rules, tokenizer version, and maximum length before and after cleaning must be the same; the evaluation sample count must not decrease, the retained-sample ratio must reach the lower bound, and all old problems must be resolved. A version whose only original problem was an exceeded duplicate ratio can also meet the replacement conditions after deduplication.
- Replacement requires all the above conditions at once. The positive case of deduplication only and the counterexamples of changing the tokenizer, changing the maximum length, and introducing new problems distinguish "has been cleaned" from "can replace"; the other cases continue to check the source, evaluation sample count, and retention ratio.

#### TODO 3: Select data versions usable for training

- The admission status being accept, a complete manifest, and no failure items must all hold at the same time. More samples cannot make up for the absence of any of them.
- First filter with these three conditions; sorting is done by the skeleton. The tests provide candidates whose "status says accept but failure items remain" and whose "manifest is missing", confirming that both are excluded; after reversing the input order, the selected version is still the same.
## Step 5: Real data admission experiment

The CPU problem area verifies the admission state machine; the real data experiment fixes the data source, tokenizer version, split rules, and maximum length, records the duplicate ratio, cross-split leakage, truncation ratio, valid supervised tokens, and sample identities, and generates the data admission manifest used by LoRA or QLoRA selection.

| Comparison layer | Input | Main evidence | Output and evidence boundary |
|:---|:---|:---|:---|
| CPU state machine | Manually constructed audit summaries | Gate priority, version replacement, deterministic selection for identical input | Confirms only the admission logic, not real data |
| Real data admission | Fixed data and tokenizer snapshot | Duplicates, leakage, truncation, supervised tokens, identity hashes | Outputs the data admission manifest; does not prove post-training model quality |

The valid stages are `prepare → collect → close`: preparation only reads the contract and dependency status, collection saves the facts, and handoff re-reads and verifies. After modifying 5.1, run in the six-layer order; the preparation stage can run in the base CPU environment.

### 5.1 Run intent and configuration

First prepare the `PT-SFT-CUDA` environment according to the [post-training optimization Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-sft-cuda-quickstart). The experiment reads real data and performs tokenization, splitting, and auditing without updating model parameters; later LoRA, QLoRA, and SFT training can continue to use this environment.

```python
RUN_LABEL = "replace_with_unique_label"  # A new audit uses a unique label; historical labels are only used for registration and reading.
RUN_STAGE = "prepare"  # prepare: only check; collect: collect data facts; close: verify and hand off.

```

### 5.2 Preflight dependencies and data identity

The preparation and reading stages use the CPU; the collection stage reuses the dataset and tokenizer dependencies of [PT-SFT-CUDA](../topic_discussion/post_training_optimization/quickstart.md#pt-sft-cuda-quickstart) and does not load model weights. The fixed contract is read from the project registry; the requested versions of the dataset and tokenizer are resolved to immutable commits during collection.


```python
import hashlib
import importlib
import importlib.util
import json
import re
from pathlib import Path

from tools.project_runtime import bootstrap_project_root
import tools.post_training_project_runtime as data_runtime

data_runtime = importlib.reload(data_runtime)
PROJECT_ROOT = bootstrap_project_root()
registry = json.loads((PROJECT_ROOT / "benchmarks/project_registry/part02.json").read_text(encoding="utf-8"))
project_entry = next(item for item in registry["projects"] if item["semantic_id"] == "PT-SFT-DATA-QUALITY")
CONTRACT = json.loads((PROJECT_ROOT / project_entry["default_experiment_contract"]).read_text(encoding="utf-8"))
if RUN_STAGE not in {"prepare", "collect", "close"}:
    raise ValueError("RUN_STAGE 必须为 prepare、collect 或 close")
if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", RUN_LABEL):
    raise ValueError("标签只允许字母、数字、下划线与连字符，最多96个字符")
if RUN_STAGE != "prepare" and RUN_LABEL == "replace_with_unique_label":
    raise ValueError("采集或交接前请设置唯一 RUN_LABEL")
RESULTS_DIR = PROJECT_ROOT / "benchmarks/results/64_sft_data_quality"
RESULT_PATH = RESULTS_DIR / f"sft_data_admission_{RUN_LABEL}.json"
MANIFEST_PATH = RESULTS_DIR / f"sft_data_manifest_{RUN_LABEL}.json"
RECEIPT_PATH = RESULTS_DIR / f"sft_data_registration_{RUN_LABEL}.json"
required_packages = ("datasets", "transformers", "huggingface_hub")
missing_packages = [name for name in required_packages if importlib.util.find_spec(name) is None]
if RUN_STAGE == "collect":
    if missing_packages:
        raise ModuleNotFoundError(f"缺少依赖：{missing_packages}；请执行 PT-SFT-CUDA Quickstart")
    if any(path.exists() for path in (RESULT_PATH, MANIFEST_PATH, RECEIPT_PATH)):
        raise FileExistsError("同名资产已存在；完成采集后使用close，重新采集需更换标签")
if RUN_STAGE == "close" and not RESULT_PATH.is_file():
    raise FileNotFoundError(f"缺少本次采集证据：{RESULT_PATH}")
print({"stage": RUN_STAGE, "profile": CONTRACT["environment_profile"],
       "collection_dependencies_missing": missing_packages, "contract": project_entry["default_experiment_contract"],
       "result_path": str(RESULT_PATH), "formal_assets_written": False})

```

### 5.3 Fixed admission gates

| Gate | Condition | Failure status |
|:---|:---|:---|
| Valid supervision | Empty response count and zero supervised-token count are both 0 | `reject` |
| Independent evaluation | Cross-split input overlap is 0 and the evaluation sample count meets the limit | `reject` |
| Duplicate risk | The full-sample duplicate ratio does not exceed the threshold | `tune` |
| Length risk | The tokenizer truncation ratio does not exceed the threshold | `tune` |

```python
DATASET_ID = CONTRACT["dataset"]["id"]
DATASET_REVISION = CONTRACT["dataset"]["requested_revision"]
MODEL_ID = CONTRACT["tokenizer"]["id"]
MODEL_REVISION = CONTRACT["tokenizer"]["requested_revision"]
SAMPLE_COUNT = CONTRACT["workload"]["sample_count"]
TRAIN_COUNT = CONTRACT["workload"]["train_count"]
MAX_LENGTH = CONTRACT["workload"]["max_length"]
SEED = CONTRACT["workload"]["seed"]
LIMITS = CONTRACT["limits"]
SCHEMA_VERSION = CONTRACT["schema_version"]
SEMANTIC_ID = CONTRACT["semantic_id"]
PROFILE_ID = CONTRACT["environment_profile"]
CONTRACT_SHA256 = hashlib.sha256(data_runtime.json_record_bytes(CONTRACT)).hexdigest()
if not (0 < TRAIN_COUNT < SAMPLE_COUNT and MAX_LENGTH >= 8
        and 0 < LIMITS["minimum_evaluation_count"] <= SAMPLE_COUNT - TRAIN_COUNT
        and all(0 <= LIMITS[key] <= 1 for key in ("maximum_duplicate_ratio", "maximum_truncation_ratio"))):
    raise ValueError("固定合同中的规模或门槛无效")

def apply_data_admission_limits(audit, limits):
    """Map real audit facts to a fixed reject, tune, or accept."""
    hard_failures = {
        "empty_instruction": audit["empty_instruction_count"] > 0,
        "empty_response": audit["empty_response_count"] > 0,
        "zero_supervision": audit["zero_supervision_count"] > 0,
        "split_leakage": audit["split_leakage_count"] > 0,
        "missing_evaluation": audit["evaluation_count"] < limits["minimum_evaluation_count"],
    }
    soft_failures = {
        "duplicate_ratio": audit["duplicate_ratio"] > limits["maximum_duplicate_ratio"],
        "truncation_ratio": audit["truncation_ratio"] > limits["maximum_truncation_ratio"],
    }
    hard_gate_passed = not any(hard_failures.values())
    soft_gate_passed = not any(soft_failures.values())
    decision = "reject" if not hard_gate_passed else "accept" if soft_gate_passed else "tune"
    return {
        "decision": decision,
        "hard_gate_passed": hard_gate_passed,
        "soft_gate_passed": soft_gate_passed,
        "hard_failures": [name for name, failed in hard_failures.items() if failed],
        "soft_failures": [name for name, failed in soft_failures.items() if failed],
    }

print({"workload": CONTRACT["workload"], "limits": LIMITS,
       "sequence_protocol": CONTRACT["sequence_protocol"], "contract_sha256": CONTRACT_SHA256})

```

### 5.4 Run the real data audit and save raw evidence

`collect` reads the fixed-size data and tokenizer from the cache or remote repository. After cleaning, the retained samples are shuffled with a fixed seed and then split into training and evaluation sets; the raw audit and the post-cleaning audit are saved together, including source indices, sample identities, and split hashes. This stage saves only collection evidence.


```python
if RUN_STAGE == "collect":
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    dataset_commit = HfApi().dataset_info(DATASET_ID, revision=DATASET_REVISION).sha
    model_commit = HfApi().model_info(MODEL_ID, revision=MODEL_REVISION).sha
    dataset = load_dataset(DATASET_ID, split=f"train[:{SAMPLE_COUNT}]", revision=dataset_commit)
    records = [dict(row) for row in dataset]
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=model_commit,
        local_files_only=False,
    )
    raw_audit = data_runtime.audit_sft_records(records, tokenizer, max_length=MAX_LENGTH, train_count=TRAIN_COUNT)
    raw_admission = apply_data_admission_limits(raw_audit, LIMITS)

    import random

    accepted_rows = []
    seen_sample_ids = set()
    for source_index, row in enumerate(records):
        instruction = data_runtime.normalized_text(row.get("instruction"))
        context = data_runtime.normalized_text(row.get("input"))
        response = data_runtime.normalized_text(row.get("output"))
        sample_id = data_runtime.stable_text_hash((instruction, context, response))
        if not instruction or not response or sample_id in seen_sample_ids:
            continue
        seen_sample_ids.add(sample_id)
        accepted_rows.append((source_index, row, sample_id))

    random.Random(SEED).shuffle(accepted_rows)
    cleaned_records = [row for _, row, _ in accepted_rows]
    cleaned_train_count = min(
        TRAIN_COUNT, len(cleaned_records) - int(LIMITS["minimum_evaluation_count"]),
    )
    if cleaned_train_count <= 0:
        raise RuntimeError("清洗后样本不足，无法同时保留训练样本和最低数量的评测样本")
    audit = data_runtime.audit_sft_records(
        cleaned_records, tokenizer, max_length=MAX_LENGTH, train_count=cleaned_train_count,
    )
    admission = apply_data_admission_limits(audit, LIMITS)
    accepted_indices = [source_index for source_index, _, _ in accepted_rows]
    accepted_sample_ids = [sample_id for _, _, sample_id in accepted_rows]
    train_sample_ids = accepted_sample_ids[:cleaned_train_count]
    evaluation_sample_ids = accepted_sample_ids[cleaned_train_count:]
    record = {
        "schema_version": SCHEMA_VERSION,
        "semantic_id": SEMANTIC_ID,
        "environment_profile": PROFILE_ID,
        "run_mode": "real_data",
        "run_label": RUN_LABEL,
        "source_revision": dataset_commit,
        "rule_version": CONTRACT["rule_version"],
        "measurement_version": CONTRACT["measurement_version"],
        "sequence_protocol": CONTRACT["sequence_protocol"],
        "contract_sha256": CONTRACT_SHA256,
        "dataset": {"id": DATASET_ID, "requested_revision": DATASET_REVISION, "resolved_commit": dataset_commit},
        "tokenizer": {"id": MODEL_ID, "requested_revision": MODEL_REVISION, "resolved_commit": model_commit},
        "workload": dict(CONTRACT["workload"]),
        "limits": LIMITS,
        "raw_audit": raw_audit,
        "raw_admission": raw_admission,
        "cleaning": {
            "rule": "drop_empty_instruction_response_and_exact_duplicates",
            "removed_count": len(records) - len(cleaned_records),
            "retained_ratio": len(cleaned_records) / len(records),
        },
        "snapshot": {
            "train_record_indices": accepted_indices[:cleaned_train_count],
            "evaluation_record_indices": accepted_indices[cleaned_train_count:],
            "train_sample_ids": train_sample_ids,
            "evaluation_sample_ids": evaluation_sample_ids,
            "train_sample_ids_hash": data_runtime.stable_text_hash(train_sample_ids),
            "evaluation_sample_ids_hash": data_runtime.stable_text_hash(evaluation_sample_ids),
        },
        "audit": audit,
        "quality": {"independent_evaluation": admission["hard_gate_passed"]},
        "decision": admission["decision"],
        "decision_details": admission,
        "admission": admission,
    }
    data_runtime.validate_sft_admission_record(record, CONTRACT, RUN_LABEL, apply_data_admission_limits)
    data_runtime.publish_json_record(RESULT_PATH, record)
    print({"result_path": str(RESULT_PATH), "decision": admission["decision"]})
else:
    print({"stage": RUN_STAGE, "collection": "skipped"})
```

### 5.5 Independently read the results and check the evidence

Re-read the raw JSON, check the run label, source commit, sequence protocol, counts and ratios, split members, and hashes against the fixed contract, and then recompute the admission status and all failure items from the saved facts. `close` can run 5.1–5.6 in order in a new kernel without reusing variables from the collection cell.


```python
if RUN_STAGE in {"collect", "close"}:
    evidence = data_runtime.read_sft_admission_record(
        RESULT_PATH, CONTRACT, RUN_LABEL, apply_data_admission_limits,
    )
    print({"run_label": evidence["run_label"], "decision": evidence["decision"],
           "failed_checks": evidence["admission"]["hard_failures"] + evidence["admission"]["soft_failures"],
           "raw_sample_count": evidence["raw_audit"]["sample_count"],
           "cleaned_sample_count": evidence["audit"]["sample_count"],
           "evaluation_count": evidence["audit"]["evaluation_count"],
           "truncation_ratio": evidence["audit"]["truncation_ratio"],
           "minimum_supervised_tokens": evidence["audit"]["minimum_supervised_tokens"]})
else:
    print({"stage": RUN_STAGE, "evidence_read": "skipped"})

```

### 5.6 Form the decision, register the result, and hand off

`accept` means the data snapshot can enter LoRA or QLoRA selection; `tune` means duplicate samples must be cleaned or the length policy adjusted first; `reject` means the supervision data or the training—evaluation isolation must be repaired first. The data admission manifest stores the adoption status and snapshot identity, while the complete audit metrics are kept in a separate evidence file.

| Decision item | Measured evidence | Result | Next action |
|:---|:---|:---|:---|
| Valid supervision | 511 records retained after removing 1 empty response; zero-supervision samples are 0 | Pass | Use the cleaned snapshot |
| Split isolation | 448 training and 63 evaluation records; cross-split overlap is 0 | Pass | Fix the split hash |
| Duplicates and length | Duplicate ratio 0; truncation ratio 1.17% | Pass | Keep the current length policy |
| Project decision | Sample IDs, source indices, random seed, and split hashes are complete | `accept` | Hand off to the 1.5B QLoRA capacity branch in 65 |

The table below is the archived result under the v1 protocol, using the manual instruction template and the segment-wise tokenization protocol; the real collection result under the v2 contract has not been registered yet. Section 63 continues to read the archived 0.5B manifest, and the capacity branch of section 65 reads the 1.5B manifest below; the two cannot be mixed into the same comparison identity.

Only `close` writes the registration receipt, and only `accept` generates the downstream manifest. The receipt binds the SHA256 of the evidence and the manifest; repeated handoff of the same evidence reuses the files, an interrupted handoff can fill in a missing manifest or receipt, and the same name with different content stops.

**Current registration result**

| Field | Registered content |
| --- | --- |
| Project and label | Section 64 SFT data admission; `alpaca_qwen25_15b_v1` |
| Run conditions | Qwen2.5-1.5B tokenizer; 512 raw records; fixed training/evaluation split |
| Raw evidence | [Data audit](../../benchmarks/results/64_sft_data_quality/sft_data_admission_alpaca_qwen25_15b_v1.json) |
| Formal evidence | The data audit stores duplicate, truncation, supervision, and cross-split isolation metrics |
| Manifest and handoff | [Data manifest](../../benchmarks/results/64_sft_data_quality/sft_data_manifest_alpaca_qwen25_15b_v1.json) |
| Conclusion | `accept`: allowed to enter the 1.5B QLoRA capacity branch in section 65 |

```python
if RUN_STAGE == "close":
    registration = data_runtime.close_sft_admission(
        PROJECT_ROOT, RESULT_PATH, MANIFEST_PATH, RECEIPT_PATH,
        CONTRACT, RUN_LABEL, apply_data_admission_limits,
    )
    print(registration)
else:
    print({"stage": RUN_STAGE, "registration": "skipped"})

```

## Related Reading

After passing admission, continue by comparing update plans and resource constraints; a data manifest is not a training-quality conclusion and still requires model experiments on a fixed evaluation.

- [Part 02 · 63 LoRA Variant Selection](./63_LoRA_Variants_Benchmark.md): compare rank configurations using the same data identity.
- [Part 02 · 65 QLoRA Low-Resource Selection](./65_QLoRA_Selection_Project.md): compare capacity and quality on the same task.
- [Hugging Face Datasets documentation](https://huggingface.co/docs/datasets): compare data version, selection, and split interfaces.
- [LIMA paper](https://arxiv.org/abs/2305.11206): further reading on the relationship between demonstration quality and instruction fine-tuning performance.