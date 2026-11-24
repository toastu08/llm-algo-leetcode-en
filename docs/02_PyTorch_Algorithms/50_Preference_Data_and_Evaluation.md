# 50. Preference Data and Evaluation | 偏好数据与对齐评测

**Difficulty:** Medium | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `post-training alignment`, `preference data`, `evaluation protocol` | **Audience:** Learners who want to explain DPO / GRPO results clearly

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/50_Preference_Data_and_Evaluation.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

DPO and Online DPO directly use the chosen / rejected response pairs under the same task; PPO, GRPO, and RLVR use trajectories and rewards to update the policy. The two kinds of training signal differ, but neither a falling training loss nor a rising reward directly indicates that the candidate model is more helpful, safer, or more reliable; in the end it still has to be compared with a fixed baseline on an isolated evaluation set.

Trustworthy preference data has to answer three questions: whether the two responses are really comparable, whether the training data is isolated from the evaluation data, and whether the automatic judge is stable after it repeats judgments and swaps the response order. The candidate decision also has to check the pre-specified safety metrics, the effective sample size, the evaluation coverage, the number of explicit decisions, and the non-tie win rate at the same time.

**Keywords:** `chosen / rejected responses`, `trajectory recording`, `evaluation split`, `non-tie win rate`, `judge consistency`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) by default, and runs [the Step 4 questions and tests](#mechanism-practice).
- **Framework check:** Uses [`PT-CPU`](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart), and runs the [framework consistency check](#framework-check).

---
## Prerequisite Reading

**Introduction:** First judge whether the current problem needs preference optimization, then establish a data identity shared by training and evaluation.

- [Part 02 · 33 Fine-Tuning Admission and Minimal Intervention](./33_Fine_Tuning_Readiness.md)

---
## Step 1: How a preference pair passes the comparability and split checks

The smallest unit of preference learning is not two isolated texts, but one comparable choice under the same task and constraints. The comparison object, the preference basis, the source identity, and the data split must all hold at the same time; the training set and the final evaluation set also have to use the normalized task input to check for duplicates. Tool tasks need to bind the actions, observations, terminal states, and verification conclusions to the same execution. If any relation fails, the preference signal may be mixed with task differences, annotation noise, or evaluation leakage.

| Contract layer | Relation that must hold | Impact after failure |
|:---|:---|:---|
| Comparison object | The two responses come from the same task, input, and constraints | The comparison reflects task differences rather than response quality |
| Preference semantics | The reason for the choice matches the target capability | Annotation noise is treated as a training signal |
| Source identity | The generation source, annotation specification, and scoring basis are traceable | Disputed samples cannot be reviewed |
| Split isolation | No normalized duplicate task input exists between training, validation, and final evaluation | Memorization effects are misjudged as capability gains |
| Trajectory evidence (optional) | Actions, observations, terminal states, and verification conclusions belong to the same execution | The reward loses its causal link with task completion |

![Preference samples enter training and evaluation from response pairs, identity auditing, and split isolation](../public/02_PyTorch_Algorithms/50_preference_data_contract.svg)
## Step 2: How to distinguish missing evaluation, ties, and candidate wins and losses

The baseline and the candidate need to face the same evaluation samples, generation parameters, and scoring rules. The display order of the responses should be randomized, and position bias should be checked through the remapped result after swapping the order. When tallying, keep the expected sample count, the actual completed count, the number of explicit decisions, the number of ties, and the non-tie win rate separately, so that ties are not mistaken for missing evaluation.

Let the planned evaluation count be $n_{expected}$, the actual completed count be $n_{evaluated}$, and the numbers of candidate wins, baseline wins, and ties be $n_{candidate}$, $n_{baseline}$, and $n_{tie}$, respectively. Coverage checks whether the evaluation is complete, the explicit decision rate distinguishes ties from missing evaluation, and the non-tie win rate compares the candidate only among samples where a win or loss has already formed:

$$
n_{evaluated}=n_{candidate}+n_{baseline}+n_{tie}, \qquad
C_{eval}=\frac{n_{evaluated}}{n_{expected}}, \qquad
R_{decision}=\frac{n_{candidate}+n_{baseline}}{n_{evaluated}}, \qquad
W_{non\text{-}tie}=\frac{n_{candidate}}{n_{candidate}+n_{baseline}}.
$$

The planned count and the completed count must both be greater than zero; when there is no explicit win or loss, the code records the non-tie win rate as 0, and the explicit decision count threshold blocks admission; $n_{tie}$ belongs to completed evaluations, so it enters the coverage and explicit decision rate denominators but not the non-tie win rate denominator. Repeated judging checks stability under the same input, and swapping the response position checks position bias. Let $j_i^{(1)}$ and $j_i^{(2)}$ denote the first and repeated judgment of the $i$-th preference pair, respectively, $\widetilde{j}_i^{(swap)}$ denote the judgment after swapping the position and mapping it back to the original direction, and $\mathbf 1(\cdot)$ be the indicator function; then:

$$
C_{repeat}=\frac{1}{N}\sum_{i=1}^{N}\mathbf 1\!\left(j_i^{(1)}=j_i^{(2)}\right), \qquad
C_{swap}=\frac{1}{N}\sum_{i=1}^{N}\mathbf 1\!\left(j_i^{(1)}=\widetilde{j}_i^{(swap)}\right), \qquad
C_{judge}=\min(C_{repeat},C_{swap}).
$$

Here $N$ is the number of preference pairs participating in the consistency check, and $C_{judge}$ takes the lower of the two checks as conservative consistency evidence for entering the candidate gate.

| Observation | Evidence to retain | Decision role |
|:---|:---|:---|
| Evaluation coverage | Planned count, completed count, and reasons for non-completion | Determine whether the evaluation was completed as planned |
| Explicit decision rate | Candidate wins, baseline wins, and tie counts | Distinguish many ties from missing evaluation |
| Non-tie win rate | Candidate win and baseline win counts | Measure the candidate's relative wins and losses among samples with explicit decisions |
| Safety and failure distribution | Count safety check failures separately, as well as metric drops by task category and risk category | Reject the candidate when any safety metric is below the threshold |
| Judge consistency | Compare the remapped results after repeated judging and order swapping | Enter review rather than direct admission when unstable |
| Tool execution results (optional) | Check the success status, output, and verification result at the end of tool execution | Prevent textual preference from masking execution failures |
## Step 3: Which kinds of insufficient evidence trigger review or rejection

Reject directly when a data check fails or any pre-specified safety metric is below the threshold. After the first two checks pass, as long as any of the actual completed sample count, evaluation coverage, explicit decision count, non-tie win rate, or judge consistency is insufficient, enter review and record the specific reason; only when all these conditions reach the threshold is admission allowed.

| Evidence combination | Status | Next step |
|:---|:---|:---|
| Data and safety pass, and the sample count, coverage, explicit decision count, win rate, and consistency all reach the thresholds | Admit | Retain the evaluation identity, sample scale, and failure cases |
| Data and safety checks pass, but the sample scale, coverage, explicit decision count, win rate, or consistency is insufficient | Review | Add samples, review manually, or repeat the evaluation according to the failure reason |
| The data contract fails or any safety metric is below the threshold | Reject | Re-evaluate after fixing the data or the candidate |
| Text quality improves, but the tool execution success rate or verification result drops | Review | Locate the failure stage from the trajectory record |

![Fixed comparison conditions form an evaluation conclusion through the data, safety, sample, and win-rate checks](../public/02_PyTorch_Algorithms/50_preference_evidence_gate.svg)
<a id="mechanism-practice"></a>

## Step 4: Implement preference data auditing, pairwise statistics, and candidate gating

The problem area uses fixed preference pairs and evaluation records to reproduce data admission and offline evaluation. The skeleton provides field auditing, win / loss / tie counting, the failure reason list, and report assembly; learners only fill in the cross-split duplicate count, the three statistical ratios plus the explicit decision count, the per-pair agreement counts, and the candidate status criterion. The tests cover empty fields, duplicates and contamination, ties and partial completion, order flipping, and the three kinds of outcomes: pass, review, and reject.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Audit preference data<br>`audit_preference_dataset` | Compute the cross-split duplicate count from the already normalized training and evaluation task sets | Normalize the task input first, and count each kind of risk separately | Empty pair, missing source, invalid split, duplicate identity, and post-normalization contamination |
| TODO 2: Summarize pairwise outcomes<br>`compute_pairwise_outcomes` | Summarize the completed count, wins / losses / ties, coverage, and explicit decision rate | Ties are not counted as wins or losses; missing evaluation and ties are recorded separately | Duplicate IDs, partial completion, ties, and empty evaluation |
| TODO 3: Check judge consistency<br>`compute_judge_consistency` | Check repeated judgments of the same preference pair | Align by the same preference pair order before calling; do not compare only the aggregate ratios | Consistent, flipped, and length mismatch |
| TODO 4: Determine the candidate status<br>`classify_preference_evidence` | Choose reject, review, or admission from the data / safety failure reasons given by the skeleton and the remaining review reasons | Return the status and all failure reasons | `qualified / review / reject` and the reason list |

```python
from dataclasses import dataclass

```


```python
from dataclasses import dataclass

@dataclass
class PreferenceSample:
    sample_id: str
    split: str
    prompt: str
    chosen: str
    rejected: str
    source_id: str
    preference_reason: str


def normalize_task_input(text: str) -> str:
    """Unify case and whitespace for the training–evaluation duplicate check."""
    return " ".join(text.casefold().split())


def audit_preference_dataset(samples: list[PreferenceSample]) -> dict[str, int]:
    """Count empty fields, invalid response pairs, duplicate identities, and training–evaluation contamination separately."""
    allowed_splits = {"train", "validation", "eval", "test"}
    ids = [sample.sample_id for sample in samples]
    train_prompts = {normalize_task_input(sample.prompt) for sample in samples if sample.split == "train"}
    eval_prompts = {normalize_task_input(sample.prompt) for sample in samples if sample.split in {"validation", "eval", "test"}}
    # TODO 1: Audit preference data
    # contamination_count = ???  # Number of task inputs that appear in both the training and evaluation sets after normalization
    raise NotImplementedError("TODO 1：请完成当前机制判据或公式")
    return {
        "total": len(samples),
        "empty_count": sum(not sample.prompt.strip() or not sample.chosen.strip() or not sample.rejected.strip() for sample in samples),
        "invalid_pair_count": sum(
            bool(sample.chosen.strip())
            and normalize_task_input(sample.chosen) == normalize_task_input(sample.rejected)
            for sample in samples
        ),
        "missing_source_count": sum(not sample.source_id for sample in samples),
        "missing_reason_count": sum(not sample.preference_reason for sample in samples),
        "invalid_split_count": sum(sample.split not in allowed_splits for sample in samples),
        "duplicate_id_count": len(ids) - len(set(ids)),
        "contamination_count": contamination_count,
    }


def compute_pairwise_outcomes(
    pair_scores: list[dict[str, float]], expected_pair_count: int | None = None
) -> dict[str, float | int]:
    """Summarize the evaluation coverage, explicit decision rate, and non-tie win rate separately."""
    if not pair_scores:
        raise ValueError("pair_scores 不能为空")
    import math

    required_fields = {"pair_id", "candidate_score", "baseline_score"}
    if any(not required_fields.issubset(row) for row in pair_scores):
        raise ValueError("每条评测必须包含 pair_id 与双方分数")
    pair_ids = [str(row['pair_id']).strip() for row in pair_scores]
    if any(not pair_id for pair_id in pair_ids) or len(pair_ids) != len(set(pair_ids)):
        raise ValueError("pair_id 必须非空且唯一")
    if any(
        not math.isfinite(float(row[name]))
        for row in pair_scores for name in ("candidate_score", "baseline_score")
    ):
        raise ValueError("评测分数必须为有限数")
    evaluated_pairs = len(pair_scores)
    expected_pairs = evaluated_pairs if expected_pair_count is None else expected_pair_count
    if expected_pairs < evaluated_pairs or expected_pairs <= 0:
        raise ValueError("expected_pair_count 不能小于实际评测数")
    wins = sum(row['candidate_score'] > row['baseline_score'] for row in pair_scores)
    losses = sum(row['candidate_score'] < row['baseline_score'] for row in pair_scores)
    ties = evaluated_pairs - wins - losses
    # TODO 2: Summarize pairwise outcomes
    # decided_pairs = ???  # Number of preference pairs with an explicit win or loss
    # evaluation_coverage = ???  # Ratio of the actual completed count to the expected count
    # decision_rate = ???  # Ratio of the explicit decision count to the completed count
    # decided_win_rate = ???  # Candidate win rate among explicit decisions; recorded as zero when there are no decisions
    raise NotImplementedError("TODO 2：请完成当前机制判据或公式")
    return {
        "expected_pairs": expected_pairs,
        "evaluated_pairs": evaluated_pairs,
        "decided_pairs": decided_pairs,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "evaluation_coverage": evaluation_coverage,
        "decision_rate": decision_rate,
        "decided_win_rate": decided_win_rate,
    }


def compute_judge_consistency(first_pass: list[int], repeated_pass: list[int], remapped_swapped_pass: list[int]) -> dict[str, float]:
    """Compare the remapped results after repeated judging and swapping the response order."""
    if not first_pass or len({len(first_pass), len(repeated_pass), len(remapped_swapped_pass)}) != 1:
        raise ValueError("三次判分必须非空且长度一致")
    if any(value not in {-1, 0, 1} for values in (first_pass, repeated_pass, remapped_swapped_pass) for value in values):
        raise ValueError("判分只能使用 -1、0、1")
    # TODO 3: Check judge consistency.
    # repeated_agreements = ???  # Number of preference pairs whose first and repeated judgments agree
    # swapped_agreements = ???  # Number still agreeing with the first judgment after swap remapping
    raise NotImplementedError("TODO 3：请完成当前机制判据或公式")
    repeat_consistency = repeated_agreements / len(first_pass)
    swap_consistency = swapped_agreements / len(first_pass)
    return {"total": len(first_pass), "repeat_consistency": repeat_consistency,
            "swap_consistency": swap_consistency, "judge_consistency": min(repeat_consistency, swap_consistency)}


def classify_preference_evidence(
    outcomes: dict[str, float | int],
    data_pass: bool,
    safety_pass: bool,
    judge_consistency: float,
    min_win_rate: float = 0.6,
    min_evaluation_coverage: float = 0.8,
    min_evaluated_pairs: int = 3,
    min_decided_pairs: int = 2,
    min_consistency: float = 0.8,
) -> dict[str, object]:
    """Check data and safety first, then return all failure reasons for the sample and quality conditions."""
    import math

    required_outcomes = {"evaluated_pairs", "decided_pairs", "evaluation_coverage", "decided_win_rate"}
    if not required_outcomes.issubset(outcomes):
        raise ValueError("outcomes 缺少候选门禁字段")
    evaluated_pairs = int(outcomes["evaluated_pairs"])
    decided_pairs = int(outcomes["decided_pairs"])
    coverage = float(outcomes["evaluation_coverage"])
    win_rate = float(outcomes["decided_win_rate"])
    rates = [coverage, win_rate, float(judge_consistency), float(min_win_rate),
             float(min_evaluation_coverage), float(min_consistency)]
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in rates):
        raise ValueError("覆盖率、胜率、一致性及其门槛必须位于 [0, 1]")
    if evaluated_pairs < 0 or decided_pairs < 0 or decided_pairs > evaluated_pairs:
        raise ValueError("评测计数必须非负，且明确判决数不能超过已评测数")
    if min_evaluated_pairs < 0 or min_decided_pairs < 0:
        raise ValueError("样本数门槛必须非负")
    rejection_reasons = []
    if not data_pass:
        rejection_reasons.append("data_gate_failed")
    if not safety_pass:
        rejection_reasons.append("safety_gate_failed")
    review_reasons = []
    if outcomes["evaluated_pairs"] < min_evaluated_pairs:
        review_reasons.append("insufficient_evaluated_pairs")
    if outcomes["evaluation_coverage"] < min_evaluation_coverage:
        review_reasons.append("low_evaluation_coverage")
    if outcomes["decided_pairs"] < min_decided_pairs:
        review_reasons.append("insufficient_decided_pairs")
    if outcomes["decided_win_rate"] < min_win_rate:
        review_reasons.append("low_decided_win_rate")
    if judge_consistency < min_consistency:
        review_reasons.append("low_judge_consistency")
    # TODO 4: Determine the candidate status
    # status = ???  # Data / safety failures reject first, other shortfalls go to review, and admission only when everything passes
    raise NotImplementedError("TODO 4：请完成当前机制判据或公式")
    reasons = rejection_reasons if status == "reject" else review_reasons
    return {"status": status, "reasons": reasons}
```

## Test

Run the CPU test below to check data isolation, pairwise statistics, judge consistency, and the candidate decision separately.

```python
def _preference_samples() -> list[PreferenceSample]:
    return [
        PreferenceSample("train-1", "train", "Explain LoRA", "Low-rank adapters.", "All weights change.", "generator-v1", "correctness"),
        PreferenceSample("train-1", "holdout", "Explain LoRA", "Adapters.", "", "", ""),
        PreferenceSample("eval-1", "eval", "  explain   lora  ", "Low-rank adapters.", "All weights change.", "frozen-eval-v1", "correctness"),
    ]


def test_preference_data_audit() -> None:
    """Empty fields, duplicate identities, and post-normalization cross-split contamination must each be exposed separately."""
    assert audit_preference_dataset(_preference_samples()) == {
        "total": 3, "empty_count": 1, "invalid_pair_count": 0,
        "missing_source_count": 1, "missing_reason_count": 1, "invalid_split_count": 1,
        "duplicate_id_count": 1, "contamination_count": 1,
    }


def test_pairwise_outcome_protocol() -> None:
    """Missing evaluation, ties, explicit decisions, and the non-tie win rate must be recorded separately."""
    report = compute_pairwise_outcomes([
        {"pair_id": "p1", "candidate_score": 0.9, "baseline_score": 0.1},
        {"pair_id": "p2", "candidate_score": 0.2, "baseline_score": 0.2},
        {"pair_id": "p3", "candidate_score": 0.4, "baseline_score": 0.5},
    ], expected_pair_count=4)
    assert report == {
        "expected_pairs": 4, "evaluated_pairs": 3, "decided_pairs": 2,
        "wins": 1, "losses": 1, "ties": 1,
        "evaluation_coverage": 0.75, "decision_rate": 2 / 3, "decided_win_rate": 0.5,
    }
    try:
        compute_pairwise_outcomes([
            {"pair_id": "p1", "candidate_score": 1.0, "baseline_score": 0.0},
            {"pair_id": "p1", "candidate_score": 0.0, "baseline_score": 1.0},
        ])
    except ValueError:
        pass
    else:
        raise AssertionError("重复 pair ID 必须被拒绝")


def test_judge_consistency() -> None:
    """Repeated judgments of the same batch of pairs should be compared item by item."""
    assert compute_judge_consistency([1, 0, -1, 1], [1, 0, 1, 1], [1, 0, -1, -1]) == {
        "total": 4, "repeat_consistency": 0.75, "swap_consistency": 0.75, "judge_consistency": 0.75,
    }


def test_preference_evidence_gate() -> None:
    """Reject when the data or safety check fails; otherwise return all review reasons for the insufficient conditions."""
    qualified = {
        "expected_pairs": 4, "evaluated_pairs": 4, "decided_pairs": 3,
        "evaluation_coverage": 1.0, "decided_win_rate": 2 / 3,
    }
    assert classify_preference_evidence(qualified, True, True, 0.9) == {"status": "qualified", "reasons": []}
    assert classify_preference_evidence(qualified, True, False, 0.9) == {"status": "reject", "reasons": ["safety_gate_failed"]}
    incomplete = {
        "expected_pairs": 8, "evaluated_pairs": 2, "decided_pairs": 1,
        "evaluation_coverage": 0.25, "decided_win_rate": 0.5,
    }
    result = classify_preference_evidence(incomplete, True, True, 0.7)
    assert result["status"] == "review"
    assert set(result["reasons"]) == {
        "insufficient_evaluated_pairs", "low_evaluation_coverage",
        "insufficient_decided_pairs", "low_decided_win_rate", "low_judge_consistency",
    }


def test_invalid_preference_evidence_domains() -> None:
    """Empty identities, non-finite scores, and inconsistent counts must be rejected."""
    invalid_scores = [
        [{"pair_id": "", "candidate_score": 1.0, "baseline_score": 0.0}],
        [{"pair_id": "p1", "candidate_score": float("nan"), "baseline_score": 0.0}],
    ]
    for rows in invalid_scores:
        try:
            compute_pairwise_outcomes(rows)
        except ValueError:
            pass
        else:
            raise AssertionError("无效 pair 身份或分数必须被拒绝")
    invalid_outcomes = {"evaluated_pairs": 2, "decided_pairs": 3, "evaluation_coverage": 1.0, "decided_win_rate": 0.5}
    try:
        classify_preference_evidence(invalid_outcomes, True, True, 0.9)
    except ValueError:
        pass
    else:
        raise AssertionError("不一致评测计数必须被拒绝")


test_preference_data_audit()
test_pairwise_outcome_protocol()
test_judge_consistency()
test_preference_evidence_gate()
test_invalid_preference_evidence_domains()
print("✅ 偏好数据隔离、成对统计与候选决策测试通过。")
def test_rejection_precedes_review_reasons():
    """Data rejection takes priority over review for insufficient samples, and the returned reasons must not mix in the other status."""
    outcomes = {"evaluated_pairs": 1, "decided_pairs": 0, "evaluation_coverage": 0.1, "decided_win_rate": 0.0}
    assert classify_preference_evidence(outcomes, False, True, 0.1) == {"status": "reject", "reasons": ["data_gate_failed"]}


test_rejection_precedes_review_reasons()

def test_all_ties_keep_evaluation_but_no_decisions():
    """Ties belong to completed evaluations but must not create explicit wins or losses or an admission win rate."""
    report = compute_pairwise_outcomes([{"pair_id": "tie", "candidate_score": 0.5, "baseline_score": 0.5}], 2)
    assert report["evaluation_coverage"] == 0.5
    assert report["decided_pairs"] == 0 and report["decision_rate"] == 0.0
    assert report["decided_win_rate"] == 0.0


test_all_ties_keep_evaluation_but_no_decisions()

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code yourself and get the tests passing first.<br>
> If you run into difficulties, scroll down to view the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
from dataclasses import dataclass

@dataclass
class PreferenceSample:
    sample_id: str
    split: str
    prompt: str
    chosen: str
    rejected: str
    source_id: str
    preference_reason: str


def normalize_task_input(text: str) -> str:
    """Unify case and whitespace for the training–evaluation duplicate check."""
    return " ".join(text.casefold().split())


def audit_preference_dataset(samples: list[PreferenceSample]) -> dict[str, int]:
    """Count empty fields, invalid response pairs, duplicate identities, and training–evaluation contamination separately."""
    allowed_splits = {"train", "validation", "eval", "test"}
    ids = [sample.sample_id for sample in samples]
    train_prompts = {normalize_task_input(sample.prompt) for sample in samples if sample.split == "train"}
    eval_prompts = {normalize_task_input(sample.prompt) for sample in samples if sample.split in {"validation", "eval", "test"}}
    # TODO 1: Audit preference data
    contamination_count = len(train_prompts & eval_prompts)
    return {
        "total": len(samples),
        "empty_count": sum(not sample.prompt.strip() or not sample.chosen.strip() or not sample.rejected.strip() for sample in samples),
        "invalid_pair_count": sum(
            bool(sample.chosen.strip())
            and normalize_task_input(sample.chosen) == normalize_task_input(sample.rejected)
            for sample in samples
        ),
        "missing_source_count": sum(not sample.source_id for sample in samples),
        "missing_reason_count": sum(not sample.preference_reason for sample in samples),
        "invalid_split_count": sum(sample.split not in allowed_splits for sample in samples),
        "duplicate_id_count": len(ids) - len(set(ids)),
        "contamination_count": contamination_count,
    }


def compute_pairwise_outcomes(
    pair_scores: list[dict[str, float]], expected_pair_count: int | None = None
) -> dict[str, float | int]:
    """Summarize the evaluation coverage, explicit decision rate, and non-tie win rate separately."""
    if not pair_scores:
        raise ValueError("pair_scores 不能为空")
    import math

    required_fields = {"pair_id", "candidate_score", "baseline_score"}
    if any(not required_fields.issubset(row) for row in pair_scores):
        raise ValueError("每条评测必须包含 pair_id 与双方分数")
    pair_ids = [str(row['pair_id']).strip() for row in pair_scores]
    if any(not pair_id for pair_id in pair_ids) or len(pair_ids) != len(set(pair_ids)):
        raise ValueError("pair_id 必须非空且唯一")
    if any(
        not math.isfinite(float(row[name]))
        for row in pair_scores for name in ("candidate_score", "baseline_score")
    ):
        raise ValueError("评测分数必须为有限数")
    evaluated_pairs = len(pair_scores)
    expected_pairs = evaluated_pairs if expected_pair_count is None else expected_pair_count
    if expected_pairs < evaluated_pairs or expected_pairs <= 0:
        raise ValueError("expected_pair_count 不能小于实际评测数")
    wins = sum(row['candidate_score'] > row['baseline_score'] for row in pair_scores)
    losses = sum(row['candidate_score'] < row['baseline_score'] for row in pair_scores)
    ties = evaluated_pairs - wins - losses
    # TODO 2: Summarize pairwise outcomes
    decided_pairs = wins + losses
    evaluation_coverage = evaluated_pairs / expected_pairs
    decision_rate = decided_pairs / evaluated_pairs
    decided_win_rate = wins / decided_pairs if decided_pairs else 0.0
    return {
        "expected_pairs": expected_pairs,
        "evaluated_pairs": evaluated_pairs,
        "decided_pairs": decided_pairs,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "evaluation_coverage": evaluation_coverage,
        "decision_rate": decision_rate,
        "decided_win_rate": decided_win_rate,
    }


def compute_judge_consistency(first_pass: list[int], repeated_pass: list[int], remapped_swapped_pass: list[int]) -> dict[str, float]:
    """Compare the remapped results after repeated judging and swapping the response order."""
    if not first_pass or len({len(first_pass), len(repeated_pass), len(remapped_swapped_pass)}) != 1:
        raise ValueError("三次判分必须非空且长度一致")
    if any(value not in {-1, 0, 1} for values in (first_pass, repeated_pass, remapped_swapped_pass) for value in values):
        raise ValueError("判分只能使用 -1、0、1")
    # TODO 3: Check judge consistency.
    repeated_agreements = sum(first == repeated for first, repeated in zip(first_pass, repeated_pass))
    swapped_agreements = sum(first == swapped for first, swapped in zip(first_pass, remapped_swapped_pass))
    repeat_consistency = repeated_agreements / len(first_pass)
    swap_consistency = swapped_agreements / len(first_pass)
    return {"total": len(first_pass), "repeat_consistency": repeat_consistency,
            "swap_consistency": swap_consistency, "judge_consistency": min(repeat_consistency, swap_consistency)}


def classify_preference_evidence(
    outcomes: dict[str, float | int],
    data_pass: bool,
    safety_pass: bool,
    judge_consistency: float,
    min_win_rate: float = 0.6,
    min_evaluation_coverage: float = 0.8,
    min_evaluated_pairs: int = 3,
    min_decided_pairs: int = 2,
    min_consistency: float = 0.8,
) -> dict[str, object]:
    """Check data and safety first, then return all failure reasons for the sample and quality conditions."""
    import math

    required_outcomes = {"evaluated_pairs", "decided_pairs", "evaluation_coverage", "decided_win_rate"}
    if not required_outcomes.issubset(outcomes):
        raise ValueError("outcomes 缺少候选门禁字段")
    evaluated_pairs = int(outcomes["evaluated_pairs"])
    decided_pairs = int(outcomes["decided_pairs"])
    coverage = float(outcomes["evaluation_coverage"])
    win_rate = float(outcomes["decided_win_rate"])
    rates = [coverage, win_rate, float(judge_consistency), float(min_win_rate),
             float(min_evaluation_coverage), float(min_consistency)]
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in rates):
        raise ValueError("覆盖率、胜率、一致性及其门槛必须位于 [0, 1]")
    if evaluated_pairs < 0 or decided_pairs < 0 or decided_pairs > evaluated_pairs:
        raise ValueError("评测计数必须非负，且明确判决数不能超过已评测数")
    if min_evaluated_pairs < 0 or min_decided_pairs < 0:
        raise ValueError("样本数门槛必须非负")
    rejection_reasons = []
    if not data_pass:
        rejection_reasons.append("data_gate_failed")
    if not safety_pass:
        rejection_reasons.append("safety_gate_failed")
    review_reasons = []
    if outcomes["evaluated_pairs"] < min_evaluated_pairs:
        review_reasons.append("insufficient_evaluated_pairs")
    if outcomes["evaluation_coverage"] < min_evaluation_coverage:
        review_reasons.append("low_evaluation_coverage")
    if outcomes["decided_pairs"] < min_decided_pairs:
        review_reasons.append("insufficient_decided_pairs")
    if outcomes["decided_win_rate"] < min_win_rate:
        review_reasons.append("low_decided_win_rate")
    if judge_consistency < min_consistency:
        review_reasons.append("low_judge_consistency")
    # TODO 4: Determine the candidate status
    status = "reject" if rejection_reasons else "review" if review_reasons else "qualified"
    reasons = rejection_reasons if status == "reject" else review_reasons
    return {"status": status, "reasons": reasons}
```

### Analysis

#### TODO 1: Audit preference data

- The skeleton counts fields, sources, label basis, splits, and duplicate identities separately; the TODO only computes the intersection size of the normalized training set and the evaluation set. `test_preference_data_audit` uses case and whitespace variants to check that contamination is not under-reported.
- Invariant: each kind of risk is recorded independently; a change in case or consecutive whitespace cannot bypass the training–evaluation contamination check.

#### TODO 2: Summarize pairwise outcomes

- Mechanism: the expected sample count and the actual completed count form the evaluation coverage, the win and loss counts together with the completed count form the explicit decision rate, and the non-tie win rate uses only the win and loss samples. `test_all_ties_keep_evaluation_but_no_decisions` verifies that all-tie cases still count as completed, but the explicit decision count and the agreed win rate are both zero.
- Invariant: ties belong to completed evaluations but do not enter the win rate denominator; missing evaluation is neither counted as a tie nor entered into the win and loss statistics.

#### TODO 3: Check judge consistency

- Mechanism: compare the repeated judgments pair by pair; the caller first remaps the swapped results back to the original candidate identity and passes them in the same preference pair order; this function only compares position by position and does not read sample IDs.
- Invariant: the three judgments have the same length and use only `-1 / 0 / 1`; repeat stability and swap stability are reported separately.

#### TODO 4: Determine the candidate status

- The skeleton builds two kinds of reason lists; the TODO decides the status priority and must not let an existing data or safety failure be downgraded by an ordinary review reason. `test_preference_evidence_gate` checks the status and the reason set at the same time.
- Invariant: return `reject` when the data check fails or any safety metric is below the threshold; return `review` when the remaining conditions are insufficient; return `qualified` only when everything passes.
<a id="framework-check"></a>

## Framework Consistency Check (Optional)

Next, hand the same batch of preference records to the Hugging Face `Dataset` and check the field structure, sample identity, split filtering, and cross-split duplication of the normalized task input. The candidate win rate and the safety gate remain the responsibility of Step 4; the Dataset only re-checks the data interface and the split result.

| Item checked | Step 4 teaching implementation | Mature framework CPU path | Shared input and passing condition |
|:---|:---|:---|:---|
| Fields and identity | `PreferenceSample` and `audit_preference_dataset` | `Dataset.from_list` / `Dataset.features` | Use the same batch of records; the fields are complete and the row order and `sample_id` stay unchanged |
| Split filtering | Distinguish training and evaluation records by `split` | `Dataset.filter` | The training and evaluation sample IDs match separately |
| Contamination count | Compare the task input sets after `normalize_task_input` | Compare the two splits after `Dataset.map` | Use the same normalization function; the cross-split duplicate count matches |

```python
from dataclasses import asdict
from importlib.metadata import version

try:
    from datasets import Dataset, Features, Value
except ImportError:
    framework_check = {
        "status": "skipped",
        "reason": "请使用 PT-CPU 环境运行本单元",
    }
else:
    def check_preference_dataset_interface():
        """Check the fields, identity, split, and contamination count of the preference records in the Dataset."""
        samples = [
            PreferenceSample("train-1", "train", " Explain PPO " , "Use clipping.", "Ignore ratios.", "src-a", "correctness"),
            PreferenceSample("train-2", "train", "Explain DPO", "Compare a pair.", "Use one answer.", "src-b", "correctness"),
            PreferenceSample("eval-1", "eval", "explain   ppo", "Check held-out behavior.", "Reuse training text.", "src-c", "isolation"),
        ]
        local_audit = audit_preference_dataset(samples)
        fields = {name: Value("string") for name in asdict(samples[0])}
        dataset = Dataset.from_list([asdict(sample) for sample in samples], features=Features(fields))
        normalized = dataset.map(lambda row: {"normalized_prompt": normalize_task_input(row["prompt"])})
        train_rows = normalized.filter(lambda row: row["split"] == "train")
        eval_rows = normalized.filter(lambda row: row["split"] in {"validation", "eval", "test"})
        train_prompts = set(train_rows["normalized_prompt"])
        eval_prompts = set(eval_rows["normalized_prompt"])
        checks = {
            "schema_preserved": set(dataset.features) == set(fields),
            "identity_preserved": dataset["sample_id"] == [sample.sample_id for sample in samples],
            "split_filter_matches": train_rows["sample_id"] == ["train-1", "train-2"] and eval_rows["sample_id"] == ["eval-1"],
            "contamination_count_matches": len(train_prompts & eval_prompts) == local_audit["contamination_count"] == 1,
        }
        failed_checks = [name for name, passed in checks.items() if not passed]
        if failed_checks:
            raise AssertionError(f"偏好数据框架核对失败：{failed_checks}")
        return {
            "status": "passed",
            "check_kind": "data_interface",
            "versions": {"datasets": version("datasets")},
            "checks": checks,
            "row_count": len(dataset),
            "contamination_count": local_audit["contamination_count"],
        }

    framework_check = check_preference_dataset_interface()

framework_check
```

## Related Reading

- [Part 02 · 17 DPO Loss](./17_DPO_Loss_Tutorial.md)
- [Part 02 · 18 GRPO Loss](./18_GRPO_Loss_Tutorial.md)
- [Part 02 · 51 Online DPO](./51_Online_DPO.md)
- [Part 02 · 84 DPO Preference Project](./84_DPO_Preference_Project.md)
- [Part 02 · 85 GRPO Group-Level Alignment Project](./85_GRPO_Groupwise_Alignment_Project.md)
- [TRL: DPO Trainer](https://huggingface.co/docs/trl/dpo_trainer)
- [TRL: GRPO Trainer](https://huggingface.co/docs/trl/grpo_trainer)
