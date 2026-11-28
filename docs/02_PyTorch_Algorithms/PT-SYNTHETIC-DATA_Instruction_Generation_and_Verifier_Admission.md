# PT-SYNTHETIC-DATA. Instruction Generation and Verifier Admission | 合成指令生成与验证准入
**Difficulty:** Medium | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `post-training`, `synthetic data`, `verifier`, `data admission` | **Audience:** post-training learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/PT-SYNTHETIC-DATA_Instruction_Generation_and_Verifier_Admission.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

When real demonstrations cannot cover the language, difficulty, or failure slices of the target task, a model can be used to generate new instructions and responses. The number of generations does not by itself mean that effective supervision has been added: template rewriting means a generation that replaces only a few words without adding a new task requirement, such as repeatedly rewriting the same refund question; this creates near-duplicates, replaying evaluation tasks contaminates independent evidence, and fluent responses that have not been verified may also put errors into the training set.

A task blueprint is the capability goal, input scope, and success conditions written down before generation, used to limit which kind of demonstration needs to be filled in. This section records the versions of the blueprint, generation model, and prompt template, then checks whether the new instruction repeats an existing task and whether the response passes rule or execution verification. After the check, candidates are classified as admit, review, or reject; admitted records keep their source and verification results and are handed to Section 32 to continue checking fields, training duplicates, and evaluation-task overlap.

**Keywords:** `task blueprint`, `generation identity`, `novelty`, `verifier`, `admission`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercise:** by default use [`BASE-CPU`](../guide.md#base-cpu), and run the [Step 4 problems and tests](#mechanism-practice).
- **Framework check:** to check whether admission records can enter Hugging Face Datasets without loss, use [`PT-CPU`](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart) and run the [framework conformance check](#framework-check).

---
## Prerequisite Reading

**Introduction:** the data engineering topic first gives the source, verification, and versioning requirements for synthetic data; this section turns those requirements into a runnable candidate admission mechanism.

- [Synthetic Data and Trajectory Validation](../topic_discussion/data_engineering/04_synthetic_data_and_trajectory_validation.md)
- [32. SFT Dataset Contract and Leakage Audit](./32_Data_Engineering_for_SFT.md)

---
## Step 1: How to record the source of a synthetic sample

A synthetic task first fixes the capability to be filled in, the input scope, and the success conditions, and then selects the generation model and prompt template. The same text still belongs to a different generation batch if it comes from a different blueprint, generator, or template version; without these fields, it is impossible later to determine whether an error came from the task design or from the generation configuration.

Placing this source information together with the sample ID within the batch is called the generation identity. Let the candidate sample be $z$, written as

$$
g(z)=\big(b(z),m(z),p(z),s(z)\big),
$$

where $b(z)$ is the task-blueprint version, $m(z)$ is the generator version, $p(z)$ is the prompt-template version, and $s(z)$ is the candidate's stable ID within the generation batch. The four components jointly determine the candidate's source. Linking the generation configuration, verification results, and subsequent processing records to the source chain of the same candidate is called generation lineage, used to trace back at which step a problem occurred; the generation identity only answers "how the sample was produced" and does not judge whether the content is novel or correct.

| Generation-identity field | Fixed content | Judgment it supports |
|:---|:---|:---|
| Task blueprint | Capability goal, input boundary, difficulty, and success conditions | Whether the candidate targets a declared data gap |
| Generator version | Model, weight, or service version | Whether failures concentrate on a certain generator |
| Template version | Role format, seed examples, and generation instructions | Whether a template change shifts the candidate distribution |
| Candidate ID | Stable and unique sample identity within the batch | Whether verification, rejection, and rework records can be traced |

![Synthetic candidates moving from the task blueprint into verifier admission](../public/02_PyTorch_Algorithms/pt_synthetic_data_generation_admission.svg)
## Step 2: How to distinguish added coverage, template rewriting, and evaluation contamination

A candidate needs to be compared both with existing training data and with frozen evaluation tasks. This example writes all task conditions into the instruction and sets no separate context; data with a separate context needs to include it in the task identity. The training-side comparison identifies templated near-duplicates, and the evaluation-side comparison blocks task replay; the two cannot be merged into a single "similarity passes" conclusion, because a near-duplicate may go to manual review, while evaluation contamination must be rejected directly.

A character $n$-gram is a fragment made of $n$ consecutive characters; for example, "refund" at $n=2$ produces "re", "ef", "fu", "un", and "nd". Jaccard similarity divides the number of shared fragments by the number of all distinct fragments. Denote the character-fragment set of text $x$ as $N_n(x)$; the maximum similarity between candidate instruction $q_z$ and the reference-instruction set $D$ is

$$
S(z,D)=\max_{d\in D}\frac{|N_n(q_z)\cap N_n(d)|}{|N_n(q_z)\cup N_n(d)|},
\qquad \operatorname{novelty}(z)=1-S(z,D).
$$

When $D$ is empty, the maximum similarity is defined as 0; the similarity of two empty fragment sets is defined as 1, and an empty instruction is still rejected for lacking a task. The higher $S(z,D)$ is, the closer the candidate is to an existing training instruction; it is only one screening signal and does not mean semantic equivalence. The frozen evaluation set additionally uses a normalized task-identity check: when the candidate fully overlaps an evaluation task, it must not enter the training data pool regardless of novelty and response quality.

| Check object | Comparison scope | Use of the result |
|:---|:---|:---|
| Training reference instructions | The candidate versus existing training tasks | Highly similar candidates go to review, to check template rewriting or insufficient coverage |
| Candidates in the same batch | Inside the current generation batch | Prevents many slight variants of the same template from crowding out the data budget |
| Frozen evaluation tasks | The candidate task versus independent evaluation tasks | Reject on full overlap to keep subsequent evaluation independent |
## Step 3: How verifier evidence decides admit, review, and reject

A verifier provides traceable judgments about a candidate: format rules check the structure, execution verification checks the running result, and quality scoring supplements the evaluation of open-ended responses. Each result keeps the verifier name, version, pass status, and failure reason. A task must first declare at least one required verifier; an empty instruction or an empty response cannot provide effective supervision even if it receives a high score.

Only after all required verifiers pass are quality and similarity used to decide the candidate's destination. Let the quality score be $Q$, and let the review line and the admit line be $\tau_r$ and $\tau_a$, with $0\le\tau_r\le\tau_a\le1$: reject when $Q<\tau_r$; review when $\tau_r\le Q<\tau_a$; admit when $Q\ge\tau_a$ and there is no other risk. For example, if the two lines are 0.60 and 0.80, 0.60 goes to review and 0.80 may be admitted. If contamination and a near-duplicate are hit at the same time, all reasons are kept, but the final decision is still reject.

| Decision | Trigger condition | Follow-up action |
|:---|:---|:---|
| Admit | Content complete, no evaluation contamination, required verification passed, similarity below the review line, and quality reaching the admit line | Keep the generation and verification evidence and enter the data contract and split audit |
| Review | Required verification passed, but the candidate is a near-duplicate or its quality lies in the review interval | Manually check the task value and response quality, then decide whether to re-admit |
| Reject | Content missing, evaluation contamination, required verification missing or failed, or quality below the review line | Keep the reasons and repair or remove the candidate |

![Similarity, evaluation contamination, and verifiers jointly decide the candidate destination](../public/02_PyTorch_Algorithms/pt_synthetic_data_verifier_gate.svg)
<a id="mechanism-practice"></a>
## Step 4: Implement verifier admission for synthetic candidates

The problem provides the task blueprint, generation source, reference instructions, and verification results. The skeleton validates thresholds, collects problems, and saves results; you will check whether the source information is complete, compute instruction similarity, choose admit/review/reject, and filter out the candidates that can be handed to Section 32 for further checking. The tests cover replication of an existing task, near-duplicates within the batch, replay of an evaluation task, missing verifiers, and threshold-equality cases.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Check whether the generation source is complete<br>`build_generation_identity` | Check whether the blueprint, generator, template, and candidate ID are complete | Any version change must change the identity; missing fields must not form a valid identity | The identity changes after the same candidate switches template version, and an error is raised when the generator is missing |
| TODO 2: Compute the set similarity<br>`max_reference_similarity` | Identify template rewriting with character-fragment Jaccard similarity | $n$ must be a positive integer; an empty reference set returns zero; an exact duplicate returns one | Exact duplicate, different task, empty reference set, and illegal $n$ give the expected results |
| TODO 3: Choose the three-state admission result<br>`decide_synthetic_admission` | After all reasons are collected, choose the admission result by risk priority | The threshold order is valid; required verifiers keep their version and failure reason; reject takes precedence over review | A clean candidate is admitted; two kinds of near-duplicate go to review; contamination, a missing verifier, or a failed verifier is rejected |
| TODO 4: Filter records that may continue to audit<br>`build_sft_candidate_records` | Judge whether the decision and the reasons simultaneously allow handoff | Sample identities must not repeat; the source, verifier versions, and decision are traceable | Reject and review rows are excluded; a contradiction between decision and reasons is excluded; generation, scoring, and verification evidence is preserved in full |

```python
from copy import deepcopy
import json
from typing import Dict, Iterable, List, Sequence

```


```python
def normalize_text(text: object) -> str:
    """Normalize case and whitespace to form the representation used by similarity and exact-task comparison."""
    return " ".join(str(text or "").casefold().split())


def build_generation_identity(candidate: Dict[str, object]) -> tuple[str, str, str, str]:
    """Read the blueprint, generation model, template version, and candidate ID, and reject missing fields or empty values."""
    fields = ("blueprint_id", "generator_id", "template_id", "candidate_id")
    identity = tuple(str(candidate.get(field) or "").strip() for field in fields)
    # ==========================================
    # TODO 1: Check that the generation source is complete
    # ==========================================
    # missing = ???  # List of field names; keep only the fields whose generation-identity component is empty.
    raise NotImplementedError("TODO 1：检查生成来源是否齐全")
    if missing:
        raise ValueError(f"生成身份字段缺失：{missing}")
    return identity


def character_ngrams(text: object, n: int = 2) -> set[str]:
    """Extract the character-fragment set, keeping short text as a single fragment."""
    normalized = normalize_text(text)
    if not normalized:
        return set()
    if len(normalized) < n:
        return {normalized}
    return {normalized[index:index + n] for index in range(len(normalized) - n + 1)}


def max_reference_similarity(
    instruction: object, references: Iterable[object], n: int = 2
) -> float:
    """Compare character sets and return the maximum overlap ratio between the candidate and the reference instructions."""
    if type(n) is not int or n <= 0:
        raise ValueError("n 必须为正整数")
    candidate_ngrams = character_ngrams(instruction, n=n)
    similarities = []
    for reference in references:
        reference_ngrams = character_ngrams(reference, n=n)
        union = candidate_ngrams | reference_ngrams
        # ==========================================
        # TODO 2: Compute the set similarity
        # ==========================================
        # similarity = ???  # [0, 1]; overlap ratio of the two character-fragment sets, with two empty sets treated as identical.
        raise NotImplementedError("TODO 2：计算集合相似度")
        similarities.append(similarity)
    return max(similarities, default=0.0)


def decide_synthetic_admission(
    candidate: Dict[str, object],
    training_references: Sequence[str],
    batch_references: Sequence[str],
    evaluation_tasks: set[str],
    required_verifiers: Sequence[str],
    similarity_review_threshold: float = 0.72,
    quality_admit_threshold: float = 0.80,
    quality_review_threshold: float = 0.60,
) -> Dict[str, object]:
    """Keep each risk and choose the result in the priority order reject, review, admit."""
    if not required_verifiers or any(not isinstance(name, str) or not name.strip() for name in required_verifiers):
        raise ValueError("必须声明至少一个具名验证器")
    if not 0.0 <= similarity_review_threshold <= 1.0:
        raise ValueError("similarity_review_threshold 必须位于 [0, 1]")
    if not 0.0 <= quality_review_threshold <= quality_admit_threshold <= 1.0:
        raise ValueError("质量阈值必须满足 0 <= review <= admit <= 1")
    generation_identity = build_generation_identity(candidate)
    instruction_key = normalize_text(candidate.get("instruction", ""))
    training_similarity = max_reference_similarity(
        candidate.get("instruction", ""), training_references
    )
    batch_similarity = max_reference_similarity(
        candidate.get("instruction", ""), batch_references
    )
    quality_score = float(candidate.get("quality_score", 0.0))
    if not 0.0 <= quality_score <= 1.0:
        raise ValueError("quality_score 必须位于 [0, 1]")
    verifier_evidence = deepcopy(candidate.get("verifier_results") or {})
    if not isinstance(verifier_evidence, dict):
        raise ValueError("verifier_results 必须为字典")
    reasons = []
    if not instruction_key:
        reasons.append("missing_instruction")
    if not normalize_text(candidate.get("response")):
        reasons.append("missing_response")
    if instruction_key in evaluation_tasks:
        reasons.append("evaluation_task_leak")
    for verifier in required_verifiers:
        evidence = verifier_evidence.get(verifier)
        if not isinstance(evidence, dict) or not evidence.get("version"):
            reasons.append(f"required_verifier_missing:{verifier}")
        elif evidence.get("passed") is not True:
            reasons.append(f"required_verifier_failed:{verifier}")
            if not str(evidence.get("failure_reason") or "").strip():
                reasons.append(f"required_verifier_reason_missing:{verifier}")
    if training_similarity >= similarity_review_threshold:
        reasons.append("high_training_similarity")
    if batch_similarity >= similarity_review_threshold:
        reasons.append("high_batch_similarity")
    if quality_review_threshold <= quality_score < quality_admit_threshold:
        reasons.append("quality_needs_review")
    elif quality_score < quality_review_threshold:
        reasons.append("quality_below_minimum")

    reject_reasons = [
        reason for reason in reasons
        if reason in {"evaluation_task_leak", "missing_instruction", "missing_response"}
        or reason.startswith("required_verifier_missing:")
        or reason.startswith("required_verifier_failed:")
        or reason.startswith("required_verifier_reason_missing:")
        or reason == "quality_below_minimum"
    ]
    # ==========================================
    # TODO 3: Choose the three-state admission result
    # ==========================================
    # decision = ???  # String; reject when there is a reject reason, otherwise review when there is a review reason, and admit otherwise.
    raise NotImplementedError("TODO 3：选择三态准入结果")
    return {
        "candidate_id": generation_identity[3],
        "blueprint_id": generation_identity[0],
        "generator_id": generation_identity[1],
        "template_id": generation_identity[2],
        "instruction": str(candidate.get("instruction") or "").strip(),
        "response": str(candidate.get("response") or "").strip(),
        "generation_identity": generation_identity,
        "training_similarity": training_similarity,
        "batch_similarity": batch_similarity,
        "quality_score": quality_score,
        "verifier_evidence": verifier_evidence,
        "decision": decision,
        "reasons": reasons,
    }


def build_sft_candidate_records(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Convert the candidates that pass screening into SFT records, preserving source versions and verification results."""
    records = []
    seen_ids = set()
    for row in rows:
        # ==========================================
        # TODO 4: Filter records that may continue to audit
        # ==========================================
        # handoff_allowed = ???  # bool; satisfies both the admission decision and the consistency of the reason list.
        raise NotImplementedError("TODO 4：筛选可继续审计的记录")
        if not handoff_allowed:
            continue
        sample_id = str(row["candidate_id"])
        if sample_id in seen_ids:
            raise ValueError(f"接纳样本身份重复：{sample_id}")
        seen_ids.add(sample_id)
        verifier_versions = {
            name: evidence["version"]
            for name, evidence in row["verifier_evidence"].items()
            if isinstance(evidence, dict) and evidence.get("version")
        }
        records.append({
            "sample_id": sample_id,
            "source_id": json.dumps(list(row["generation_identity"]), ensure_ascii=False, separators=(",", ":")),
            "split": "train",
            "instruction": row["instruction"],
            "input": "",
            "response": row["response"],
            "admission_decision": row["decision"],
            "verifier_versions": verifier_versions,
            "provenance": {
                "generation_identity": list(row["generation_identity"]),
                "admission_decision": row["decision"],
                "verifier_evidence": deepcopy(row["verifier_evidence"]),
                "quality_score": row["quality_score"],
                "training_similarity": row["training_similarity"],
                "batch_similarity": row["batch_similarity"],
                "reasons": list(row["reasons"]),
            },
        })
    return records
```

## Tests

Run the CPU mechanism tests below to check whether the source versions are complete, how similarity affects the candidate destination, whether a verification failure takes priority for rejection, and whether the records handed to Section 32 still keep the generation and verification information.

```python
def _candidate(**overrides) -> Dict[str, object]:
    """Build a candidate whose source, quality, and verification results can be overridden."""
    base = {
        "candidate_id": "candidate-1",
        "blueprint_id": "refund-v1",
        "generator_id": "teacher-v2",
        "template_id": "self-instruct-v1",
        "instruction": "说明未发货订单如何修改收货地址",
        "response": "先核对订单状态，再更新地址并确认结果。",
        "quality_score": 0.92,
        "verifier_results": {
            "format": {"passed": True, "version": "format-v1", "failure_reason": None},
            "answer": {"passed": True, "version": "answer-v2", "failure_reason": None},
        },
    }
    return {**base, **overrides}


def _assert_raises(error_type, fn) -> None:
    """Confirm that invalid input raises the specified exception."""
    try:
        fn()
    except error_type:
        return
    raise AssertionError(f"预期抛出 {error_type.__name__}")


def test_generation_identity():
    """Check the generation-version change and the missing identity."""
    original = _candidate()
    changed = _candidate(template_id="self-instruct-v2")
    assert build_generation_identity(original) != build_generation_identity(changed)
    _assert_raises(ValueError, lambda: build_generation_identity(_candidate(generator_id="")))


def test_similarity_boundaries():
    """Check similarity for an empty reference, an exact duplicate, and a different task."""
    instruction = "说明未发货订单如何修改收货地址"
    assert max_reference_similarity(instruction, []) == 0.0
    assert max_reference_similarity(instruction, [instruction]) == 1.0
    different = max_reference_similarity(instruction, ["计算两个矩阵的乘积"])
    assert 0.0 <= different < 0.5
    _assert_raises(ValueError, lambda: max_reference_similarity(instruction, [], n=0))


def test_admission_decisions():
    """Cover the sources of admit, review, and reject separately."""
    required = ["format", "answer"]
    clean = decide_synthetic_admission(
        _candidate(), ["解释退款处理时限"], [], set(), required
    )
    assert clean["decision"] == "admit" and clean["reasons"] == []

    repeated = decide_synthetic_admission(
        _candidate(), [_candidate()["instruction"]], [], set(), required
    )
    assert repeated["decision"] == "review"
    assert "high_training_similarity" in repeated["reasons"]

    batch_duplicate = decide_synthetic_admission(
        _candidate(), [], [_candidate()["instruction"]], set(), required
    )
    assert batch_duplicate["decision"] == "review"
    assert "high_batch_similarity" in batch_duplicate["reasons"]

    contaminated = decide_synthetic_admission(
        _candidate(), [], [], {normalize_text(_candidate()["instruction"])}, required
    )
    assert contaminated["decision"] == "reject"
    assert "evaluation_task_leak" in contaminated["reasons"]

    failed = decide_synthetic_admission(
        _candidate(verifier_results={
            "format": {"passed": True, "version": "format-v1", "failure_reason": None},
            "answer": {"passed": False, "version": "answer-v2", "failure_reason": "wrong_answer"},
        }),
        [], [], set(), required,
    )
    assert failed["decision"] == "reject"
    assert failed["reasons"] == ["required_verifier_failed:answer"]

    uncertain = decide_synthetic_admission(
        _candidate(quality_score=0.70), [], [], set(), required
    )
    assert uncertain["decision"] == "review"
    assert uncertain["reasons"] == ["quality_needs_review"]
    _assert_raises(
        ValueError,
        lambda: decide_synthetic_admission(
            _candidate(), [], [], set(), required,
            quality_admit_threshold=0.5, quality_review_threshold=0.8,
        ),
    )


def test_reject_precedes_review():
    """Record multiple reasons at once and ensure reject takes precedence."""
    candidate = _candidate(
        quality_score=0.70,
        verifier_results={
            "format": {"passed": False, "version": "format-v1", "failure_reason": "bad_format"},
            "answer": {"passed": True, "version": "answer-v2", "failure_reason": None},
        },
    )
    row = decide_synthetic_admission(
        candidate,
        [candidate["instruction"]],
        [],
        {normalize_text(candidate["instruction"])},
        ["format", "answer"],
    )
    assert row["decision"] == "reject"
    assert set(row["reasons"]) == {
        "evaluation_task_leak",
        "required_verifier_failed:format",
        "high_training_similarity",
        "quality_needs_review",
    }


def test_sft_candidate_handoff():
    """Check handoff filtering, duplicate identities, and verifier versions."""
    admitted = decide_synthetic_admission(
        _candidate(), ["解释退款处理时限"], [], set(), ["format", "answer"]
    )
    rejected = decide_synthetic_admission(
        _candidate(candidate_id="candidate-2"),
        [], [], {normalize_text(_candidate()["instruction"])}, ["format", "answer"],
    )
    records = build_sft_candidate_records([admitted, rejected])
    assert build_sft_candidate_records([rejected]) == []
    assert build_sft_candidate_records([{**admitted, "decision": "review"}]) == []
    assert [record["sample_id"] for record in records] == ["candidate-1"]
    assert json.loads(records[0]["source_id"]) == ["refund-v1", "teacher-v2", "self-instruct-v1", "candidate-1"]
    assert records[0]["split"] == "train" and records[0]["response"]
    assert records[0]["verifier_versions"] == {"format": "format-v1", "answer": "answer-v2"}
    _assert_raises(ValueError, lambda: build_sft_candidate_records([admitted, admitted]))



def test_empty_content_and_verifier_policy():
    """Empty supervision, an empty verification policy, and a missing version must all fail admission."""
    required = ["format", "answer"]
    for field in ("instruction", "response"):
        row = decide_synthetic_admission(_candidate(**{field: "   "}), [], [], set(), required)
        assert row["decision"] == "reject" and f"missing_{field}" in row["reasons"]
    _assert_raises(ValueError, lambda: build_generation_identity(_candidate(template_id=None)))
    _assert_raises(ValueError, lambda: decide_synthetic_admission(_candidate(), [], [], set(), []))
    row = decide_synthetic_admission(_candidate(verifier_results={"format": {"passed": True}}), [], [], set(), required)
    assert row["decision"] == "reject"
    assert set(row["reasons"]) == {"required_verifier_missing:format", "required_verifier_missing:answer"}
    _assert_raises(ValueError, lambda: max_reference_similarity("文本", [], n=True))


def test_quality_threshold_boundaries():
    """When the quality exactly equals the review line or the admit line, it enters the corresponding interval."""
    for score, expected in ((0.59, "reject"), (0.60, "review"), (0.799, "review"), (0.80, "admit")):
        row = decide_synthetic_admission(_candidate(quality_score=score), [], [], set(), ["format", "answer"])
        assert row["decision"] == expected
    for score in (float("nan"), -0.1, 1.1):
        _assert_raises(ValueError, lambda: decide_synthetic_admission(_candidate(quality_score=score), [], [], set(), ["format", "answer"]))


def test_handoff_evidence_and_consistency():
    """Evidence is handed off completely and copied independently; a decision that contradicts the reasons must not be handed off."""
    candidate = _candidate()
    row = decide_synthetic_admission(candidate, [], [], set(), ["format", "answer"])
    record = build_sft_candidate_records([row])[0]
    assert record["provenance"]["generation_identity"] == list(row["generation_identity"])
    assert record["provenance"]["verifier_evidence"] == candidate["verifier_results"]
    row["verifier_evidence"]["answer"]["version"] = "changed"
    assert record["provenance"]["verifier_evidence"]["answer"]["version"] == "answer-v2"
    inconsistent = {**row, "reasons": ["evaluation_task_leak"]}
    assert build_sft_candidate_records([inconsistent]) == []
    # JSON encoding preserves component boundaries, so a component containing a separator does not change the source.
    special = decide_synthetic_admission(_candidate(blueprint_id="refund|v1"), [], [], set(), ["format", "answer"])
    assert json.loads(build_sft_candidate_records([special])[0]["source_id"])[0] == "refund|v1"


test_generation_identity()
test_similarity_boundaries()
test_admission_decisions()
test_reject_precedes_review()
test_sft_candidate_handoff()
print("✅ 合成候选生成身份、相似度、验证器与三态准入测试通过。")
test_empty_content_and_verifier_policy()
test_quality_threshold_boundaries()
test_handoff_evidence_and_consistency()

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please first try to complete the code yourself and get the tests passing.<br>
> If you get stuck and have no idea, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
def normalize_text(text: object) -> str:
    """Normalize case and whitespace to form the representation used by similarity and exact-task comparison."""
    return " ".join(str(text or "").casefold().split())


def build_generation_identity(candidate: Dict[str, object]) -> tuple[str, str, str, str]:
    """Read the blueprint, generation model, template version, and candidate ID, and reject missing fields or empty values."""
    fields = ("blueprint_id", "generator_id", "template_id", "candidate_id")
    identity = tuple(str(candidate.get(field) or "").strip() for field in fields)
    # TODO 1: Check that the generation source is complete
    missing = [field for field, value in zip(fields, identity) if not value]
    if missing:
        raise ValueError(f"生成身份字段缺失：{missing}")
    return identity


def character_ngrams(text: object, n: int = 2) -> set[str]:
    """Extract the character-fragment set, keeping short text as a single fragment."""
    normalized = normalize_text(text)
    if not normalized:
        return set()
    if len(normalized) < n:
        return {normalized}
    return {normalized[index:index + n] for index in range(len(normalized) - n + 1)}


def max_reference_similarity(
    instruction: object, references: Iterable[object], n: int = 2
) -> float:
    """Compare character sets and return the maximum overlap ratio between the candidate and the reference instructions."""
    if type(n) is not int or n <= 0:
        raise ValueError("n 必须为正整数")
    candidate_ngrams = character_ngrams(instruction, n=n)
    similarities = []
    for reference in references:
        reference_ngrams = character_ngrams(reference, n=n)
        union = candidate_ngrams | reference_ngrams
        # TODO 2: Compute the set similarity
        similarity = len(candidate_ngrams & reference_ngrams) / len(union) if union else 1.0
        similarities.append(similarity)
    return max(similarities, default=0.0)


def decide_synthetic_admission(
    candidate: Dict[str, object],
    training_references: Sequence[str],
    batch_references: Sequence[str],
    evaluation_tasks: set[str],
    required_verifiers: Sequence[str],
    similarity_review_threshold: float = 0.72,
    quality_admit_threshold: float = 0.80,
    quality_review_threshold: float = 0.60,
) -> Dict[str, object]:
    """Keep each risk and choose the result in the priority order reject, review, admit."""
    if not required_verifiers or any(not isinstance(name, str) or not name.strip() for name in required_verifiers):
        raise ValueError("必须声明至少一个具名验证器")
    if not 0.0 <= similarity_review_threshold <= 1.0:
        raise ValueError("similarity_review_threshold 必须位于 [0, 1]")
    if not 0.0 <= quality_review_threshold <= quality_admit_threshold <= 1.0:
        raise ValueError("质量阈值必须满足 0 <= review <= admit <= 1")
    generation_identity = build_generation_identity(candidate)
    instruction_key = normalize_text(candidate.get("instruction", ""))
    training_similarity = max_reference_similarity(
        candidate.get("instruction", ""), training_references
    )
    batch_similarity = max_reference_similarity(
        candidate.get("instruction", ""), batch_references
    )
    quality_score = float(candidate.get("quality_score", 0.0))
    if not 0.0 <= quality_score <= 1.0:
        raise ValueError("quality_score 必须位于 [0, 1]")
    verifier_evidence = deepcopy(candidate.get("verifier_results") or {})
    if not isinstance(verifier_evidence, dict):
        raise ValueError("verifier_results 必须为字典")
    reasons = []
    if not instruction_key:
        reasons.append("missing_instruction")
    if not normalize_text(candidate.get("response")):
        reasons.append("missing_response")
    if instruction_key in evaluation_tasks:
        reasons.append("evaluation_task_leak")
    for verifier in required_verifiers:
        evidence = verifier_evidence.get(verifier)
        if not isinstance(evidence, dict) or not evidence.get("version"):
            reasons.append(f"required_verifier_missing:{verifier}")
        elif evidence.get("passed") is not True:
            reasons.append(f"required_verifier_failed:{verifier}")
            if not str(evidence.get("failure_reason") or "").strip():
                reasons.append(f"required_verifier_reason_missing:{verifier}")
    if training_similarity >= similarity_review_threshold:
        reasons.append("high_training_similarity")
    if batch_similarity >= similarity_review_threshold:
        reasons.append("high_batch_similarity")
    if quality_review_threshold <= quality_score < quality_admit_threshold:
        reasons.append("quality_needs_review")
    elif quality_score < quality_review_threshold:
        reasons.append("quality_below_minimum")

    reject_reasons = [
        reason for reason in reasons
        if reason in {"evaluation_task_leak", "missing_instruction", "missing_response"}
        or reason.startswith("required_verifier_missing:")
        or reason.startswith("required_verifier_failed:")
        or reason.startswith("required_verifier_reason_missing:")
        or reason == "quality_below_minimum"
    ]
    # TODO 3: Choose the three-state admission result
    decision = "reject" if reject_reasons else "review" if reasons else "admit"
    return {
        "candidate_id": generation_identity[3],
        "blueprint_id": generation_identity[0],
        "generator_id": generation_identity[1],
        "template_id": generation_identity[2],
        "instruction": str(candidate.get("instruction") or "").strip(),
        "response": str(candidate.get("response") or "").strip(),
        "generation_identity": generation_identity,
        "training_similarity": training_similarity,
        "batch_similarity": batch_similarity,
        "quality_score": quality_score,
        "verifier_evidence": verifier_evidence,
        "decision": decision,
        "reasons": reasons,
    }


def build_sft_candidate_records(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    """Convert the candidates that pass screening into SFT records, preserving source versions and verification results."""
    records = []
    seen_ids = set()
    for row in rows:
        # TODO 4: Filter records that may continue to audit
        handoff_allowed = row["decision"] == "admit" and not row["reasons"]
        if not handoff_allowed:
            continue
        sample_id = str(row["candidate_id"])
        if sample_id in seen_ids:
            raise ValueError(f"接纳样本身份重复：{sample_id}")
        seen_ids.add(sample_id)
        verifier_versions = {
            name: evidence["version"]
            for name, evidence in row["verifier_evidence"].items()
            if isinstance(evidence, dict) and evidence.get("version")
        }
        records.append({
            "sample_id": sample_id,
            "source_id": json.dumps(list(row["generation_identity"]), ensure_ascii=False, separators=(",", ":")),
            "split": "train",
            "instruction": row["instruction"],
            "input": "",
            "response": row["response"],
            "admission_decision": row["decision"],
            "verifier_versions": verifier_versions,
            "provenance": {
                "generation_identity": list(row["generation_identity"]),
                "admission_decision": row["decision"],
                "verifier_evidence": deepcopy(row["verifier_evidence"]),
                "quality_score": row["quality_score"],
                "training_similarity": row["training_similarity"],
                "batch_similarity": row["batch_similarity"],
                "reasons": list(row["reasons"]),
            },
        })
    return records
```

### Analysis

#### TODO 1: Check that the generation source is complete

- The source identity contains the blueprint, generator, template, and candidate ID; an empty value should be treated as missing and must not first be converted into the seemingly valid text "None".
- The skeleton normalizes the source in a fixed order, and the answer finds the missing components. `test_generation_identity` and the empty-content test check version changes, empty strings, and empty values, and the skeleton uniformly rejects an incomplete identity.

#### TODO 2: Compute the set similarity

- Jaccard compares the proportion of shared fragments among all distinct fragments. An empty reference set has nothing to compare against, so the maximum is defined as 0; two empty sets are treated as completely overlapping.
- The answer computes the intersection-over-union of each pair of sets, and the skeleton takes the maximum; the similarity tests cover an exact duplicate, a different task, an empty reference, and an illegal fragment length.

#### TODO 3: Choose the three-state admission result

- Reject reasons take precedence over review reasons: contamination or verification failure is not offset by a high quality score. When the quality exactly equals the review line or the admit line, it should enter the corresponding interval respectively.
- The answer judges the reject reasons first and then the remaining reasons. `test_reject_precedes_review` keeps the combined risks, and the threshold and empty-supervision tests check low scores, equality boundaries, and cases with no valid response.

#### TODO 4: Filter records that may continue to audit

- Handoff requires both an admit decision and an empty reason list; review does not mean the problem has already been fixed and must not enter training together with admitted rows.
- Only records whose status is admit and whose problem list is empty are copied. The test deliberately provides a candidate that "is marked admit but still has reject reasons" and confirms that it is excluded; for passing records, the generation configuration, score, and verifier information are preserved in full.
<a id="framework-check"></a>

## Framework conformance check (optional)

Using the same candidates, thresholds, and verification results, compare the three-state admission implementation of Step 4 with the admitted set, generation identity, and SFT fields after filtering by Hugging Face Datasets.

| Check object | Step 4 teaching implementation | Mature-framework CPU path | Shared input and pass condition |
|:---|:---|:---|:---|
| Admitted set | `decide_synthetic_admission` produces the three-state records | `Dataset.filter` selects `decision == "admit"` | Use the same batch of candidates; the candidate IDs after filtering exactly match the local admitted set |
| Generation lineage | `generation_identity` and `source_id` | `Dataset.features` and row fields | Use the same generation identity; the blueprint, generator, template, and candidate ID stay unchanged after conversion |
| SFT handoff fields | `build_sft_candidate_records` | `Dataset.from_list` forms the training candidate dataset | Use the same admitted rows; the sample, source, split, instruction, and response fields are non-empty and readable |

```python
from importlib.metadata import version

try:
    from datasets import Dataset
except ImportError:
    framework_check = {
        "status": "skipped",
        "reason": "请使用 PT-CPU 环境运行本单元",
    }
else:
    def check_synthetic_data_interface():
        """Check the local admission decisions against Datasets filtering, lineage, and SFT handoff fields."""
        def framework_candidate(**overrides):
            """Build a three-state candidate for the interface round trip."""
            base = {
                "candidate_id": "candidate-1",
                "blueprint_id": "refund-v1",
                "generator_id": "teacher-v2",
                "template_id": "self-instruct-v1",
                "instruction": "说明未发货订单如何修改收货地址",
                "response": "先核对订单状态，再更新地址并确认结果。",
                "quality_score": 0.92,
                "verifier_results": {
                    "format": {"passed": True, "version": "format-v1", "failure_reason": None},
                    "answer": {"passed": True, "version": "answer-v2", "failure_reason": None},
                },
            }
            return {**base, **overrides}

        candidates = [
            framework_candidate(),
            framework_candidate(candidate_id="candidate-2", instruction="解释退款处理时限"),
            framework_candidate(
                candidate_id="candidate-3",
                instruction="列出账户注销步骤",
                verifier_results={
                    "format": {"passed": True, "version": "format-v1", "failure_reason": None},
                    "answer": {"passed": False, "version": "answer-v2", "failure_reason": "wrong_answer"},
                },
            ),
        ]
        references = ["解释退款处理时限"]
        rows = [
            decide_synthetic_admission(
                candidate, references, [], set(), ["format", "answer"]
            )
            for candidate in candidates
        ]
        serializable_rows = [
            {
                **row,
                "generation_identity": list(row["generation_identity"]),
                "reasons": list(row["reasons"]),
            }
            for row in rows
        ]
        dataset = Dataset.from_list(serializable_rows)
        admitted_dataset = dataset.filter(lambda row: row["decision"] == "admit")
        local_admitted_ids = [row["candidate_id"] for row in rows if row["decision"] == "admit"]
        framework_admitted_ids = admitted_dataset["candidate_id"]
        sft_records = build_sft_candidate_records(rows)
        sft_dataset = Dataset.from_list(sft_records)
        checks = {
            "admitted_ids_match": framework_admitted_ids == local_admitted_ids,
            "rows_values_and_order_preserved": dataset.to_list() == serializable_rows,
            "handoff_values_preserved": sft_dataset.to_list() == sft_records,
            "lineage_fields_preserved": all(
                row["blueprint_id"] and row["generator_id"] and row["template_id"]
                for row in admitted_dataset
            ),
            "generation_identity_preserved": all(
                len(row["generation_identity"]) == 4
                for row in admitted_dataset
            ),
            "sft_handoff_fields_readable": all(
                row["sample_id"] and row["source_id"] and row["split"] == "train"
                and row["instruction"] and row["response"]
                for row in sft_dataset
            ),
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise AssertionError(f"合成数据框架核对失败：{failed}")
        return {
            "status": "passed",
            "check_kind": "data_interface",
            "versions": {"datasets": version("datasets")},
            "checks": checks,
            "candidate_rows": len(dataset),
            "admitted_rows": len(admitted_dataset),
        }

    framework_check = check_synthetic_data_interface()

framework_check
```

## Related Reading

After understanding generation and screening, you can compare data synthesis methods and then hand the admitted candidates to the split audit and the quality project.

- [Self-Instruct paper](https://arxiv.org/abs/2212.10560): observe how seed tasks, generation, and filtering jointly affect the data distribution.
- [Magpie paper](https://arxiv.org/abs/2406.08464): compare another synthetic source and its generation hypothesis.
- [32. SFT Dataset Contract and Leakage Audit](./32_Data_Engineering_for_SFT.md): continue checking concrete records, training duplicates, and frozen evaluation tasks.
- [64. SFT Data Quality Project](./64_SFT_Data_Quality_Project.md): compare the actual impact of data selection under a fixed model and evaluation convention.