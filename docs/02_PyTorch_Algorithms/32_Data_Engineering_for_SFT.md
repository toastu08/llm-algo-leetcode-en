# 32. Data Engineering for SFT | SFT 数据契约与泄漏审计
**Difficulty:** Medium | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `post-training`, `SFT`, `data governance` | **Audience:** post-training learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/32_Data_Engineering_for_SFT.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

After deciding to use demonstration answers for SFT, you still need to check where these demonstrations come from, whether they are duplicated, and whether they contain tasks that were originally used for evaluation. When the source is unclear, it is impossible to confirm which batch of data the model used; duplicate samples change the proportion of each kind of task in training; and evaluation tasks entering training or candidate adjustment constitute evaluation leakage, which makes the score unable to show how the model performs on unseen tasks.

This section first checks whether the source, purpose, instruction, and answer are complete, then compares task inputs and complete samples separately: the former finds the task overlap between training and evaluation, and the latter finds duplicate demonstrations in the training set. After the checks pass, it saves the records actually used and their sources; rejected records keep all the reasons. Then it uses the passing content to build prompts, answers, and supervision labels.

**Keywords:** `data contract`, `deduplication`, `split isolation`, `decontamination`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) by default, and runs [the Step 4 questions and tests](#mechanism-practice).
- **Framework check:** To check whether the admission records can enter Hugging Face Datasets losslessly, use [`PT-CPU`](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart); after completing Step 4, run the [framework consistency check](#framework-check).

---
## Prerequisite Reading

**Introduction:** Section 33 first determines whether SFT is needed and produces the data request; this section then uses structured samples and stable identities to check whether the candidate demonstrations can enter training.
- [33. Post-Training Admission and Stage Selection](./33_Fine_Tuning_Readiness.md)
- [04. Python Config and Data Entry](../00_Prerequisites/04_Python_Config_and_Data_Entry.md)

---

## Step 1: How an SFT sample goes from its source into supervision data

A candidate demonstration must state its source, its split, the task condition, and the expected answer at the same time. The data contract is the shared agreement on this content: the identity is used for traceability, the training/validation/test split determines the purpose, the instruction and context describe the task, and the answer provides the supervision target. After the fields are complete, duplicates and evaluation overlap must still be checked before a trainable record can be formed.

For example, one demonstration of the refund task has a clear source and answer; another one changes the identifier but copies the same task and answer; and a third task has already been used for the independent evaluation. These records may all have complete fields, yet they cannot enter training together for that reason. The audit result needs to carry the specific content that passed, rather than looking up the original candidate pool only by an identifier that may be reused.

| Contract dimension | Acceptance condition | What it means when not satisfied |
|:---|:---|:---|
| Traceable identity | The sample identifier and source are non-empty, and generated data also keeps the generation and verification records | The data source and the failure samples cannot be traced back |
| Split role | Explicitly belongs to training, validation, or test | The purpose of the record cannot be determined |
| Task input | The instruction is non-empty, and the optional context together with the instruction defines the task | The model lacks the task condition |
| Supervision target | The answer is non-empty and separated from the task input | There is no effective target, or the supervision scope cannot be delimited |

![SFT data admission chain](../public/02_PyTorch_Algorithms/32_sft_data_admission_flow.svg)
## Step 2: How to identify training-set duplicates and evaluation data leakage

Duplicate identity can only reveal that the same sample identity is reused, and cannot find the same content after the identity is changed. The frozen evaluation set is a validation or test set whose members and purposes are fixed in advance, and its tasks do not enter the training pool. The validation set can be used for candidate selection, and the final test set is used for the independent inspection after the scheme is fixed. Training-set deduplication needs to compare complete samples, while the leakage check between training and evaluation compares only the task inputs; if the leakage check mixes in the answer, the same task with a different answer may escape the check. A fingerprint here is a content key used for equality comparison, not a semantic similarity score. This example strips leading and trailing whitespace and unifies letter case, keeping the whitespace inside the body; the comparison scope differs, but the normalization rule stays the same.

Let the normalized instruction, context, and answer be $i(x)$, $c(x)$, and $r(x)$ respectively, then the two comparison keys are

$$
f_{\mathrm{task}}(x)=\big(i(x),c(x)\big),\qquad
f_{\mathrm{example}}(x)=\big(i(x),c(x),r(x)\big).
$$

The task-input fingerprint characterizes "what the model has to answer", and the complete-sample fingerprint also includes "how the model is expected to answer". Such exact comparison can find duplicate tasks with a changed identifier or a changed answer; near-duplicates after rewriting still need similarity screening and review. For data such as code, where letter case itself affects the meaning, the normalization rule should be adjusted and the audit re-run.

| Comparison key | Composition | Comparison scope | Problem found |
|:---|:---|:---|:---|
| Sample identity | The stable identifier declared by the data source | Inside the training set | The same identity is reused |
| Task-input fingerprint | The complete normalized task condition, excluding the target answer | Training set and independent evaluation set | A training task leaks into the evaluation set |
| Complete-sample fingerprint | The normalized task condition and target answer | Inside the training set | Different identities point to the same supervision sample |

![SFT data risk matrix](./../public/02_PyTorch_Algorithms/32_sft_data_risk_matrix.svg)
## Step 3: How the admission result preserves risk and limits the training content

Missing fields, duplicate identity, duplicate content, and evaluation leakage may occur at the same time. For example, a record with an empty answer may still hit an evaluation task; if the check stops immediately after a field check fails, the contamination reason that is already identifiable is lost. Comparable risks should be recorded separately; a record with incomplete fields must not occupy the deduplication position of a later legitimate sample.

Let the hit rejection reasons be a set $R(x)$; the admission decision for sample $x$ is $A(x)$:

$$
R(x)=R_{\mathrm{contract}}(x)\cup R_{\mathrm{id}}(x)\cup R_{\mathrm{duplicate}}(x)\cup R_{\mathrm{leak}}(x),\qquad
A(x)=\mathbf{1}[R(x)=\varnothing].
$$

The four subsets correspond to the contract, duplicate identity, duplicate complete sample, and evaluation leakage; $\mathbf{1}$ takes 1 when the condition holds and 0 otherwise. A record snapshot is an independent copy of the content at the time the audit passes, containing the task, answer, source, and existing verification records. After the audit passes, keep this snapshot and the source evidence, then use this content to build the prompt and answer; saving only the admission identifier and looking up the candidate pool again may bring a rejected row with the same identifier back into training.

| Risk or result | Basis for the judgment | Follow-up action |
|:---|:---|:---|
| Contract failure | The source, split, instruction, or answer is missing, or the split value is invalid | Keep the specific missing item, and re-audit after it is completed |
| Duplicate identity | An already seen training record uses the same identifier | Check the source and the data version |
| Duplicate complete sample | Both the task input and the answer have already appeared | Deduplicate and keep the source |
| Evaluation task leakage | The task input hits the frozen validation or test set | Remove the contaminated training record and keep the independent evaluation |
| Record admission | None of the determinable risks is hit | Build supervision data from the audited content, and keep the source and verification evidence |
<a id="mechanism-practice"></a>
## Step 4: Implement the SFT data contract and leakage audit

The problem provides candidate records, the training/evaluation purpose, and source information. The skeleton provides the record structure and saves a copy of the content when the checks pass; you will build the comparison keys of task inputs and complete samples, and judge duplicates and evaluation task overlap separately. The tests check a changed answer, a duplicated number, an empty answer, and preservation of the source information, and also check whether a rejected record re-enters training because its number is reused.

| TODO / Function | Mechanism the learner implements | Constraints that must be met | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Build the two kinds of fingerprints<br>`build_sft_fingerprints` | Separate the comparison keys of the task input and the complete supervision sample | A changed answer may only change the complete-sample fingerprint | After the answer is modified, the task-input fingerprint stays unchanged and the complete-sample fingerprint changes accordingly |
| TODO 2: Audit duplicates and leakage<br>`audit_sft_dataset` | Judge complete-sample duplication and task-input leakage separately | Risks are recorded independently, and the same sample may hit several at once; the handoff uses the specific admission records rather than an identifier lookup | Duplicate identity, duplicate sample, evaluation leakage, and missing supervision are recorded separately; rejected rows and evaluation rows with the same identifier do not re-enter training; the content and the generation verification evidence stay unchanged |

```python
from copy import deepcopy
from typing import Dict, List

```


```python
def normalize_sft_record(record: Dict[str, object]) -> Dict[str, object]:
    """Normalize the text fields, and keep the generation and verification evidence of synthetic data."""
    normalized = {}
    for field in ("sample_id", "source_id", "split", "instruction", "input", "response"):
        value = record.get(field)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{field} 必须为字符串或空值")
        normalized[field] = value.strip() if value is not None else ""
    provenance = record.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("provenance 必须为字典")
    normalized["provenance"] = deepcopy(provenance)
    return normalized


def assess_sft_contract(record: Dict[str, object]) -> Dict[str, object]:
    """Decide the identity and supervision contract, and keep the explainable missing fields."""
    required_identity_fields = ("sample_id", "source_id", "split")
    missing_identity_fields = [name for name in required_identity_fields if not record[name]]
    split_allowed = record["split"] in {"train", "validation", "test"}
    supervision_complete = bool(record["instruction"] and record["response"])
    contract_issues = [f"missing_{name}" for name in missing_identity_fields]
    if record["split"] and not split_allowed:
        contract_issues.append("invalid_split")
    if not record["instruction"]:
        contract_issues.append("missing_instruction")
    if not record["response"]:
        contract_issues.append("missing_response")
    admitted = not contract_issues
    return {"missing_identity_fields": missing_identity_fields, "supervision_complete": supervision_complete, "contract_issues": contract_issues, "admitted": admitted}


def build_sft_fingerprints(record: Dict[str, str]) -> Dict[str, tuple]:
    """Build the comparison keys of the task input and the complete supervision sample separately."""
    instruction = record["instruction"].casefold()
    input_text = record["input"].casefold()
    response = record["response"].casefold()
    # ==========================================
    # TODO 1: Separate the task-input fingerprint from the complete-sample fingerprint.
    # ==========================================
    # task_fingerprint = ???  # 2-tuple; identifies the task condition and does not change with the answer.
    # example_fingerprint = ???  # 3-tuple; identifies the complete supervision sample.
    raise NotImplementedError("TODO 1：构造两类指纹")
    return {"task": task_fingerprint, "example": example_fingerprint}


def audit_sft_dataset(records: List[Dict[str, object]], evaluation_task_fingerprints: set[tuple[str, str]]) -> Dict[str, object]:
    """Output the training duplicates, the cross-split leakage, and the list of admission reasons."""
    seen_sample_ids = set()
    seen_training_examples = set()
    rows = []
    admitted_sample_ids = []
    admitted_records = []
    for record in records:
        if record["split"] in {"validation", "test"}:
            continue
        contract = assess_sft_contract(record)
        fingerprints = build_sft_fingerprints(record)
        is_duplicate_identity = bool(record["sample_id"]) and record["sample_id"] in seen_sample_ids
        # ==========================================
        # TODO 2: Judge complete-sample duplication and task-input leakage separately.
        # ==========================================
        # is_duplicate_example = ???  # bool; has complete supervision content and duplicates an already seen training sample.
        # is_evaluation_leak = ???  # bool; the task input has already hit the frozen evaluation, independent of whether the answer is complete.
        raise NotImplementedError("TODO 2：审计重复与泄漏")
        reasons = []
        reasons.extend(contract["contract_issues"])
        if is_duplicate_identity:
            reasons.append("duplicate_identity")
        if is_duplicate_example:
            reasons.append("duplicate_example")
        if is_evaluation_leak:
            reasons.append("evaluation_task_leak")
        admitted = not reasons
        rows.append({"sample_id": record["sample_id"], "source_id": record["source_id"], "task_fingerprint": fingerprints["task"], "example_fingerprint": fingerprints["example"], "decision": "admit" if admitted else "reject", "reasons": reasons})
        if admitted:
            admitted_sample_ids.append(record["sample_id"])
            admitted_records.append(deepcopy(record))
        if contract["admitted"]:
            seen_sample_ids.add(record["sample_id"])
            seen_training_examples.add(fingerprints["example"])
    return {"rows": rows, "admitted_sample_ids": admitted_sample_ids, "admitted_records": admitted_records}


def build_sft_training_examples(audit_report: Dict[str, object], template_prefix: str) -> List[Dict[str, object]]:
    """Build training examples from the admission records saved during the audit, rather than looking up the candidate pool by ID."""
    examples = []
    for record in audit_report["admitted_records"]:
        prompt = template_prefix + record["instruction"]
        if record["input"]:
            prompt += "\n### Input\n" + record["input"]
        examples.append({
            "sample_id": record["sample_id"], "source_id": record["source_id"],
            "split": record["split"], "prompt": prompt, "response": record["response"],
            "provenance": deepcopy(record["provenance"]),
        })
    return examples

```

## Test

Run the CPU mechanism test below to check the sample fields, the duplication and leakage risks, the final admission list, and the training record contract handed to Section 13.


```python
def _sample_sft_records():
    """Return samples containing duplicate identity, duplicate content, evaluation contamination, empty supervision, and clean samples."""
    raw = [
        {"sample_id": "train-1", "source_id": "source-a", "split": "train", "instruction": " 按三步处理退款请求 ", "input": "订单已签收", "response": " 申请、核验、确认。 "},
        {"sample_id": "train-2", "source_id": "source-b", "split": "train", "instruction": "按三步处理退款请求", "input": "订单已签收", "response": "申请、核验、确认。"},
        {"sample_id": "train-3", "source_id": "source-c", "split": "train", "instruction": "说明退款进度", "input": "已经提交申请", "response": ""},
        {"sample_id": "train-1", "source_id": "source-d", "split": "train", "instruction": "解释退款时限", "input": "订单已签收", "response": "核验后告知处理时限。"},
        {"sample_id": "train-4", "source_id": "source-e", "split": "train", "instruction": "说明修改地址步骤", "input": "订单尚未发货", "response": "核对订单、更新地址、确认结果。"},
    ]
    return [normalize_sft_record(record) for record in raw]


def _assert_raises(error_type, fn) -> None:
    """Assert that the call raises the specified exception."""
    try:
        fn()
    except error_type:
        return
    raise AssertionError(f"预期抛出 {error_type.__name__}")


def test_contract_assessment():
    """Identity and supervision must be judged separately, and both must be satisfied for admission."""
    valid, duplicate, empty = _sample_sft_records()[:3]
    assert assess_sft_contract(valid) == {"missing_identity_fields": [], "supervision_complete": True, "contract_issues": [], "admitted": True}
    assert assess_sft_contract(empty) == {"missing_identity_fields": [], "supervision_complete": False, "contract_issues": ["missing_response"], "admitted": False}
    missing_source = {**duplicate, "source_id": ""}
    assert assess_sft_contract(missing_source)["missing_identity_fields"] == ["source_id"]
    invalid_split = {**duplicate, "split": "holdout"}
    assert assess_sft_contract(invalid_split)["contract_issues"] == ["invalid_split"]


def test_fingerprint_semantics():
    """A changed answer only changes the complete-sample fingerprint, not the task-input fingerprint."""
    first = normalize_sft_record({"instruction": "解释 LoRA", "input": "", "response": "答案 A"})
    second = normalize_sft_record({"instruction": "解释 LoRA", "input": "", "response": "答案 B"})
    first_keys = build_sft_fingerprints(first)
    second_keys = build_sft_fingerprints(second)
    assert first_keys["task"] == second_keys["task"]
    assert first_keys["example"] != second_keys["example"]


def test_dataset_audit():
    """Complete duplication and evaluation task leakage must be recorded independently."""
    records = _sample_sft_records()
    evaluation_tasks = {build_sft_fingerprints(records[0])["task"]}
    report = audit_sft_dataset(records, evaluation_tasks)
    assert report["admitted_sample_ids"] == ["train-4"]
    assert report["rows"][0]["reasons"] == ["evaluation_task_leak"]
    assert report["rows"][1]["reasons"] == ["duplicate_example", "evaluation_task_leak"]
    assert report["rows"][2]["reasons"] == ["missing_response"]
    assert report["rows"][3]["reasons"] == ["duplicate_identity"]


def test_admission_handoff():
    """Only samples that pass the admission list can enter templating."""
    records = _sample_sft_records()
    evaluation_tasks = {build_sft_fingerprints(records[0])["task"]}
    report = audit_sft_dataset(records, evaluation_tasks)
    examples = build_sft_training_examples(report, "### Instruction\n")
    assert [example["sample_id"] for example in examples] == ["train-4"]


def test_training_interface_contract():
    """The records handed to Section 13 must keep both the supervision content and the audit identity."""
    records = _sample_sft_records()
    evaluation_tasks = {build_sft_fingerprints(records[0])["task"]}
    report = audit_sft_dataset(records, evaluation_tasks)
    examples = build_sft_training_examples(report, "### Instruction\n")
    assert set(examples[0]) == {"sample_id", "source_id", "split", "prompt", "response", "provenance"}
    assert examples[0]["source_id"] == "source-e" and examples[0]["split"] == "train"
    assert [(row["sample_id"], row["source_id"], row["response"]) for row in examples] == [
        (row["sample_id"], row["source_id"], row["response"]) for row in report["admitted_records"]
    ]


def test_rejected_record_does_not_poison_seen_state():
    """A record with incomplete fields must not make a later legitimate sample be mistaken for a duplicate identity."""
    records = [
        normalize_sft_record({"sample_id": "same", "source_id": "", "split": "train", "instruction": "解释 SFT", "response": "坏记录"}),
        normalize_sft_record({"sample_id": "same", "source_id": "source-ok", "split": "train", "instruction": "解释 SFT", "response": "监督微调"}),
    ]
    report = audit_sft_dataset(records, set())
    assert report["rows"][0]["reasons"] == ["missing_source_id"]
    assert report["rows"][1]["decision"] == "admit"



def test_reused_identity_cannot_reenter_handoff():
    """Rejected rows and evaluation rows with the same ID cannot re-enter training through an ID lookup."""
    records = _sample_sft_records()
    records.append({**records[0], "split": "validation"})
    report = audit_sft_dataset(records, set())
    assert report["admitted_sample_ids"] == ["train-1", "train-4"]
    records[0]["response"] = "审计后的外部修改"
    examples = build_sft_training_examples(report, "")
    assert [row["response"] for row in examples] == ["申请、核验、确认。", "核对订单、更新地址、确认结果。"]
    assert all(row["split"] == "train" for row in examples)
    assert not any(row["source_id"] == "source-d" for row in examples)


def test_incomplete_supervision_still_reports_leak():
    """An empty answer must not hide an already identifiable evaluation task leakage."""
    record = normalize_sft_record({
        "sample_id": "empty", "source_id": "source", "split": "train",
        "instruction": "评测任务", "response": None,
    })
    report = audit_sft_dataset([record], {build_sft_fingerprints(record)["task"]})
    assert report["rows"][0]["reasons"] == ["missing_response", "evaluation_task_leak"]
    assert report["admitted_records"] == []


def test_provenance_survives_handoff():
    """The verifier evidence keeps its content after normalization, admission, and templating, and does not share mutable objects."""
    raw = {
        "sample_id": "generated", "source_id": "teacher-v1", "split": "train",
        "instruction": "解释 SFT", "response": "监督微调",
        "provenance": {"verifier_evidence": {"format": {"passed": True, "version": "v1"}}},
    }
    record = normalize_sft_record(raw)
    report = audit_sft_dataset([record], set())
    examples = build_sft_training_examples(report, "")
    assert examples[0]["provenance"] == raw["provenance"]
    raw["provenance"]["verifier_evidence"]["format"]["version"] = "changed"
    assert examples[0]["provenance"]["verifier_evidence"]["format"]["version"] == "v1"
    _assert_raises(ValueError, lambda: normalize_sft_record({**raw, "response": 123}))


test_contract_assessment()
test_fingerprint_semantics()
test_dataset_audit()
test_admission_handoff()
test_training_interface_contract()
test_rejected_record_does_not_poison_seen_state()
print("✅ SFT 契约、指纹、泄漏审计与准入清单测试通过。")
test_reused_identity_cannot_reenter_handoff()
test_incomplete_supervision_still_reports_leak()
test_provenance_survives_handoff()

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
def normalize_sft_record(record: Dict[str, object]) -> Dict[str, object]:
    """Normalize the text fields, and keep the generation and verification evidence of synthetic data."""
    normalized = {}
    for field in ("sample_id", "source_id", "split", "instruction", "input", "response"):
        value = record.get(field)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"{field} 必须为字符串或空值")
        normalized[field] = value.strip() if value is not None else ""
    provenance = record.get("provenance", {})
    if not isinstance(provenance, dict):
        raise ValueError("provenance 必须为字典")
    normalized["provenance"] = deepcopy(provenance)
    return normalized


def assess_sft_contract(record: Dict[str, object]) -> Dict[str, object]:
    """Decide the identity and supervision contract, and keep the explainable missing fields."""
    required_identity_fields = ("sample_id", "source_id", "split")
    missing_identity_fields = [name for name in required_identity_fields if not record[name]]
    split_allowed = record["split"] in {"train", "validation", "test"}
    supervision_complete = bool(record["instruction"] and record["response"])
    contract_issues = [f"missing_{name}" for name in missing_identity_fields]
    if record["split"] and not split_allowed:
        contract_issues.append("invalid_split")
    if not record["instruction"]:
        contract_issues.append("missing_instruction")
    if not record["response"]:
        contract_issues.append("missing_response")
    admitted = not contract_issues
    return {"missing_identity_fields": missing_identity_fields, "supervision_complete": supervision_complete, "contract_issues": contract_issues, "admitted": admitted}


def build_sft_fingerprints(record: Dict[str, str]) -> Dict[str, tuple]:
    """Build the comparison keys of the task input and the complete supervision sample separately."""
    instruction = record["instruction"].casefold()
    input_text = record["input"].casefold()
    response = record["response"].casefold()
    # TODO 1: Separate the task-input fingerprint from the complete-sample fingerprint.
    task_fingerprint = (instruction, input_text)
    example_fingerprint = (instruction, input_text, response)
    return {"task": task_fingerprint, "example": example_fingerprint}


def audit_sft_dataset(records: List[Dict[str, object]], evaluation_task_fingerprints: set[tuple[str, str]]) -> Dict[str, object]:
    """Output the training duplicates, the cross-split leakage, and the list of admission reasons."""
    seen_sample_ids = set()
    seen_training_examples = set()
    rows = []
    admitted_sample_ids = []
    admitted_records = []
    for record in records:
        if record["split"] in {"validation", "test"}:
            continue
        contract = assess_sft_contract(record)
        fingerprints = build_sft_fingerprints(record)
        is_duplicate_identity = bool(record["sample_id"]) and record["sample_id"] in seen_sample_ids
        # TODO 2: Judge complete-sample duplication and task-input leakage separately.
        is_duplicate_example = bool(record["instruction"] and record["response"]) and fingerprints["example"] in seen_training_examples
        is_evaluation_leak = bool(record["instruction"]) and fingerprints["task"] in evaluation_task_fingerprints
        reasons = []
        reasons.extend(contract["contract_issues"])
        if is_duplicate_identity:
            reasons.append("duplicate_identity")
        if is_duplicate_example:
            reasons.append("duplicate_example")
        if is_evaluation_leak:
            reasons.append("evaluation_task_leak")
        admitted = not reasons
        rows.append({"sample_id": record["sample_id"], "source_id": record["source_id"], "task_fingerprint": fingerprints["task"], "example_fingerprint": fingerprints["example"], "decision": "admit" if admitted else "reject", "reasons": reasons})
        if admitted:
            admitted_sample_ids.append(record["sample_id"])
            admitted_records.append(deepcopy(record))
        if contract["admitted"]:
            seen_sample_ids.add(record["sample_id"])
            seen_training_examples.add(fingerprints["example"])
    return {"rows": rows, "admitted_sample_ids": admitted_sample_ids, "admitted_records": admitted_records}


def build_sft_training_examples(audit_report: Dict[str, object], template_prefix: str) -> List[Dict[str, object]]:
    """Build training examples from the admission records saved during the audit, rather than looking up the candidate pool by ID."""
    examples = []
    for record in audit_report["admitted_records"]:
        prompt = template_prefix + record["instruction"]
        if record["input"]:
            prompt += "\n### Input\n" + record["input"]
        examples.append({
            "sample_id": record["sample_id"], "source_id": record["source_id"],
            "split": record["split"], "prompt": prompt, "response": record["response"],
            "provenance": deepcopy(record["provenance"]),
        })
    return examples

```

### Analysis

#### TODO 1: Build the two kinds of fingerprints

- The same task with a changed answer can still contaminate the evaluation, so the task-input key describes only the instruction and the context; training deduplication then compares the answer as well.
- The answer builds a 2-tuple and a 3-tuple respectively. `test_fingerprint_semantics` changes the answer and then checks how the two kinds of key change differently, which prevents the target answer from being mixed into the task identity.

#### TODO 2: Audit duplicates and leakage

- Multiple risks are judged independently: a missing answer does not make a known evaluation task overlap disappear. `test_incomplete_supervision_still_reports_leak` checks that the missing supervision and the contamination reason are kept at the same time, and that a record with incomplete fields does not occupy the seen set.
- The skeleton saves an independent copy of the passing records instead of looking up the original list by number. `test_reused_identity_cannot_reenter_handoff` inserts a rejected record and an evaluation record with the same number, then modifies the original content, confirming that training still uses only the previously passed copies; the source and verification information are also kept with the copies.
<a id="framework-check"></a>

## Framework Consistency Check (Optional)

Using the same raw records and frozen evaluation fingerprints, compare the Step 4 audit result with the field structure, the admission set, and the sample lineage in Hugging Face Datasets.

| Item checked | Step 4 teaching implementation | Mature framework CPU path | Shared input and passing condition |
| --- | --- | --- | --- |
| Field structure | `build_sft_training_examples` generates the training records | `Features` and `Dataset.from_list` | Use the same admitted samples; the identity, split, prompt, and answer fields are complete and have consistent types |
| Admission set | `audit_sft_dataset` excludes contract-error, duplicate, and leaked samples | `Dataset.to_list` reads the admitted rows | Use the same raw records and evaluation fingerprints; the admission ID set is the same, rejected records do not enter the Dataset, and the complete rows and their order are checked |
| Sample lineage | Keeps `sample_id`, `source_id`, `split` | Dataset rows and the feature definition | Use the same admitted samples; after conversion the identity and the nested generation verification field values stay unchanged |
| Downstream supervision fields | Outputs `prompt` and `response` | Dataset string columns | Use the same admitted samples; both columns are non-empty and can be read by the SFT batch processor |

```python
from importlib.metadata import version

try:
    from datasets import Dataset, Features, Value
except ImportError:
    framework_check = {
        "status": "skipped",
        "reason": "请使用 PT-CPU 环境运行本单元",
    }
else:
    def check_sft_data_interface():
        """Check whether the admitted SFT records can enter a Hugging Face Dataset losslessly."""
        raw_records = [
            {"sample_id": "train-1", "source_id": "source-a", "split": "train", "instruction": "按三步处理退款请求", "input": "订单已签收", "response": "申请、核验、确认。"},
            {"sample_id": "train-2", "source_id": "source-b", "split": "train", "instruction": "说明修改地址步骤", "input": "订单尚未发货", "response": "核对订单、更新地址、确认结果。"},
            {"sample_id": "train-3", "source_id": "source-c", "split": "train", "instruction": "说明退款进度", "input": "已经提交申请", "response": ""},
        ]
        raw_records[1]["provenance"] = {
            "generator_id": "teacher-v2", "verifier_versions": {"format": "format-v1"},
        }
        raw_records.append({**raw_records[1], "source_id": "rejected-source", "response": "同标识的被拒内容"})
        records = [normalize_sft_record(record) for record in raw_records]
        evaluation_tasks = {build_sft_fingerprints(records[0])["task"]}
        audit = audit_sft_dataset(records, evaluation_tasks)
        examples = build_sft_training_examples(
            audit, "### Instruction\n"
        )
        features = Features({
            "sample_id": Value("string"),
            "source_id": Value("string"),
            "split": Value("string"),
            "prompt": Value("string"),
            "response": Value("string"),
            "provenance": {
                "generator_id": Value("string"),
                "verifier_versions": {"format": Value("string")},
            },
        })
        dataset = Dataset.from_list(examples, features=features)
        dataset_rows = dataset.to_list()
        checks = {
            "schema_preserved": dataset.features == features,
            "values_and_order_preserved": dataset_rows == examples,
            "admitted_rows_only": [row["sample_id"] for row in dataset_rows] == audit["admitted_sample_ids"],
            "rejected_duplicate_excluded": not any(row["source_id"] == "rejected-source" for row in dataset_rows),
            "lineage_preserved": all(row["source_id"] and row["split"] == "train" for row in dataset_rows),
            "supervision_fields_readable": all(row["prompt"] and row["response"] for row in dataset_rows),
        }
        failed_checks = [name for name, passed in checks.items() if not passed]
        if failed_checks:
            raise AssertionError(f"框架数据接口核对失败：{failed_checks}")
        return {
            "status": "passed",
            "check_kind": "data_interface",
            "versions": {"datasets": version("datasets")},
            "checks": checks,
            "admitted_rows": len(dataset),
            "rejected_rows": sum(row["decision"] == "reject" for row in audit["rows"]),
        }

    framework_check = check_sft_data_interface()

framework_check
```

## Related Reading

After completing the audit of sample identity, duplication, and training–evaluation leakage, you can continue with length handling and real training delivery.

- [Hugging Face Datasets official documentation](https://huggingface.co/docs/datasets)
- [30. Long-Context Fine-Tuning Mechanics](./30_Long_Context_Fine_Tuning.md)
- [62. Instruction Fine-Tuning Project](./62_Instruction_Fine_Tuning_Project.md)
- [64. SFT Data Quality Project](./64_SFT_Data_Quality_Project.md)
