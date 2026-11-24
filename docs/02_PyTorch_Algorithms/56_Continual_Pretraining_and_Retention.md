# 56. Continual Pretraining and Retention | 持续预训练与能力保留

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `continual pretraining`, `full-sequence supervision`, `in-domain evaluation`, `capability retention`, `checkpoint` | **Audience:** learners who need to judge whether domain continued training is worth continuing, rather than only comparing training loss

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/56_Continual_Pretraining_and_Retention.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Continual pretraining continues training an existing language model on new domain text, with the goal of changing the model's probability distribution over token sequences in that domain. It usually uses full-sequence supervision: every non-padding token participates in next-token prediction. This differs from the response-only mask of SFT, which supervises only the assistant's answer part. This section puts domain data, independent domain evaluation, a general retention set, and a recoverable checkpoint into a single decision chain.

**Keywords:** `continual pretraining`, `full-sequence supervision`, `domain evaluation`, `retention set`, `checkpoint recovery`
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** use [`BASE-CPU`](../guide.md#base-cpu) by default, and run the [problems and tests in Step 4](#mechanism-practice).
- **Framework check:** use [`TRAIN-CPU`](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cpu-quickstart), and after finishing Step 4 run the [framework conformance check](#framework-check).
- **GPU measurement:** use `TRAIN-CUDA-MECHANISM`, and configure and run it as described in [Step 5](#gpu-experiment).

---
## Prerequisite Reading

**Introduction:** First understand how one effective update is composed of gradients and state; then distinguish the supervision scope of full-sequence supervision from that of SFT, and finally use an independent domain set and a retention set to judge the cost of continuing training.

- [Part 02 · 55 Training Update Dynamics](./55_Training_Update_Dynamics.md)
- [Part 02 · 13 SFT Training Loop](./13_SFT_Training_Loop.md)
- [Post-Training Optimization · 01 SFT Data and Supervision Contract](../topic_discussion/post_training_optimization/01_sft_data_and_loss.md)

---
## Step 1: Which Tokens Participate in the Continual Pretraining Loss

Continual pretraining follows the autoregressive language modeling objective: every non-padding token in the sequence provides supervision for next-token prediction. It uses a different label mask from SFT, which supervises only the answer span; the figure below first contrasts the two supervision scopes.

![Comparison of the supervision scope of continual pretraining and SFT](../public/02_PyTorch_Algorithms/56_supervision_scope.svg)

Let the set of valid prediction positions be $\mathcal V$. The average autoregressive loss of continual pretraining is

$$
L_{CLM}=-\frac{1}{|\mathcal V|}\sum_{t\in\mathcal V}\log p_\theta(x_{t+1}\mid x_{\le t}).
$$

| Symbol | Meaning | Role in the objective |
|:---|:---|:---|
| $\mathcal V$, $|\mathcal V|$ | The set of valid non-padding prediction positions and its size | Determines which positions participate in the average |
| $t$ | Index of the current prediction position | Enumerates each valid supervised position |
| $x_{\le t}$, $x_{t+1}$ | The current and earlier context, and the next-token target | Defines one causal language modeling prediction |
| $p_\theta$ | The current model distribution with parameters $\theta$ | Gives the conditional probability of the target token |
| $L_{CLM}$ | The average negative log-likelihood over valid positions | Serves as the optimization objective of continual pretraining |
## Step 2: How to Measure Gain and Degradation with a Domain Set and a Retention Set

Training loss only shows how well the model fits the data that participated in the update. To judge whether continual pretraining is worthwhile, you need to isolate the domain training set, the independent domain evaluation set, and the general retention set by sample identity, and use the same evaluation protocol before and after the update.

Let the changes of the domain evaluation loss and the general retention loss before and after training be

$$
\Delta_{domain}=L^{after}_{domain}-L^{before}_{domain},\qquad
\Delta_{retain}=L^{after}_{retain}-L^{before}_{retain}.
$$

Here $L^{before}_{domain}$ and $L^{after}_{domain}$ are the domain evaluation losses before and after the update, and $L^{before}_{retain}$ and $L^{after}_{retain}$ are the general retention losses; $\Delta_{domain}<0$ means the in-domain loss decreased, and $\Delta_{retain}>0$ means the retention set degraded. If the maximum allowed retention loss increase is $\tau_{retain}\ge0$, the minimum acceptance gate can be written as $\Delta_{domain}<0$ and $\Delta_{retain}\le\tau_{retain}$.

![Dual-evaluation path of domain gain and general capability retention](../public/02_PyTorch_Algorithms/56_retention_decision.svg)

| Data split | Participates in the parameter update | The question it answers | Prohibited mixing |
|:---|:---|:---|:---|
| Domain training set | Yes | What new-domain tokens let the model see | Also serving directly as domain evaluation |
| Domain evaluation set | No | Whether the in-domain loss or task metric improves | Flowing back as training samples |
| General retention set | No | Whether the original general capability degrades noticeably | Being derived from the domain training text |
## Step 3: When to Continue, Tune Down, or Roll Back Continual Pretraining

Domain gain and retention cost are interpretable only when the update values are finite, the data splits are independent, and the checkpoint is recoverable. The judgment order should first handle unrecoverable and non-finite states, then check the retention threshold, and finally confirm whether the domain evaluation improves.

| Check order | What passing means | Handling on failure |
|:---|:---|:---|
| The checkpoint contains model, optimizer, scheduler, RNG state, and global step | Training can continue from the same training state after an interruption | Complete the state and do not accept the candidate for now |
| The update and both loss changes are finite | This round's parameter write-back and metrics are interpretable | Locate the numerical or input problem |
| $\Delta_{retain}\le\tau_{retain}$ | General capability degradation does not exceed the preset ceiling | Reduce the number of steps or the learning rate, or roll back the checkpoint |
| $\Delta_{domain}<0$ | The language modeling loss on the independent domain set decreased | Adjust the data mixture or the training schedule |
| All checks pass | The candidate can enter a more complete task evaluation | Continue observing; do not directly claim a capability improvement |
<a id="mechanism-practice"></a>

## Step 4: Implement the Full-Sequence Loss, Split Audit, and Continue-Training Decision

The problem area uses token IDs, logits, and sample IDs to build a minimal continual pretraining decision. Learners first construct full-sequence labels and reduce the next-token loss over valid tokens, then audit the three data splits, and finally form an ordered decision from domain gain, retention degradation, and the recovery checklist.

| TODO / function | Mechanism the learner completes | Constraints that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1: construct full-sequence labels<br>`build_continual_pretraining_labels` | Keep all non-padding tokens and mask padding | Input and mask shapes match; the mask may only take 0 or 1 | Non-padding labels keep the original token, padding labels are `-100` |
| TODO 2: reduce the full-sequence loss<br>`continual_pretraining_loss` | Shift logits and labels, and average only over valid prediction positions | batch and sequence dimensions align; at least one valid target exists | Matches a hand-computed valid-token average; an all-ignored input is rejected |
| TODO 3: audit the data splits<br>`audit_continual_splits` | Check the sample identity of the training, domain evaluation, and retention sets | All three sets are non-empty; no two sets may overlap | A clean split returns the size of each group; a contaminated split is rejected |
| TODO 4: form the continue-training decision<br>`decide_continual_pretraining` | Judge in order by recovery, numerical values, the retention threshold, and domain gain | The threshold is non-negative; loss changes are finite; unrecoverable states block first | Distinguishes blocking, rollback, adjusting the data schedule, and continuing evaluation |

```python
import math
import torch
```


```python
# Problem design: build a minimal continual pretraining decision from labels, sample identity, and recoverable state.

def build_continual_pretraining_labels(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Construct full-sequence supervision labels that mask only padding."""
    # TODO 1: Check the shapes and the binary mask, and write -100 at padding positions.
    raise NotImplementedError

def continual_pretraining_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Shift the causal language modeling target and average the loss over the valid token count."""
    # TODO 2: Align the next-token target, ignore -100, and reduce over valid positions.
    raise NotImplementedError

def audit_continual_splits(train_ids: set[str], domain_eval_ids: set[str], retention_ids: set[str]) -> dict:
    """Audit sample identity across the domain training, domain evaluation, and general retention sets."""
    # TODO 3: Reject empty sets and any set overlap, and return the size of each group.
    raise NotImplementedError

def decide_continual_pretraining(*, update_finite: bool, domain_loss_change: float, retention_loss_change: float, max_retention_increase: float, checkpoint_fields: set[str]) -> dict:
    """Give a continue, tune-down, or block recommendation once recovery, the update, and both independent evaluations are available."""
    # TODO 4: Validate the threshold and metrics, then judge by unrecoverable, non-finite, retention degradation, and domain gain.
    raise NotImplementedError

```

## Test

```python
# Each test targets the supervision scope, data isolation, or decision priority.

def test_full_sequence_labels():
    """Continual pretraining keeps all non-padding tokens and rejects an invalid mask."""
    labels = build_continual_pretraining_labels(torch.tensor([[5, 6, 7, 0]]), torch.tensor([[1, 1, 1, 0]]))
    assert labels.tolist() == [[5, 6, 7, -100]]
    invalid_inputs = [
        (torch.ones(1, 2, dtype=torch.long), torch.ones(1, 3, dtype=torch.long)),
        (torch.ones(1, 2, dtype=torch.long), torch.tensor([[1, 2]])),
    ]
    for input_ids, attention_mask in invalid_inputs:
        try:
            build_continual_pretraining_labels(input_ids, attention_mask)
        except ValueError:
            continue
        raise AssertionError('形状不一致或非二值掩码必须被拒绝')

def test_effective_token_loss():
    """The next-token loss averages only over valid target positions that are not -100."""
    torch.manual_seed(7)
    logits = torch.randn(1, 4, 10, dtype=torch.double)
    labels = torch.tensor([[2, 4, 6, -100]])
    actual = continual_pretraining_loss(logits, labels)
    log_probs = torch.log_softmax(logits[:, :-1], dim=-1)
    expected = -torch.stack([log_probs[0, 0, 4], log_probs[0, 1, 6]]).mean()
    assert torch.allclose(actual, expected, atol=1e-10)
    try:
        continual_pretraining_loss(logits, torch.full_like(labels, -100))
    except ValueError:
        pass
    else:
        raise AssertionError('没有有效下一 Token 目标时必须被拒绝')

def test_continual_split_audit():
    """The three data sets must be non-empty and isolated by sample identity."""
    report = audit_continual_splits({'train-1'}, {'domain-1'}, {'retain-1'})
    assert report == {'clean': True, 'counts': {'train': 1, 'domain_eval': 1, 'retention': 1}}
    try:
        audit_continual_splits({'shared'}, {'shared'}, {'retain-1'})
    except ValueError:
        pass
    else:
        raise AssertionError('训练和领域评测重叠必须被拒绝')

def test_continual_decision_priority():
    """Recovery and numerical preconditions take priority over a short-term improvement in domain loss."""
    fields = {'model', 'optimizer', 'scheduler', 'rng', 'global_step'}
    assert decide_continual_pretraining(update_finite=True, domain_loss_change=-0.2, retention_loss_change=0.01, max_retention_increase=0.05, checkpoint_fields=fields)['decision'] == 'continue_with_evaluation'
    assert decide_continual_pretraining(update_finite=True, domain_loss_change=-0.2, retention_loss_change=0.08, max_retention_increase=0.05, checkpoint_fields=fields)['decision'] == 'tune_or_rollback'
    assert decide_continual_pretraining(update_finite=True, domain_loss_change=0.01, retention_loss_change=0.0, max_retention_increase=0.05, checkpoint_fields=fields)['decision'] == 'tune_data_or_schedule'
    assert decide_continual_pretraining(update_finite=True, domain_loss_change=-0.2, retention_loss_change=0.0, max_retention_increase=0.05, checkpoint_fields={'model'})['decision'] == 'blocked_unrecoverable'
    assert decide_continual_pretraining(update_finite=True, domain_loss_change=float('nan'), retention_loss_change=0.0, max_retention_increase=0.05, checkpoint_fields=fields)['decision'] == 'blocked_nonfinite'

test_full_sequence_labels()
test_effective_token_loss()
test_continual_split_audit()
test_continual_decision_priority()
print('✅ 持续预训练机制测试通过')

```

---

🛑 **STOP HERE** 🛑

> Complete the problem area and run the tests first, then view the reference code.

---
## Reference Code and Analysis

### Code

```python
# Reference implementation: keep the functions, parameters, and TODO positions of the problem area, and only complete the mechanism rules.

def build_continual_pretraining_labels(input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Construct full-sequence supervision labels that mask only padding."""
    # TODO 1: Check the shapes and the binary mask, and write -100 at padding positions.
    if input_ids.shape != attention_mask.shape:
        raise ValueError('input_ids 与 attention_mask 形状必须一致')
    if not bool(torch.all((attention_mask == 0) | (attention_mask == 1))):
        raise ValueError('attention_mask 只能包含 0 或 1')
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    return labels

def continual_pretraining_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Shift the causal language modeling target and average the loss over the valid token count."""
    # TODO 2: Align the next-token target, ignore -100, and reduce over valid positions.
    if logits.ndim != 3 or labels.ndim != 2:
        raise ValueError('logits 必须为 [batch, seq, vocab]，labels 必须为 [batch, seq]')
    if logits.shape[:2] != labels.shape or logits.size(1) < 2:
        raise ValueError('logits 与 labels 的 batch/序列维必须一致，且序列长度至少为 2')
    shift_logits = logits[:, :-1].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid_count = int(shift_labels.ne(-100).sum().item())
    if valid_count == 0:
        raise ValueError('至少需要一个有效的下一 Token 目标')
    loss_sum = torch.nn.functional.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction='sum',
    )
    return loss_sum / valid_count

def audit_continual_splits(train_ids: set[str], domain_eval_ids: set[str], retention_ids: set[str]) -> dict:
    """Audit sample identity across the domain training, domain evaluation, and general retention sets."""
    # TODO 3: Reject empty sets and any set overlap, and return the size of each group.
    groups = {'train': train_ids, 'domain_eval': domain_eval_ids, 'retention': retention_ids}
    if any(not ids for ids in groups.values()):
        raise ValueError('三类数据集都必须非空')
    overlaps = {
        'train_domain_eval': train_ids & domain_eval_ids,
        'train_retention': train_ids & retention_ids,
        'domain_eval_retention': domain_eval_ids & retention_ids,
    }
    if any(overlaps.values()):
        raise ValueError(f'数据切分存在样本重叠：{overlaps}')
    return {'clean': True, 'counts': {name: len(ids) for name, ids in groups.items()}}

def decide_continual_pretraining(*, update_finite: bool, domain_loss_change: float, retention_loss_change: float, max_retention_increase: float, checkpoint_fields: set[str]) -> dict:
    """Give a continue, tune-down, or block recommendation once recovery, the update, and both independent evaluations are available."""
    # TODO 4: Validate the threshold and metrics, then judge by unrecoverable, non-finite, retention degradation, and domain gain.
    if not math.isfinite(max_retention_increase) or max_retention_increase < 0:
        raise ValueError('max_retention_increase 必须是有限非负数')
    required_fields = {'model', 'optimizer', 'scheduler', 'rng', 'global_step'}
    if not required_fields.issubset(checkpoint_fields):
        return {'decision': 'blocked_unrecoverable', 'missing_fields': sorted(required_fields - checkpoint_fields)}
    metric_values = (domain_loss_change, retention_loss_change)
    if not update_finite or not all(math.isfinite(value) for value in metric_values):
        return {'decision': 'blocked_nonfinite'}
    if retention_loss_change > max_retention_increase:
        return {'decision': 'tune_or_rollback'}
    if domain_loss_change >= 0:
        return {'decision': 'tune_data_or_schedule'}
    return {'decision': 'continue_with_evaluation'}

```

### Analysis

#### TODO 1: Construct full-sequence labels

- Continual pretraining supervises every non-padding token, so the input and the mask must have the same shape, and the mask can only express keep or mask; a response-only mask cannot be reused directly.
- The answer copies `input_ids` and writes `-100` at padding positions; `test_full_sequence_labels` verifies normal labels and both kinds of invalid mask on the CPU at the same time.

#### TODO 2: Reduce the full-sequence loss

- Causal language modeling uses the logits at position $t$ to predict the label at position $t+1$, so the averaging denominator may only include valid targets that are not `-100`.
- The answer performs the time shift, reduces with `sum / valid_count`, and rejects an all-ignored input; `test_effective_token_loss` checks the value and the empty-denominator boundary on the CPU against a hand-computed log-prob average.

#### TODO 3: Audit the data splits

- The domain training, domain evaluation, and general retention sets must be non-empty and pairwise disjoint; otherwise the loss changes after the update cannot distinguish training memorization, domain gain, and general degradation.
- The answer explicitly computes the three pairwise intersections and returns the sample counts; `test_continual_split_audit` verifies a clean split and training–evaluation contamination on the CPU, but it cannot replace a version and provenance audit of real data.

#### TODO 4: Form the continue-training decision

- The recovery fields and finite values are preconditions for interpreting the gain, and only after that are the retention threshold and the domain loss change compared; a short-term domain improvement cannot override an unrecoverable or non-finite state.
- The answer returns the state in the order unrecoverable, non-finite, retention degradation, and no domain gain; `test_continual_decision_priority` covers the four failure branches and the continue-evaluation branch on the CPU, but it does not prove that real domain capability has improved.
<a id="framework-check"></a>

## Framework Conformance Check (Optional)

The following uses a tiny random Causal LM from Transformers to check the full-sequence labels, the next-token shift, and the averaging over valid positions; this check does not download a model.

| Check target | This section's implementation | Mature framework entry point | Pass condition |
| --- | --- | --- | --- |
| Full-sequence labels | `build_continual_pretraining_labels` | Transformers Causal LM label interface | Non-padding tokens are kept, padding is written as `-100` |
| Next-token loss | `continual_pretraining_loss` | The built-in loss of `AutoModelForCausalLM` | The loss matches under the same logits, labels, and valid positions |

```python
from importlib.metadata import version

try:
    from transformers import AutoModelForCausalLM, GPT2Config
except ImportError:
    framework_check = {
        'status': 'skipped',
        'reason': '请使用 TRAIN-CPU 环境运行本单元',
    }
else:
    def check_continual_pretraining_framework_conformance():
        """Check whether the full-sequence labels and their next-token loss match the Transformers Causal LM."""
        input_ids = torch.tensor([[1, 5, 7, 2, 0], [1, 8, 9, 4, 2]])
        attention_mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]])
        labels = build_continual_pretraining_labels(input_ids, attention_mask)
        torch.manual_seed(42)
        model = AutoModelForCausalLM.from_config(GPT2Config(
            vocab_size=16, n_positions=8, n_ctx=8, n_embd=24, n_layer=1, n_head=2,
            bos_token_id=1, eos_token_id=2, pad_token_id=0,
        )).eval()
        with torch.no_grad():
            output = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            local_loss = continual_pretraining_loss(output.logits, labels)
        checks = {
            'padding_ignored': bool(torch.all(labels[attention_mask == 0] == -100)),
            'non_padding_supervised': bool(torch.equal(labels[attention_mask == 1], input_ids[attention_mask == 1])),
            'causal_loss_match': bool(torch.allclose(local_loss, output.loss, atol=1e-6, rtol=1e-6)),
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise AssertionError(f'框架一致性核对失败：{failed}')
        return {
            'status': 'passed',
            'check_kind': 'framework_conformance',
            'versions': {'torch': version('torch'), 'transformers': version('transformers')},
            'checks': checks,
        }

    framework_check = check_continual_pretraining_framework_conformance()

framework_check
```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU Experiment — Domain Gain and Retention Cost

The CPU problems confirm the supervision scope, sample isolation, and decision order; the GPU experiment compares, on the same real model, the token loss of independent domain text and general retention text before and after the update. The experiment uses a built-in small text set to verify the method and does not treat it as a performance conclusion about real domain corpora.

| Learning question | Already confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Whether a small amount of domain continued training brings both a domain change and an acceptable retention cost | Labels, splits, decision priority, and recovery fields | Domain / retention token loss before and after the update, finiteness, step time, peak memory, and checkpoint state; a real project must switch to task data and an independent retention set |

#### 5.1 Environment and Fixed Workload

This experiment uses `TRAIN-CUDA-MECHANISM`; on the first run, complete the [topic Quickstart](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cuda-mechanism-quickstart) first.

| Configuration layer | Fixed basis in this section | Modification rule |
| --- | --- | --- |
| Runtime environment | A single CUDA GPU; `TRAIN-CUDA-MECHANISM` | Stop when the Profile pre-check fails |
| Model and precision | `Qwen/Qwen2.5-0.5B`; FP32 | Use a new `RUN_LABEL` after changing the model or commit |
| Data roles | Built-in domain training, independent domain evaluation, general retention text | No text may be reused across roles |
| Comparison variable | `base` with 0 updates → `continual` with a fixed number of update steps | Change only whether the full-sequence domain update is executed |
| Result fields | Three groups of token loss, finiteness, update records, checkpoint fields, step median/P95, peak | The built-in text result only verifies the measurement chain and is not extrapolated to domain capability |

```python
RUN_MODE = 'dry_run'
RUN_LABEL = 'default'
PROFILE_ID = 'TRAIN-CUDA-MECHANISM'
SEMANTIC_ID = 'TRAIN-CONTINUAL-PRETRAIN'
MODEL_ID = 'Qwen/Qwen2.5-0.5B'
MODEL_REVISION = 'main'
LOCAL_FILES_ONLY = False
GPU_CONFIG = {
    'parameter_dtype': 'float32', 'seq_len': 128, 'train_steps': 8, 'warmup_steps': 1, 'repeat_steps': 5, 'learning_rate': 1e-4, 'seed': 42,
    'domain_train_texts': ['A vector database stores embeddings for semantic retrieval.', 'Retrieval pipelines rank documents before generating an answer.'],
    'domain_eval_texts': ['Embedding indexes support nearest-neighbor search for retrieved context.'],
    'retention_texts': ['A small function returns the sum of two integers.'],
}
RESULTS_RELATIVE_DIR = 'benchmarks/results/train_continual_pretrain'

```

#### 5.2 Execute and Save JSON

The cell below measures the token loss of the three kinds of text on a fixed commit, then performs the full-sequence domain update and re-measures. The model, optimizer, RNG state, and global step are recorded in the result so that the next-layer project can take over.

```python
from pathlib import Path
import gc
import json
import statistics
import torch
from tools.project_runtime import resolve_project_root
from tools.training_mechanism_runtime import cuda_hardware_snapshot, gradient_l2_norm, load_causal_lm, median_and_p95
from tools.notebook_runtime import resolve_model_commit
from transformers import AutoTokenizer

REPO_ROOT = resolve_project_root()
RESULTS_DIR = REPO_ROOT / RESULTS_RELATIVE_DIR

if RUN_MODE == 'real_gpu':
    if PROFILE_ID != 'TRAIN-CUDA-MECHANISM' or not torch.cuda.is_available():
        raise RuntimeError('需要通过 TRAIN-CUDA-MECHANISM 预检的 CUDA GPU。')
    device = torch.device('cuda')
    torch.manual_seed(GPU_CONFIG['seed'])
    torch.cuda.manual_seed_all(GPU_CONFIG['seed'])
    commit, resolution_source = resolve_model_commit(MODEL_ID, MODEL_REVISION, local_files_only=LOCAL_FILES_ONLY)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=commit, local_files_only=LOCAL_FILES_ONLY)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    def encode(texts):
        encoded = tokenizer(texts, padding=True, truncation=True, max_length=GPU_CONFIG['seq_len'], return_tensors='pt')
        encoded['labels'] = encoded['input_ids'].clone()
        encoded['labels'][encoded['attention_mask'] == 0] = -100
        return {key: value.to(device) for key, value in encoded.items()}

    def mean_loss(model, texts):
        model.eval()
        with torch.no_grad():
            return float(model(**encode(texts)).loss)

    model = load_causal_lm(MODEL_ID, commit, device, parameter_dtype=torch.float32, local_files_only=LOCAL_FILES_ONLY)
    optimizer = torch.optim.AdamW(model.parameters(), lr=GPU_CONFIG['learning_rate'])
    before = {'domain_eval_loss': mean_loss(model, GPU_CONFIG['domain_eval_texts']), 'retention_loss': mean_loss(model, GPU_CONFIG['retention_texts'])}
    train_batch = encode(GPU_CONFIG['domain_train_texts'])
    for _ in range(GPU_CONFIG['warmup_steps']):
        optimizer.zero_grad(set_to_none=True); model.train(); model(**train_batch).loss.backward(); optimizer.step()
    step_ms, peaks, losses, norms, finite_flags = [], [], [], [], []
    for _ in range(GPU_CONFIG['train_steps']):
        optimizer.zero_grad(set_to_none=True); torch.cuda.empty_cache(); torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(); model.train(); loss = model(**train_batch).loss; loss.backward(); norm = gradient_l2_norm(model.parameters()); finite = bool(torch.isfinite(loss).item()) and torch.isfinite(torch.tensor(norm)).item(); optimizer.step(); end.record(); torch.cuda.synchronize(device)
        step_ms.append(start.elapsed_time(end)); peaks.append(torch.cuda.max_memory_allocated(device) / 2**20); losses.append(float(loss.detach())); norms.append(norm); finite_flags.append(bool(finite))
    after = {'domain_eval_loss': mean_loss(model, GPU_CONFIG['domain_eval_texts']), 'retention_loss': mean_loss(model, GPU_CONFIG['retention_texts'])}
    median_ms, p95_ms = median_and_p95(step_ms)
    record = {
        'schema_version': 'continual-pretraining-mechanism/v1', 'semantic_id': SEMANTIC_ID, 'environment_profile': PROFILE_ID, 'run_mode': RUN_MODE, 'run_label': RUN_LABEL,
        'workload': {**GPU_CONFIG, 'model_id': MODEL_ID, 'requested_revision': MODEL_REVISION, 'resolved_commit': commit, 'revision_resolution_source': resolution_source},
        'metrics': {'before': before, 'after': after, 'domain_loss_change': after['domain_eval_loss'] - before['domain_eval_loss'], 'retention_loss_change': after['retention_loss'] - before['retention_loss'], 'train_loss_start': losses[0], 'train_loss_end': losses[-1], 'gradient_norm_median': statistics.median(norms), 'finite_all': all(finite_flags), 'median_step_ms': median_ms, 'p95_step_ms': p95_ms, 'peak_allocated_mb': max(peaks)},
        'checkpoint_fields': ['model', 'optimizer', 'scheduler', 'rng', 'global_step'], 'hardware': cuda_hardware_snapshot(), 'evidence_level': 'local_mechanism_benchmark', 'decision': 'observe_with_domain_and_retention_evaluation',
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_path = RESULTS_DIR / f'{SEMANTIC_ID.lower()}_{RUN_LABEL}.json'
    result_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'result_path': str(result_path), 'metrics': record['metrics']}, ensure_ascii=False, indent=2))
    del optimizer, model
    gc.collect(); torch.cuda.empty_cache()
else:
    print('dry_run：已核对数据角色、固定工作负载和结果字段；改 RUN_MODE 后执行真实 GPU 对照。')

```

#### 5.3 Read the Results

First check whether the domain and retention texts are really independent, then read the loss changes before and after the update, finiteness, time, and peak.

```python
if RUN_MODE == 'real_gpu':
    result_path = RESULTS_DIR / f'{SEMANTIC_ID.lower()}_{RUN_LABEL}.json'
    if not result_path.is_file():
        raise FileNotFoundError(f'未找到结果，请先运行 5.2：{result_path}')
    record = json.loads(result_path.read_text(encoding='utf-8'))
    metrics = record['metrics']
    print(f"domain Δloss={metrics['domain_loss_change']:.4f} | retention Δloss={metrics['retention_loss_change']:.4f} | finite={metrics['finite_all']}")
    print(f"median={metrics['median_step_ms']:.2f} ms | peak={metrics['peak_allocated_mb']:.1f} MB | decision={record['decision']}")
else:
    print('dry_run：没有读取 GPU 结果。')

```

#### 5.4 Interpret the Evidence and Decision

First check `finite_all` and `checkpoint_fields`; if either fails, do not interpret the loss changes. Then compare `domain_loss_change` with `retention_loss_change`: only a negative former means that the token loss on this set of independent domain text decreased, and a positive latter means that the retention-text loss increased. The built-in text only verifies the measurement chain of "domain gain — retention cost — recovery fields", and is not enough to decide whether real domain training should be adopted. A real project should switch to versioned domain corpora, independent domain tasks, and pre-declared thresholds.
## Related Reading

- [Part 02 · 13 SFT Training Loop](./13_SFT_Training_Loop.md)
- [Part 02 · 55 Training Update Dynamics](./55_Training_Update_Dynamics.md)
- [Post-Training Optimization · 01 SFT Data and Supervision Contract](../topic_discussion/post_training_optimization/01_sft_data_and_loss.md)
- [Post-Training Optimization · 10 Independent Evaluation and Adoption Decision](../topic_discussion/post_training_optimization/10_evaluation_and_adoption_decision.md)