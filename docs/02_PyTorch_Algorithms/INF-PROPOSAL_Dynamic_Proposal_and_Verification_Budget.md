# INF-PROPOSAL. Dynamic Proposal and Verification Budget | 动态候选生成与验证预算

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `inference optimization`, `speculative decoding`, `dynamic proposals` | **Audience:** readers who understand autoregressive generation

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/INF-PROPOSAL_Dynamic_Proposal_and_Verification_Budget.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

The benefit of speculative decoding depends not only on whether the drafter is faster, but also on how many candidates are proposed per round, how many the target model can accept consecutively, and how much correction cost must be paid after a rejection. For example, with the same five candidates proposed, accepting four consecutively and accepting only one spread the verification cost very differently.

This section first adjusts the next round's candidate count based on recent acceptance, then computes the cost of drafting, verification, and correction separately, and explains why fewer calls do not necessarily mean faster generation.

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercise:** use [BASE-CPU](../guide.md#base-cpu) to run this page's CPU problem and tests.
- **GPU experiment:** use [INF-CUDA-MECHANISM](../topic_discussion/inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart); the model and workload are in 5.1.

## Prerequisite Reading

First understand how speculative verification obtains a consecutively accepted prefix, then compare the trade-offs of candidate length; native multi-token prediction can be compared in Related Reading.

- [Part 02 · 23: Speculative Decoding](./23_Speculative_Decoding.md)
- [Part 02 · 35: Multi-Token Decoding](./35_Multi_Token_Decoding.md)
## Step 1: The candidate budget changes the workload, and verification decides the final commit

The drafter is the model or retrieval path that proposes candidates, and the target model is responsible for verification; the candidate budget $k$ is the maximum number of tokens proposed in this round, not the number finally committed. Verification keeps only the consecutively accepted prefix and discards the suffix at the first rejection; when everything is accepted, one more target token can be appended, and the final commit is still limited by EOS and the remaining generation length.

Greedy verification compares the candidate with the target's highest-probability token at the same position and uses the target choice on rejection; stochastic verification uses an acceptance probability and a positive residual correction, and cannot simply compare whether two tokens are the same. Both paths must continue from the committed context and roll back the uncommitted candidate state.

| Stage | Information used | Output | Relation to the budget |
| --- | --- | --- | --- |
| Propose candidates | The current context and the upper limit $k$ | A segment of candidates | The proposed count can be less than the limit |
| Target verification | Target evidence at aligned positions | A consecutively accepted prefix or the first rejection | Proposing more does not guarantee accepting more |
| Correct or append | The rejection position or the extra target position | The token finally committed in this round | This token does not count toward the draft acceptance length |
| Update state | Committed tokens and the valid cache | The next round's context | The candidate state after rejection must be rolled back |

![Dynamic proposals and verification feedback](../public/02_PyTorch_Algorithms/inf_proposal_loop.svg)

## Step 2: How recent acceptance changes the next round's candidate length

If candidates are too short, the target model may advance too few positions in one verification; if candidates are too long, drafting and verification cost may be paid for a suffix that is finally discarded. A dynamic policy can adjust the next round's candidate upper limit $k$ using the sliding acceptance rate, the consecutive acceptance length, drafter uncertainty, or current queue pressure. The recent acceptance rate can be computed as the number of accepted drafts divided by the number proposed per round, with empty-proposal rounds listed separately; it is not the same quantity as the model's confidence in the next candidate. Confidence-based early stopping may also make the actual proposed count smaller than the budget limit.

| Signal | Condition for increasing the budget | Condition for decreasing the budget |
| --- | --- | --- |
| Acceptance rate | High acceptance in several consecutive rounds | Frequent rejections |
| Draft confidence | Concentrated distribution | Rising uncertainty |
| System load | Verification has headroom | High queue or memory pressure on the target model |
## Step 3: How the acceptance benefit covers drafting and verification cost

Let the number of accepted drafts be $A$, the total proposed count be $K$, the per-token cost of ordinary decoding be $t_b$, the per-token draft cost be $t_d$, and this round's verification and rejection-correction times be $t_v$ and $t_c$. First compute the time difference for the accepted drafts alone: $G_A=A t_b-[K t_d+t_v+\mathbf{1}_{A<K}t_c]$. For example, with $A=K=4$, $t_b=2$ ms, $t_d=0.2$ ms, and $t_v=1$ ms, the result is 6.2 ms; when all four drafts fail, the drafting and verification cost is still paid.

This estimate does not count the output of corrected or appended tokens, so a negative value alone cannot prove that full generation is slower. A complete comparison should fix the output protocol, divide the total generation time by the number of finally committed tokens, and record the draft acceptance length separately; queues, caches, and overlapping execution further change the actual elapsed time.

![Benefit and waste of the candidate budget](../public/02_PyTorch_Algorithms/inf_proposal_budget.svg)

## Step 4: Implement the dynamic budget, contiguous verification, and benefit ledger

This problem observes the budget, the contiguous prefix, and the time estimate with the recent acceptance rate, fixed draft/target greedy token sequences, and time costs. Input validation, budget bounds, and the report structure are given; you will complete the budget adjustment, the first rejection position, and the two cost terms of the net benefit. The prefix function checks the positions where the sequences are equal and does not implement stochastic acceptance or model caching. The tests cover the thresholds, full/partial acceptance, an empty candidate, an insufficient target sequence, and the correction cost.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `choose_proposal_budget` | Adjust the candidate budget according to the recent acceptance rate | Within `min_k` / `max_k`, increase, keep, or decrease by the high / low thresholds | High, medium, and low acceptance rates and the budget bounds |
| TODO 2 · `verify_candidate_prefix` | Find the consecutive acceptance boundary | Stop at the first differing token; no rejection position when all agree | Full acceptance, mid-way rejection, and an empty candidate |
| TODO 3 · `estimate_net_gain` | Estimate the time difference of the accepted draft part | The baseline saving and the draft, verify, and correction extra costs are recorded item by item | Positive gain, negative gain, and rejection correction |

```python
from statistics import mean

```


```python
def choose_proposal_budget(
    recent_acceptance,
    current_k,
    min_k=1,
    max_k=8,
    high=0.8,
    low=0.4,
):
    """Adjust the next round's candidate length according to recent acceptance-rate evidence."""
    if not (1 <= min_k <= current_k <= max_k):
        raise ValueError('候选预算边界非法')
    if not (0.0 <= low < high <= 1.0):
        raise ValueError('接受率阈值非法')
    if any(not 0.0 <= value <= 1.0 for value in recent_acceptance):
        raise ValueError('接受率必须位于 [0, 1]')
    if not recent_acceptance:
        return current_k
    rate = mean(recent_acceptance)
    # ==========================================
    # TODO 1: Adjust the next round's budget by the high / low thresholds.
    # ==========================================
    # adjustment = ???  # +1, -1, or 0 depending on the high/low interval.
    raise NotImplementedError("请完成 TODO 1：adjustment")
    return min(max(current_k + adjustment, min_k), max_k)


def verify_candidate_prefix(draft_tokens, target_tokens):
    """Compare the draft and target tokens and return the consecutive acceptance count and the first rejection position."""
    # ==========================================
    # TODO 2: Find the position of the first differing token.
    # ==========================================
    # rejected_at = ???  # The first mismatching index; None when the comparable prefixes are fully identical.
    raise NotImplementedError("请完成 TODO 2：rejected_at")
    accepted = min(len(draft_tokens), len(target_tokens)) if rejected_at is None else rejected_at
    if rejected_at is None and len(draft_tokens) > len(target_tokens):
        rejected_at = accepted
    return {'accepted': accepted, 'rejected_at': rejected_at}


def estimate_net_gain(
    accepted,
    proposed,
    baseline_token_ms,
    draft_token_ms,
    verify_ms,
    correction_ms=0.0,
):
    """Return the time saved, the extra cost, and the net benefit of the candidate path."""
    if not 0 <= accepted <= proposed:
        raise ValueError('accepted 必须位于 0..proposed')
    if min(baseline_token_ms, draft_token_ms, verify_ms, correction_ms) < 0:
        raise ValueError('时间成本不得为负')
    # ==========================================
    # TODO 3: Compute the baseline time and the extra cost of the accepted drafts.
    # ==========================================
    # saved_ms = ???  # Time saved by executing the accepted tokens one by one at the baseline.
    # extra_cost_ms = ???  # Cost of all drafts, one verification, and the necessary correction.
    raise NotImplementedError("请完成 TODO 3：saved_ms、extra_cost_ms")
    return {
        'saved_ms': saved_ms,
        'extra_cost_ms': extra_cost_ms,
        'net_gain_ms': saved_ms - extra_cost_ms,
    }

```

## Tests

The tests cover the dynamic budget bounds, the consecutive acceptance semantics, and the sign of the net benefit.

```python
def test_budget_adaptation():
    """The budget should rise or fall with the recent acceptance rate and stay within the bounds."""
    assert choose_proposal_budget([1, 1, 1], 4) == 5
    assert choose_proposal_budget([0, 0, 1], 4) == 3
    assert choose_proposal_budget([], 4) == 4
    assert choose_proposal_budget([1], 8) == 8
    assert choose_proposal_budget([0.8], 4) == 5
    assert choose_proposal_budget([0.4], 4) == 3
    assert choose_proposal_budget([0.6], 4) == 4
    assert choose_proposal_budget([0], 1) == 1


def test_budget_rejects_invalid_acceptance():
    """Input should be rejected when the acceptance rate is outside [0, 1]."""
    for invalid in ([1.2], [-0.1]):
        try:
            choose_proposal_budget(invalid, 4)
        except ValueError:
            pass
        else:
            raise AssertionError('接受率必须位于 [0, 1]')


def test_contiguous_verification():
    """Verification can accept only the consecutive prefix before the first divergence."""
    assert verify_candidate_prefix([1, 2, 3, 4], [1, 2, 9, 4]) == {'accepted': 2, 'rejected_at': 2}
    assert verify_candidate_prefix([1, 2], [1, 2]) == {'accepted': 2, 'rejected_at': None}
    assert verify_candidate_prefix([1, 2, 3], [1, 2]) == {'accepted': 2, 'rejected_at': 2}
    assert verify_candidate_prefix([], [1]) == {'accepted': 0, 'rejected_at': None}


def test_net_gain_ledger():
    """The benefit ledger should distinguish effective advancement from rejection-correction cost."""
    assert estimate_net_gain(4, 4, 2.0, 0.2, 1.0)['net_gain_ms'] == 6.2
    assert estimate_net_gain(0, 4, 2.0, 0.5, 2.0, 1.0)['net_gain_ms'] < 0
    assert estimate_net_gain(4, 4, 2.0, 0.2, 1.0, 99.0)['net_gain_ms'] == 6.2
    partial = estimate_net_gain(2, 4, 2.0, 0.5, 1.0, 0.25)
    assert partial == {'saved_ms': 4.0, 'extra_cost_ms': 3.25, 'net_gain_ms': 0.75}


test_budget_adaptation()
test_budget_rejects_invalid_acceptance()
test_contiguous_verification()
test_net_gain_ledger()
print('✅ 动态候选机制测试通过')

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code and pass the tests yourself first.<br>
> If you get stuck, look further down at the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
# TODO 1: Adjust the candidate budget according to the recent acceptance rate.
def choose_proposal_budget(
    recent_acceptance,
    current_k,
    min_k=1,
    max_k=8,
    high=0.8,
    low=0.4,
):
    """Adjust the next round's candidate length according to recent acceptance-rate evidence."""
    if not (1 <= min_k <= current_k <= max_k):
        raise ValueError('候选预算边界非法')
    if not (0.0 <= low < high <= 1.0):
        raise ValueError('接受率阈值非法')
    if any(not 0.0 <= value <= 1.0 for value in recent_acceptance):
        raise ValueError('接受率必须位于 [0, 1]')
    if not recent_acceptance:
        return current_k
    rate = mean(recent_acceptance)
    adjustment = 1 if rate >= high else -1 if rate <= low else 0
    return min(max(current_k + adjustment, min_k), max_k)


# TODO 2: Find the consecutive acceptance boundary.
def verify_candidate_prefix(draft_tokens, target_tokens):
    """Compare the draft and target tokens and return the consecutive acceptance count and the first rejection position."""
    rejected_at = next(
        (index for index, pair in enumerate(zip(draft_tokens, target_tokens)) if pair[0] != pair[1]),
        None,
    )
    accepted = min(len(draft_tokens), len(target_tokens)) if rejected_at is None else rejected_at
    if rejected_at is None and len(draft_tokens) > len(target_tokens):
        rejected_at = accepted
    return {'accepted': accepted, 'rejected_at': rejected_at}


# TODO 3: Compute the net benefit of the candidate path.
def estimate_net_gain(
    accepted,
    proposed,
    baseline_token_ms,
    draft_token_ms,
    verify_ms,
    correction_ms=0.0,
):
    """Return the time saved, the extra cost, and the net benefit of the candidate path."""
    if not 0 <= accepted <= proposed:
        raise ValueError('accepted 必须位于 0..proposed')
    if min(baseline_token_ms, draft_token_ms, verify_ms, correction_ms) < 0:
        raise ValueError('时间成本不得为负')
    saved_ms = accepted * baseline_token_ms
    extra_cost_ms = proposed * draft_token_ms + verify_ms + (correction_ms if accepted < proposed else 0.0)
    return {
        'saved_ms': saved_ms,
        'extra_cost_ms': extra_cost_ms,
        'net_gain_ms': saved_ms - extra_cost_ms,
    }

```

### Analysis

#### TODO 1: Adjust the budget by recent acceptance

- When the average acceptance rate reaches the high threshold, add one step; when it falls to the low threshold, subtract one step; in between, keep it; the bounds limit the final budget.
- The tests check both end thresholds, the middle interval, an empty history, and budget saturation, and distinguish "greater than" from "greater than or equal to" at the boundary.

#### TODO 2: Find the verifiable consecutive prefix

- The greedy prefix ends at the first differing token, and matching again later cannot add it back; when the target sequence ends first, that position is the verification limit, not evidence of a probabilistic rejection.
- The tests cover a mid-way divergence, full agreement, a shorter target, and an empty candidate, and check the accepted count and the first failed position.

#### TODO 3: Check the time ledger of accepted drafts

- The draft cost is counted by the total proposed count, the baseline benefit by the accepted count, and the correction cost is added only when a rejection occurs; this estimate does not count the extra committed tokens.
- The tests compare positive and negative time differences and change the correction cost separately, checking that no correction is deducted on full acceptance and that it is deducted only once on partial acceptance.

## Step 5: GPU mechanism experiment — Transformers dynamic assisted generation

| Learning question | Already confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| How fixed, heuristic, and dynamic candidate budgets change target-model calls and end-to-end latency | Budget adjustment, consecutive acceptance, and the net benefit ledger | Confirm output agreement, target forward-pass count, median/P95, peak memory, and the speedup boundary on the same target/assistant model and prompt set; the result feeds the speculative backend re-measurement in 68 |

### 5.1 Environment and fixed workload

Use the `INF-CUDA-MECHANISM` profile; the reference environment has at least 12 GB of single-GPU memory, and the first run downloads the target model and the assistant model and needs no external dataset. For environment creation and preflight, see the [Inference Optimization Experiments Quickstart](../topic_discussion/inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart); for the experiment registration, see the [Inference Optimization Experiment Asset Table](../topic_discussion/inference_optimization/experiment_assets.md). The profile preflight before running must return `status=ok`.

| Configuration layer | Fixed baseline of this experiment | Modification rule |
| --- | --- | --- |
| Model | Qwen2.5 1.5B target model + 0.5B assistant model; same tokenizer and dtype | Results must not be merged with old ones after changing either model or revision |
| Workload | Three fixed prompts; greedy generation of 64 tokens | Increment the workload version after changing the prompt, length, or sampling semantics |
| Paired variable | No-assistant baseline → constant / heuristic / dynamic | Share the input, target model, generation parameters, warmup, and repeat rules |
| Measurement | Output agreement, target/assistant forward-pass count, median/P95, peak memory | Pass agreement first, then interpret the call count and latency |
| Result | Candidate matrix and JSON path | Use a unique `RUN_LABEL` for a formal re-measurement |


```python
RUN_MODE = 'dry_run'  # Default dry_run: only register the plan; change to real_gpu to run the real assisted generation matrix.
RUN_LABEL = 'dry_run'  # Default default; for a formal re-measurement use a unique label, so old results are not overwritten.
ENVIRONMENT_PROFILE = 'INF-CUDA-MECHANISM'  # Default single-GPU inference mechanism profile; the preflight must return status=ok.
WORKLOAD_ID = 'inf-dynamic-assisted-generation'  # Stable experiment identity; do not encode the run label in the ID.
WORKLOAD_VERSION = 'v1'  # Default v1: compare no-assistant, fixed, heuristic, and dynamic budgets.
TARGET_MODEL_ID = 'Qwen/Qwen2.5-1.5B-Instruct'  # Default target model; responsible for final verification and output.
TARGET_MODEL_REVISION = 'main'  # Default main; 5.2 resolves it automatically and records the actual commit.
ASSISTANT_MODEL_ID = 'Qwen/Qwen2.5-0.5B-Instruct'  # Default assistant model; shares the tokenizer with the target model.
ASSISTANT_MODEL_REVISION = 'main'  # Default main; 5.2 resolves it automatically and records the actual commit.
MODEL_DTYPE = 'float16'  # Default float16; results cannot be merged directly after changing dtype.
PROMPTS = (  # Default three kinds of short prompts; increment the workload version after changing the text.
    '请用三点解释 KV Cache 为什么随上下文增长。',
    'Write a Python function that merges overlapping intervals.',
    'A serving system has high TPOT but low queue wait. Diagnose likely causes.',
)
MAX_NEW_TOKENS = 64  # Default generates 64 tokens; increasing it raises re-measurement time and memory usage.
INITIAL_ASSISTANT_TOKENS = 5  # Default initial candidate budget of 5 tokens.
DYNAMIC_CONFIDENCE_THRESHOLD = 0.4  # Default dynamic stop threshold 0.4; used only for the confidence candidate.
ASSISTED_CANDIDATES = (  # The three candidates isolate a fixed budget, a heuristic budget, and confidence-based early stopping.
    {'name': 'constant', 'schedule': 'constant', 'confidence_threshold': 0.0},
    {'name': 'heuristic_transient', 'schedule': 'heuristic_transient', 'confidence_threshold': 0.0},
    {'name': 'dynamic_confidence', 'schedule': 'constant', 'confidence_threshold': DYNAMIC_CONFIDENCE_THRESHOLD},
)
WARMUP_STEPS = 1  # Default warms up each path once; not included in the statistics.
REPEAT_STEPS = 5  # Default repeats 5 times; used to compute median and P95.
SEED = 42  # Default random seed 42; still recorded for greedy generation to fix the environment state.
OUTPUT_RELATIVE_PATH = f'benchmarks/results/inf_proposal_{RUN_LABEL}.json'  # Default repository-relative result path.

```

### 5.2 Execute and save JSON

The execution cell consumes only the 5.1 configuration. It first generates a no-assistant reference output, then runs the three assistant budget policies in turn; each measurement resets the candidate budget and records the target/assistant forward-pass count, output agreement, median/P95, peak memory, and failure reason.


```python
from tools.notebook_runtime import package_version, resolve_model_commit
from tools.project_runtime import resolve_project_root

import copy
import json
import math
import os
import platform
import statistics
import time

import torch


REPO_ROOT = resolve_project_root()
OUTPUT_PATH = REPO_ROOT / OUTPUT_RELATIVE_PATH


def percentile_95(values):
    """Return the nearest-rank P95 of discrete samples."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]


def greedy_generation_config(model, tokenizer):
    """Copy a greedy configuration with no sampling and no repetition penalty from the model defaults."""
    config = copy.deepcopy(model.generation_config)
    config.do_sample = False
    config.temperature = None
    config.top_p = None
    config.top_k = None
    config.repetition_penalty = 1.0
    config.max_new_tokens = MAX_NEW_TOKENS
    config.min_new_tokens = 0
    config.use_cache = True
    config.pad_token_id = tokenizer.eos_token_id
    return config


def run_generation(model, tokenizer, prompts, assistant_model=None, generation_config=None):
    """Run the full prompt set and record outputs, forward-pass counts, and CUDA latency."""
    target_calls = 0
    assistant_calls = 0

    def count_target(_module, _inputs):
        nonlocal target_calls
        target_calls += 1

    def count_assistant(_module, _inputs):
        nonlocal assistant_calls
        assistant_calls += 1

    target_hook = model.register_forward_pre_hook(count_target)
    assistant_hook = assistant_model.register_forward_pre_hook(count_assistant) if assistant_model is not None else None
    outputs = []
    started = torch.cuda.Event(enable_timing=True)
    finished = torch.cuda.Event(enable_timing=True)
    torch.cuda.reset_peak_memory_stats()
    try:
        started.record()
        with torch.inference_mode():
            for prompt in prompts:
                inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
                generated = model.generate(
                    **inputs,
                    assistant_model=assistant_model,
                    generation_config=generation_config,
                )
                outputs.append(generated[0].detach().cpu().tolist())
        finished.record()
        torch.cuda.synchronize()
    finally:
        target_hook.remove()
        if assistant_hook is not None:
            assistant_hook.remove()
    generated_tokens = sum(max(0, len(ids) - len(tokenizer(prompt).input_ids)) for ids, prompt in zip(outputs, prompts))
    return {
        'outputs': outputs,
        'latency_ms': started.elapsed_time(finished),
        'target_forward_calls': target_calls,
        'assistant_forward_calls': assistant_calls,
        'generated_tokens': generated_tokens,
        'tokens_per_target_call': generated_tokens / max(1, target_calls),
        'peak_memory_bytes': int(torch.cuda.max_memory_allocated()),
    }


result = {
    'schema_version': 'inference-mechanism-gpu/v1',
    'semantic_id': 'INF-PROPOSAL',
    'environment_profile': ENVIRONMENT_PROFILE,
    'run_mode': RUN_MODE,
    'run_label': RUN_LABEL,
    'framework': {
        'python': platform.python_version(),
        'torch': torch.__version__,
        'transformers': package_version('transformers'),
    },
    'hardware': {
        'cuda_available': torch.cuda.is_available(),
        'cuda': torch.version.cuda,
        'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    },
    'workload': {
        'id': WORKLOAD_ID,
        'version': WORKLOAD_VERSION,
        'target_model_id': TARGET_MODEL_ID,
        'target_revision': TARGET_MODEL_REVISION,
        'target_commit': None,
        'assistant_model_id': ASSISTANT_MODEL_ID,
        'assistant_revision': ASSISTANT_MODEL_REVISION,
        'assistant_commit': None,
        'dtype': MODEL_DTYPE,
        'prompt_count': len(PROMPTS),
        'max_new_tokens': MAX_NEW_TOKENS,
        'assisted_candidates': list(ASSISTED_CANDIDATES),
        'initial_assistant_tokens': INITIAL_ASSISTANT_TOKENS,
        'dynamic_confidence_threshold': DYNAMIC_CONFIDENCE_THRESHOLD,
        'warmup_steps': WARMUP_STEPS,
        'repeat_steps': REPEAT_STEPS,
        'seed': SEED,
    },
    'baseline': None,
    'candidates': [],
    'failure': None,
    'evidence_level': 'dry_run',
    'decision': 'not_measured',
}

if RUN_MODE == 'real_gpu':
    try:
        if not torch.cuda.is_available():
            raise RuntimeError('RUN_MODE=real_gpu，但 CUDA 不可用')
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cache_dir = os.getenv('HF_HUB_CACHE') or None
        local_only = os.getenv('HF_HUB_OFFLINE') == '1'
        target_commit, _ = resolve_model_commit(TARGET_MODEL_ID, TARGET_MODEL_REVISION, cache_dir, local_only)
        assistant_commit, _ = resolve_model_commit(ASSISTANT_MODEL_ID, ASSISTANT_MODEL_REVISION, cache_dir, local_only)
        result['workload']['target_commit'] = target_commit
        result['workload']['assistant_commit'] = assistant_commit

        dtype = getattr(torch, MODEL_DTYPE)
        torch.manual_seed(SEED)
        tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL_ID, revision=target_commit, cache_dir=cache_dir, local_files_only=local_only)
        target = AutoModelForCausalLM.from_pretrained(TARGET_MODEL_ID, revision=target_commit, cache_dir=cache_dir, local_files_only=local_only, dtype=dtype).to('cuda').eval()
        target_generation_config = greedy_generation_config(target, tokenizer)
        target.generation_config = copy.deepcopy(target_generation_config)
        for _ in range(WARMUP_STEPS):
            run_generation(target, tokenizer, PROMPTS[:1], generation_config=target_generation_config)
        baseline_runs = [run_generation(target, tokenizer, PROMPTS, generation_config=target_generation_config) for _ in range(REPEAT_STEPS)]
        reference_outputs = baseline_runs[0]['outputs']
        result['baseline'] = {
            'name': 'target_only',
            'median_latency_ms': statistics.median(item['latency_ms'] for item in baseline_runs),
            'p95_latency_ms': percentile_95([item['latency_ms'] for item in baseline_runs]),
            'median_target_forward_calls': statistics.median(item['target_forward_calls'] for item in baseline_runs),
            'peak_memory_bytes': max(item['peak_memory_bytes'] for item in baseline_runs),
        }

        assistant = AutoModelForCausalLM.from_pretrained(ASSISTANT_MODEL_ID, revision=assistant_commit, cache_dir=cache_dir, local_files_only=local_only, dtype=dtype).to('cuda').eval()
        assistant_generation_config = greedy_generation_config(assistant, tokenizer)
        assistant.generation_config = copy.deepcopy(assistant_generation_config)

        for candidate in ASSISTED_CANDIDATES:
            assistant.generation_config.num_assistant_tokens_schedule = candidate['schedule']
            assistant.generation_config.num_assistant_tokens = INITIAL_ASSISTANT_TOKENS
            assistant.generation_config.assistant_confidence_threshold = candidate['confidence_threshold']
            runs = []
            for _ in range(REPEAT_STEPS):
                assistant.generation_config.num_assistant_tokens = INITIAL_ASSISTANT_TOKENS
                runs.append(run_generation(target, tokenizer, PROMPTS, assistant_model=assistant, generation_config=target_generation_config))
            median_ms = statistics.median(item['latency_ms'] for item in runs)
            outputs_match = all(item['outputs'] == reference_outputs for item in runs)
            result['candidates'].append({
                'candidate': candidate['name'],
                'schedule': candidate['schedule'],
                'confidence_threshold': candidate['confidence_threshold'],
                'outputs_match_baseline': outputs_match,
                'median_latency_ms': median_ms,
                'p95_latency_ms': percentile_95([item['latency_ms'] for item in runs]),
                'latency_ratio_vs_baseline': median_ms / result['baseline']['median_latency_ms'],
                'median_target_forward_calls': statistics.median(item['target_forward_calls'] for item in runs),
                'median_assistant_forward_calls': statistics.median(item['assistant_forward_calls'] for item in runs),
                'median_tokens_per_target_call': statistics.median(item['tokens_per_target_call'] for item in runs),
                'peak_memory_bytes': max(item['peak_memory_bytes'] for item in runs),
                'final_num_assistant_tokens': assistant.generation_config.num_assistant_tokens,
                'path_confirmed': True,
            })

        valid = [item for item in result['candidates'] if item['outputs_match_baseline'] and item['path_confirmed']]
        faster = [item for item in valid if item['latency_ratio_vs_baseline'] < 0.95]
        result['evidence_level'] = 'local_mechanism_benchmark'
        result['decision'] = 'accept' if faster else ('tune' if valid else 'reject')
    except Exception as error:
        result['failure'] = {'type': type(error).__name__, 'message': str(error)}
        result['evidence_level'] = 'failed_real_gpu_attempt'
        result['decision'] = 'reject_until_fixed'

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
result

```

### 5.3 Read the results

Read only the JSON saved in 5.2. First show the environment, workload, failure, evidence level, and decision, then compare output agreement, target/assistant forward-pass counts, median/P95, peak memory, and relative latency of the three budget policies.


```python
import json
from tools.project_runtime import resolve_project_root

result_path = resolve_project_root() / OUTPUT_RELATIVE_PATH
report = json.loads(result_path.read_text(encoding='utf-8')) if result_path.exists() else {'failure': {'type': 'not_run', 'message': str(result_path)}, 'candidates': []}
summary = {
    'schema_version': report.get('schema_version'),
    'framework': report.get('framework'),
    'hardware': report.get('hardware'),
    'workload': report.get('workload'),
    'failure': report.get('failure'),
    'evidence_level': report.get('evidence_level'),
    'decision': report.get('decision'),
}
matrix = [
    {
        'candidate': item.get('candidate'),
        'schedule': item.get('schedule'),
        'confidence_threshold': item.get('confidence_threshold'),
        'outputs_match_baseline': item.get('outputs_match_baseline'),
        'latency_ratio_vs_baseline': item.get('latency_ratio_vs_baseline'),
        'median_latency_ms': item.get('median_latency_ms'),
        'p95_latency_ms': item.get('p95_latency_ms'),
        'median_target_forward_calls': item.get('median_target_forward_calls'),
        'median_assistant_forward_calls': item.get('median_assistant_forward_calls'),
        'median_tokens_per_target_call': item.get('median_tokens_per_target_call'),
        'peak_memory_bytes': item.get('peak_memory_bytes'),
        'path_confirmed': item.get('path_confirmed'),
    }
    for item in report.get('candidates', [])
]
summary, report.get('baseline'), matrix

```

### 5.4 Interpret the results and make a decision

First check that the target/assistant model commits, prompts, generation length, and greedy semantics are consistent, then confirm that the candidate path is enabled and its output is exactly identical to the no-assistant baseline. Then compare the target forward-pass count, the effective tokens per target call, median/P95, and peak memory; when there are fewer calls but higher latency, the assistant cost or synchronization overhead has offset the benefit.

`rtx5070ti_proposal_v2` has completed the paired experiment on an RTX 5070 Ti Laptop 12 GiB. All three candidates keep the greedy output identical to the target-only baseline. The fixed budget lowers the median target-model forward-pass count from 192 to 61, but the latency ratio is 1.059; the heuristic budget lowers it to 68 with a latency ratio of 1.006, and in both cases the assistant cost offsets the reduction in calls. The confidence-based dynamic candidate reaches 73 target forward passes and 186 assistant forward passes with a latency ratio of 0.854, lowering the median from 2594.6 ms to 2216.9 ms, and becomes the candidate on this machine.

| Observation | Field to read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run and convention | `failure`, model commit, workload, generation parameters | No failures; target 1.5B, assistant 0.5B, greedy generation of 64 tokens | Results must not be merged with old ones after the baseline definition changes |
| Fixed budget | Target/assistant forward-pass counts, relative latency | 61 / 289; 1.059 | Fewer calls but slower end to end; reject the current configuration |
| Heuristic budget | Target/assistant forward-pass counts, relative latency | 68 / 256; 1.006 | No stable benefit yet; continue tuning |
| Confidence-based dynamic candidate | Output agreement, target/assistant forward-pass counts, relative latency | Agreement; 73 / 186; 0.854 | Accept as the mechanism candidate on this machine |
| Evidence and next step | `evidence_level`, `decision` | `local_mechanism_benchmark`, `accept` | Form a backend conclusion after expanding the input and load |

## Related Reading

Continue by comparing native candidates with real backend selection, or consult the framework's assisted generation protocol.

- [Native multi-token prediction](./35_Multi_Token_Decoding.md): how the model proposes multiple candidates internally.
- [Speculative decoding mechanism selection benchmark](./68_Speculative_Decoding_Benchmark.md): joint judgment of capability, assets, output agreement, and net benefit.

- [Transformers Assisted Decoding](https://huggingface.co/docs/transformers/main/assisted_decoding)
- [Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [vLLM Speculators: algorithm selection](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/decision_guide/)
