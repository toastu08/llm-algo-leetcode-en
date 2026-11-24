# 35. Multi Token Decoding | Native Multi-Token Prediction｜原生多 Token 预测

**Difficulty:** Hard | **Environment:** CPU + GPU | **Tags:** `inference optimization`, `speculative decoding`, `MTP`

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/35_Multi_Token_Decoding.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Native multi-token prediction (MTP) places prediction modules for future positions inside the target model and uses the shared state to form multiple candidates, no longer relying on a separate draft model. This section focuses on how the built-in candidates are produced, how they are verified position by position against the target model's results, and how the consecutive acceptance length determines the effective advancement of a single round.

## Prerequisite Reading

- [Part 02 · 21 Decoding Strategies](./21_Decoding_Strategies.md)
- [Part 02 · 23 Speculative Decoding](./23_Speculative_Decoding.md)

### Step 1: How the built-in prediction modules form candidates

Native MTP candidates come from inside the target model checkpoint. Multiple prediction depths reuse the main model state and each provides vocabulary scores for a farther future position; after one candidate is selected for each depth, they form an ordered candidate block by position. When the model checkpoint does not have the corresponding modules, runtime parameters cannot enable this path out of thin air.

| Object | Role | Condition that must hold |
| --- | --- | --- |
| Main model state | Provides the current context representation | Shares the same model semantics as this round's target verification |
| MTP prediction depth | Gives vocabulary scores for different future positions | The checkpoint contains the corresponding number of built-in modules |
| Ordered candidate block | Arranges candidate Tokens by prediction depth | The order corresponds one-to-one with the positions to be verified |

![Native MTP and speculative decoding mechanism chain](../public/02_PyTorch_Algorithms/35_multi_token_overview.svg)

### Step 2: How candidates are verified position by position against the target results

The target model gives verification results for the candidate positions. On the greedy path, the $i$-th MTP candidate is compared with the target model's preferred Token at the same position: if they are the same, it enters the consecutively accepted prefix; at the first difference, the suffix is closed and the target model's result at that position is used to correct this round's output.

| Verification state | Condition | State change |
| --- | --- | --- |
| Current position matches | The MTP candidate equals the target's preferred Token | Acceptance length increases by one, and checking continues |
| First mismatch | The two differ at the current position | Commit the accepted prefix and the target correction Token |
| All match | All candidates pass | Commit the candidate block and the additional target Token |

### Step 3: How the consecutive acceptance length translates into effective advancement

The number of candidates only indicates how many positions are attempted at most; the consecutive acceptance length is what determines how many candidates can be reused in this round. A longer candidate block expands the potential advancement but also increases candidate computation and verification cost; the earlier the first mismatch occurs, the harder it is for the later candidates to translate into actual gain.

| Observation | Mechanism it represents | Conclusion that cannot be drawn from it alone |
| --- | --- | --- |
| Candidate length | Maximum attempt range of this round | Not equal to the actual advancement |
| Consecutive acceptance length | Number of candidates that can be committed directly | Not equal to the end-to-end speedup |
| Output length per round | Accepted prefix plus corrected or appended Tokens | Still needs to be combined with candidate and verification cost |

![Acceptance length and gain of multi-token decoding](../public/02_PyTorch_Algorithms/35_acceptance_budget.svg)

### Step 4: Implement native MTP candidates and greedy verification

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `select_mtp_candidates` | Form an ordered candidate block from each prediction depth | Each depth selects independently; the number of candidates does not exceed the budget | Normal candidates, budget truncation, empty input, and dimension error |
| TODO 2 · `continuous_match_length` | Compute the consecutive match length between candidates and target results | Stop immediately at the first mismatch | First-position failure, mid-way failure, and all match |
| TODO 3 · `build_mtp_round` | Commit a correction or an appended Token according to the match boundary | The suffix must not cross the first mismatch position | Correction path, all-match path, and unified state record |


```python
from typing import List, Sequence
import torch

```


```python
def _validate_depth_logits(depth_logits: torch.Tensor) -> torch.Tensor:
    """Check the MTP prediction depth and vocabulary dimensions."""
    scores = torch.as_tensor(depth_logits)
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] == 0:
        raise ValueError("depth_logits 必须是非空二维张量 [depth, vocab]")
    if not torch.isfinite(scores).all():
        raise ValueError("词表分数不能包含 NaN 或 Inf")
    return scores


def select_mtp_candidates(depth_logits: torch.Tensor, max_candidates: int) -> List[int]:
    """Form an ordered candidate block constrained by the budget according to prediction depth."""
    scores = _validate_depth_logits(depth_logits)
    if not isinstance(max_candidates, int) or isinstance(max_candidates, bool) or max_candidates < 1:
        raise ValueError("max_candidates 必须是正整数")
    # ==========================================
    # TODO 1: Form an ordered candidate block from each prediction depth.
    # ==========================================
    # candidates = ???  # Highest-scoring Token at each depth, with length not exceeding max_candidates.
    raise NotImplementedError("TODO 1：请形成 MTP 候选块")
    return candidates


def continuous_match_length(
    candidates: Sequence[int],
    target_tokens: Sequence[int],
) -> int:
    """Return the length of consecutive matches between candidates and target results starting from the first position."""
    if len(target_tokens) < len(candidates):
        raise ValueError("目标结果必须覆盖所有候选位置")
    accepted_length = 0
    for candidate, target in zip(candidates, target_tokens):
        # ==========================================
        # TODO 2: Stop consecutive acceptance at the first mismatch position.
        # ==========================================
        # matches = ???  # True when the current MTP candidate equals the target's preferred Token.
        raise NotImplementedError("TODO 2：请比较当前位置")
        if not matches:
            break
        accepted_length += 1
    return accepted_length


def build_mtp_round(candidates: Sequence[int], target_tokens: Sequence[int]) -> dict:
    """Form this round's output and the next round's state according to the consecutive match boundary."""
    if len(target_tokens) != len(candidates) + 1:
        raise ValueError("目标结果必须包含候选位置和一个额外位置")
    accepted_length = continuous_match_length(candidates, target_tokens)
    # ==========================================
    # TODO 3: Commit the accepted prefix and append the corrected or additional target Token.
    # ==========================================
    # emitted_tokens = ???  # Append target_tokens[accepted_length] after the accepted prefix.
    # all_candidates_accepted = ???  # True when the acceptance length equals the candidate length.
    raise NotImplementedError("TODO 3：请形成本轮输出")
    return {
        "candidate_count": len(candidates),
        "accepted_length": accepted_length,
        "emitted_tokens": emitted_tokens,
        "all_candidates_accepted": all_candidates_accepted,
        "first_mismatch": None if all_candidates_accepted else accepted_length,
    }

```

### Test

The tests respectively check built-in candidate formation, consecutive match boundaries, and the two state paths of correction and appending.


```python
def test_select_mtp_candidates():
    """Candidates should be ordered by prediction depth and limited by the maximum candidate count."""
    logits = torch.tensor([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1], [0.2, 0.3, 0.5]])
    assert select_mtp_candidates(logits, 2) == [1, 0]
    assert select_mtp_candidates(logits, 8) == [1, 0, 2]
    for invalid in (torch.empty(0, 3), torch.tensor([0.1, 0.9])):
        try:
            select_mtp_candidates(invalid, 2)
        except ValueError:
            pass
        else:
            raise AssertionError("空输入或非二维输入应失败")


def test_continuous_match_length():
    """Consecutive matching must stop at the first differing position."""
    assert continuous_match_length([4, 5, 6], [4, 5, 9, 8]) == 2
    assert continuous_match_length([4, 5], [9, 5, 8]) == 0
    assert continuous_match_length([4, 5], [4, 5, 8]) == 2


def test_build_mtp_round():
    """A mid-way mismatch uses the target correction, while a full match uses the additional target Token."""
    rejected = build_mtp_round([4, 5, 6], [4, 5, 9, 8])
    assert rejected == {
        "candidate_count": 3,
        "accepted_length": 2,
        "emitted_tokens": [4, 5, 9],
        "all_candidates_accepted": False,
        "first_mismatch": 2,
    }
    accepted = build_mtp_round([4, 5], [4, 5, 8])
    assert accepted["emitted_tokens"] == [4, 5, 8]
    assert accepted["all_candidates_accepted"] is True
    assert accepted["first_mismatch"] is None


test_select_mtp_candidates()
test_continuous_match_length()
test_build_mtp_round()
print("✅ 原生 MTP 候选与贪心验证测试通过")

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
def _validate_depth_logits(depth_logits: torch.Tensor) -> torch.Tensor:
    """Check the MTP prediction depth and vocabulary dimensions."""
    scores = torch.as_tensor(depth_logits)
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] == 0:
        raise ValueError("depth_logits 必须是非空二维张量 [depth, vocab]")
    if not torch.isfinite(scores).all():
        raise ValueError("词表分数不能包含 NaN 或 Inf")
    return scores


# ==========================================
# TODO 1: Form an ordered candidate block from each prediction depth.
# ==========================================
def select_mtp_candidates(depth_logits: torch.Tensor, max_candidates: int) -> List[int]:
    """Form an ordered candidate block constrained by the budget according to prediction depth."""
    scores = _validate_depth_logits(depth_logits)
    if not isinstance(max_candidates, int) or isinstance(max_candidates, bool) or max_candidates < 1:
        raise ValueError("max_candidates 必须是正整数")
    candidates = scores.argmax(dim=-1)[:max_candidates].tolist()
    return candidates


# ==========================================
# TODO 2: Stop consecutive acceptance at the first mismatch position.
# ==========================================
def continuous_match_length(
    candidates: Sequence[int],
    target_tokens: Sequence[int],
) -> int:
    """Return the length of consecutive matches between candidates and target results starting from the first position."""
    if len(target_tokens) < len(candidates):
        raise ValueError("目标结果必须覆盖所有候选位置")
    accepted_length = 0
    for candidate, target in zip(candidates, target_tokens):
        matches = int(candidate) == int(target)
        if not matches:
            break
        accepted_length += 1
    return accepted_length


# ==========================================
# TODO 3: Commit the accepted prefix and append the corrected or additional target Token.
# ==========================================
def build_mtp_round(candidates: Sequence[int], target_tokens: Sequence[int]) -> dict:
    """Form this round's output and the next round's state according to the consecutive match boundary."""
    if len(target_tokens) != len(candidates) + 1:
        raise ValueError("目标结果必须包含候选位置和一个额外位置")
    accepted_length = continuous_match_length(candidates, target_tokens)
    emitted_tokens = list(candidates[:accepted_length]) + [int(target_tokens[accepted_length])]
    all_candidates_accepted = accepted_length == len(candidates)
    return {
        "candidate_count": len(candidates),
        "accepted_length": accepted_length,
        "emitted_tokens": emitted_tokens,
        "all_candidates_accepted": all_candidates_accepted,
        "first_mismatch": None if all_candidates_accepted else accepted_length,
    }

```

### Analysis

#### TODO 1: Form the MTP candidate block

- **Mechanism:** Each built-in prediction depth provides vocabulary scores for one future position; candidates are selected in depth order to form the candidate block.
- **Invariant:** The candidate order must not be rearranged, and the count must not exceed the prediction depth or this round's budget.
- **Test evidence:** The tests cover normal candidates, budget truncation, a budget larger than the number of depths, empty input, and dimension errors.

#### TODO 2: Compute the consecutive match length

- **Mechanism:** Compare the MTP candidates with the target's preferred Tokens one by one from the first position; the accepted prefix ends at the first mismatch.
- **Invariant:** The accepted result is always a consecutive prefix of the candidate block; a later match cannot cross an earlier mismatch position.
- **Test evidence:** The tests cover first-position failure, mid-way failure, and a full match.

#### TODO 3: Form this round's output

- **Mechanism:** Commit the consecutively accepted prefix, then add the target model's correction Token at the first mismatch position; when all match, add the additional target Token.
- **Invariant:** Each round adds only one target Token after the accepted prefix, and the unverified candidate suffix must not enter the output.
- **Test evidence:** The tests check the correction path, the all-match path, the first mismatch position, and the unified state fields.

### Step 5: GPU mechanism experiment — the native MTP path

The CPU problems confirm built-in candidates, consecutive matching, and the correction/appending states; the GPU experiment further checks whether the model checkpoint contains native MTP layers, whether the backend hits the corresponding path, and the correctness, effective advancement, latency, and memory on a real model.

| Learning question | Confirmed on CPU | To confirm on GPU |
| --- | --- | --- |
| Whether native MTP can increase the effective advancement per target model call | Candidate formation, consecutive matching, and first-mismatch handling | Whether target-only/MTP-1 of the same model checkpoint pair successfully, plus output, acceptance length, Median/P95, throughput, and peak memory |

#### 5.1 Environment and fixed workload

This experiment uses the isolated `INF-VLLM-MTP` environment. On the first run, complete the [Inference Optimization Experiment Quickstart](../topic_discussion/inference_optimization/quickstart.md#inf-vllm-mtp-quickstart) first; for an existing environment, run the pre-check through the Profile of the same name first. Enable MTP-1 only after the target-only path has completed model loading, kernel initialization, warmup, and fixed-input generation.

| Configuration layer | Fixed convention in this section | Modification rule |
| --- | --- | --- |
| Runtime environment | `INF-VLLM-MTP`; an isolated combination of vLLM, PyTorch, CUDA wheel, and Triton | After changing the driver, wheel, or Triton, use a new run label and rerun the target-only path first |
| 12 GB configuration | `Qwen/Qwen3.5-0.8B`; MTP-1; BF16; batch 1; `max_model_len=2048`; GPU memory utilization 0.75 | The model checkpoint must contain native MTP layers; the candidate depth must not exceed the number of available layers |
| 24 GB configuration | Reuse the 0.8B pairing first, then expand the context, concurrency, or repeat count | 9B BF16 is not the default configuration; after changing the model, register the workload version separately |
| Paired variable | Target-only → MTP-1 of the same model checkpoint | Both paths share the input, data type, generation length, random seed, and execution mode |
| Measurement method | Output consistency, acceptance length, Median/P95, throughput, peak memory, and failure stage | Initialization and download are not counted in the formal latency; warm up each path separately |
| Result asset | `benchmarks/results/inf_mtp_<run_label>.json` | Use a unique label for formal re-measurement; failed results must not be overwritten |


```python
RUN_MODE = 'real_backend'  # Default real_backend; change to dry_run when only checking the configuration.
RUN_LABEL = 'rtx5070ti_qwen35_08b_mtp1_v4'  # Does not overwrite measured results by default; use a unique label for a real re-measurement.
PROFILE_ID = 'INF-VLLM-MTP'  # Native MTP uses an isolated vLLM environment.
SEMANTIC_ID = 'INF-MTP'  # Stable mechanism identity.
WORKLOAD_ID = 'inf-native-mtp-qwen35-08b'  # Stable workload identity.
WORKLOAD_VERSION = 'v2'  # v2 fixes the pairing protocol between native MTP-1 and the isolated worker.
MODEL_ID = 'Qwen/Qwen3.5-0.8B'  # Default small model with native MTP.
MODEL_REVISION = 'main'  # Resolved automatically at runtime and recorded as an immutable commit.
DTYPE = 'bfloat16'  # Baseline and candidate share BF16.
MAX_NEW_TOKENS = 64  # Generate a fixed 64 Tokens per prompt.
MAX_MODEL_LEN = 2048  # The single-GPU mechanism experiment keeps only a short context capacity.
GPU_MEMORY_UTILIZATION = 0.75  # Reserve memory headroom for the Notebook and the backend.
ENFORCE_EAGER = False  # Both paths share the vLLM default compile/CUDA Graph path.
WARMUP_STEPS = 2  # Warm up each path independently 2 times.
REPEAT_STEPS = 5  # Formally repeat each path 5 times.
SPECULATIVE_TOKENS = 1  # The checkpoint has only one native MTP layer.
SEED = 42  # Fix greedy generation and the backend random state.
PROMPTS = [
    'Explain why speculative decoding can reduce latency in two concise paragraphs.',
    'Write a Python function that checks whether a string is a palindrome, then explain its complexity.',
    'A shop applies a 20 percent discount and then a 10 percent tax. Explain the final price for an item costing 100 dollars.',
]
OUTPUT_RELATIVE_PATH = f'02_PyTorch_Algorithms/benchmarks/results/inf_mtp_{RUN_LABEL}.json'

```

#### 5.2 Execute the real-backend pairing and save JSON

This cell first checks the native MTP layer in the model configuration, then runs target-only and MTP-1 sequentially in two separate subprocesses. Initialization and model download are not counted in the formal latency; results are collected only after each path has been warmed up separately.


```python
import importlib
from tools.project_runtime import resolve_project_root
import tools.mtp_mechanism_runtime as mtp_runtime

mtp_runtime = importlib.reload(mtp_runtime)
RESULT_PATH = resolve_project_root() / OUTPUT_RELATIVE_PATH
GPU_REPORT = mtp_runtime.run_native_mtp_benchmark(
    semantic_id=SEMANTIC_ID, profile_id=PROFILE_ID, run_mode=RUN_MODE, run_label=RUN_LABEL,
    workload_id=WORKLOAD_ID, workload_version=WORKLOAD_VERSION,
    model_id=MODEL_ID, model_revision=MODEL_REVISION, dtype=DTYPE, prompts=PROMPTS,
    max_new_tokens=MAX_NEW_TOKENS, max_model_len=MAX_MODEL_LEN,
    gpu_memory_utilization=GPU_MEMORY_UTILIZATION, enforce_eager=ENFORCE_EAGER,
    warmup_steps=WARMUP_STEPS, repeat_steps=REPEAT_STEPS,
    speculative_tokens=SPECULATIVE_TOKENS, seed=SEED, output_path=RESULT_PATH,
)
GPU_REPORT

```

#### 5.3 Read the results

Read the stable identity, model contract, both paths, and the paired comparison. When `failure` is non-empty, handle the environment, model, or execution backend first and do not interpret the performance fields.


```python
import json
from pathlib import Path

report = json.loads(Path(RESULT_PATH).read_text(encoding='utf-8'))
{
    'semantic_id': report.get('semantic_id'),
    'workload': report.get('workload'),
    'model_contract': report.get('model_contract'),
    'comparison': report.get('comparison'),
    'failure': report.get('failure'),
    'evidence_level': report.get('evidence_level'),
    'decision': report.get('decision'),
}

```

#### 5.4 Interpret the results and make a decision

An RTX 5070 Ti has completed one real-backend attempt. The Qwen3.5-0.8B model configuration and one native MTP layer were both identified, but target-only failed when vLLM initialized the Triton RoPE kernel, so this run produced no baseline/candidate paired result.

The failure occurred before MTP was enabled, which means the current driver, CUDA 12.9 wheel, vLLM, and Triton combination did not pass execution admission; it is neither a conclusion about MTP performance nor one about insufficient memory. The next re-measurement should first let target-only fully generate the fixed output, and then enable MTP-1.

| Observation | Fields read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Model contract | `model_contract`, resolved commit | Qwen3.5-0.8B commit `2fc0636`; 1 MTP layer identified | The checkpoint supports MTP-1 |
| Backend startup | `failure`, `evidence_level` | The Triton RoPE kernel reports `device kernel image is invalid` | target-only did not pass execution admission; keep the failed environment snapshot |
| Correctness and advancement | `comparison`, acceptance statistics | Not produced | Regenerate paired evidence after fixing the execution stack |
| Performance and resources | Median/P95, throughput, peak memory | Not produced | Do not infer performance from the duration of a failed initialization |
| Evidence and decision | `evidence_level`, `decision` | `failed_real_backend_attempt`; `reject_until_fixed` | Re-measure starting from target-only in a compatible environment |

## Related Reading

- [DeepSeek-V3: Multi-Token Prediction](https://arxiv.org/abs/2412.19437)
- [vLLM Speculators: MTP](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/decision_guide/)
- [Part 02 · INF-EAGLE Feature Drafter and Candidate Tree](./INF-EAGLE_Feature_Drafter_and_Candidate_Tree.md)
- [Part 02 · INF-PARALLEL-DRAFTING Parallel Drafting and Confidence Scheduling](./INF-PARALLEL-DRAFTING_DFlash_and_DSpark.md)
