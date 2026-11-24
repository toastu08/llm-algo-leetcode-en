# 23. Speculative Decoding | Speculative Decoding｜投机解码

**Difficulty:** Hard | **Environment:** [CPU-first, GPU optional](#runtime-environment) | **Tags:** `inference optimization`, `decoding`, `speculative decoding` | **Audience:** learners who understand autoregressive generation

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/23_Speculative_Decoding.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Speculative decoding first uses a lower-cost draft model to propose multiple candidates, and then the target model verifies them together. It can reduce the number of times the target model advances one position at a time; acceptance and rejection correction jointly preserve the target distribution, while the extra cost of drafting and verification determines whether it actually speeds up.

This section proceeds along "draft proposal → position alignment → acceptance or correction → state advancement", focusing on understanding the acceptance probability, rejection correction, and the appended Token after all candidates are accepted.

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [BASE-CPU](../guide.md#base-cpu) and runs the CPU problems and tests on this page.
- **GPU experiment:** Uses [INF-CUDA-MECHANISM](../topic_discussion/inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart); the model and workload are described in 5.1.

## Prerequisite Reading

First distinguish vocabulary scores, sampling distributions, and advancing one token at a time; then understand why the draft suffix needs rollback.

- [Part 02 · 21 Decoding Strategies](./21_Decoding_Strategies.md)
- [Part 01 · 11 KV Cache and Memory Growth](../01_Hardware_Math_and_Systems/11_KV_Cache_and_Memory_Growth.md)

## Step 1: How draft–verify increases the amount of advancement per round

The draft model first proposes candidates consecutively, and then the target model covers these positions with a single verification pass. The draft is responsible for proposing, and the target decides the final output; the two are not parallel votes. When a candidate passes, checking continues onward; on the first rejection, the correction result is output and the round ends; when all candidates pass, the target model can also advance one more Token from an additional position.

Commit here means incorporating the token into the final generated sequence, not handing the entire draft segment directly to the user. After the first rejection, the cache of uncommitted candidates cannot remain as valid history; the K/V of a corrected or appended token is usually produced when that token is subsequently processed.

| Stage | Input | Mechanism responsibility | Output |
| --- | --- | --- | --- |
| Draft proposal | Current context | Produce consecutive candidates and their distributions at low cost | Candidate Tokens and draft distribution |
| Target verification | Candidate sequence | Give the target distribution at each candidate position simultaneously | Verification evidence aligned with candidate positions |
| Accept or correct | Draft distribution and target distribution | Keep the accepted prefix and correct at the first rejection | Output of this round and the new state |
| All accepted | Complete candidate block | Continue advancing using the additional target position | Appended Token |

![Speculative decoding flow](../public/02_PyTorch_Algorithms/23_speculative_decoding_flow.svg)

## Step 2: How the draft and target distributions are aligned by position

Let a round have $K$ draft candidates in total. The $i$-th candidate corresponds to draft distribution $q_i$ and target distribution $p_i$; the two must be conditioned on the same verified prefix, describe the same position and the same vocabulary, and use their respectively declared temperature and candidate filtering rules before the acceptance probability can be computed. The target model also provides the $K+1$-th position for continued sampling after all candidates are accepted.

| Object | Position relation | Role |
| --- | --- | --- |
| Candidate $x_i$ | The $i$-th draft position | Indicates the Token actually proposed in this round |
| Draft distribution $q_i$ | Aligned with candidate $x_i$ | Describes the draft path's prediction for this position |
| Target distribution $p_i$ | Aligned with candidate $x_i$ | Determines the acceptance probability or rejection correction |
| Additional target distribution $p_{K+1}$ | Located after the candidate block | Produces the appended Token after all candidates are accepted |

## Step 3: Acceptance, rejection correction, and the appended Token

Verification proceeds from left to right. Let the target and draft distributions at the same position be $p$ and $q$ respectively, and let candidate $x$ be sampled from $q$, so $q(x)>0$. In standard stochastic verification, the acceptance probability of the candidate is:

$$\alpha(x)=\min\left(1,\frac{p(x)}{q(x)}\right).$$

If the candidate is rejected, sample a correction token from the positive residual distribution $r(v)=\max(p(v)-q(v),0)/\sum_u\max(p(u)-q(u),0)$ and end this round, where $u$ ranges over the vocabulary and $v$ is the token to be sampled; resampling directly from $p$ would change the resulting distribution. If the candidate is accepted, continue checking; after all candidates are accepted, sample an appended token from the additional target position. For example, with $q=(0.8,0.2)$ and $p=(0.4,0.6)$, the two acceptance probabilities are 0.5 and 1, and after rejection the result can only be corrected to the second item, still yielding $(0.4,0.6)$. These are the stochastic sampling rules; the greedy path instead checks the token with the maximum target probability at each position.

| Verification result | Evidence used | State change in this round |
| --- | --- | --- |
| Accepted | Ratio of target probability to draft probability | Commit the current candidate and continue verification |
| First rejection | Positive probability difference between the two distributions | Output the correction Token and close the candidate suffix |
| All accepted | Complete accepted prefix and the additional target position | Commit the candidate block and append one Token |

![Speculative decoding verification outcomes](../public/02_PyTorch_Algorithms/23_speculative_acceptance_flow.svg)

## Step 4: Implement single-round speculative decoding

This problem directly provides position-aligned draft and target probabilities, without running a model or maintaining a physical cache. You will complete the acceptance probability, the positive residual, and the single-round branch; the tests use fixed distributions to check rejection, appending, and total probability mass. Zero draft probability is a defensive case for the helper function, not a candidate normally sampled from the draft distribution.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `_accept_probability` | Compute the candidate acceptance probability | Handle zero draft probability and clip the ratio to 1 | Zero probability, certain acceptance, and ratio acceptance |
| TODO 2 · `_normalized_residual` | Construct the rejection correction distribution | Keep only the positive probability difference and normalize | Normal correction and zero-mass error |
| TODO 3 · `speculative_decode_step` | Decide whether to accept based on the random sample | Continue when accepted, and stop immediately at the first rejection | Accepted count, rejection position, and closed suffix |
| TODO 4 · `speculative_decode_step` | Sample the appended Token after all candidates are accepted | Use the additional target position | All accepted and the appended Token |


```python
import torch
```


```python
def _validate_probability_contract(draft_probs, target_probs, draft_tokens):
    """Check whether draft, target, and candidate tokens correspond one-to-one by position."""
    if draft_probs.dim() != 2 or target_probs.dim() != 2:
        raise ValueError('概率张量必须是二维 [K, vocab]')
    K, vocab_size = draft_probs.shape
    if target_probs.shape != (K + 1, vocab_size) or len(draft_tokens) != K:
        raise ValueError('draft/target/token 的长度或词表维度不匹配')
    if not (torch.isfinite(draft_probs).all() and torch.isfinite(target_probs).all()):
        raise ValueError('概率分布不能包含 NaN 或 Inf')
    if (draft_probs < 0).any() or (target_probs < 0).any():
        raise ValueError('概率分布不能包含负数')
    expected_draft = torch.ones(K, device=draft_probs.device, dtype=draft_probs.dtype)
    expected_target = torch.ones(K + 1, device=target_probs.device, dtype=target_probs.dtype)
    if not (torch.allclose(draft_probs.sum(-1), expected_draft, atol=1e-5) and torch.allclose(target_probs.sum(-1), expected_target, atol=1e-5)):
        raise ValueError('输入必须是归一化概率分布')
    if any(not isinstance(token_id, int) or not 0 <= token_id < vocab_size for token_id in draft_tokens):
        raise ValueError('draft token id 必须是词表范围内的整数')
    return K, vocab_size

def _accept_probability(target_prob, draft_prob):
    """Return the acceptance probability alpha of the current candidate."""
    # ==========================================
    # TODO 1: Compute the candidate acceptance probability
    # Purpose: handle q=0 and clip p/q to [0, 1].
    # alpha = ???  # Acceptance probability of the current candidate
    # ==========================================
    raise NotImplementedError('TODO 1：请计算接受概率')

def _normalized_residual(target_row, draft_row):
    """Construct the normalized residual distribution used for correction on rejection."""
    # ==========================================
    # TODO 2: Construct the rejection correction distribution
    # Purpose: keep the positive probability mass of target-draft and normalize it.
    # residual = ???  # Unnormalized positive probability difference
    # residual_mass = ???  # Total probability mass of residual
    # ==========================================
    raise NotImplementedError('TODO 2：请构造 residual 分布')

def speculative_decode_step(draft_probs, target_probs, draft_tokens, generator=None):
    """
    Verify K drafts, and generate a correction token on rejection or when all are accepted.
    
    Args:
        draft_probs: Probability distribution of the draft model at K positions, shape [K, vocab_size]
        target_probs: Probability distribution of the target model at K verification positions plus 1 bonus position, shape [K+1, vocab_size]
        draft_tokens: The K token_ids actually proposed by the draft model, shape [K]
        
    Returns:
        dict: Contains the final token sequence, the accepted count, the rejection state, and the checked positions.
    """
    K, vocab_size = _validate_probability_contract(draft_probs, target_probs, draft_tokens)
    accepted_tokens = []
    
    for i in range(K):
        token_id = draft_tokens[i]
        
        if not 0 <= int(token_id) < vocab_size:
            raise ValueError('draft token id 超出词表范围')
        p = target_probs[i, token_id]
        q = draft_probs[i, token_id]
        
        alpha = _accept_probability(p, q)
        random_draw = torch.rand((), generator=generator).item()
        # ==========================================
        # TODO 3: Decide whether the current candidate is accepted
        # Purpose: compare the random sample with the acceptance probability.
        # accepted = ???  # Boolean acceptance state of the current candidate
        # ==========================================
        raise NotImplementedError('TODO 3：请判断当前候选是否接受')
        if accepted:
            accepted_tokens.append(int(token_id))
            continue
        residual = _normalized_residual(target_probs[i], draft_probs[i])
        correction = torch.multinomial(residual, 1, generator=generator).item()
        return {'tokens': accepted_tokens + [correction], 'accepted_count': len(accepted_tokens), 'rejected': True, 'target_positions_checked': i + 1}
    
    # ==========================================
    # TODO 4: Sample the appended token after all candidates are accepted
    # Purpose: sample from the additional K-th row of the target distribution instead of reusing a verification position.
    # bonus = ???  # Integer ID of the appended token
    # ==========================================
    raise NotImplementedError('TODO 4：请采样全部接受后的追加 token')
    return {'tokens': accepted_tokens + [bonus], 'accepted_count': K, 'rejected': False, 'target_positions_checked': K}


```

## Test

The tests respectively verify the input contract, acceptance probability, first rejection, rejection correction, and the all-accepted path.


```python
# Split the tests by mechanism to locate the input contract, acceptance, residual, bonus, and boundary states respectively.
def _build_speculative_fixture():
    draft_tokens = [0, 1, 2]
    draft_probs = torch.zeros(3, 5)
    target_probs = torch.zeros(4, 5)
    draft_probs[0, 0] = 1.0; target_probs[0, 0] = 1.0
    draft_probs[1, 1] = 1.0; target_probs[1, 3] = 1.0
    draft_probs[2, 2] = 1.0; target_probs[2, 2] = 1.0
    target_probs[3, 4] = 1.0
    return draft_tokens, draft_probs, target_probs

def test_probability_contract():
    """Input probabilities, shapes, and token positions should be explicitly rejected when invalid."""
    draft_tokens, draft_probs, target_probs = _build_speculative_fixture()
    invalid = draft_probs.clone()
    invalid[0, 0] = -0.1
    try:
        speculative_decode_step(invalid, target_probs, draft_tokens)
    except ValueError:
        return
    raise AssertionError('负概率应明确被拒绝')

def test_rejection_and_residual():
    """On first rejection, sample from the correction distribution and stop verification for this round."""
    draft_tokens, draft_probs, target_probs = _build_speculative_fixture()
    result = speculative_decode_step(draft_probs, target_probs, draft_tokens)
    assert result['tokens'] == [0, 3]
    assert result['accepted_count'] == 1 and result['rejected']
    assert result['target_positions_checked'] == 2

def test_all_accept_and_bonus():
    """After all candidates are accepted, sample the appended token from the additional target position."""
    _, _, target_probs = _build_speculative_fixture()
    all_accepted = speculative_decode_step(target_probs[:3], target_probs, [0, 3, 2])
    assert all_accepted['tokens'] == [0, 3, 2, 4]
    assert all_accepted['accepted_count'] == 3
    assert not all_accepted['rejected']

def test_zero_q_acceptance():
    """When the draft probability is zero while the target probability is positive, the candidate should be accepted."""
    zero_q_draft = torch.tensor([[0.0, 1.0, 0.0]])
    zero_q_target = torch.tensor([[0.5, 0.5, 0.0], [0.0, 1.0, 0.0]])
    result = speculative_decode_step(zero_q_draft, zero_q_target, [0])
    assert result['accepted_count'] == 1 and not result['rejected']

def test_zero_residual_failure():
    """When the rejection position has no positive correction mass, an error should be raised explicitly."""
    draft = torch.tensor([[1.0, 0.0]])
    target = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    try:
        speculative_decode_step(draft, target, [1])
    except ValueError:
        return
    raise AssertionError('residual 概率质量为 0 时应明确报错')

def test_probability_mass_recovery():
    """The accepted mass plus the positive-residual correction recovers the target distribution."""
    draft = torch.tensor([0.8, 0.2], dtype=torch.float64)
    target = torch.tensor([0.4, 0.6], dtype=torch.float64)
    alpha = torch.tensor([_accept_probability(p, q) for p, q in zip(target, draft)], dtype=torch.float64)
    accepted_mass = draft * alpha
    rejected_mass = 1.0 - accepted_mass.sum()
    recovered = accepted_mass + rejected_mass * _normalized_residual(target, draft)
    torch.testing.assert_close(recovered, target)
    assert not torch.allclose(accepted_mass + rejected_mass * target, target)


def test_speculative_decoding():
    """Run the mechanism tests for single-round speculative decoding together."""
    try:
        torch.manual_seed(42)
        test_probability_contract()
        test_rejection_and_residual()
        test_all_accept_and_bonus()
        test_zero_q_acceptance()
        test_zero_residual_failure()
        test_probability_mass_recovery()
        print("✅ 投机解码机制测试通过：输入契约、接受、拒绝修正和追加 Token 均通过。")
    except NotImplementedError:
        print("请先完成 TODO 代码。")
        raise
    except Exception as error:
        print(f"❌ 投机解码测试失败: {type(error).__name__}: {error}")
        raise

test_speculative_decoding()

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
def _validate_probability_contract(draft_probs, target_probs, draft_tokens):
    """Check whether draft, target, and candidate tokens correspond one-to-one by position."""
    if draft_probs.dim() != 2 or target_probs.dim() != 2:
        raise ValueError('概率张量必须是二维 [K, vocab]')
    K, vocab_size = draft_probs.shape
    if target_probs.shape != (K + 1, vocab_size) or len(draft_tokens) != K:
        raise ValueError('draft/target/token 的长度或词表维度不匹配')
    if not (torch.isfinite(draft_probs).all() and torch.isfinite(target_probs).all()):
        raise ValueError('概率分布不能包含 NaN 或 Inf')
    if (draft_probs < 0).any() or (target_probs < 0).any():
        raise ValueError('概率分布不能包含负数')
    ones_draft = torch.ones(K, device=draft_probs.device, dtype=draft_probs.dtype)
    ones_target = torch.ones(K + 1, device=target_probs.device, dtype=target_probs.dtype)
    if not (torch.allclose(draft_probs.sum(-1), ones_draft, atol=1e-5) and torch.allclose(target_probs.sum(-1), ones_target, atol=1e-5)):
        raise ValueError('输入必须是归一化概率分布')
    if any(not isinstance(token_id, int) or not 0 <= token_id < vocab_size for token_id in draft_tokens):
        raise ValueError('draft token id 必须是词表范围内的整数')
    return K, vocab_size

def _accept_probability(target_prob, draft_prob):
    """Return the acceptance probability alpha of the current candidate."""
    # TODO 1 (acceptance probability): handle q=0 and compute alpha = min(1, p / q).
    p, q = float(target_prob), float(draft_prob)
    if q == 0.0:
        return 1.0 if p > 0.0 else 0.0
    return min(1.0, p / q)

def _normalized_residual(target_row, draft_row):
    """Construct the normalized residual distribution used for correction on rejection."""
    # TODO 2 (rejection correction): keep the positive probability mass of target-draft and normalize it.
    residual = torch.clamp(target_row - draft_row, min=0)
    residual_mass = residual.sum()
    if residual_mass <= 0:
        raise ValueError('residual 概率质量必须大于 0')
    return residual / residual_mass

def speculative_decode_step(draft_probs, target_probs, draft_tokens, generator=None):
    """Complete one speculative decoding step.

    `target_probs[:K]` verifies the draft, and `target_probs[K]` generates the bonus token.
    """
    K, vocab_size = _validate_probability_contract(draft_probs, target_probs, draft_tokens)
    accepted_tokens = []
    
    for i in range(K):
        token_id = draft_tokens[i]
        alpha = _accept_probability(target_probs[i, token_id], draft_probs[i, token_id])
        random_draw = torch.rand((), generator=generator).item()
        # TODO 3 (acceptance decision): compare the random sample with the acceptance probability.
        accepted = random_draw < alpha
        if accepted:
            accepted_tokens.append(int(token_id))
            continue
        residual = _normalized_residual(target_probs[i], draft_probs[i])
        correction = torch.multinomial(residual, 1, generator=generator).item()
        return {'tokens': accepted_tokens + [correction], 'accepted_count': len(accepted_tokens), 'rejected': True, 'target_positions_checked': i + 1}
                
    # TODO 4 (all accepted): sample the appended token from the additional K-th row of the target distribution.
    bonus = torch.multinomial(target_probs[K], 1, generator=generator).item()
    return {'tokens': accepted_tokens + [bonus], 'accepted_count': K, 'rejected': False, 'target_positions_checked': K}


```

### Analysis

#### TODO 1: Compute the acceptance probability

- Use the ratio of target probability to draft probability to describe the candidate's chance of being accepted by the target distribution, and limit the result to within 1. The acceptance probability lies in $[0,1]$; division by zero must not occur when the draft probability is zero.
- The tests cover certain acceptance, ratio acceptance, and zero draft probability.

#### TODO 2: Construct the rejection correction distribution

- Keep only the probability mass by which the target distribution exceeds the draft distribution, then normalize it into the correction distribution. The correction distribution is non-negative and sums to 1; it must fail when no positive probability mass exists.
- The tests check the correction distribution values, the normalization result, and the zero-mass error; the two-token probability ledger also adds the accepted mass and the rejection correction mass, and checks that the result recovers the target distribution.

#### TODO 3: Maintain the consecutive accepted prefix

- When the random sample is below the acceptance probability, commit the current candidate; otherwise perform rejection correction at that position. The first rejection immediately closes the suffix, and subsequent candidates cannot re-enter this round's output.
- The tests cover certain acceptance, first rejection, checked positions, and accepted count.

#### TODO 4: Append a Token after all candidates are accepted

- After the entire candidate block passes, continue sampling one Token from the additional target position. The appended Token must not reuse the verification distribution of the last candidate position.
- The tests cover the all-accepted path and the final output length.

## Step 5: GPU mechanism experiment — comparing a real draft model with the target model

| Learning question | Confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Can draft–verify reduce target model calls while preserving output semantics | Acceptance probability, rejection correction, and the appended Token | Use the real target/draft models to compare outputs, target forward counts, Median/P95, peak memory, and net gain; the results feed into the backend re-measurement in 68 |

### 5.1 Environment and fixed workload

Uses the `INF-CUDA-MECHANISM` Profile; the first run needs to download the target model and draft model, and does not require an external dataset. For environment creation and pre-check, see [Inference Optimization Experiment Quickstart](../topic_discussion/inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart). The CPU problem area verifies only the probability mechanism; the real experiment must complete Draft–Verify and compare against target-only generation, and must not substitute a probability fixture for backend evidence.

| Configuration layer | Fixed convention in this section | Modification rule |
| --- | --- | --- |
| Model | Qwen2.5 3B target model + 0.5B draft model | Register separately from historical 1.5B/0.5B results |
| Workload | Three fixed prompts, greedy generation of 64 Tokens; each path is warmed up 3 times and formally repeated 10 times | Increment the workload version when changing prompts, length, or measurement protocol |
| Control | Target model only → fixed 5-Token draft budget | Both paths share inputs, data type, warmup, and repeat count |
| Results | Output consistency, forward count, advancement per target call, Median/P95, TPOT, peak memory, and failure state | Register per-candidate acceptance rate only when the backend exposes it directly |


```python
RUN_MODE = 'dry_run'  # Default dry_run; change to real_gpu for re-measurement.
RUN_LABEL = 'dry_run'  # Default does not overwrite registered results; formal re-measurement must use a unique label.
PROFILE_ID = 'INF-CUDA-MECHANISM'  # Default single-GPU inference mechanism environment.
SEMANTIC_ID = 'INF-SPECULATIVE-DECODING'  # Stable mechanism identity.
WORKLOAD_ID = 'inf-classic-draft-verify'  # Stable workload identity.
WORKLOAD_VERSION = 'v6'  # v6 warms up baseline and candidate separately and records BF16 ULP diagnostics.
TARGET_MODEL_ID = 'Qwen/Qwen2.5-3B-Instruct'  # Default 3B target model, widening the target/assistant cost difference.
TARGET_MODEL_REVISION = 'main'  # 5.2 resolves the actual commit automatically.
ASSISTANT_MODEL_ID = 'Qwen/Qwen2.5-0.5B-Instruct'  # Default draft model.
ASSISTANT_MODEL_REVISION = 'main'  # 5.2 resolves the actual commit automatically.
MODEL_DTYPE = 'bfloat16'  # Default BF16; used to re-measure numerical drift on the FP16 batched verification path.
PROMPTS = ('请解释 KV Cache 的增长原因。', 'Write a Python binary search.', 'Diagnose high TPOT in an LLM service.')
MAX_NEW_TOKENS = 64  # Default maximum of 64 tokens generated per prompt.
ASSISTANT_TOKENS = 5  # Default maximum of 5 candidates proposed per round.
WARMUP_STEPS = 3  # Default warms up each path independently 3 times, excluded from statistics.
REPEAT_STEPS = 10  # Default repeats 10 times and computes Median/P95.
SEED = 42  # Default random seed; greedy generation still keeps the record.
OUTPUT_RELATIVE_PATH = f'benchmarks/results/inf_speculative_decoding_{RUN_LABEL}.json'

```

### 5.2 Execute and save the JSON

The execution cell consumes only the 5.1 configuration, testing target-only first, then the real assistant path with a fixed budget. Transformers does not expose per-candidate acceptance logs, so this experiment does not infer the acceptance rate from the forward count.


```python
import importlib
from tools.project_runtime import resolve_project_root
import tools.speculative_mechanism_runtime as speculative_runtime

speculative_runtime = importlib.reload(speculative_runtime)  # Ensure the Notebook uses the latest runtime in the repository.
RESULT_PATH = resolve_project_root() / OUTPUT_RELATIVE_PATH
GPU_REPORT = speculative_runtime.run_transformers_assisted_benchmark(
    semantic_id=SEMANTIC_ID, profile_id=PROFILE_ID, run_mode=RUN_MODE, run_label=RUN_LABEL,
    workload_id=WORKLOAD_ID, workload_version=WORKLOAD_VERSION,
    target_model_id=TARGET_MODEL_ID, target_revision=TARGET_MODEL_REVISION,
    assistant_model_id=ASSISTANT_MODEL_ID, assistant_revision=ASSISTANT_MODEL_REVISION,
    dtype_name=MODEL_DTYPE, prompts=PROMPTS, max_new_tokens=MAX_NEW_TOKENS,
    assistant_tokens=ASSISTANT_TOKENS, warmup_steps=WARMUP_STEPS,
    repeat_steps=REPEAT_STEPS, seed=SEED, output_path=RESULT_PATH,
)
GPU_REPORT

```

### 5.3 Read the results

Read only the JSON saved in 5.2; first check failures, model commits, baseline/candidate stability, the first divergent token per prompt, the target top-1/top-2 margin and its BF16 ULP multiple, and then compare target forward counts, Median/P95, and memory.


```python
from tools.speculative_mechanism_runtime import read_mechanism_result

from tools.project_runtime import resolve_project_root

report = read_mechanism_result(resolve_project_root() / OUTPUT_RELATIVE_PATH)
summary = {key: report.get(key) for key in ('semantic_id', 'framework', 'hardware', 'workload', 'failure', 'evidence_level', 'decision')}
summary, report.get('baseline'), report.get('candidates', [])

```

### 5.4 Interpret the results and make a decision

`rtx5070ti_qwen3b_05b_v2` stably reproduces the gain after each of the two paths is warmed up 3 times and formally repeated 10 times: Median drops from 4661.6 ms to 3634.8 ms and P95 drops from 4742.8 ms to 3699.8 ms, about a 1.28× speedup; target model forward count drops from 192 to 64, and peak memory rises from 5.87 GiB to 6.81 GiB. Two of the three prompts agree token by token; the third still diverges stably at the 4th generated token, with a target top-1/top-2 margin of 0.125, equal to one BF16 ULP. This result passes the mechanism and performance evidence gates, but does not pass the strict token-by-token reproduction gate.

| Observation item | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run and convention | `failure`, model commit, workload | v2 succeeds; model commit matches v1 | baseline/candidate are warmed up separately; 10 results are stable |
| Correctness | stability, output hashes, first mismatch, margin in ULPs | Two agree; one diverges at 1 BF16 ULP | Keep the strict reproduction failure and mark the near-tie numerical boundary |
| Advancement mechanism | target/assistant calls, tokens per target call | Target forwards 192 → 64; each target forward advances 3 tokens | Do not equate this field with the per-candidate acceptance rate |
| Performance and resources | Median/P95, peak memory, latency ratio | Median/P95 both decrease by about 22.0%; memory increases by about 0.94 GiB | The 3B/0.5B cost difference has formed a stable net gain |
| Decision | `evidence_level`, `decision` | `tune_numeric_equivalence` | Accept the mechanism evidence; keep strict reproduction and real-backend admission as separate judgments |

## Related Reading

Next, compare how candidate length affects verification cost, or learn about the model's built-in multi-token candidates.

- [Speculative Sampling original paper](https://arxiv.org/abs/2302.01318)
- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [Transformers Assisted Generation documentation](https://huggingface.co/docs/transformers/main/en/generation_strategies#speculative-decoding)
- [Part 02 · 35 Native Multi-Token Prediction](./35_Multi_Token_Decoding.md)
- [Part 02 · INF-PROPOSAL Dynamic Candidates and Verification Budget](./INF-PROPOSAL_Dynamic_Proposal_and_Verification_Budget.md)
