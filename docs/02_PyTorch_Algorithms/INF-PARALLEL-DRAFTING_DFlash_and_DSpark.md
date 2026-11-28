# INF-PARALLEL-DRAFTING. DFlash and DSpark | Parallel Drafting and Confidence Scheduling

**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `inference optimization`, `speculative decoding`, `DFlash`, `DSpark`

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/INF-PARALLEL-DRAFTING_DFlash_and_DSpark.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Autoregressive drafters generate candidates one by one; the longer the draft length, the higher the serial overhead. DFlash proposes a group of candidates at the same time; DSpark then uses a lightweight sequential correction to restore local dependencies, and uses per-position confidence to control the candidate length sent to the target model. This section focuses on how candidates are formed, how dependencies are restored, and how low-confidence candidates trigger a fallback to ordinary decoding.

## Prerequisite Reading

- [Part 02 · 23 Speculative Decoding](./23_Speculative_Decoding.md)

### Step 1: From serial drafting to block-parallel drafting

What DFlash changes is the dependency structure of candidate generation: autoregressive drafting must wait for the previous position, whereas block-parallel drafting provides the base scores of multiple positions at once from the same forward pass. It shortens the drafting path, but the later positions lack real predecessor conditions, so candidate quality may decay toward later positions.

| Draft path | Position dependency | Single-round output | Main cost |
| --- | --- | --- | --- |
| Autoregressive drafting | The next position waits for the previous candidate | Sequential candidates | Draft latency grows with length |
| DFlash | Multiple positions are formed in parallel | Candidate block | Later candidates may deviate |
| DSpark | A lightweight sequential correction is added after the parallel backbone | Candidate block and confidence | Added correction and calibration cost |

![Differences in candidate generation between DFlash and DSpark](../public/02_PyTorch_Algorithms/inf_parallel_drafting_overview.svg)

### Step 2: Restore local dependencies with a low-rank Markov mechanism

DSpark keeps the base scores produced by the parallel backbone, then uses the low-dimensional state corresponding to the previous candidate to correct the current position. The preceding Token is first mapped to a state vector of rank $r$, then projected to obtain a vocabulary bias; when $r$ is much smaller than the vocabulary size, the state and compute scale of the sequential correction are lower than re-running the full draft model.

| Object | Representation | Role |
| --- | --- | --- |
| Parallel backbone | Base vocabulary scores at each position | Forms the base distribution of the entire candidate block in one pass |
| Predecessor state | $e(x_{i-1}) \in \mathbb{R}^{r}$ | Compresses the local condition carried by the previous candidate |
| Low-rank projection | $b_i=e(x_{i-1})P$, $P\in\mathbb{R}^{r\times V}$ | Restores the local condition as a vocabulary bias |
| Corrected score | Base score $+b_i$ | Sequentially updates the current position and affects the next position |

### Step 3: Control the verification budget with confidence

Per-position confidence determines the consecutive candidate prefix sent to the target model in this round. The budget grows from left to right and stops as soon as a position below the threshold is encountered; if the first position is also untrustworthy, the budget should be zero and fall back to ordinary Decode. The target model is still responsible for accepting or rejecting; draft confidence cannot replace verification.

| State | Budget result | Follow-up action |
| --- | --- | --- |
| First position below the threshold | $k=0$ | Submit no draft candidates and run ordinary Decode |
| The first $k$ positions pass consecutively | $0<k<K$ | Verify only the consecutive prefix of length $k$ |
| All positions pass | $k=K$ | Verify the full candidate block |

![Division of labor between the DSpark confidence budget and target verification](../public/02_PyTorch_Algorithms/inf_parallel_drafting_budget.svg)

### Step 4: Implement parallel candidates, low-rank correction, and a consecutive budget

| TODO / function | Mechanism completed by the learner | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `dflash_parallel_candidates` | Form a parallel candidate block from the base scores at each position | Each position selects independently and does not read neighboring position candidates | Candidate result, position independence, empty block, and dimension mismatch |
| TODO 2 · `project_markov_bias` | Project the low-dimensional state of the preceding Token into a vocabulary bias | Projection dimensions match; an unknown predecessor returns a zero bias | Numerical projection, unknown predecessor, rank and vocabulary dimension errors |
| TODO 3 · `choose_confident_prefix` | Choose the consecutive high-confidence candidate prefix | Stop immediately at the first low-confidence position; allow a zero budget; do not exceed the limit | Mid-way stop, first-position failure, empty sequence, budget truncation, and invalid input |


```python
from typing import Dict, List, Sequence

```


```python
def _validate_block_logits(block_logits: Sequence[Sequence[float]]) -> int:
    """Validate the number of positions and the vocabulary dimension, and return the vocabulary size."""
    if not block_logits or not block_logits[0]:
        raise ValueError("候选块分数不能为空")
    vocab_size = len(block_logits[0])
    if any(len(row) != vocab_size for row in block_logits):
        raise ValueError("所有位置必须共享词表维度")
    return vocab_size


def dflash_parallel_candidates(block_logits: Sequence[Sequence[float]]) -> List[int]:
    """Independently select the highest-scoring Token for each position in the candidate block."""
    vocab_size = _validate_block_logits(block_logits)
    # ==========================================
    # TODO 1: Form a parallel candidate block whose positions are independent of each other.
    # ==========================================
    # candidates = ???  # The highest-scoring Token selected independently at each position; the list length equals the number of positions.
    return candidates


def project_markov_bias(
    previous_token: int,
    markov_embeddings: Dict[int, Sequence[float]],
    markov_projection: Sequence[Sequence[float]],
    vocab_size: int,
) -> List[float]:
    """Project the low-dimensional state of the preceding Token into a vocabulary bias."""
    if vocab_size <= 0 or not markov_projection:
        raise ValueError("词表大小和 Markov 投影不能为空")
    rank = len(markov_projection)
    if any(len(row) != vocab_size for row in markov_projection):
        raise ValueError("Markov 投影的每一行必须匹配词表维度")
    latent = markov_embeddings.get(previous_token)
    if latent is None:
        return [0.0] * vocab_size
    if len(latent) != rank:
        raise ValueError("前驱状态维度必须匹配 Markov 秩")
    # ==========================================
    # TODO 2: Perform the projection from the low-rank state to the vocabulary bias.
    # ==========================================
    # bias = ???  # Length vocab_size; item v is the inner product of the rank components with column v of the projection.
    return bias


def dspark_markov_candidates(
    block_logits: Sequence[Sequence[float]],
    anchor_token: int,
    markov_embeddings: Dict[int, Sequence[float]],
    markov_projection: Sequence[Sequence[float]],
) -> List[int]:
    """Use the low-rank Markov bias in candidate order to correct the parallel backbone scores."""
    vocab_size = _validate_block_logits(block_logits)
    previous = anchor_token
    candidates: List[int] = []
    for row in block_logits:
        bias = project_markov_bias(previous, markov_embeddings, markov_projection, vocab_size)
        corrected = [float(score) + delta for score, delta in zip(row, bias)]
        previous = max(range(vocab_size), key=lambda token: corrected[token])
        candidates.append(previous)
    return candidates


def choose_confident_prefix(
    confidences: Sequence[float],
    threshold: float,
    max_tokens: int = 8,
) -> int:
    """Return the length of the consecutive candidate prefix worth handing to the target model for verification."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("置信度阈值必须位于 [0, 1]")
    if max_tokens < 1:
        raise ValueError("最大预算必须大于零")
    prefix_length = 0
    for confidence in confidences[:max_tokens]:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("每个置信度必须位于 [0, 1]")
        # ==========================================
        # TODO 3: Stop the consecutive prefix at the first low-confidence position.
        # ==========================================
        # should_stop = ???  # True when the current confidence is insufficient to enter the verification prefix.
        if should_stop:
            break
        prefix_length += 1
    return prefix_length


def build_draft_record(mode, candidates, confidences, threshold, max_tokens=8):
    """Organize the candidate block and the verification budget into a unified record."""
    if mode not in {"dflash", "dspark"}:
        raise ValueError("mode 必须是 dflash 或 dspark")
    if not candidates or len(candidates) != len(confidences):
        raise ValueError("候选与置信度必须非空且等长")
    budget = choose_confident_prefix(confidences, threshold, max_tokens=max_tokens)
    return {
        "mode": mode,
        "block_tokens": list(candidates),
        "verify_tokens": list(candidates[:budget]),
        "proposed": len(candidates),
        "verify_budget": budget,
        "fallback_to_decode": budget == 0,
    }

```

### Tests

The tests separately pin down position independence, low-rank projection, and zero-budget fallback, avoiding checking only one normal example.


```python
def test_dflash_parallel_candidates():
    """Parallel candidates should be selected position by position; changing one row must not affect other positions."""
    logits = [[0.1, 0.8, 0.1], [0.6, 0.2, 0.2], [0.1, 0.2, 0.7]]
    assert dflash_parallel_candidates(logits) == [1, 0, 2]
    changed = [logits[0], [0.1, 0.2, 0.9], logits[2]]
    assert dflash_parallel_candidates(changed) == [1, 2, 2]
    for invalid in ([], [[0.1, 0.9], [0.3]]):
        try:
            dflash_parallel_candidates(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("空块或词表维度失配时应失败")


def test_project_markov_bias():
    """The low-rank state should be restored into a vocabulary bias according to the projection columns."""
    embeddings = {7: [2.0, -1.0]}
    projection = [[0.5, 0.0, 1.0], [1.0, -1.0, 0.5]]
    assert project_markov_bias(7, embeddings, projection, 3) == [0.0, 1.0, 1.5]
    assert project_markov_bias(9, embeddings, projection, 3) == [0.0, 0.0, 0.0]
    try:
        project_markov_bias(7, {7: [1.0]}, projection, 3)
    except ValueError:
        pass
    else:
        raise AssertionError("前驱状态与 Markov 秩不匹配时应失败")


def test_dspark_markov_candidates():
    """The previous candidate should change the correction direction of the next position through the low-rank state."""
    logits = [[0.4, 0.6], [0.7, 0.3], [0.6, 0.4]]
    embeddings = {9: [1.0], 0: [-1.0], 1: [1.0]}
    projection = [[0.5, -0.5]]
    assert dspark_markov_candidates(logits, 9, embeddings, projection) == [0, 1, 0]


def test_choose_confident_prefix():
    """The consecutive budget should support mid-way stopping, a zero budget, an empty sequence, and upper-limit truncation."""
    assert choose_confident_prefix([0.9, 0.8, 0.3, 0.95], 0.5, 4) == 2
    assert choose_confident_prefix([0.1, 0.9], 0.5, 4) == 0
    assert choose_confident_prefix([], 0.5, 4) == 0
    assert choose_confident_prefix([0.9] * 10, 0.5, 4) == 4
    for args in (([1.1], 0.5, 4), ([0.9], -0.1, 4), ([0.9], 0.5, 0)):
        try:
            choose_confident_prefix(*args)
        except ValueError:
            pass
        else:
            raise AssertionError("非法置信度、阈值或预算上限应失败")


def test_unified_draft_record():
    """A zero-budget record must not submit candidates to the target model and should explicitly trigger a fallback."""
    record = build_draft_record("dspark", [4, 5], [0.2, 0.9], 0.5, 2)
    assert record["verify_tokens"] == []
    assert record["verify_budget"] == 0
    assert record["fallback_to_decode"] is True
    try:
        build_draft_record("unknown", [1], [0.9], 0.5)
    except ValueError:
        pass
    else:
        raise AssertionError("未知草稿模式应失败")


test_dflash_parallel_candidates()
test_project_markov_bias()
test_dspark_markov_candidates()
test_choose_confident_prefix()
test_unified_draft_record()
print("✅ 并行草稿、低秩修正与连续预算测试通过")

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
def _validate_block_logits(block_logits: Sequence[Sequence[float]]) -> int:
    """Validate the number of positions and the vocabulary dimension, and return the vocabulary size."""
    if not block_logits or not block_logits[0]:
        raise ValueError("候选块分数不能为空")
    vocab_size = len(block_logits[0])
    if any(len(row) != vocab_size for row in block_logits):
        raise ValueError("所有位置必须共享词表维度")
    return vocab_size


# ==========================================
# TODO 1: Form a parallel candidate block whose positions are independent of each other.
# ==========================================
def dflash_parallel_candidates(block_logits: Sequence[Sequence[float]]) -> List[int]:
    """Independently select the highest-scoring Token for each position in the candidate block."""
    vocab_size = _validate_block_logits(block_logits)
    candidates = [max(range(vocab_size), key=lambda token: row[token]) for row in block_logits]
    return candidates


# ==========================================
# TODO 2: Perform the projection from the low-rank state to the vocabulary bias.
# ==========================================
def project_markov_bias(
    previous_token: int,
    markov_embeddings: Dict[int, Sequence[float]],
    markov_projection: Sequence[Sequence[float]],
    vocab_size: int,
) -> List[float]:
    """Project the low-dimensional state of the preceding Token into a vocabulary bias."""
    if vocab_size <= 0 or not markov_projection:
        raise ValueError("词表大小和 Markov 投影不能为空")
    rank = len(markov_projection)
    if any(len(row) != vocab_size for row in markov_projection):
        raise ValueError("Markov 投影的每一行必须匹配词表维度")
    latent = markov_embeddings.get(previous_token)
    if latent is None:
        return [0.0] * vocab_size
    if len(latent) != rank:
        raise ValueError("前驱状态维度必须匹配 Markov 秩")
    bias = [
        sum(float(latent[index]) * float(markov_projection[index][token]) for index in range(rank))
        for token in range(vocab_size)
    ]
    return bias


def dspark_markov_candidates(
    block_logits: Sequence[Sequence[float]],
    anchor_token: int,
    markov_embeddings: Dict[int, Sequence[float]],
    markov_projection: Sequence[Sequence[float]],
) -> List[int]:
    """Use the low-rank Markov bias in candidate order to correct the parallel backbone scores."""
    vocab_size = _validate_block_logits(block_logits)
    previous = anchor_token
    candidates: List[int] = []
    for row in block_logits:
        bias = project_markov_bias(previous, markov_embeddings, markov_projection, vocab_size)
        corrected = [float(score) + delta for score, delta in zip(row, bias)]
        previous = max(range(vocab_size), key=lambda token: corrected[token])
        candidates.append(previous)
    return candidates


# ==========================================
# TODO 3: Stop the consecutive prefix at the first low-confidence position.
# ==========================================
def choose_confident_prefix(
    confidences: Sequence[float],
    threshold: float,
    max_tokens: int = 8,
) -> int:
    """Return the length of the consecutive candidate prefix worth handing to the target model for verification."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("置信度阈值必须位于 [0, 1]")
    if max_tokens < 1:
        raise ValueError("最大预算必须大于零")
    prefix_length = 0
    for confidence in confidences[:max_tokens]:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("每个置信度必须位于 [0, 1]")
        should_stop = confidence < threshold
        if should_stop:
            break
        prefix_length += 1
    return prefix_length


def build_draft_record(mode, candidates, confidences, threshold, max_tokens=8):
    """Organize the candidate block and the verification budget into a unified record."""
    if mode not in {"dflash", "dspark"}:
        raise ValueError("mode 必须是 dflash 或 dspark")
    if not candidates or len(candidates) != len(confidences):
        raise ValueError("候选与置信度必须非空且等长")
    budget = choose_confident_prefix(confidences, threshold, max_tokens=max_tokens)
    return {
        "mode": mode,
        "block_tokens": list(candidates),
        "verify_tokens": list(candidates[:budget]),
        "proposed": len(candidates),
        "verify_budget": budget,
        "fallback_to_decode": budget == 0,
    }

```

### Analysis

#### TODO 1: Form the parallel candidate block

- **Mechanism:** Each position reads only its own base scores, so a single forward pass can directly form the entire candidate block.
- **Invariant:** Changing the score at one position can only change the candidate at that position and cannot propagate to other positions.
- **Test evidence:** The test changes the middle position and the remaining candidates stay unchanged; an empty block and inconsistent vocabulary dimensions must fail.

#### TODO 2: Project the low-rank Markov state

- **Mechanism:** The preceding Token first obtains a low-dimensional state, which is then multiplied by the projection matrix to produce the vocabulary bias needed to correct the current position.
- **Invariant:** The state length must equal the Markov rank, and each row of the projection must cover the full vocabulary; an unknown predecessor should not introduce an arbitrary bias.
- **Test evidence:** The test checks the projection values, the zero-bias fallback, and the rank-mismatch error, and verifies that the preceding candidate changes the direction of the subsequent correction.

#### TODO 3: Choose the consecutive confidence prefix

- **Mechanism:** The verification budget contains only candidates that pass the threshold consecutively starting from the first position; the first low-confidence position truncates the entire suffix.
- **Invariant:** The budget may be zero and must not exceed the number of candidates or the configured limit; a zero budget must fall back to ordinary Decode.
- **Test evidence:** The test covers mid-way stopping, first-position failure, an empty sequence, budget truncation, invalid input, and zero-candidate submission in the unified record.

## Related Reading

- [Part 02 · 35 Native Multi-Token Prediction](./35_Multi_Token_Decoding.md)
- [Part 02 · INF-PROPOSAL Dynamic Candidate Budget](./INF-PROPOSAL_Dynamic_Proposal_Budget.md)
- [DFlash paper](https://arxiv.org/abs/2602.06036)
- [DSpark paper](https://arxiv.org/abs/2607.05147)
- [vLLM Speculators: DSpark](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dspark/)
- [Inference Optimization Experiment Asset Table](../topic_discussion/inference_optimization/experiment_assets.md)
