# 21. Decoding Strategies | Decoding Strategies｜解码策略

**Difficulty:** Medium | **Environment:** [CPU-first](#runtime-environment) | **Tags:** `inference optimization`, `decoding`, `sampling` | **Audience:** learners who understand probability and tensor operations

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/21_Decoding_Strategies.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

At each generation position, the model produces unnormalized scores (logits) for every token in the vocabulary. The decoding strategy determines how to change the distribution, restrict the candidate set, and choose the next token from it, trading off determinism against diversity.

This section first establishes a greedy decoding baseline, then compares the effects of temperature, Top-K, and Top-p on the distribution and the candidate set.

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [BASE-CPU](../guide.md#base-cpu) and runs the CPU problems and tests on this page.

## Prerequisite Reading

First review how the attention module produces the representation of the current position and how the model maps the representation to vocabulary logits; then observe how different decoding rules change the candidate set and the sampling result.
- [04. Attention MHA GQA](./04_Attention_MHA_GQA.md)

---

## Step 1: From vocabulary scores to the next Token

Greedy decoding always selects the highest-scoring Token, so the result is deterministic; sampling decoding instead draws the result from the normalized probabilities. Temperature and candidate truncation sit before selection; they process the scores in this round and do not directly rewrite the model weights or the existing KV Cache; the selected token enters the next round's context and therefore affects the subsequent state. A positive temperature $T$ turns a score $z$ into $z/T$, which then passes through Softmax to produce probabilities.

| Path | Main processing | Output and observation focus |
| --- | --- | --- |
| Raw vocabulary scores | Describe the relative preference for each Token | Ordering and distribution shape |
| Greedy decoding | Select the highest-scoring Token | Deterministic result, usable as a baseline |
| Sampling decoding | Sample from the normalized probabilities | The result is random |
| Top-K / Top-p | Shrink the candidate set before sampling | Change in candidate count or cumulative probability mass |

![Decoding strategy pipeline](../public/02_PyTorch_Algorithms/21_decoding_pipeline.svg)
## Step 2: How the candidate-processing order changes the distribution

This section uses the order "temperature scaling → Top-K → Top-p → probability normalization → selection". Temperature changes the sharpness of the distribution but preserves the ordering; Top-K fixes the ranking range; Top-p determines the candidate boundary from the cumulative probability mass. A very low temperature is still not equivalent to greedy decoding, because the sampling path may still select a non-highest-scoring Token.

| Stage | Input | Output or effect | Observation focus |
| --- | --- | --- | --- |
| Temperature scaling | Raw vocabulary scores, temperature $T$ | Scaled scores | Ordering unchanged, sharpness changes |
| Top-K | Scaled scores, $K$ | The top-K candidates | Tied boundaries may keep more candidates |
| Top-p | Candidate distribution, $p$ | The smallest set covering the cumulative probability threshold | The boundary Token that first reaches the threshold must be kept |
| Selection | Final candidate distribution | One next Token | Greedy takes the maximum, sampling draws by probability |

## Step 3: How Top-p determines the candidate boundary

Top-p first accumulates probabilities from high to low and keeps the boundary Token at which the cumulative mass first reaches or exceeds the threshold. If the sorted probabilities are `[0.5, 0.3, 0.1, 0.05, 0.05]`, then at $p=0.85$ the first three Tokens form the minimal candidate set. If the cumulative probability equals the threshold exactly, expansion should also stop at that position rather than keeping one more token. Once the candidate set is fixed, the probabilities inside it are renormalized.

| Processing stage | Mechanism | Example checkpoint |
| --- | --- | --- |
| Probability sorting | Establish the high-to-low accumulation order | Original vocabulary positions do not take part in boundary decisions yet |
| Cumulative probability | Find the position that first reaches the threshold | $0.5, 0.8, 0.9$ crosses $0.85$ at the third item |
| Boundary retention | Include the Token that first reaches the threshold in the set | The third Token must not be deleted by mistake |
| Renormalization | Restore the total probability to 1 within the retained set | Excluded Tokens no longer take part in sampling |

![Top-p boundary retention illustration](../public/02_PyTorch_Algorithms/21_top_p_boundary.svg)
## Step 4: Implement candidate filtering and verify the decoding flow

Given vocabulary scores, this problem asks you to complete temperature scaling and the two kinds of candidate filtering; the selection step and the token-by-token append loop are provided by the skeleton. The loop ends after a fixed number of new tokens and does not include EOS (end-of-sequence token) handling; a complete request also needs to record the stop reason. The tests check boundary candidates, batch dimensions, invalid parameters, and selection results under a fixed seed.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `apply_temperature` | Validate the temperature and scale the vocabulary scores | Preserve ordering, shape, data type, and device | Normal scaling, unchanged ordering, and invalid temperature |
| TODO 2 · `apply_top_k` | Filter candidates by the K-th largest value | Keep tied candidates together and mask the remaining positions | Ordinary candidates, tied boundaries, and batch input |
| TODO 3 · `apply_top_p` | Keep the cumulative-probability boundary and restore vocabulary order | The Token that first reaches the threshold must not be deleted | Boundary set, invalid threshold, and batch input |


```python
import torch
import torch.nn.functional as F
```


```python
def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale the vocabulary scores before probability normalization."""
    # ==========================================
    # TODO 1: Validate the temperature and scale the vocabulary scores.
    # ==========================================
    # temperature_is_valid = ???  # True when temperature is a finite positive number.
    # scaled_logits = ???  # Scaled result that keeps the shape, data type, device, and ordering.
    raise NotImplementedError("TODO 1：请校验温度并缩放")
    if not temperature_is_valid:
        raise ValueError("temperature 必须是有限正数")
    return scaled_logits


def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Filter the vocabulary scores by the K-th largest value, keeping tied boundaries together."""
    if top_k is None:
        return logits
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
        raise ValueError("top_k 必须为非负整数")
    if top_k == 0 or top_k >= logits.size(-1):
        return logits
    # ==========================================
    # TODO 2: Form the candidate mask from the K-th largest value.
    # ==========================================
    # kth_values = ???  # K-th largest threshold for each sample, keeping the last dimension.
    # filtered_logits = ???  # Positions below the threshold are set to negative infinity.
    raise NotImplementedError("TODO 2：请实现 Top-K 过滤")
    return filtered_logits


def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Keep the minimal candidate set at which the cumulative probability first reaches the threshold."""
    if top_p is None or top_p == 1.0:
        return logits
    if not 0.0 < top_p < 1.0:
        raise ValueError("top_p 必须满足 0 < top_p <= 1")
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    remove_mask = cumulative_probs >= top_p
    # ==========================================
    # TODO 3: Keep the boundary Token and restore the original vocabulary order.
    # ==========================================
    # shifted_mask = ???  # Boundary-retention mask after shifting remove_mask right by one.
    # restored_logits = ???  # Result restored to the original vocabulary order after masking the candidates.
    raise NotImplementedError("TODO 3：请实现 Top-p 边界过滤")
    remove_mask[..., 1:] = shifted_mask
    remove_mask[..., 0] = False
    sorted_logits[remove_mask] = float("-inf")
    return restored_logits


def decode_next_token(logits, temperature=0.7, top_k=50, top_p=0.9, do_sample=True, generator=None):
    """Apply the candidate strategies and select one Token."""
    if logits.dim() == 1:
        logits = logits.unsqueeze(0)
    elif logits.dim() != 2:
        raise ValueError("logits 必须是 [vocab] 或 [batch, vocab]")
    logits = apply_temperature(logits, temperature)
    logits = apply_top_k(logits, top_k)
    logits = apply_top_p(logits, top_p)
    probabilities = F.softmax(logits, dim=-1)
    if not do_sample:
        return torch.argmax(logits, dim=-1, keepdim=True)
    return torch.multinomial(probabilities, num_samples=1, generator=generator)


def autoregressive_decode(prompt_ids, logits_fn, max_new_tokens, **decode_kwargs):
    """Call the vocabulary score function Token by Token and append the results."""
    tokens = prompt_ids.clone()
    for _ in range(max_new_tokens):
        step_logits = logits_fn(tokens)
        if step_logits.dim() == 3:
            step_logits = step_logits[:, -1, :]
        next_token = decode_next_token(step_logits, **decode_kwargs)
        tokens = torch.cat([tokens, next_token], dim=-1)
    return tokens

```

## Test

The tests verify the temperature, Top-K, Top-p, the selection path, and the batch-input contract separately.


```python
def _fixture_logits():
    """Return fixed vocabulary scores with an explicit ordering relationship."""
    return torch.tensor([[0.1, 2.3, 0.4, 1.2, -0.5, 4.0, 3.1, 0.0, 1.1, -1.0]])


def test_temperature_contract():
    """Verify that temperature scaling preserves ordering, shape, and data type, and rejects invalid temperatures."""
    logits = _fixture_logits()
    scaled = apply_temperature(logits, 0.5)
    assert torch.allclose(scaled[0, 5] - scaled[0, 6], (logits[0, 5] - logits[0, 6]) * 2)
    assert scaled.shape == logits.shape and scaled.dtype == logits.dtype
    assert torch.equal(torch.argsort(logits), torch.argsort(scaled))
    try:
        apply_temperature(logits, 0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("非法 temperature 应失败")


def test_top_k_filtering():
    """Verify the Top-K threshold, tied boundaries, and tensor attributes."""
    logits = _fixture_logits().to(dtype=torch.float64)
    filtered = apply_top_k(logits, 3)
    assert torch.isfinite(filtered).sum().item() == 3
    assert filtered.shape == logits.shape and filtered.dtype == logits.dtype and filtered.device == logits.device
    tied = torch.tensor([[2.0, 2.0, 2.0, 1.0]])
    assert torch.isfinite(apply_top_k(tied, 2)).sum().item() == 3


def test_top_p_boundary():
    """Verify that Top-p keeps the boundary Token that first crosses the threshold."""
    logits = _fixture_logits().to(dtype=torch.float64)
    filtered = apply_top_p(logits, 0.8)
    assert torch.isfinite(filtered).sum().item() == 3
    assert torch.equal(filtered[0, [5, 6, 1]], logits[0, [5, 6, 1]])
    exact_logits = torch.log(torch.tensor([[0.5, 0.25, 0.125, 0.125]], dtype=torch.float64))
    exact_filtered = apply_top_p(exact_logits, 0.75)
    assert torch.equal(torch.isfinite(exact_filtered), torch.tensor([[True, True, False, False]]))
    for invalid_p in (0.0, 1.1):
        try:
            apply_top_p(logits, invalid_p)
        except ValueError:
            continue
        raise AssertionError("非法 top_p 应失败")


def test_selection_and_autoregressive_loop():
    """Verify greedy selection, reproducible sampling, and Token-by-Token state advancement."""
    logits = _fixture_logits()
    assert decode_next_token(logits, 1.0, 0, 1.0, do_sample=False).item() == 5
    g1, g2 = torch.Generator().manual_seed(7), torch.Generator().manual_seed(7)
    assert torch.equal(decode_next_token(logits, generator=g1), decode_next_token(logits, generator=g2))
    prompt = torch.tensor([[1, 2]])

    def fake_logits(tokens):
        result = torch.zeros(tokens.size(0), tokens.size(1), 10)
        result[..., 3] = 2.0
        return result

    generated = autoregressive_decode(prompt, fake_logits, 3, temperature=1.0, top_k=0, top_p=1.0, do_sample=False)
    assert generated.shape == (1, 5) and torch.equal(generated[0, -3:], torch.tensor([3, 3, 3]))


def test_batch_and_input_contract():
    """Verify that batch input is processed along the vocabulary dimension and keeps the batch dimension."""
    logits = _fixture_logits().repeat(2, 1)
    assert apply_top_k(logits, 3).shape == logits.shape
    assert apply_top_p(logits, 0.8).shape == logits.shape
    assert decode_next_token(logits[0], 1.0, 0, 1.0, do_sample=False).shape == (1, 1)


test_temperature_contract()
test_top_k_filtering()
test_top_p_boundary()
test_selection_and_autoregressive_loop()
test_batch_and_input_contract()
print("✅ 解码策略测试通过")

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code yourself and get the tests passing first.<br>
> If you get stuck, then scroll down to view the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Analysis

### Code


```python
# ==========================================
# TODO 1: Validate the temperature and scale the vocabulary scores.
# ==========================================
def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Scale the vocabulary scores before probability normalization."""
    temperature_is_valid = torch.isfinite(torch.tensor(temperature)).item() and temperature > 0
    if not temperature_is_valid:
        raise ValueError("temperature 必须是有限正数")
    scaled_logits = logits / temperature
    return scaled_logits


# ==========================================
# TODO 2: Form the candidate mask from the K-th largest value.
# ==========================================
def apply_top_k(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Filter the vocabulary scores by the K-th largest value, keeping tied boundaries together."""
    if top_k is None:
        return logits
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 0:
        raise ValueError("top_k 必须为非负整数")
    if top_k == 0 or top_k >= logits.size(-1):
        return logits
    kth_values = torch.topk(logits, top_k, dim=-1).values[..., -1:]
    filtered_logits = torch.where(logits < kth_values, torch.full_like(logits, float("-inf")), logits)
    return filtered_logits


# ==========================================
# TODO 3: Keep the boundary Token and restore the original vocabulary order.
# ==========================================
def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Keep the minimal candidate set at which the cumulative probability first reaches the threshold."""
    if top_p is None or top_p == 1.0:
        return logits
    if not 0.0 < top_p < 1.0:
        raise ValueError("top_p 必须满足 0 < top_p <= 1")
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    remove_mask = cumulative_probs >= top_p
    shifted_mask = remove_mask[..., :-1].clone()
    remove_mask[..., 1:] = shifted_mask
    remove_mask[..., 0] = False
    sorted_logits[remove_mask] = float("-inf")
    restored_logits = torch.zeros_like(logits).scatter_(-1, sorted_indices, sorted_logits)
    return restored_logits


def decode_next_token(logits, temperature=0.7, top_k=50, top_p=0.9, do_sample=True, generator=None):
    """Apply the candidate strategies and select one Token."""
    if logits.dim() == 1:
        logits = logits.unsqueeze(0)
    elif logits.dim() != 2:
        raise ValueError("logits 必须是 [vocab] 或 [batch, vocab]")
    logits = apply_temperature(logits, temperature)
    logits = apply_top_k(logits, top_k)
    logits = apply_top_p(logits, top_p)
    probabilities = F.softmax(logits, dim=-1)
    if not do_sample:
        return torch.argmax(logits, dim=-1, keepdim=True)
    return torch.multinomial(probabilities, num_samples=1, generator=generator)


def autoregressive_decode(prompt_ids, logits_fn, max_new_tokens, **decode_kwargs):
    """Call the vocabulary score function Token by Token and append the results."""
    tokens = prompt_ids.clone()
    for _ in range(max_new_tokens):
        step_logits = logits_fn(tokens)
        if step_logits.dim() == 3:
            step_logits = step_logits[:, -1, :]
        next_token = decode_next_token(step_logits, **decode_kwargs)
        tokens = torch.cat([tokens, next_token], dim=-1)
    return tokens

```

### Analysis

#### TODO 1: Temperature scaling

- Temperature applies the same scaling factor to all vocabulary scores, changing the sharpness after normalization. The temperature must be a finite positive number; scaling preserves the shape, data type, device, and Token ordering.
- The tests check the scaling factor of the score differences, the unchanged ordering, and the invalid-temperature error.

#### TODO 2: Top-K candidate filtering

- Use the K-th largest score as the candidate boundary and keep every position not below it. Tied Tokens are kept together, so the candidate count may exceed K; the output tensor attributes stay unchanged.
- The tests cover ordinary candidates, tied boundaries, batch input, and tensor attributes.

#### TODO 3: Top-p candidate filtering

- Find the cumulative-mass boundary in the probability-sorted space, keep the boundary Token, and then restore the original vocabulary order. The Token that first reaches the threshold must be kept; positions outside the candidates no longer take part in the final sampling.
- The tests check the retained set, the original vocabulary positions, batch input, and invalid thresholds.

## Related Reading

Continue by observing how one selection expands into request generation, and how speculative verification preserves the sampling semantics.

- [The original Nucleus Sampling paper](https://arxiv.org/abs/1904.09751)
- [Transformers text generation strategies documentation](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation)
- [vLLM SamplingParams documentation](https://docs.vllm.ai/en/latest/api/vllm/sampling_params.html)
- [Part 02 · 23 Speculative Decoding](./23_Speculative_Decoding.md)
- [Part 02 · 35 Native Multi-Token Prediction](./35_Multi_Token_Decoding.md)
- [Part 02 · 36 Decode Scheduling](./36_Decode_Scheduling.md)
