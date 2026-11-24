# 13. SFT Training Loop | SFT 监督边界与损失

**Difficulty:** Medium | **Environment:** [CPU-first](#runtime-environment) | **Tags:** `training fine-tuning`, `SFT`, `training loop` | **Audience:** learners of training mechanisms

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/13_SFT_Training_Loop.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Once the model architecture is written out, the next step is to let it learn to answer from supervision data. Fine-tuning is the general term for continuing to train a pretrained model to adapt to a downstream task; supervised fine-tuning (SFT) uses labeled data consisting of prompts and responses. The prompt gives the task and context, and the response provides the content expected to be generated.

The tokenizer converts text into a Token sequence; a Token can be a word, a subword, or a symbol, and the boundaries depend on the tokenizer used. SFT first needs to determine which positions provide supervision, how predictions and labels are offset by one position, and how many effective supervision Tokens the loss should be divided by: the prompt and the response together form the input, but this example uses only the response range as the learning target.

This section follows one sample to trace how Tokens, labels, and predictions enter the loss computation, and then compares the mean loss after samples of different lengths are combined into one batch. After clarifying these positions and the denominator, continue to Section 15 to check how gradient accumulation obtains the same parameter update.

**Keywords:** `SFT`, `chat template`, `label masking`, `next-token prediction`, `effective tokens`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) by default and runs the [Step 4 questions and tests](#mechanism-practice).
- **Framework check:** To check the behavior of mature frameworks, use [`PT-CPU`](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart); this environment already contains the basic-exercise dependencies, so you can run the [framework consistency check](#framework-check) directly after completing Step 4.

---
## Prerequisite Reading

**Overview:** First confirm that the samples have passed the data contract and leakage audit, then combine the loss function and the minimal training lifecycle to observe how SFT restricts the supervision positions.

- [32. SFT Dataset Contract and Leakage Audit](./32_Data_Engineering_for_SFT.md)
- [P0: 11. PyTorch Optimizers and Loss](../00_Prerequisites/11_PyTorch_Optimizers_and_Loss.md)
- [P0: 12. PyTorch Data Interface and Training Lifecycle](../00_Prerequisites/12_PyTorch_Minimal_Training_Interface.md)

---
## Step 1: How one SFT sample forms the next-token prediction target

SFT continues training a pretrained model with input–response samples. It shares the next-token prediction and backward propagation chain with language-model pretraining, but the data sources, supervision scope, and training objectives of the two differ. The chat template arranges roles, messages, and separator markers into the sequence expected by the model: the training sequence contains the assistant's response, whereas the inference input stops at the starting prompt of the assistant's response. The end-of-sequence marker (EOS) marks the end of the response, and padding is used to pad different samples in a batch to the same length. The chat template, tokenizer configuration, and supervision boundary must belong to the same model version; otherwise the supervision positions may shift.

For the templated Token sequence $x_{1:T}$, the causal language model decomposes the joint probability into per-position conditional probabilities. Here, $T$ is the sequence length, $t$ is the current prediction position, and $\theta$ denotes the model parameters. The output of the model at position $t$ is used to predict $x_{t+1}$; SFT follows this probability chain but computes the loss only on the targets within the response range.

$$
p_\theta(x_{1:T})=\prod_{t=0}^{T-1}p_\theta(x_{t+1}\mid x_{\le t})
$$

| Aspect | Language-model pretraining | Supervised fine-tuning (SFT) |
| --- | --- | --- |
| Common starting point | Random initialization or an intermediate checkpoint | Pretrained model |
| Data form | Continuous text or a document corpus | Prompt–response / dialogue samples |
| Training objective | Learn the general language distribution | Learn instruction following and response behavior |
| Supervision scope | Usually covers all non-padding Tokens | Usually covers only the response and the optional end-of-sequence marker |
| Effective supervision positions | Non-padding positions in the body text | Positions of the response and the optional end-of-sequence marker |
| Shared mechanism | Next-token cross-entropy, backward propagation, and parameter update | Next-token cross-entropy, backward propagation, and parameter update |

![SFT training sequence and prediction targets](../public/02_PyTorch_Algorithms/13_sft_example_flow.svg)

## Step 2: What roles do context, response, and padding positions play

The templated sequence contains context, response, the optional end-of-sequence marker, and padding positions at the same time. The context helps the model understand the task but is usually not an SFT target; the response and the end-of-sequence marker provide supervision; padding only serves to group samples of different lengths into one batch. The starting point of the assistant's response must be determined from the templated sequence and cannot be guessed from a fixed character length.

Let $b$ denote the sample index, $j$ the target Token position, $\mathbf{1}[\cdot]$ the indicator function, and $\text{attention}_{b,j}$ the attention mask. A mask is a per-position selection marker: the attention mask distinguishes real inputs from padding, and the supervision mask decides which targets count toward the loss. The supervision mask $m_{b,j}$ indicates whether the position participates in supervision: the response and the optional end-of-sequence marker take 1, while prompt and padding positions take 0. The target position $j$ corresponds to the prediction at model position $j-1$; therefore the valid positions of the labels must be aligned with the predictions after completing the next-token shift.

$$
m_{b,j}=\mathbf{1}[j\in\text{response/EOS}]\,\mathbf{1}[\text{attention}_{b,j}=1]
$$

| Position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Semantics | Prompt | Prompt | Prompt | Response | Response | Response | Response | EOS | Padding |
| Provides context | Yes | Yes | Yes | Yes | Yes | Yes | Yes | Yes | No |
| Provides supervision | No | No | No | Yes | Yes | Yes | Yes | Yes | No |

## Step 3: How to obtain the effective-Token mean loss from the supervision positions

The model at position $t$ predicts position $t+1$ from the current and earlier context. SFT collects the loss only from the predictions corresponding to the response and the optional end-of-sequence marker; context and padding positions contribute no supervision. Reduction is the aggregation of losses from multiple positions into a scalar; here we first sum and then divide by the total number of supervised targets. The loss of a batch should first accumulate all effective supervision positions and then divide by the number of effective supervision Tokens, rather than letting short and long samples or micro-batches receive uncontrolled weights.

$$
\ell_{b,j}=-\log p_\theta(x_{b,j}\mid x_{b,<j}), \qquad L_{\mathrm{SFT}}=\frac{\sum_{b,j}m_{b,j}\ell_{b,j}}{\sum_{b,j}m_{b,j}}
$$

A logical batch refers to all the samples that together form one parameter update; a micro-batch is a subset of them that is fed to the model for one computation. If the logical batch is split into multiple micro-batches, the $k$-th micro-batch produces a loss sum $S_k$ and an effective target count $N_k$ respectively, and exact aggregation is still the total numerator divided by the total denominator; directly averaging the micro-batch means would give short and long responses the wrong weights.

$$
L_{\mathrm{logical\ batch}}=\frac{\sum_k S_k}{\sum_k N_k}, \qquad S_k=\sum_{(b,j)\in k}m_{b,j}\ell_{b,j}, \quad N_k=\sum_{(b,j)\in k}m_{b,j}
$$

| Prediction position | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Next-token role | Prompt | Prompt | Response | Response | Response | Response | EOS | Padding |
| Counted in the loss | No | No | Yes | Yes | Yes | Yes | Yes | No |

![SFT data and loss alignment](../public/02_PyTorch_Algorithms/13_sft_alignment.svg)

<a id="mechanism-practice"></a>

## Step 4: Implement the supervision boundary and token-weighted loss

Given the prompt and response Token boundaries determined by the chat template and the tokenizer, `build_sft_data` constructs the inputs, valid positions, and supervision labels, `compute_sft_loss_terms` computes the loss sum and the number of valid Tokens, and `compute_sft_loss` then obtains the batch mean loss. The template is generated by the tokenizer, and the code is responsible for the supervision boundary, the next-Token alignment, and the loss denominator for variable-length samples.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Establish the supervision boundary<br>`build_sft_data` | Construct the supervision labels corresponding to $m_{b,j}$ and count the effective supervision amount | prompt is `-100`, response / EOS are kept; reject the sample when the supervision amount is insufficient | Check prompt masking, response and EOS retention, the effective supervision count, and rejection when supervision is insufficient after truncation |
| TODO 2: Pad synchronously on the right<br>`build_sft_data` | Write the padding conditions into the inputs, valid positions, and the labels corresponding to $m_{b,j}$ | The three sequences are of equal length, and padding participates in neither attention nor supervision | Check that the three sequences are of equal length, that the right-padding values are correct, and that padding exits both attention and supervision |
| TODO 3: Align predictions and targets<br>`compute_sft_loss_terms` | Align $p_\theta(x_{b,j}\mid x_{b,<j})$ and accumulate $\ell_{b,j}$ | The batch, sequence, and vocabulary dimension contracts still hold after the shift | Check that the shifted tensor dimensions, supervision scope, and manual cross-entropy results agree |
| TODO 4: Reduce by valid Tokens<br>`compute_sft_loss` | Obtain the batch loss as $\sum m\ell / \sum m$ | Do not average equally by sample count or micro-batch count | Check that the full batch and the Token-weighted micro-batches agree, and that an incorrect equal-weight micro-batch mean can be distinguished |


```python
import torch
import torch.nn as nn
```


```python
# First determine the supervision boundary, then explicitly compute the loss sum and denominator of the valid Tokens.
# The four TODOs cover labels, padding, next-token alignment, and token-weighted aggregation respectively.
def build_sft_data(
    prompt_ids: list[int],
    response_ids: list[int],
    pad_id: int = 0,
    eos_id: int | None = None,
    max_len: int = 16,
    min_response_tokens: int = 1,
):
    """Construct one right-padded SFT sample.

    Parameters: prompt_ids / response_ids are lists of token ids; pad_id and eos_id
    specify padding and the optional EOS respectively; max_len is the fixed output length;
    min_response_tokens is the number of supervision tokens that must be kept after truncation.

    Returns three torch.long tensors of length max_len: input_ids,
    attention_mask, and labels; -100 in labels does not participate in cross-entropy.
    Raises ValueError when the effective supervision tokens after truncation are insufficient.
    """
    response_with_eos = response_ids + ([] if eos_id is None else [eos_id])
    input_ids = (prompt_ids + response_with_eos)[:max_len]

    # ==========================================
    # TODO 1: Establish the supervision boundary after truncation
    # ==========================================
    # labels = ???  # Same length as input_ids; prompt is ignored, response / EOS keep the target token.
    # valid_supervised = ???  # Number of tokens that still participate in supervision after truncation.
    raise NotImplementedError("TODO 1：建立监督边界并统计有效监督 token")
    if valid_supervised < min_response_tokens:
        raise ValueError("截断后没有足够的 response token 参与监督")

    attention_mask = [1] * len(input_ids)
    pad_len = max_len - len(input_ids)
    # ==========================================
    # TODO 2: Synchronously append the right-padding values
    # ==========================================
    # padded_input_ids = ???  # Append pad_id after the real tokens.
    # padded_attention_mask = ???  # Real positions are 1, padding positions are 0.
    # padded_labels = ???  # Padding positions must ignore supervision.
    raise NotImplementedError("TODO 2：同步填充输入、有效位置与监督目标")

    return (
        torch.tensor(padded_input_ids, dtype=torch.long),
        torch.tensor(padded_attention_mask, dtype=torch.long),
        torch.tensor(padded_labels, dtype=torch.long),
    )


def compute_sft_loss_terms(
    logits: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
):
    """Return the loss sum and token count of the effective supervision positions.

    logits has shape [batch_size, seq_len, vocab_size]; labels and
    attention_mask have shape [batch_size, seq_len]. When there are no effective
    supervision tokens, raises ValueError.
    """
    # ==========================================
    # TODO 3: Complete the next-token alignment
    # ==========================================
    # shift_logits = ???  # [batch, seq_len-1, vocab]; paired with the target at the next position.
    # shift_labels = ???  # [batch, seq_len-1]; each target corresponds to the prediction at the previous position.
    raise NotImplementedError("TODO 3：对齐预测与目标")

    if attention_mask is not None:
        shift_attention_mask = attention_mask[..., 1:].contiguous()
        shift_labels = shift_labels.masked_fill(shift_attention_mask == 0, -100)
    valid_token_count = (shift_labels != -100).sum()
    if valid_token_count.item() == 0:
        raise ValueError("当前 batch 没有有效监督 token")

    # Per-position cross-entropy keeps the loss of each effective target; positions corresponding to ignore_index contribute 0.
    token_losses = nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    )
    loss_sum = token_losses.sum()
    return loss_sum, valid_token_count


def compute_sft_loss(logits: torch.Tensor, labels: torch.Tensor, attention_mask: torch.Tensor | None = None):
    """Normalize by the number of effective supervision tokens and return the batch mean loss."""
    loss_sum, valid_token_count = compute_sft_loss_terms(logits, labels, attention_mask)

    # ==========================================
    # TODO 4: Reduce the loss by effective supervision tokens
    # ==========================================
    # mean_loss = ???  # Scalar loss with equal weight per effective supervision Token, not averaged by sample count.
    raise NotImplementedError("TODO 4：按有效监督 token 数归一化损失")
    return mean_loss

```

## Test


```python
# Verify the data contract, supervision boundary, next-Token alignment, and effective-Token denominator respectively.
# The last item uses a short/long sample comparison to check that the full batch and the token-weighted split agree.
def _build_sft_test_case():
    """Construct a reproducible CPU-first SFT test sample."""
    prompt = [10, 20, 30]
    response = [40, 50, 60, 70]
    pad_id, eos_id, max_len = 0, 2, 9
    tensors = build_sft_data(prompt, response, pad_id, eos_id, max_len)
    return tensors, prompt, pad_id, eos_id, max_len

def _assert_sft_data_contract(tensors):
    """Verify the structural contract of input_ids, attention_mask, and labels."""
    input_ids, attention_mask, labels = tensors
    assert input_ids.tolist() == [10, 20, 30, 40, 50, 60, 70, 2, 0], "Input IDs 构造错误！"
    assert attention_mask.tolist() == [1, 1, 1, 1, 1, 1, 1, 1, 0], "attention_mask 构造错误！"
    assert labels.tolist() == [-100, -100, -100, 40, 50, 60, 70, 2, -100], "Labels 构造或 Padding 错误！"

def _assert_truncation_guard(prompt, pad_id, eos_id):
    """Verify that truncation cannot lose all effective response supervision."""
    try:
        build_sft_data(prompt, [40], pad_id=pad_id, eos_id=eos_id, max_len=3)
    except ValueError:
        return
    raise AssertionError("截断后没有 response token 时应该报错")

def _make_aligned_logits(labels, max_len):
    """Construct logits that predict correctly only at effective response positions."""
    torch.manual_seed(42)
    logits = torch.randn(1, max_len, 100)
    for position, target in [(2, 40), (3, 50), (4, 60), (5, 70), (6, 2)]:
        logits[0, position, target] = 50.0
    return logits

def _assert_loss_alignment(tensors, max_len):
    """Verify the alignment of the shifted logits, labels, and attention_mask."""
    input_ids, attention_mask, labels = tensors
    logits = _make_aligned_logits(labels, max_len)
    loss = compute_sft_loss(logits, labels.unsqueeze(0), attention_mask.unsqueeze(0))
    assert loss.item() < 0.01, f"Loss 异常偏大，可能包含了 Prompt 或 Padding 的计算！Loss = {loss.item()}"
    return logits, labels.unsqueeze(0), attention_mask.unsqueeze(0)

def _assert_supervision_scope(logits, labels_batch, attention_batch):
    """Verify that the prompt is not supervised, the response is supervised, and padding is masked."""
    neutral_logits = torch.zeros_like(logits)
    neutral_loss = compute_sft_loss(neutral_logits, labels_batch, attention_batch)

    prompt_candidate = neutral_logits.clone()
    prompt_candidate[0, 0, 99] = 50.0
    prompt_loss = compute_sft_loss(prompt_candidate, labels_batch, attention_batch)
    assert torch.allclose(prompt_loss, neutral_loss), "Prompt 位置不应参与 loss"

    response_candidate = neutral_logits.clone()
    response_candidate[0, 2, 40] = 10.0
    response_loss = compute_sft_loss(response_candidate, labels_batch, attention_batch)
    assert response_loss < neutral_loss, "response 目标位置没有参与 loss"

    labels_with_pad_target = labels_batch.clone()
    labels_with_pad_target[0, -1] = 99
    protected_loss = compute_sft_loss(neutral_logits, labels_with_pad_target, attention_batch)
    assert torch.allclose(protected_loss, neutral_loss), "padding 目标没有被 attention_mask 屏蔽"

def _assert_effective_token_reduction():
    """Variable-length samples must aggregate loss and gradients by the number of effective tokens."""
    labels = torch.tensor([
        [-100, -100, 1, -100, -100],
        [-100, 2, 3, 4, -100],
    ])
    attention_mask = torch.ones_like(labels)
    base_logits = torch.zeros(2, 5, 7)
    base_logits[0, 1, 1] = 8.0  # The only supervision position of the short sample predicts well.

    full_logits = base_logits.clone().requires_grad_(True)
    full_loss = compute_sft_loss(full_logits, labels, attention_mask)
    full_loss.backward()

    split_logits = base_logits.clone().requires_grad_(True)
    short_sum, short_count = compute_sft_loss_terms(
        split_logits[:1], labels[:1], attention_mask[:1]
    )
    long_sum, long_count = compute_sft_loss_terms(
        split_logits[1:], labels[1:], attention_mask[1:]
    )
    token_weighted_loss = (short_sum + long_sum) / (short_count + long_count)
    token_weighted_loss.backward()

    unweighted_micro_mean = 0.5 * (short_sum / short_count + long_sum / long_count)
    assert torch.allclose(full_loss, token_weighted_loss), "完整 batch 与 token 加权结果不一致"
    assert torch.allclose(full_logits.grad, split_logits.grad), "token 加权后的梯度尺度不一致"
    assert not torch.allclose(full_loss, unweighted_micro_mean), "变长样本不应等权平均 micro-batch mean"

def test_sft_pipeline():
    """Check the supervision positions, target alignment, and the loss and gradient reduction of variable-length samples."""
    tensors, prompt, pad_id, eos_id, max_len = _build_sft_test_case()
    _assert_sft_data_contract(tensors)
    _assert_truncation_guard(prompt, pad_id, eos_id)
    logits, labels_batch, attention_batch = _assert_loss_alignment(tensors, max_len)
    _assert_supervision_scope(logits, labels_batch, attention_batch)
    _assert_effective_token_reduction()
    print("✅ SFT 监督边界、有效词元分母与梯度归约测试通过。")


test_sft_pipeline()

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code yourself and get the tests passing first.<br>
> If you are running in Colab and get stuck without any idea, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code


```python
def build_sft_data(
    prompt_ids: list[int],
    response_ids: list[int],
    pad_id: int = 0,
    eos_id: int | None = None,
    max_len: int = 16,
    min_response_tokens: int = 1,
):
    """Construct one right-padded SFT sample.

    Parameters: prompt_ids / response_ids are lists of token ids; pad_id and eos_id
    specify padding and the optional EOS respectively; max_len is the fixed output length;
    min_response_tokens is the number of supervision tokens that must be kept after truncation.

    Returns three torch.long tensors of length max_len; -100 in labels does not participate in cross-entropy.
    Raises ValueError when the effective supervision tokens after truncation are fewer than min_response_tokens.
    """
    response_with_eos = response_ids + ([] if eos_id is None else [eos_id])
    input_ids = (prompt_ids + response_with_eos)[:max_len]

    # TODO 1: Establish the supervision boundary after truncation.
    labels = ([-100] * len(prompt_ids) + response_with_eos)[:max_len]
    valid_supervised = sum(label != -100 for label in labels)
    if valid_supervised < min_response_tokens:
        raise ValueError("截断后没有足够的 response token 参与监督，请调大 max_len 或过滤该样本。")

    # TODO 2: Synchronously append the right-padding values.
    attention_mask = [1] * len(input_ids)
    pad_len = max_len - len(input_ids)
    padded_input_ids = input_ids + [pad_id] * pad_len
    padded_attention_mask = attention_mask + [0] * pad_len
    padded_labels = labels + [-100] * pad_len

    return (
        torch.tensor(padded_input_ids, dtype=torch.long),
        torch.tensor(padded_attention_mask, dtype=torch.long),
        torch.tensor(padded_labels, dtype=torch.long),
    )


def compute_sft_loss_terms(
    logits: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
):
    """Return the loss sum and token count of the effective supervision positions."""
    # TODO 3: Complete the next-token alignment.
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()

    if attention_mask is not None:
        shift_attention_mask = attention_mask[..., 1:].contiguous()
        shift_labels = shift_labels.masked_fill(shift_attention_mask == 0, -100)

    valid_token_count = (shift_labels != -100).sum()
    if valid_token_count.item() == 0:
        raise ValueError("当前 batch 没有有效监督 token，请检查 labels、padding 或截断策略。")

    token_losses = nn.functional.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    )
    loss_sum = token_losses.sum()
    return loss_sum, valid_token_count


def compute_sft_loss(logits: torch.Tensor, labels: torch.Tensor, attention_mask: torch.Tensor | None = None):
    """Normalize by the number of effective supervision tokens and return the batch mean loss."""
    loss_sum, valid_token_count = compute_sft_loss_terms(logits, labels, attention_mask)

    # TODO 4: Reduce the loss by effective supervision tokens.
    mean_loss = loss_sum / valid_token_count
    return mean_loss

```

### Analysis

#### TODO 1: Establish the supervision boundary

- The prompt provides context, and the response and the optional end-of-sequence marker provide targets. The labels use the same truncation range as the inputs, and enough effective supervision positions must still be kept after truncation.
- The answer constructs the labels first and then counts the retained amount; the data contract and truncation tests verify prompt ignoring, response retention, and rejection when supervision is insufficient respectively.

#### TODO 2: Pad synchronously on the right

- Padding changes the input length, attention range, and label range at the same time; all three must be of equal length, and the padding labels stay ignored.
- After synchronously appending the input padding values, invalid attention markers, and ignored labels, the variable-length sample test checks the complete sequence; the mask test also deliberately writes an incorrect target to confirm that it is excluded.

#### TODO 3: Align predictions and targets

- The output at position t predicts the Token at position t+1; after the two offset shifts, the prediction, target, and valid positions must still point to the same target Token.
- The answer aligns the predictions with the labels and then applies the attention range; the alignment test checks known prediction positions, and the supervision-scope test compares changes at the prompt, response, and padding.

#### TODO 4: Reduce by valid Tokens

- Variable-length micro-batches contain different numbers of targets, so the loss sum and the effective target count should first be aggregated, and then the mean over the whole logical batch should be computed.
- The answer reduces by the effective target count; the short/long sample test compares the loss and gradients of the full batch and the weighted split at the same time, and confirms that an incorrect equal-weight micro-batch mean produces different results. This denominator is then used for the actual gradient accumulation in the training-control page.

<a id="framework-check"></a>

## Framework Consistency Check (Optional)

Using the same controlled samples, compare the labels, masks, and effective-Token reduction results produced by the Step 4 teaching implementation, the TRL collator, and the Transformers language-model loss.

| Item checked | Step 4 teaching implementation | Mature framework CPU path | Shared input and passing condition |
| --- | --- | --- | --- |
| Inputs and padding | `build_sft_data` constructs the Tokens, labels, and mask | TRL `DataCollatorForLanguageModeling` | Use the same samples; the Token order, labels, attention mask, and padding positions agree |
| Supervision boundary | prompt and padding are marked `-100` | TRL completion-only labels | Use the same prompt, response, and EOS; the ignored positions and the effective Token count agree |
| Shift and reduction | `compute_sft_loss` performs the shift and the effective-Token mean | Transformers `AutoModelForCausalLM.loss` | Use the same logits and labels; the losses of the two paths agree within the numerical tolerance |

```python
from importlib.metadata import version

try:
    from transformers import AutoModelForCausalLM, GPT2Config
    from trl.trainer.sft_trainer import DataCollatorForLanguageModeling
except ImportError:
    framework_check = {
        "status": "skipped",
        "reason": "请使用 PT-CPU 环境运行本单元",
    }
else:
    def check_sft_framework_conformance():
        """Check the local SFT supervision boundary against the batching and loss semantics of TRL and Transformers."""
        sample_specs = [
            {"prompt": [10, 20, 30], "response": [40, 41]},
            {"prompt": [11], "response": [42, 43]},
        ]
        source_samples = [
            build_sft_data(spec["prompt"], spec["response"], eos_id=2, max_len=10)
            for spec in sample_specs
        ]
        # First remove the local right padding so that the TRL collator rebuilds the batch layout independently.
        framework_examples = []
        sequence_lengths = []
        for input_ids, attention_mask, labels in source_samples:
            sequence_length = int(attention_mask.sum().item())
            sequence_lengths.append(sequence_length)
            framework_examples.append({
                "input_ids": input_ids[:sequence_length].tolist(),
                "labels": labels[:sequence_length].tolist(),
            })

        collator = DataCollatorForLanguageModeling(pad_token_id=0)
        framework_batch = collator(framework_examples)
        checks = {
            "input_ids_match": True,
            "labels_match": True,
            "attention_mask_match": True,
            "padding_ignored": True,
            "prompt_ignored": True,
            "response_and_eos_supervised": True,
        }
        batch_length = framework_batch["input_ids"].shape[1]
        for row, (spec, example, sequence_length) in enumerate(zip(
            sample_specs, framework_examples, sequence_lengths
        )):
            prompt_length = len(spec["prompt"])
            checks["input_ids_match"] &= (
                framework_batch["input_ids"][row, :sequence_length].tolist() == example["input_ids"]
            )
            checks["labels_match"] &= (
                framework_batch["labels"][row, :sequence_length].tolist() == example["labels"]
            )
            expected_mask = [1] * sequence_length + [0] * (batch_length - sequence_length)
            checks["attention_mask_match"] &= (
                framework_batch["attention_mask"][row].tolist() == expected_mask
            )
            checks["padding_ignored"] &= bool(torch.all(
                framework_batch["labels"][row, sequence_length:] == -100
            ).item())
            checks["prompt_ignored"] &= bool(torch.all(
                framework_batch["labels"][row, :prompt_length] == -100
            ).item())
            checks["response_and_eos_supervised"] &= bool(torch.equal(
                framework_batch["labels"][row, prompt_length:sequence_length],
                framework_batch["input_ids"][row, prompt_length:sequence_length],
            ))

        effective_tokens = int((framework_batch["labels"][:, 1:] != -100).sum().item())
        expected_effective_tokens = sum(
            sequence_length - len(spec["prompt"])
            for spec, sequence_length in zip(sample_specs, sequence_lengths)
        )
        checks["effective_token_count_match"] = (
            effective_tokens == expected_effective_tokens
        )

        # Compare the loss on the same set of logits and labels to isolate differences in the next-Token shift and reduction.
        torch.manual_seed(42)
        tiny_model = AutoModelForCausalLM.from_config(GPT2Config(
            vocab_size=64, n_positions=16, n_ctx=16, n_embd=24, n_layer=1, n_head=2,
            bos_token_id=1, eos_token_id=2, pad_token_id=0,
        )).eval()
        with torch.no_grad():
            framework_output = tiny_model(**framework_batch)
            reference_loss = compute_sft_loss(
                framework_output.logits,
                framework_batch["labels"],
                framework_batch["attention_mask"],
            )
        checks["loss_match"] = bool(torch.isclose(
            framework_output.loss, reference_loss, atol=1e-6, rtol=1e-6
        ).item())
        failed_checks = [name for name, passed in checks.items() if not passed]
        if failed_checks:
            raise AssertionError(f"框架一致性核对失败：{failed_checks}")

        framework_loss = float(framework_output.loss.item())
        local_loss = float(reference_loss.item())
        return {
            "status": "passed",
            "versions": {
                "transformers": version("transformers"),
                "trl": version("trl"),
            },
            "checks": checks,
            "batch_shape": list(framework_batch["input_ids"].shape),
            "effective_tokens": effective_tokens,
            "local_loss": round(local_loss, 6),
            "framework_loss": round(framework_loss, 6),
            "absolute_error": abs(local_loss - framework_loss),
        }

    framework_check = check_sft_framework_conformance()

framework_check
```

## Related Reading

After the local reduction of the loss and gradients is confirmed, connect the same denominator to the parameter update; for long samples, continue by checking the supervision retention after truncation.

- [Part 02 · 15 SFT Effective Updates and the Training Loop](./15_End_to_End_Fine_Tuning_Experiment.md): compare full-batch and variable-length micro-batch updates.
- [Part 02 · 30 Long-Context Fine-Tuning Mechanism](./30_Long_Context_Fine_Tuning.md): check the window, supervision retention, and sample boundaries.
- [Post-training optimization formula index](../topic_discussion/post_training_optimization/formula_reference.md): look up the supervision positions and the reduction denominator again.
- [TRL SFTTrainer documentation](https://huggingface.co/docs/trl/sft_trainer): further compare completion-only supervision and the batching interface.
