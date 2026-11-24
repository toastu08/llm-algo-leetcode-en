# 15. End to End Fine Tuning Experiment | SFT 有效更新与训练闭环

**Difficulty:** Medium | **Environment:** [CPU-first, GPU optional](#runtime-environment) | **Tags:** `SFT`, `training loop`, `training control` | **Audience:** practitioners who have completed the study of training components

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/15_End_to_End_Fine_Tuning_Experiment.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

For the SFT loss to actually change the model, gradient accumulation, parameter updates, learning-rate scheduling, and evaluation records must also share the same effective-update clock. Here, an "effective update" means that after all samples that jointly participate in one update (the logical batch) have been accumulated, the optimizer completes one write-back of parameters; the "clock" counts these write-backs rather than wall-clock time. Once the clock is misaligned, parameters, learning rate, and training records contradict one another.

This section is organized around one effective update: a micro-batch is a subset of the logical batch processed in one forward and backward pass. Multiple micro-batches first form an accumulated gradient, the parameters are then written back, and the scheduler, evaluation, and records advance by the same update number.

---

<a id="runtime-environment"></a>
## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) by default and runs the [Step 4 questions and tests](#mechanism-practice).
- **Framework check:** To check Accelerate's gradient accumulation and update clock, use [`PT-CPU`](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart); this environment already contains the basic-exercise dependencies, so you can run the [training-control consistency check](#framework-check) directly after completing Step 4.
- **Real GPU measurement:** To verify the effective updates and resource records of a real model, read [Step 5](#gpu-experiment); the experiment environment and fixed workload are described in 5.1.
  
---

## Prerequisite Reading

**Overview:** First pin down the SFT loss, gradient accumulation, and the optimizer update clock, then wire these interfaces into the training loop.

- [13. SFT Supervision and Loss](../02_PyTorch_Algorithms/13_SFT_Training_Loop.md)
- [12. Optimizer Updates and Learning Rate Scheduling](../02_PyTorch_Algorithms/12_Optimizer_Updates_and_Learning_Rate_Scheduling.md)
- [11. Gradient Accumulation](../02_PyTorch_Algorithms/11_Gradient_Accumulation.md)

---

## Step 1: How training and evaluation compute the loss and handle state

Training and evaluation use the same supervision positions, the same prediction-to-label alignment, and the same loss denominator; the difference is whether gradients are computed and whether parameters are modified. For a fixed batch $B$, both first accumulate the loss over valid supervision positions and then divide by the target total; training keeps the computation graph for backpropagation, while evaluation temporarily switches modes and disables gradient recording. After evaluation, the original mode is restored so that the next training step can continue.

Let $\mathcal{L}_{\mathrm{SFT}}$ denote the average loss over valid supervision tokens. For the same parameters, inputs, and a deterministic forward computation, the loss values of the two paths satisfy

$$
\mathcal{L}_{\mathrm{train}}(B;\theta)=\mathcal{L}_{\mathrm{eval}}(B;\theta)=\mathcal{L}_{\mathrm{SFT}}(B;\theta).
$$

Dropout randomly masks some features during training and is disabled during evaluation, so training mode and evaluation mode may produce different values even with the same input. Both modes should still use the same supervision positions and reduction. The training path produces gradients from this loss and updates $\theta$; the evaluation path reads the current parameters, restores the mode that was active before the call after computing, and leaves the existing gradients and optimizer state unchanged.

| Path | Input and output | Semantics that must be preserved |
|:---|:---|:---|
| Loss computation | Fixed batch → SFT loss | Supervision positions, prediction-to-label alignment, and valid-token reduction agree |
| Training path | SFT loss → gradients → parameters | Keeps the computation graph and writes back parameters only at effective-update boundaries |
| Evaluation path | Current parameters and fixed data → evaluation loss | Builds no gradients and does not pollute the training state |

![Training and evaluation share the loss but isolate state](../public/02_PyTorch_Algorithms/15_train_eval_isolation.svg)
## Step 2: Which states one effective update advances

An effective update is not an isolated parameter change but a group of synchronized state transitions. After the accumulated gradient triggers the parameter write-back, the optimizer, the learning-rate scheduler, and the process records should each advance exactly once.

| State object | Normal change | Anomaly signal |
|:---|:---|:---|
| Accumulated gradient | Formed jointly by multiple micro-batches before the update boundary | Cleared midway, becomes non-finite, or triggers a parameter change early |
| Model parameters | Written back only once per effective update | Gradients exist but parameters do not change, or one logical batch writes back multiple times |
| Optimizer state | Advances once in sync with the parameter write-back | State is not established, or it advances incorrectly per micro-batch |
| Learning-rate state | Stays consistent with the effective-update number | One step fewer or more than the parameter updates |
| Evaluation and records | Records the training loss and validation loss of the model after the same update | Evaluation pollutes the training state, or the record number uses the micro-batch count |

## Step 3: How gradient accumulation forms one effective update

An effective update starts from an empty gradient state. Micro-batches contribute gradients one by one, and parameters are written back only after the entire logical batch has been processed; the learning-rate state and process records also advance at this boundary. Splitting into micro-batches saves activations that would otherwise reside simultaneously, but it should not change the weight of each supervision token in the objective.

Let the $k$-th micro-batch of the $u$-th update have $N_{u,k}$ valid supervision tokens and a total loss of $S_{u,k}$, and let the target total of the logical batch be $N_u=\sum_k N_{u,k}>0$. The accumulated gradient should be

$$
g_u=\sum_k\nabla_\theta\frac{S_{u,k}}{N_u},\qquad
\theta_{u+1}=\operatorname{OptimizerStep}(\theta_u,g_u).
$$

For example, two micro-batches each contain two samples, but their valid supervision token counts are 4 and 10 respectively; both total losses should be divided by 14. If each is averaged first and then multiplied by $1/2$, every token in the short response receives a larger weight; equal-weight averaging is equivalent only when the micro-batches have the same number of valid targets. A micro-batch with no valid targets contributes a zero gradient; when the entire logical batch has no targets, the average loss cannot be defined.

| Stage | State change | Invariant that must hold |
|:---|:---|:---|
| Update start | Gradients are zeroed and the target total of the logical batch is determined | All micro-batches share the same denominator |
| Micro-batch accumulation | The total loss is scaled by the logical-batch target count and backpropagated | Parameters stay unchanged during accumulation |
| Effective update | Parameters and the learning-rate state each advance once | One logical batch produces only one parameter write-back |
| Post-update evaluation | Reads the training and validation loss of the current parameters | Disables gradient recording and restores the pre-call mode |
| Process records | Writes the update number and metrics | Advance by effective update rather than by micro-batch |

![State-advancement timeline of one effective update](../public/02_PyTorch_Algorithms/15_training_loop.svg)
<a id="mechanism-practice"></a>
## Step 4: Implement evaluation state restoration and gradient-accumulation updates

The problems use the same supervision labels and next-token loss to compute training and evaluation results. You will complete the handling that restores the model mode after evaluation, scale the micro-batch loss by the target total of the entire logical batch, and then accumulate gradients. In the tests, the micro-batches have the same number of samples, but response lengths and valid supervision token counts may differ.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Keep evaluation state isolated<br>`evaluate_loss` | Evaluate without gradients and restore the pre-call mode | Reuses the training loss and, after returning, does not pollute the model mode or parameter gradients | Checks that the original mode is restored after training mode, evaluation mode, and abnormal exit, and that parameters and existing gradients are not modified |
| TODO 2: Form one effective update<br>`run_finetuning_experiment` | Scale the total loss by the valid supervision token total of the logical batch and backpropagate | Each logical batch updates only once, and the scheduler and records advance by effective update | Checks that the gradients and parameters of variable-length responses and empty-supervision micro-batches match the full batch; uses an equal-weight averaging counterexample to expose the error, and checks the update count |


```python
import torch
import torch.nn as nn
```


```python
def build_sft_batch(prompt_ids, response_ids, pad_id=0, eos_id=2, max_len=10):
    """Assemble one SFT sample and return fixed-length inputs, masks, and supervision labels.

    The prompt only provides context; the response and the end marker provide the supervision targets; padding positions produce no loss.
    """
    response_with_eos = response_ids + [eos_id]
    input_ids = prompt_ids + response_with_eos
    labels = [-100] * len(prompt_ids) + response_with_eos

    if len(input_ids) > max_len:
        input_ids = input_ids[:max_len]
        labels = labels[:max_len]
    if not any(label != -100 for label in labels):
        raise ValueError("截断后没有有效监督 token")

    attention_mask = [1] * len(input_ids)
    pad_len = max_len - len(input_ids)
    input_ids = input_ids + [pad_id] * pad_len
    attention_mask = attention_mask + [0] * pad_len
    labels = labels + [-100] * pad_len

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def collate_sft_batch(samples, pad_id=0, eos_id=2, max_len=10):
    """Stack multiple fixed-length SFT samples into a batch."""
    items = [build_sft_batch(prompt, response, pad_id=pad_id, eos_id=eos_id, max_len=max_len) for prompt, response in samples]
    return {key: torch.stack([item[key] for item in items], dim=0) for key in items[0]}


class TinyCausalLM(nn.Module):
    """Minimal language model for validating the training interface."""
    def __init__(self, vocab_size=64, hidden_size=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.rnn = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids, attention_mask=None):
        x = self.embedding(input_ids)
        hidden, _ = self.rnn(x)
        logits = self.lm_head(hidden)
        return logits


def count_supervised_targets(labels, attention_mask=None):
    """Count the targets that participate in supervision after next-token alignment."""
    targets = labels[..., 1:]
    valid = targets != -100
    if attention_mask is not None:
        valid = valid & (attention_mask[..., 1:] != 0)
    return int(valid.sum().item())


def compute_sft_loss_terms(logits, labels, attention_mask=None):
    """Return the loss total and count of valid supervision targets."""
    targets = labels[..., 1:].contiguous()
    if attention_mask is not None:
        targets = targets.masked_fill(attention_mask[..., 1:] == 0, -100)
    count = count_supervised_targets(labels, attention_mask)
    if count == 0:
        raise ValueError("当前批次没有有效监督词元")
    loss_sum = nn.functional.cross_entropy(
        logits[..., :-1, :].reshape(-1, logits.size(-1)),
        targets.reshape(-1), ignore_index=-100, reduction="sum",
    )
    return loss_sum, count


def compute_sft_loss(logits, labels, attention_mask=None):
    """Reduce the loss total by the number of valid supervision tokens."""
    loss_sum, count = compute_sft_loss_terms(logits, labels, attention_mask)
    return loss_sum / count


def evaluate_loss(model, batch):
    """Compute one batch with the training loss reused and no gradient recording."""
    # ==========================================
    # TODO 1: Restore the pre-call mode after gradient-free evaluation
    # ==========================================
    was_training = model.training  # The skeleton saves the pre-call state so that abnormal paths do not pollute the model mode.
    try:
        model.eval()
        with torch.no_grad():
            # logits = ???  # Real model output for the current batch.
            # loss = ???  # Scalar tensor obtained by reusing compute_sft_loss.
            raise NotImplementedError("TODO 1：在无梯度模式下复用 SFT 损失")
    finally:
        model.train(was_training)
    return float(loss.item())


def run_finetuning_experiment(model, optimizer, train_batch, val_batch=None, accum_steps=2, num_updates=40, eval_every=10, scheduler=None):
    """
    Train on a small batch of samples and validate gradient accumulation, parameter updates, optional learning-rate scheduling, and train / val reporting.

    Before each parameter write-back, accumulate gradients by the valid supervision token total of the logical batch.
    """
    for name, value in (("accum_steps", accum_steps), ("num_updates", num_updates), ("eval_every", eval_every)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} 必须为正整数")
    logical_token_count = count_supervised_targets(
        train_batch["labels"], train_batch.get("attention_mask")
    )
    if logical_token_count == 0:
        raise ValueError("逻辑批次没有有效监督词元")
    if train_batch["input_ids"].size(0) % accum_steps != 0:
        raise ValueError("批次大小必须能被累积步数整除")

    report = {
        "initial_train_loss": evaluate_loss(model, train_batch),
        "initial_val_loss": evaluate_loss(model, val_batch) if val_batch is not None else None,
        "final_train_loss": None,
        "final_val_loss": None,
        "history": [],
    }
    micro_size = train_batch["input_ids"].size(0) // accum_steps
    for step in range(1, num_updates + 1):
        model.train()
        optimizer.zero_grad()
        for idx in range(accum_steps):
            start, end = idx * micro_size, (idx + 1) * micro_size
            mb = {key: value[start:end] for key, value in train_batch.items()}
            if count_supervised_targets(mb["labels"], mb.get("attention_mask")) == 0:
                continue
            logits = model(mb["input_ids"], mb.get("attention_mask"))
            loss_sum, _ = compute_sft_loss_terms(
                logits, mb["labels"], mb.get("attention_mask")
            )
            # ==========================================
            # TODO 2: Scale the micro-batch loss and backpropagate
            # ==========================================
            # scaled_loss = ???  # Scalar contribution of the current micro-batch to the logical-batch average loss.
            raise NotImplementedError("TODO 2：完成有效更新中的缩放反传")
            scaled_loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        if step == 1 or step % eval_every == 0 or step == num_updates:
            record = {"step": step, "train_loss": evaluate_loss(model, train_batch)}
            if val_batch is not None:
                record["val_loss"] = evaluate_loss(model, val_batch)
            report["history"].append(record)
    report["final_train_loss"] = evaluate_loss(model, train_batch)
    report["final_val_loss"] = evaluate_loss(model, val_batch) if val_batch is not None else None
    return report

```

## Test

Run the CPU mechanism test below. The SFT batch and loss checks confirm that the upstream interfaces are connected; the main checks in this section are evaluation state isolation, gradient accumulation, effective updates, and training records.


```python
# First check the upstream SFT interfaces, then verify evaluation isolation, effective updates, and the report contract.
def _build_sft_case():
    """Construct fixed repeated training samples and an independent validation batch."""
    train_samples = [([1, 2, 3], [4, 5, 6, 7])] * 4
    val_samples = [([1, 2, 3], [4, 5, 6, 8])] * 2
    return (
        collate_sft_batch(train_samples, pad_id=0, eos_id=2, max_len=9),
        collate_sft_batch(val_samples, pad_id=0, eos_id=2, max_len=9),
    )


def _assert_sft_batch_contract(train_batch):
    """Supervision labels, padding, and truncation must follow the same SFT batch contract."""
    assert train_batch["input_ids"].shape == (4, 9), "train batch shape 错误"
    assert torch.all(train_batch["labels"][:, :3] == -100), "prompt token 不应参与监督"
    assert torch.all(train_batch["attention_mask"][:, 8] == 0), "padding 的 attention_mask 应为 0"
    assert torch.all(train_batch["labels"][:, 8] == -100), "padding 不应参与 loss"
    truncated = build_sft_batch([1, 2, 3, 4], [5, 6], max_len=5)
    assert truncated["labels"].tolist() == [-100, -100, -100, -100, 5], "截断后监督标签错误"


def _assert_next_token_loss():
    """The next-token shift and padding mask must agree with a manual cross-entropy computation."""
    torch.manual_seed(9)
    logits = torch.randn(1, 4, 8)
    labels = torch.tensor([[-100, 2, 3, -100]])
    mask = torch.tensor([[1, 1, 1, 0]])
    actual = compute_sft_loss(logits, labels, mask)
    expected_labels = labels[:, 1:].masked_fill(mask[:, 1:] == 0, -100)
    expected = nn.CrossEntropyLoss(ignore_index=-100)(logits[:, :-1, :].reshape(-1, 8), expected_labels.reshape(-1))
    assert torch.allclose(actual, expected), "next-token shift 或 padding mask 错误"


def _assert_evaluation_state(train_batch):
    """Evaluation must restore the pre-call mode and keep existing parameter gradients unchanged."""
    model = TinyCausalLM(vocab_size=64, hidden_size=32)
    model.train()
    training_logits = model(train_batch["input_ids"], train_batch.get("attention_mask"))
    compute_sft_loss(training_logits, train_batch["labels"], train_batch.get("attention_mask")).backward()
    parameters_before = [parameter.detach().clone() for parameter in model.parameters()]
    gradients_before = [parameter.grad.detach().clone() for parameter in model.parameters()]
    loss = evaluate_loss(model, train_batch)
    assert isinstance(loss, float), "evaluate_loss 应返回 Python float"
    assert model.training, "evaluate_loss 不应污染调用前的训练模式"
    assert all(torch.equal(before, parameter.grad) for before, parameter in zip(gradients_before, model.parameters())), "评估不应修改已有梯度"
    model.eval()
    evaluate_loss(model, train_batch)
    assert not model.training, "评估模式调用后仍应保持评估模式"
    model.train()
    invalid_batch = {**train_batch, "labels": torch.full_like(train_batch["labels"], -100)}
    try:
        evaluate_loss(model, invalid_batch)
    except ValueError:
        pass
    else:
        raise AssertionError("无有效监督的评估批次应失败")
    assert model.training, "评估失败后也必须恢复调用前模式"
    assert all(torch.equal(saved, parameter) for saved, parameter in zip(parameters_before, model.parameters())), "评估不应修改参数"


def _assert_gradient_accumulation_equivalence(train_batch):
    """Accumulation over equal-size micro-batches should be approximately equivalent to a one-shot update on the same effective batch."""
    accumulated_model = TinyCausalLM(vocab_size=64, hidden_size=32)
    full_batch_model = TinyCausalLM(vocab_size=64, hidden_size=32)
    full_batch_model.load_state_dict(accumulated_model.state_dict())
    accumulated_optimizer = torch.optim.SGD(accumulated_model.parameters(), lr=0.01)
    full_batch_optimizer = torch.optim.SGD(full_batch_model.parameters(), lr=0.01)
    run_finetuning_experiment(accumulated_model, accumulated_optimizer, train_batch, accum_steps=2, num_updates=1, eval_every=1)
    full_batch_optimizer.zero_grad()
    logits = full_batch_model(train_batch["input_ids"], train_batch.get("attention_mask"))
    compute_sft_loss(logits, train_batch["labels"], train_batch.get("attention_mask")).backward()
    full_batch_optimizer.step()
    for accumulated, full_batch in zip(accumulated_model.parameters(), full_batch_model.parameters()):
        assert torch.allclose(accumulated, full_batch, atol=1e-6, rtol=1e-5), "梯度累积与完整批次更新不等价"


def _assert_training_update_and_report(train_batch, val_batch):
    """Repeated samples should produce effective updates, and the scheduler and history should record only by update."""
    model = TinyCausalLM(vocab_size=64, hidden_size=32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda update: 1.0 / (1.0 + 0.01 * update))
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    report = run_finetuning_experiment(model, optimizer, train_batch, val_batch, accum_steps=2, num_updates=30, eval_every=10, scheduler=scheduler)
    assert any(not torch.equal(before[name], parameter.detach()) for name, parameter in model.named_parameters()), "参数没有更新"
    assert len(optimizer.state) > 0, "完成有效 update 后应建立 optimizer state"
    assert scheduler.last_epoch == 30, "scheduler 应按有效 update 推进"
    assert len(report["history"]) >= 3, "训练过程应记录评估 history"
    assert report["final_train_loss"] < report["initial_train_loss"], "train loss 没有下降"
    assert torch.isfinite(torch.tensor(report["final_val_loss"])), "验证损失应为有限值"
    assert [row["step"] for row in report["history"]] == [1, 10, 20, 30]



def _assert_token_weighted_accumulation():
    """Use micro-batches with different target counts to compare against the full batch and the old equal-weight average."""
    samples = [([1, 2, 3], [4])] * 2 + [([1, 2, 3], [4, 5, 6, 7])] * 2
    batch = collate_sft_batch(samples, max_len=9)
    counts = [count_supervised_targets(batch["labels"][i:i + 2]) for i in (0, 2)]
    assert counts == [4, 10]
    for empty_first in (False, True):
        current = {key: value.clone() for key, value in batch.items()}
        if empty_first:
            current["labels"][:2] = -100
        torch.manual_seed(37)
        full = TinyCausalLM()
        weighted = TinyCausalLM()
        old_mean = TinyCausalLM()
        weighted.load_state_dict(full.state_dict())
        old_mean.load_state_dict(full.state_dict())
        full_optimizer = torch.optim.SGD(full.parameters(), lr=0.1)
        weighted_optimizer = torch.optim.SGD(weighted.parameters(), lr=0.1)
        compute_sft_loss(full(current["input_ids"]), current["labels"], current["attention_mask"]).backward()
        full_optimizer.step()
        run_finetuning_experiment(weighted, weighted_optimizer, current, num_updates=1)
        for expected, actual in zip(full.parameters(), weighted.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
        if not empty_first:
            for start in (0, 2):
                micro = {key: value[start:start + 2] for key, value in current.items()}
                (compute_sft_loss(old_mean(micro["input_ids"]), micro["labels"], micro["attention_mask"]) / 2).backward()
            assert any(
                not torch.allclose(old.grad, expected.grad, atol=1e-6, rtol=1e-5)
                for old, expected in zip(old_mean.parameters(), full.parameters())
            ), "反例必须区分旧的等权平均"
            torch.optim.SGD(old_mean.parameters(), lr=0.1).step()
            assert any(
                not torch.allclose(old, expected, atol=1e-6, rtol=1e-5)
                for old, expected in zip(old_mean.parameters(), full.parameters())
            )


def _assert_invalid_update_inputs(train_batch):
    """Reject empty-supervision logical batches and invalid update configurations, keeping parameters unchanged."""
    model = TinyCausalLM()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = [p.detach().clone() for p in model.parameters()]
    empty = {**train_batch, "labels": torch.full_like(train_batch["labels"], -100)}
    cases = [(empty, {})]
    cases += [(train_batch, {name: value}) for name in ("accum_steps", "num_updates", "eval_every") for value in (0, -1, 1.5, True)]
    for batch, kwargs in cases:
        try:
            run_finetuning_experiment(model, optimizer, batch, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("无效配置应在参数更新前失败")
    assert all(torch.equal(p, saved) for p, saved in zip(model.parameters(), before))


def test_end_to_end_finetuning():
    """Run the supervision counting, gradient weighting, evaluation isolation, and update clock tests."""
    torch.manual_seed(7)
    train_batch, val_batch = _build_sft_case()
    _assert_sft_batch_contract(train_batch)
    _assert_next_token_loss()
    _assert_evaluation_state(train_batch)
    _assert_gradient_accumulation_equivalence(train_batch)
    _assert_token_weighted_accumulation()
    _assert_invalid_update_inputs(train_batch)
    _assert_training_update_and_report(train_batch, val_batch)
    print("PASSED: 有效词元加权、评估隔离及更新时钟核对通过。")


test_end_to_end_finetuning()

```

## CPU Run Record

The tests check the loss, gradients, parameters, and update numbers separately. First read which location passed or failed, then inspect the corresponding assertion: the variable-length response comparison uses the same initial parameters and the same logical batch; the repeated-sample training checks that the parameters really update and that the optimizer, scheduler, and records keep the same clock.

| Check item | Test source | Passing condition |
|:---|:---|:---|
| Supervision reduction | `_assert_next_token_loss` | The loss after next-token alignment agrees with manual cross-entropy |
| Token weighting | `_assert_token_weighted_accumulation` | Gradients and parameters of variable-length and empty-supervision micro-batches agree with the full batch; the old equal-weight average differs |
| Evaluation isolation | `_assert_evaluation_state` | The mode is restored, parameters and existing gradients stay unchanged, and an abnormal exit also restores them |
| Updates and records | `_assert_training_update_and_report` | Parameters change and optimizer state is established; after 30 updates the scheduler has advanced 30 times, and the record numbers are 1, 10, 20, 30 |
| Loss records | The `report` returned above | The final loss on repeated training samples decreases, and the validation loss on independent responses is finite |

To inspect the actual curve, read the initial and final losses and the `history` from the `report` returned by `run_finetuning_experiment(...)`. The CPU results above explain the update mechanism on a tiny deterministic model; the GPU resource cost and task quality are compared in Step 5 and in later projects respectively.

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code yourself and get the tests passing first, and fill in the CPU run record.<br>
> If you are running in Colab and get stuck without any idea, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Analysis

### Code


```python
def build_sft_batch(prompt_ids, response_ids, pad_id=0, eos_id=2, max_len=10):
    """Assemble one SFT sample and return fixed-length inputs, masks, and supervision labels.

    The prompt only provides context; the response and the end marker provide the supervision targets; padding positions produce no loss.
    """
    response_with_eos = response_ids + [eos_id]
    input_ids = prompt_ids + response_with_eos
    labels = [-100] * len(prompt_ids) + response_with_eos

    if len(input_ids) > max_len:
        input_ids = input_ids[:max_len]
        labels = labels[:max_len]
    if not any(label != -100 for label in labels):
        raise ValueError("截断后没有有效监督 token")

    attention_mask = [1] * len(input_ids)
    pad_len = max_len - len(input_ids)
    input_ids = input_ids + [pad_id] * pad_len
    attention_mask = attention_mask + [0] * pad_len
    labels = labels + [-100] * pad_len

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def collate_sft_batch(samples, pad_id=0, eos_id=2, max_len=10):
    """Stack multiple fixed-length SFT samples into a batch."""
    items = [build_sft_batch(prompt, response, pad_id=pad_id, eos_id=eos_id, max_len=max_len) for prompt, response in samples]
    return {key: torch.stack([item[key] for item in items], dim=0) for key in items[0]}


class TinyCausalLM(nn.Module):
    """Minimal language model for validating the training interface."""
    def __init__(self, vocab_size=64, hidden_size=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.rnn = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids, attention_mask=None):
        x = self.embedding(input_ids)
        hidden, _ = self.rnn(x)
        logits = self.lm_head(hidden)
        return logits


def count_supervised_targets(labels, attention_mask=None):
    """Count the targets that participate in supervision after next-token alignment."""
    targets = labels[..., 1:]
    valid = targets != -100
    if attention_mask is not None:
        valid = valid & (attention_mask[..., 1:] != 0)
    return int(valid.sum().item())


def compute_sft_loss_terms(logits, labels, attention_mask=None):
    """Return the loss total and count of valid supervision targets."""
    targets = labels[..., 1:].contiguous()
    if attention_mask is not None:
        targets = targets.masked_fill(attention_mask[..., 1:] == 0, -100)
    count = count_supervised_targets(labels, attention_mask)
    if count == 0:
        raise ValueError("当前批次没有有效监督词元")
    loss_sum = nn.functional.cross_entropy(
        logits[..., :-1, :].reshape(-1, logits.size(-1)),
        targets.reshape(-1), ignore_index=-100, reduction="sum",
    )
    return loss_sum, count


def compute_sft_loss(logits, labels, attention_mask=None):
    """Reduce the loss total by the number of valid supervision tokens."""
    loss_sum, count = compute_sft_loss_terms(logits, labels, attention_mask)
    return loss_sum / count


def evaluate_loss(model, batch):
    """Compute one batch with the training loss reused and no gradient recording."""
    # ==========================================
    # TODO 1: Restore the pre-call mode after gradient-free evaluation
    # ==========================================
    was_training = model.training  # The skeleton saves the pre-call state so that abnormal paths do not pollute the model mode.
    try:
        model.eval()
        with torch.no_grad():
            logits = model(batch["input_ids"], batch.get("attention_mask"))
            loss = compute_sft_loss(logits, batch["labels"], batch.get("attention_mask"))
    finally:
        model.train(was_training)
    return float(loss.item())


def run_finetuning_experiment(model, optimizer, train_batch, val_batch=None, accum_steps=2, num_updates=40, eval_every=10, scheduler=None):
    """
    Train on a small batch of samples and validate gradient accumulation, parameter updates, optional learning-rate scheduling, and train / val reporting.

    Before each parameter write-back, accumulate gradients by the valid supervision token total of the logical batch.
    """
    for name, value in (("accum_steps", accum_steps), ("num_updates", num_updates), ("eval_every", eval_every)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} 必须为正整数")
    logical_token_count = count_supervised_targets(
        train_batch["labels"], train_batch.get("attention_mask")
    )
    if logical_token_count == 0:
        raise ValueError("逻辑批次没有有效监督词元")
    if train_batch["input_ids"].size(0) % accum_steps != 0:
        raise ValueError("批次大小必须能被累积步数整除")

    report = {
        "initial_train_loss": evaluate_loss(model, train_batch),
        "initial_val_loss": evaluate_loss(model, val_batch) if val_batch is not None else None,
        "final_train_loss": None,
        "final_val_loss": None,
        "history": [],
    }
    micro_size = train_batch["input_ids"].size(0) // accum_steps
    for step in range(1, num_updates + 1):
        model.train()
        optimizer.zero_grad()
        for idx in range(accum_steps):
            start, end = idx * micro_size, (idx + 1) * micro_size
            mb = {key: value[start:end] for key, value in train_batch.items()}
            if count_supervised_targets(mb["labels"], mb.get("attention_mask")) == 0:
                continue
            logits = model(mb["input_ids"], mb.get("attention_mask"))
            loss_sum, _ = compute_sft_loss_terms(
                logits, mb["labels"], mb.get("attention_mask")
            )
            # ==========================================
            # TODO 2: Scale the micro-batch loss and backpropagate
            # ==========================================
            scaled_loss = loss_sum / logical_token_count
            scaled_loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        if step == 1 or step % eval_every == 0 or step == num_updates:
            record = {"step": step, "train_loss": evaluate_loss(model, train_batch)}
            if val_batch is not None:
                record["val_loss"] = evaluate_loss(model, val_batch)
            report["history"].append(record)
    report["final_train_loss"] = evaluate_loss(model, train_batch)
    report["final_val_loss"] = evaluate_loss(model, val_batch) if val_batch is not None else None
    return report

```

### Analysis

#### TODO 1: Keep evaluation state isolated

- Evaluation reuses the training supervision positions and loss reduction, but only reads parameters. Save the mode first, switch to evaluation mode, and disable gradient recording; restore the mode through `finally`, so it is also restored when the loss computation raises an exception.
- `_assert_evaluation_state` enters from training mode and evaluation mode separately and checks existing gradients and the abnormal path. The validation set uses different responses; its loss only needs to be recorded validly, and whether it decreases is left to the quality evaluation.

#### TODO 2: Form one effective update

- Each micro-batch loss total is divided by the valid target count of the entire logical batch and then backpropagated. The shared denominator gives every token the same weight; empty-supervision micro-batches are skipped, and at the end of the logical batch the parameters and scheduler still each advance once.
- `_assert_token_weighted_accumulation` compares the gradients and parameters against the full batch using 4 and 10 targets, and confirms that the old equal-weight average differs. `_assert_training_update_and_report` then checks the optimizer state, the learning-rate clock, and the record numbers.

<a id="framework-check"></a>

## Framework Consistency Check (Optional)

Using the same model, micro-batches, and optimizer configuration, compare the effective-update behavior of the Step 4 teaching training loop, Accelerate gradient accumulation, and TRL `SFTTrainer`.

| Item checked | Step 4 teaching implementation | Mature framework CPU path | Shared input and passing condition |
| --- | --- | --- | --- |
| Accumulation boundary | Calls `optimizer.step()` once after two micro-batches | `accumulate` and `sync_gradients` control the write-back | Parameters are unchanged after the first micro-batch and change after the second |
| Final parameters | Divides the micro-batch loss total by the logical-batch target count | Compensates for Accelerate's automatic accumulation scaling, then uses the same token denominator | After updates with 4 and 10 target micro-batches, the parameters of the two paths agree |
| Update clock | The scheduler advances by effective update | Accelerate advances the scheduler only when `sync_gradients=True` | Both schedulers advance only once |
| Trainer effective update | This section's loop updates parameters per logical batch | `SFTTrainer.train()` executes one training step | `global_step=1` and the model parameters change; this item checks the update wiring, and the numerical equivalence of token weighting is checked by the previous item |


```python
import copy
import tempfile
from importlib.metadata import version

try:
    from accelerate import Accelerator
    from datasets import Dataset
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    from trl import SFTConfig, SFTTrainer
except ImportError:
    framework_check = {
        "status": "skipped",
        "reason": "请使用 PT-CPU 环境运行本单元",
        "check_kind": "framework_conformance",
    }
else:
    def check_accelerate_training_control():
        """Compare the accumulation boundary and effective update of this section's loop with Accelerate."""
        torch.manual_seed(23)
        train_samples = [([1, 2, 3], [4])] * 2 + [([1, 2, 3], [4, 5, 6, 7])] * 2
        train_batch = collate_sft_batch(train_samples, pad_id=0, eos_id=2, max_len=9)
        reference_model = TinyCausalLM(vocab_size=64, hidden_size=32)
        accelerated_model = copy.deepcopy(reference_model)

        reference_optimizer = torch.optim.SGD(reference_model.parameters(), lr=0.01)
        reference_scheduler = torch.optim.lr_scheduler.LambdaLR(reference_optimizer, lr_lambda=lambda _: 1.0)
        run_finetuning_experiment(
            reference_model, reference_optimizer, train_batch,
            accum_steps=2, num_updates=1, eval_every=1, scheduler=reference_scheduler,
        )

        accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
        accelerated_optimizer = torch.optim.SGD(accelerated_model.parameters(), lr=0.01)
        accelerated_model, accelerated_optimizer = accelerator.prepare(
            accelerated_model, accelerated_optimizer
        )
        accelerated_scheduler = torch.optim.lr_scheduler.LambdaLR(
            accelerated_optimizer, lr_lambda=lambda _: 1.0
        )
        initial_parameters = [parameter.detach().clone() for parameter in accelerated_model.parameters()]
        parameter_snapshots = []
        sync_flags = []
        micro_size = train_batch["input_ids"].size(0) // 2
        accelerated_optimizer.zero_grad()
        logical_token_count = count_supervised_targets(train_batch["labels"], train_batch["attention_mask"])

        for index in range(2):
            start, end = index * micro_size, (index + 1) * micro_size
            micro_batch = {key: value[start:end] for key, value in train_batch.items()}
            with accelerator.accumulate(accelerated_model):
                logits = accelerated_model(
                    micro_batch["input_ids"], micro_batch.get("attention_mask")
                )
                loss_sum, _ = compute_sft_loss_terms(
                    logits, micro_batch["labels"], micro_batch.get("attention_mask")
                )
                # backward automatically divides by the accumulation steps; after compensation, every token still shares the logical-batch denominator.
                accelerator.backward(loss_sum * accelerator.gradient_accumulation_steps / logical_token_count)
                # Accelerate intercepts the parameter write-back on non-synchronized micro-batches, so both paths still share the same effective-update boundary.
                accelerated_optimizer.step()
                if accelerator.sync_gradients:
                    accelerated_scheduler.step()
                accelerated_optimizer.zero_grad()
                sync_flags.append(bool(accelerator.sync_gradients))
            parameter_snapshots.append(
                [parameter.detach().clone() for parameter in accelerated_model.parameters()]
            )

        unwrapped_model = accelerator.unwrap_model(accelerated_model)
        reference_parameters = list(reference_model.parameters())
        accelerated_parameters = list(unwrapped_model.parameters())
        checks = {
            "sync_boundary_match": sync_flags == [False, True],
            "no_early_parameter_update": all(
                torch.equal(before, after)
                for before, after in zip(initial_parameters, parameter_snapshots[0])
            ),
            "parameter_updated_after_accumulation": any(
                not torch.equal(before, after)
                for before, after in zip(initial_parameters, parameter_snapshots[1])
            ),
            "final_parameters_match": all(
                torch.allclose(reference, accelerated, atol=1e-6, rtol=1e-5)
                for reference, accelerated in zip(reference_parameters, accelerated_parameters)
            ),
            "scheduler_update_count_match": (
                reference_scheduler.last_epoch == accelerated_scheduler.last_epoch == 1
            ),
        }
        accelerator.free_memory()
        return {
            "status": "passed" if all(checks.values()) else "failed",
            "check_kind": "framework_conformance",
            "versions": {"torch": torch.__version__, "accelerate": version("accelerate")},
            "checks": checks,
        }


    def check_sft_trainer_path():
        """Check a single effective update of SFTTrainer using in-memory data."""
        tokenizer_backend = Tokenizer(
            WordLevel(
                {"<pad>": 0, "<eos>": 1, "<unk>": 2, "hello": 3, "world": 4, "answer": 5},
                unk_token="<unk>",
            )
        )
        tokenizer_backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer_backend,
            pad_token="<pad>", eos_token="<eos>", unk_token="<unk>",
        )
        torch.manual_seed(29)
        model = GPT2LMHeadModel(GPT2Config(
            vocab_size=len(tokenizer), n_layer=1, n_head=1, n_embd=16, n_positions=32,
            bos_token_id=1, eos_token_id=1, pad_token_id=0,
        ))
        dataset = Dataset.from_dict({"text": ["hello world answer", "hello answer world"]})
        initial_parameters = [parameter.detach().clone() for parameter in model.parameters()]

        with tempfile.TemporaryDirectory(prefix="sft-conformance-") as output_dir:
            args = SFTConfig(
                output_dir=output_dir, use_cpu=True, bf16=False, fp16=False, report_to="none",
                dataset_text_field="text", max_length=16,
                per_device_train_batch_size=2, max_steps=1, learning_rate=0.01,
                logging_strategy="no", save_strategy="no",
            )
            trainer = SFTTrainer(
                model=model, args=args, train_dataset=dataset, processing_class=tokenizer
            )
            trainer.train()

        return {
            "single_step_completed": trainer.state.global_step == 1,
            "parameters_updated": any(
                not torch.equal(before, after)
                for before, after in zip(initial_parameters, model.parameters())
            ),
        }


    accelerate_result = check_accelerate_training_control()
    sft_trainer_checks = check_sft_trainer_path()
    combined_checks = {
        **{f"accelerate_{name}": passed for name, passed in accelerate_result["checks"].items()},
        **{f"sft_trainer_{name}": passed for name, passed in sft_trainer_checks.items()},
    }
    framework_check = {
        "status": "passed" if all(combined_checks.values()) else "failed",
        "check_kind": "framework_conformance",
        "versions": {
            "torch": torch.__version__, "accelerate": version("accelerate"),
            "transformers": version("transformers"), "trl": version("trl"),
        },
        "framework_paths": ["Accelerator.accumulate", "SFTTrainer.compute_loss", "SFTTrainer.train"],
        "checks": combined_checks,
    }
    if framework_check["status"] != "passed":
        failed = [name for name, passed in combined_checks.items() if not passed]
        raise AssertionError(f"SFT 框架一致性核对失败：{failed}")
    print("✅ Accelerate 更新控制与 TRL SFTTrainer 路径一致。")
```

<a id="gpu-experiment"></a>
## Step 5: Optional GPU experiment — real SFT effective updates and training state

The CPU experiment confirms that the SFT loss is already connected to evaluation isolation and effective updates. The GPU experiment migrates the same training control to a real model and instruction data, compares the fixed training-set and validation-set losses before and after the update, and records update time, supervision Tokens, and peak memory.

| Learning question | Already confirmed on CPU | To confirm on GPU |
|---|---|---|
| Whether the SFT loss can form an effective update on a real model | Loss wiring, evaluation isolation, and the effective-update clock | Valid supervision Tokens under a real tokenizer, paired losses before and after training, resource cost, and failure states |

<a id="gpu-experiment-setup"></a>
### 5.1 Environment and fixed workload

This experiment uses [`PT-SFT-CUDA`](../gpu_environment_assets.md#pt-sft-cuda). On the first run, first complete the [post-training experiment Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-sft-cuda-quickstart); an existing environment only needs to be activated, pass the Profile preflight, and launch JupyterLab from the same interpreter. The page, workload, and result states are described in the [post-training optimization experiment asset table](../topic_discussion/post_training_optimization/experiment_assets.md). The reference memory is 8 GiB, and the default model runs on a single card that supports BF16; if memory is insufficient, first reduce the sequence length, and do not modify the model, sample count, and update count at the same time.

| Configuration layer | Fixed conditions in this section | Modification rule |
|:---|:---|:---|
| Runtime environment | `PT-SFT-CUDA`; a single NVIDIA GPU | Do not mix with vLLM, quantized serving, or distributed environments |
| Model and data | `Qwen/Qwen2.5-0.5B`; `tatsu-lab/alpaca` | 5.2 automatically resolves and records the actual model and data commit versions |
| Data split | Fixed sample of 32 records; 24 for training, 8 for validation | The two sets are isolated by sample ID, and the same samples are reused before and after the model update |
| Workload | batch 1; length 256; 8 effective updates | A normal re-measurement changes only the run label; a stress experiment creates a separate workload version |
| Paired variables | The same initialized model: before update → after update | tokenizer, template, labels, data, dtype, and evaluation function stay unchanged |
| Result asset | `benchmarks/results/pt_sft_training/pt-sft-training_<run_label>.json` | Records versions, supervision Tokens, loss, time, memory, failures, and decisions |

`dry_run` only registers the experiment protocol; only `real_gpu` downloads the fixed snapshot and performs training; this mechanism experiment saves only the result JSON and does not save a deployable checkpoint.


```python
# Learner entry point: a normal re-measurement usually changes only these two items.
RUN_MODE = "dry_run"  # Default is dry_run; change to real_gpu to perform real SFT updates.
RUN_LABEL = "default"  # Default is default; for a formal re-measurement, change to a unique label to avoid overwriting results with the same name.

# Model and data sources: 5.2 automatically resolves main and records it as the commit actually used this time.
MODEL_ID = "Qwen/Qwen2.5-0.5B"  # Use the base model to avoid mixing existing instruction ability into the minimal SFT evidence.
MODEL_REVISION = "main"  # Requested model revision; may be a branch, tag, or commit hash.
DATASET_ID = "tatsu-lab/alpaca"  # Data source with fixed instruction / input / output fields.
DATASET_REVISION = "main"  # Requested data revision; 5.2 records the resolved commit.

# Fixed workload: keep unchanged for a normal re-measurement; increment WORKLOAD_VERSION after changing it.
ENVIRONMENT_PROFILE = "PT-SFT-CUDA"  # Must first pass the Profile preflight of the same name.
WORKLOAD_ID = "pt-sft-training"  # Fixed workload identity.
WORKLOAD_VERSION = "v1"  # v1 fixes the supervision boundary, the split, and the paired evaluation before and after training.
TOTAL_SAMPLES = 32  # Total number of fixed samples; the training and validation sets are isolated from it.
TRAIN_SAMPLES = 24  # Used for parameter updates and paired training-set evaluation.
MAX_LENGTH = 256  # Maximum number of Tokens after merging prompt and response.
BATCH_SIZE = 1  # Micro-batch size sent to the GPU at one time.
UPDATES = 8  # Number of effective optimizer updates.
LEARNING_RATE = 2e-5  # Full-parameter SFT learning rate.
SEED = 42  # Fixes sampling, data order, and model random state.
LOCAL_FILES_ONLY = False  # Default is False; change to True when the model and data are already cached and you need to run offline.

OUTPUT_RELATIVE_PATH = f"benchmarks/results/pt_sft_training/{WORKLOAD_ID}_{RUN_LABEL}.json"  # Derived from the run label; no need to fill in an absolute path by hand.
```

### 5.2 Execute the paired before/after training experiment and write JSON

The execution cell resolves the fixed commit versions of the model and data, constructs labels that supervise only the response / EOS, and compares the losses before and after the update on the same training set and validation set. The result also records supervision Tokens, truncation, update time, peak memory, failure stage, and decision, and does not extrapolate a few updates into an improvement in task ability.


```python
# 5.2 reads the single configuration from 5.1, runs the real paired before/after SFT training experiment, and saves JSON.
import gc
import platform
import random
import time

import torch
from tools.notebook_runtime import failure_record, hash_ids, package_version, resolve_model_commit, save_json, stable_sample
from tools.project_runtime import resolve_project_root
from tools.training_mechanism_runtime import cuda_hardware_snapshot, median_and_p95

REPO_ROOT = resolve_project_root()
OUTPUT_PATH = REPO_ROOT / OUTPUT_RELATIVE_PATH
result = {
    "schema_version": "post-training-mechanism-gpu/v1",
    "semantic_id": "PT-SFT-TRAINING",
    "environment_profile": ENVIRONMENT_PROFILE,
    "run_mode": RUN_MODE,
    "run_label": RUN_LABEL,
    "framework": {"python": platform.python_version(), "torch": torch.__version__, "transformers": package_version("transformers"), "datasets": package_version("datasets")},
    "hardware": {"cuda_available": torch.cuda.is_available(), "cuda": torch.version.cuda},
    "model": {"id": MODEL_ID, "requested_revision": MODEL_REVISION, "resolved_commit": None},
    "dataset": {"id": DATASET_ID, "requested_revision": DATASET_REVISION, "resolved_commit": None, "train_ids_hash": None, "evaluation_ids_hash": None},
    "workload": {"id": WORKLOAD_ID, "version": WORKLOAD_VERSION, "total_samples": TOTAL_SAMPLES, "train_samples": TRAIN_SAMPLES, "evaluation_samples": TOTAL_SAMPLES - TRAIN_SAMPLES, "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE, "updates": UPDATES, "learning_rate": LEARNING_RATE, "seed": SEED},
    "baseline": None, "candidate": None, "mechanism_metrics": None, "failure": None,
    "evidence_level": "dry_run", "decision": "not_measured",
}

execution_stage = "environment_preflight"
if RUN_MODE == "real_gpu":
    model = optimizer = None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("RUN_MODE=real_gpu，但 CUDA 不可用")
        if TRAIN_SAMPLES <= 0 or TRAIN_SAMPLES >= TOTAL_SAMPLES:
            raise ValueError("TRAIN_SAMPLES 必须位于 0 与 TOTAL_SAMPLES 之间")
        from datasets import load_dataset
        from huggingface_hub import HfApi
        from transformers import AutoModelForCausalLM, AutoTokenizer

        random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        execution_stage = "revision_resolution"
        model_commit, model_revision_source = resolve_model_commit(MODEL_ID, MODEL_REVISION, local_files_only=LOCAL_FILES_ONLY)
        if LOCAL_FILES_ONLY:
            dataset_commit, dataset_revision_source = DATASET_REVISION, "local_cache_requested_revision"
        else:
            dataset_commit = HfApi().dataset_info(DATASET_ID, revision=DATASET_REVISION).sha
            dataset_revision_source = "huggingface_hub_api"
        result["model"].update({"resolved_commit": model_commit, "resolution_source": model_revision_source})
        result["dataset"].update({"resolved_commit": dataset_commit, "resolution_source": dataset_revision_source})

        execution_stage = "dataset_and_supervision"
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=model_commit, local_files_only=LOCAL_FILES_ONLY)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        source = load_dataset(DATASET_ID, split="train", revision=dataset_commit)
        sampled, sampled_ids = stable_sample(source, TOTAL_SAMPLES * 2, SEED, text_column="output")

        def encode_record(record):
            instruction = str(record.get("instruction", "")).strip()
            context = str(record.get("input", "")).strip()
            response = str(record.get("output", "")).strip()
            prompt = f"### Instruction:\n{instruction}\n"
            if context:
                prompt += f"### Input:\n{context}\n"
            prompt += "### Response:\n"
            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            response_ids = tokenizer(response, add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
            input_ids = (prompt_ids + response_ids)[:MAX_LENGTH]
            labels = ([-100] * len(prompt_ids) + response_ids)[:MAX_LENGTH]
            supervised = sum(token != -100 for token in labels[1:])
            if supervised == 0:
                return None
            pad = MAX_LENGTH - len(input_ids)
            return {"input_ids": input_ids + [tokenizer.pad_token_id] * pad, "attention_mask": [1] * len(input_ids) + [0] * pad, "labels": labels + [-100] * pad, "supervised_tokens": supervised, "truncated": len(prompt_ids) + len(response_ids) > MAX_LENGTH}

        encoded, kept_ids = [], []
        for record, sample_id in zip(sampled, sampled_ids):
            item = encode_record(record)
            if item is not None:
                encoded.append(item)
                kept_ids.append(sample_id)
            if len(encoded) == TOTAL_SAMPLES:
                break
        if len(encoded) < TOTAL_SAMPLES:
            raise ValueError(f"有效监督样本不足：需要 {TOTAL_SAMPLES}，实际 {len(encoded)}")
        train_items, evaluation_items = encoded[:TRAIN_SAMPLES], encoded[TRAIN_SAMPLES:]
        train_ids, evaluation_ids = kept_ids[:TRAIN_SAMPLES], kept_ids[TRAIN_SAMPLES:]
        result["dataset"].update({"train_ids_hash": hash_ids(train_ids), "evaluation_ids_hash": hash_ids(evaluation_ids), "selection_seed": SEED})

        def batches(items):
            for start in range(0, len(items), BATCH_SIZE):
                chunk = items[start:start + BATCH_SIZE]
                yield {key: torch.tensor([item[key] for item in chunk], dtype=torch.long, device=device) for key in ("input_ids", "attention_mask", "labels")}

        def evaluate(items):
            model.eval()
            weighted_loss, token_count = 0.0, 0
            with torch.no_grad():
                for batch in batches(items):
                    count = int((batch["labels"][:, 1:] != -100).sum().item())
                    with torch.autocast("cuda", dtype=dtype):
                        loss = model(**batch).loss
                    weighted_loss += float(loss.item()) * count
                    token_count += count
            return weighted_loss / token_count, token_count

        execution_stage = "model_loading_and_baseline"
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=model_commit, local_files_only=LOCAL_FILES_ONLY, dtype=dtype).to(device)
        model.config.use_cache = False
        initial_train_loss, train_supervised_tokens = evaluate(train_items)
        initial_evaluation_loss, evaluation_supervised_tokens = evaluate(evaluation_items)
        result["baseline"] = {"name": "initial_model", "train_token_weighted_loss": initial_train_loss, "evaluation_token_weighted_loss": initial_evaluation_loss}

        execution_stage = "effective_updates"
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
        scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
        update_losses, update_times_ms = [], []
        train_batches = list(batches(train_items))
        for step in range(UPDATES):
            batch = train_batches[step % len(train_batches)]
            model.train()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.autocast("cuda", dtype=dtype):
                loss = model(**batch).loss
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            torch.cuda.synchronize()
            update_times_ms.append((time.perf_counter() - started) * 1000)
            update_losses.append(float(loss.detach().item()))

        execution_stage = "paired_evaluation"
        final_train_loss, _ = evaluate(train_items)
        final_evaluation_loss, _ = evaluate(evaluation_items)
        median_update_ms, p95_update_ms = median_and_p95(update_times_ms)
        truncated_samples = sum(item["truncated"] for item in encoded)
        train_decreased = final_train_loss < initial_train_loss
        evaluation_finite = bool(torch.isfinite(torch.tensor(final_evaluation_loss)))
        result.update({
            "hardware": cuda_hardware_snapshot(),
            "candidate": {"name": "full_parameter_sft_after_updates", "train_token_weighted_loss": final_train_loss, "evaluation_token_weighted_loss": final_evaluation_loss, "update_losses": update_losses},
            "mechanism_metrics": {"train_supervised_tokens": train_supervised_tokens, "evaluation_supervised_tokens": evaluation_supervised_tokens, "truncated_samples": truncated_samples, "median_update_ms": median_update_ms, "p95_update_ms": p95_update_ms, "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()), "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()), "train_loss_decreased": train_decreased, "evaluation_loss_finite": evaluation_finite},
            "evidence_level": "real_model_training_mechanism_benchmark",
            "decision": "accept_mechanism" if train_decreased and evaluation_finite else "tune",
        })
    except Exception as error:
        result["failure"] = failure_record(execution_stage, error)
        result["evidence_level"] = "failed_real_gpu_attempt"
        result["decision"] = "reject_until_fixed"
    finally:
        del optimizer, model
        gc.collect()
        torch.cuda.empty_cache()
elif RUN_MODE != "dry_run":
    raise ValueError("RUN_MODE 只能是 dry_run 或 real_gpu")

save_json(OUTPUT_PATH, result)
print(OUTPUT_PATH)
print(result["decision"], result["failure"])

```

### 5.3 Read the paired before/after training results

First check `failure`, then verify the model and data commit versions, sample identity, supervision Tokens, losses before and after training, update time, and memory. `accept_mechanism` only means that the final training loss is lower than the initial value and the final validation loss is finite; it does not mean that the validation loss passes a regression gate, nor that the model ability has improved.


```python
# 5.3 reads only the result generated by 5.2 for the current RUN_LABEL and does not fall back to other runs.
import json

if not OUTPUT_PATH.exists():
    print(f"尚未找到结果文件：{OUTPUT_PATH}")
else:
    record = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    summary = {
        "run_label": record.get("run_label"),
        "model_commit": record.get("model", {}).get("resolved_commit"),
        "dataset_commit": record.get("dataset", {}).get("resolved_commit"),
        "baseline": record.get("baseline"),
        "candidate": record.get("candidate"),
        "mechanism_metrics": record.get("mechanism_metrics"),
        "failure": record.get("failure"),
        "evidence_level": record.get("evidence_level"),
        "decision": record.get("decision"),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
```

### 5.4 Interpret the update, loss, and resource evidence

First check `failure`, the model and data versions, and sample identity; after confirming that the workload and comparison conditions agree, read the supervision contract, the losses before and after training, the resource cost, and the decision. The `rtx5070ti_sft_v1` measurement on the RTX 5070 Ti has connected the supervised training path.

| Observation item | Field read | Current result | Interpretation and action |
|:---|:---|:---|:---|
| Run and comparability | `failure`, model / dataset commit, the two `ids_hash` values | No failure; both model and data resolve to fixed commits | This result can serve as a mechanism snapshot of the same workload |
| Mechanism and path | `train_supervised_tokens`, `evaluation_supervised_tokens`, `truncated_samples` | 1445 / 351; 1 truncated | Response supervision is valid, and the truncation count is already part of the result contract |
| Loss finiteness and change | The two `token_weighted_loss` values of baseline / candidate | train 1.552 → 1.340; eval 1.654 → 1.634 | After eight updates the training loss decreases, and the final validation loss is finite; this mechanism experiment sets no validation-loss regression gate |
| Resources and performance | `median_update_ms`, `p95_update_ms`, peak memory | 98.5 / 173.0 ms; peak allocation about 4.66 GiB | Applies only to the current matrix of 0.5B, length 256, batch 1 |
| Evidence and decision | `failure`, `evidence_level`, `decision` | `accept_mechanism` | The current supervision update chain passes; project experiments continue to set a validation-loss regression gate and verify checkpoint delivery and independent task metrics |

## Related Reading

- [63. LoRA Variants Benchmark](../02_PyTorch_Algorithms/63_LoRA_Variants_Benchmark.md)
- [62. Instruction Fine-Tuning Project](../02_PyTorch_Algorithms/62_Instruction_Fine_Tuning_Project.md)
- [65. QLoRA Selection Project](../02_PyTorch_Algorithms/65_QLoRA_Selection_Project.md)
- [73. Training Performance Analysis](../02_PyTorch_Algorithms/73_Training_Performance_Analysis.md)
- [Hugging Face Transformers: causal language modeling](https://huggingface.co/docs/transformers/tasks/language_modeling)
- [TRL SFTTrainer documentation](https://huggingface.co/docs/trl/sft_trainer)
