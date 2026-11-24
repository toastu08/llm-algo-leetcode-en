# 11. Gradient Accumulation | 梯度累积

**Difficulty:** Medium | **Environment:** [CPU-first, GPU optional](#runtime-environment) | **Tags:** `training control`, `gradient accumulation`, `effective batch` | **Audience:** learners of training mechanisms

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/11_Gradient_Accumulation.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

When memory is insufficient, you do not necessarily have to reduce the amount of data seen by one parameter update. Gradient accumulation splits one logical batch into multiple micro-batches: each micro-batch completes a forward pass and a backward pass, and the gradients are retained temporarily; after accumulation completes, one parameter update is performed. What this reduces is the activation peak of a single computation, not the long-term residency of parameters, gradients, or optimizer state.

This section explains the relationship among micro-batches, the effective batch, and one parameter update, and verifies when an accumulated update can align with a full batch. After completing it, you will be able to distinguish the computation batch from the update batch and establish a unified update convention for subsequent learning-rate scheduling and end-to-end training.
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) by default and runs the [Step 4 questions and tests](#mechanism-practice).
- **Framework check:** Uses [`TRAIN-CPU`](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cpu-quickstart); after completing Step 4, run the [framework consistency check](#framework-check).
- **Real GPU measurement:** Uses `TRAIN-CUDA-MECHANISM`; configure and run it according to the instructions in [Step 5](#gpu-experiment).

---
## Prerequisite Reading

**Overview:** First understand how the optimizer reads gradients and writes them back to parameters, then see how multiple micro-batches compose one effective update.
- [P0: 11. PyTorch Optimizers and Loss](../00_Prerequisites/11_PyTorch_Optimizers_and_Loss.md)
- [P0: 12. PyTorch Data Interface and Training Lifecycle](../00_Prerequisites/12_PyTorch_Minimal_Training_Interface.md)

---
## Step 1: When do multiple micro-batches form one parameter update

One logical batch can be split into multiple micro-batches. A micro-batch is the unit of computation for a single forward pass and backward pass; the effective batch is all the samples accumulated by one parameter update; only after all the micro-batches required by this round have contributed gradients is one effective update formed.

| Object | What it represents | Relationship under gradient accumulation |
|:---|:---|:---|
| Micro-batch | Samples processed by a single forward and backward pass | Determines the activation peak of a single computation |
| Accumulation count | How many micro-batch computations one logical update contains | Determines the number of gradient summations |
| Effective batch | Total samples seen by one parameter update | Micro-batch size × accumulation count |
| Parameter update | One event in which gradients are written back to parameters | Exactly once per effective batch |

![Gradient accumulation overview](../public/02_PyTorch_Algorithms/11_gradient_accumulation_overview.svg)
## Step 2: Which part of memory does gradient accumulation change

After splitting one logical batch, activations are established for only one micro-batch at a time, so the peak of a single computation usually drops. Parameters, gradients, and optimizer state still remain resident across all micro-batches; the accumulated gradients are also retained until this effective update completes.

| State object | Behavior across micro-batches | Observation focus |
|:---|:---|:---|
| Activations | Can be released after the current micro-batch's backward pass completes | Activation peak of a single computation |
| Parameters and optimizer state | Remain resident throughout the entire training run | Long-term memory occupancy |
| Gradient buffer | Accumulates continuously across multiple micro-batches | Cannot be cleared early before an effective update |
| Inputs and supervision targets | Enter the model in batches | All fields must be split synchronously |
## Step 3: How to keep the same update semantics as a full batch

Suppose the full batch is evenly divided into $K$ micro-batches, and each micro-batch computes the sample-mean loss. For the accumulated gradients to align with the full batch's mean gradient, the gradient weight of the $i$-th micro-batch should be $1/K$. If the micro-batch sizes are unequal, the weight should instead be $n_i/N$, where $n_i$ is the number of samples in the current micro-batch and $N$ is the total number of samples in the effective batch.

$$
\nabla L = \sum_{i=1}^{K} \frac{n_i}{N}\nabla L_i,\qquad N=\sum_{i=1}^{K}n_i.
$$

When all micro-batches are of equal length, i.e. $n_i=N/K$, the above formula reduces to $\nabla L=\frac{1}{K}\sum_{i=1}^{K}\nabla L_i$. Here $L_i$ is the sample-mean loss of the $i$-th micro-batch, and $n_i/N$ is its weight in the full batch's mean gradient.

| Alignment condition | Approach | Result when not satisfied |
|:---|:---|:---|
| Samples and order | Both paths use the same set of samples and order | Different gradient sources; not comparable |
| Input fields | Inputs, masks, and supervision targets use the same slice range | Samples and supervision targets are misaligned |
| Loss convention | Both paths use the same sum or mean convention | Different gradient scales |
| Gradient weights | Equal-length micro-batches use $1/K$; unequal ones use $n_i/N$ | Accumulated gradients cannot represent the full batch's mean gradient |
| Update boundary | Update only once after all micro-batches contribute gradients | The number of parameter updates changes |
| Randomness and batch-statistics state | Both paths maintain comparable random state and batch-statistics semantics | Even with identical samples, strict equivalence may be impossible |

![Update equivalence conditions for a full batch and gradient accumulation](../public/02_PyTorch_Algorithms/11_gradient_accumulation_equivalence.svg)
<a id="mechanism-practice"></a>

## Step 4: Implement the accumulation boundary and equivalent gradient update

The problem area reproduces one accumulated update with a fixed-size logical batch. The skeleton provides the model, loss computation, backward call, parameter update, and log aggregation; learners only complete the synchronized slice boundaries, the mean-loss scaling, and the effective update boundary. The tests check field alignment, update equivalence, boundary judgment, and invalid inputs respectively.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Synchronously split the micro-batch<br>`slice_micro_batch` | Compute the current slice boundary and split all fields synchronously | Slices are contiguous and non-overlapping, and all fields use the same range | `test_micro_batch_slicing` checks content and shape |
| TODO 2: Scale the mean loss<br>`train_step_with_accumulation` | Convert the current micro-batch loss into its gradient weight in the effective batch | Equal-length micro-batches use $1/K$, and the recorded value still keeps the original loss convention | `test_accumulated_update_equivalence` compares against the full batch |
| TODO 3: Identify the effective update boundary<br>`is_update_boundary` | Judge whether the number of completed micro-batches constitutes one effective update | Only integer multiples of the accumulation count return true | `test_update_boundary` checks the boundary and the number of parameter updates |

```python
import copy
import torch
import torch.nn as nn

```


```python
class TinyRegressor(nn.Module):
    """Minimal regression model for comparing full-batch and gradient-accumulation update results."""
    def __init__(self, in_dim=4, out_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.ReLU(),
            nn.Linear(16, out_dim),
        )

    def forward(self, x):
        """Accept an input of shape `[batch, in_dim]` and return the predictions."""
        return self.net(x)


def slice_micro_batch(batch: dict[str, torch.Tensor], idx: int, accum_steps: int):
    """Synchronously split any tensor dictionary aligned on the first dimension by micro-batch."""
    if accum_steps <= 0:
        raise ValueError("accum_steps 必须为正数")
    if idx < 0 or idx >= accum_steps:
        raise IndexError("micro-batch idx 超出范围")
    batch_size = next(iter(batch.values())).size(0)
    if any(value.size(0) != batch_size for value in batch.values()):
        raise ValueError("batch 字典中的 tensor 第一维必须一致")
    if batch_size % accum_steps != 0:
        raise ValueError("batch size 必须能被 accum_steps 整除")
    micro_size = batch_size // accum_steps
    # ==========================================
    # TODO 1: Synchronously split the micro-batch
    # ==========================================
    # start = ???  # Start position of the current micro-batch in the logical batch
    # end = ???  # End position of the current micro-batch, exclusive
    # micro_batch = ???  # All fields use the same [start:end] range
    raise NotImplementedError("TODO 1: 请同步切分当前微批次")
    return micro_batch


def train_step_full_batch(model, optimizer, x, y):
    """Complete one parameter update using the full batch, as the comparison baseline for gradient accumulation.

    The first dimension of `x` and `y` must be the same; returns the unscaled mean loss.
    """
    model.train()
    criterion = nn.MSELoss(reduction='mean')
    optimizer.zero_grad()
    pred = model(x)
    loss = criterion(pred, y)
    loss.backward()
    optimizer.step()
    return loss.detach().item()


def train_step_with_accumulation(model, optimizer, x, y, accum_steps=4):
    """Complete one logical update using multiple micro-batches.

    The first dimension of `x` and `y` must be consistent, and the batch size must be divisible by `accum_steps`.
    Returns the unscaled mean loss for comparison with the full batch; the scheduler should advance outside this function,
    immediately after this `optimizer.step()`.
    """
    if x.size(0) != y.size(0):
        raise ValueError("x 和 y 的 batch 维度必须一致")
    if accum_steps <= 0 or x.size(0) % accum_steps != 0:
        raise ValueError("accum_steps 必须为正数，且 batch size 必须能被整除")

    model.train()
    criterion = nn.MSELoss(reduction="mean")
    optimizer.zero_grad()
    batch = {"x": x, "y": y}
    total_loss = 0.0

    for idx in range(accum_steps):
        micro_batch = slice_micro_batch(batch, idx, accum_steps)
        xb, yb = micro_batch["x"], micro_batch["y"]
        micro_loss = criterion(model(xb), yb)
        # ==========================================
        # TODO 2: Scale the mean loss
        # ==========================================
        # scaled_loss = ???  # Weight of the current loss in the effective batch's mean gradient is 1 / accum_steps
        raise NotImplementedError("TODO 2: 请缩放当前微批次损失")
        scaled_loss.backward()
        total_loss += micro_loss.detach().item() / accum_steps

        if is_update_boundary(idx + 1, accum_steps):
            optimizer.step()
            optimizer.zero_grad()

    return total_loss


def is_update_boundary(completed_micro_steps: int, accum_steps: int):
    """Judge whether the number of completed micro-batches constitutes one effective update."""
    if completed_micro_steps <= 0 or accum_steps <= 0:
        raise ValueError("completed_micro_steps 和 accum_steps 必须为正数")
    # ==========================================
    # TODO 3: Identify the effective update boundary
    # ==========================================
    # update_now = ???  # True only when the completed count reaches the accumulation boundary
    raise NotImplementedError("TODO 3: 请判断有效更新边界")
    return update_now

```

## Test

```python
# Each test function corresponds to one mechanism or input boundary in Step 4.
def _build_accumulation_case():
    """Construct full-batch / accumulation comparison inputs with a fixed random seed."""
    torch.manual_seed(42)
    return torch.randn(8, 4), torch.randn(8, 2), TinyRegressor()


def test_micro_batch_slicing():
    """Verify TODO 1: all fields use the same contiguous slice range."""
    batch = {
        "input_ids": torch.arange(24).view(8, 3),
        "attention_mask": torch.ones(8, 3, dtype=torch.long),
        "labels": torch.arange(24).view(8, 3),
    }
    micro = slice_micro_batch(batch, idx=1, accum_steps=4)
    for name, value in batch.items():
        assert torch.equal(micro[name], value[2:4]), f"{name} 未同步切分"


def test_update_boundary():
    """Verify TODO 3: only integer multiples of the accumulation count form an effective update boundary."""
    observed = [is_update_boundary(step, 4) for step in range(1, 9)]
    assert observed == [False, False, False, True, False, False, False, True]


def test_accumulated_update_equivalence():
    """Verify TODO 2/3: the scaled accumulated update matches the full batch and occurs only once."""
    x, y, base_model = _build_accumulation_case()
    full_model, accum_model = copy.deepcopy(base_model), copy.deepcopy(base_model)
    full_opt = torch.optim.SGD(full_model.parameters(), lr=0.1)
    accum_opt = torch.optim.SGD(accum_model.parameters(), lr=0.1)
    accum_calls = [0]
    accum_step = accum_opt.step

    def counted_accum_step(*args, **kwargs):
        accum_calls[0] += 1
        return accum_step(*args, **kwargs)

    accum_opt.step = counted_accum_step
    loss_full = train_step_full_batch(full_model, full_opt, x, y)
    loss_accum = train_step_with_accumulation(accum_model, accum_opt, x, y, accum_steps=4)
    assert abs(loss_full - loss_accum) < 1e-6, "loss 记录口径不一致"
    assert accum_calls[0] == 1, "一次逻辑批次必须只更新一次"
    with torch.no_grad():
        assert torch.allclose(full_model(x), accum_model(x), atol=1e-6), "更新后的输出不一致"
    for full_param, accum_param in zip(full_model.parameters(), accum_model.parameters()):
        assert torch.allclose(full_param, accum_param, atol=1e-6), "参数更新不一致"


def test_gradient_accumulation_input_contract():
    """Verify that invalid accumulation counts, misaligned batches, and invalid boundaries are explicitly rejected."""
    x, y, base_model = _build_accumulation_case()
    for bad_steps in (0, 3):
        model = copy.deepcopy(base_model)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        try:
            train_step_with_accumulation(model, optimizer, x, y, bad_steps)
        except ValueError:
            continue
        raise AssertionError(f"accum_steps={bad_steps} 应被拒绝")
    model = copy.deepcopy(base_model)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    try:
        train_step_with_accumulation(model, optimizer, x, y[:-1], 4)
    except ValueError:
        pass
    else:
        raise AssertionError("x 和 y 的 batch 维度不一致时应被拒绝")
    for args in ((0, 4), (1, 0)):
        try:
            is_update_boundary(*args)
        except ValueError:
            continue
        raise AssertionError("非正更新计数必须被拒绝")


test_micro_batch_slicing()
test_accumulated_update_equivalence()
test_update_boundary()
test_gradient_accumulation_input_contract()
print("✅ 微批次切分、梯度尺度和有效更新边界测试通过。")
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
import copy
import torch
import torch.nn as nn

class TinyRegressor(nn.Module):
    def __init__(self, in_dim=4, out_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 16),
            nn.ReLU(),
            nn.Linear(16, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def slice_micro_batch(batch: dict[str, torch.Tensor], idx: int, accum_steps: int):
    """Synchronously split any tensor dictionary aligned on the first dimension by micro-batch."""
    if accum_steps <= 0:
        raise ValueError("accum_steps 必须为正数")
    if idx < 0 or idx >= accum_steps:
        raise IndexError("micro-batch idx 超出范围")
    batch_size = next(iter(batch.values())).size(0)
    if any(value.size(0) != batch_size for value in batch.values()):
        raise ValueError("batch 字典中的 tensor 第一维必须一致")
    if batch_size % accum_steps != 0:
        raise ValueError("batch size 必须能被 accum_steps 整除")
    micro_size = batch_size // accum_steps
    # TODO 1: Synchronously split the micro-batch
    start = idx * micro_size
    end = (idx + 1) * micro_size
    micro_batch = {key: value[start:end] for key, value in batch.items()}
    return micro_batch


def train_step_full_batch(model, optimizer, x, y):
    """Complete one parameter update using the full batch.

    Args:
        model: Model to train.
        optimizer: Optimizer bound to the model parameters.
        x, y: Input and target tensors whose first dimension is the batch.

    Returns:
        Unscaled loss of the current batch.
    """
    model.train()
    criterion = nn.MSELoss(reduction='mean')
    optimizer.zero_grad()
    pred = model(x)
    loss = criterion(pred, y)
    loss.backward()
    optimizer.step()
    return loss.detach().item()


def train_step_with_accumulation(model, optimizer, x, y, accum_steps=4):
    """Complete one logical update using multiple micro-batches and return the unscaled mean loss."""
    if x.size(0) != y.size(0):
        raise ValueError("x 和 y 的 batch 维度必须一致")
    if accum_steps <= 0 or x.size(0) % accum_steps != 0:
        raise ValueError("accum_steps 必须为正数，且 batch size 必须能被整除")

    model.train()
    criterion = nn.MSELoss(reduction="mean")
    optimizer.zero_grad()
    batch = {"x": x, "y": y}
    total_loss = 0.0

    for idx in range(accum_steps):
        micro_batch = slice_micro_batch(batch, idx, accum_steps)
        xb, yb = micro_batch["x"], micro_batch["y"]
        micro_loss = criterion(model(xb), yb)

        # TODO 2: Scale the mean loss
        scaled_loss = micro_loss / accum_steps
        scaled_loss.backward()
        total_loss += micro_loss.detach().item() / accum_steps

        if is_update_boundary(idx + 1, accum_steps):
            optimizer.step()
            optimizer.zero_grad()
    return total_loss


def is_update_boundary(completed_micro_steps: int, accum_steps: int):
    """Judge whether the number of completed micro-batches constitutes one effective update."""
    if completed_micro_steps <= 0 or accum_steps <= 0:
        raise ValueError("completed_micro_steps 和 accum_steps 必须为正数")
    # TODO 3: Identify the effective update boundary
    update_now = completed_micro_steps % accum_steps == 0
    return update_now

```

### Analysis

**TODO 1: Synchronously split the micro-batch**

- Every field must use the same half-open interval so that samples, masks, and supervision targets stay aligned.
- `test_micro_batch_slicing` checks whether the shapes and contents of all fields come from the same range.

**TODO 2: Scale the mean loss**

- The mean loss of equal-length micro-batches must be multiplied by $1/K$ so that the accumulated gradient has the same scale as the full batch's mean gradient.
- `test_accumulated_update_equivalence` compares the loss, parameters, and post-update outputs of the two paths.

**TODO 3: Identify the effective update boundary**

- Only when the number of completed steps reaches an integer multiple of the accumulation count does it constitute one effective update.
- `test_update_boundary` checks the continuous boundary sequence, and the equivalence test further confirms that one logical batch updates only once.

<a id="framework-check"></a>

## Framework Consistency Check (Optional)

Below, Accelerate's gradient accumulation context is used to check the update boundary and parameter equivalence; the comparison uses only a tiny linear layer on the CPU.

| Item checked | Implementation in this section | Mature framework entry | Passing condition |
| --- | --- | --- | --- |
| Effective update boundary | `is_update_boundary` | `sync_gradients` of `Accelerator.accumulate` | The two micro-batches form an effective update only on the last one |
| Parameters after update | Full-batch update | Accelerate accumulated update | Parameters match under the same initialization, samples, and learning rate |

```python
from importlib.metadata import version

try:
    from accelerate import Accelerator
except ImportError:
    framework_check = {
        'status': 'skipped',
        'reason': '请使用 TRAIN-CPU 环境运行本单元',
    }
else:
    def check_gradient_accumulation_framework_conformance():
        """Check whether Accelerate's accumulation boundary and full-batch parameter update are consistent."""
        torch.manual_seed(42)
        x = torch.randn(4, 3)
        y = torch.randn(4, 2)
        full_model = nn.Linear(3, 2)
        accum_model = copy.deepcopy(full_model)
        full_optimizer = torch.optim.SGD(full_model.parameters(), lr=0.1)
        full_optimizer.zero_grad()
        nn.functional.mse_loss(full_model(x), y, reduction='mean').backward()
        full_optimizer.step()

        accelerator = Accelerator(cpu=True, gradient_accumulation_steps=2)
        accum_optimizer = torch.optim.SGD(accum_model.parameters(), lr=0.1)
        accum_model, accum_optimizer = accelerator.prepare(accum_model, accum_optimizer)
        sync_pattern = []
        for start in (0, 2):
            with accelerator.accumulate(accum_model):
                loss = nn.functional.mse_loss(
                    accum_model(x[start:start + 2]), y[start:start + 2], reduction='mean'
                )
                accelerator.backward(loss)
                sync_pattern.append(bool(accelerator.sync_gradients))
                accum_optimizer.step()
                accum_optimizer.zero_grad()

        unwrapped = accelerator.unwrap_model(accum_model)
        checks = {
            'sync_boundary_match': sync_pattern == [False, True],
            'parameter_update_match': all(
                torch.allclose(left, right, atol=1e-6, rtol=1e-6)
                for left, right in zip(full_model.parameters(), unwrapped.parameters())
            ),
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise AssertionError(f'框架一致性核对失败：{failed}')
        return {
            'status': 'passed',
            'check_kind': 'framework_conformance',
            'versions': {'torch': version('torch'), 'accelerate': version('accelerate')},
            'checks': checks,
            'sync_gradients': sync_pattern,
        }

    framework_check = check_gradient_accumulation_framework_conformance()

framework_check
```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment — effective batch, memory, and time comparison

The CPU problems confirm micro-batch splitting, loss scaling, and the update boundary; the GPU experiment further compares update consistency, incremental peak memory, and training step time under the same effective batch.

| Learning question | Already confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Can gradient accumulation reduce the training peak while keeping the same effective update | Slice order, loss scaling, and the boundary of one update | Whether parameters and outputs match, and the memory–time trade-off of 1 / 2 / 4 accumulations; the results can feed into training-strategy re-measurement |

#### 5.1 Environment and fixed workload

This experiment uses `TRAIN-CUDA-MECHANISM`. On the first run, complete the [topic Quickstart](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cuda-mechanism-quickstart) first; an existing environment must first pass the pre-check of the same-named Profile. This page downloads a fixed Qwen2.5-0.5B checkpoint and builds training batches from fixed text; it does not download external datasets.

| Configuration layer | Fixed convention in this section | Modification rule |
| --- | --- | --- |
| Runtime environment | A single CUDA GPU; `TRAIN-CUDA-MECHANISM` | Stop the experiment when the Profile pre-check does not return `status=ok` |
| Resource tier | The default matrix recommends at least 8 GiB; on an RTX 5070 Ti, the 128 / 256 sequence comparison measured a maximum `max_memory_allocated` of about 6.48 GB | When memory is insufficient, first reduce the sequence length to 64; if it is still insufficient, shrink the effective batch and adjust the accumulation candidates accordingly |
| Workload | `Qwen/Qwen2.5-0.5B`; effective batch 4; sequence length 128 | After changing the model, commit, effective batch, or length, use a new run label |
| Paired variable | Each update uses 1 / 2 / 4 micro-batches | Share the model initial values, sample order, learning rate, effective batch, and number of updates |
| Measurement method | Parameter/output differences, step median/P95, incremental peak memory | First pass update consistency, then interpret capacity and time |
| Result asset | `benchmarks/results/train_gradient_accumulation/<semantic_id>_<run_label>.json` | Formal re-measurements use a unique label and keep old results |

```python
RUN_MODE = "dry_run"  # Default dry_run: only checks the configuration; change to real_gpu to execute the real GPU matrix.
RUN_LABEL = "default"  # Default default; formal re-measurements use a unique label to avoid overwriting old results.
PROFILE_ID = "TRAIN-CUDA-MECHANISM"  # Default environment Profile; this section does not support mixing with other topic environments.
SEMANTIC_ID = "TRAIN-GRADIENT-ACCUMULATION"  # Default stable mechanism ID; used for result aggregation and cross-page references.
MODEL_ID = "Qwen/Qwen2.5-0.5B"  # Default real model; the four sections share the same checkpoint.
MODEL_REVISION = "main"  # Default requests the main branch; 5.2 resolves and records the immutable commit.
LOCAL_FILES_ONLY = False  # Default allows the first download; after caching, it can be set to True for offline re-measurement.
GPU_CONFIG = {
    "parameter_dtype": "float32",  # Default FP32 parameters; isolates differences caused by micro-batch splitting.
    "effective_batch": 4,        # Default 4; the number of samples seen by one update stays the same for all candidates.
    "micro_batch_counts": [1, 2, 4],  # Default compares the full batch, 2 accumulations, and 4 accumulations.
    "seq_len": 128,              # Default 128 tokens; increasing it raises activation memory.
    "warmup_steps": 1,           # Default 1; warm-up results are not included in the statistics.
    "repeat_steps": 20,          # Default 20; used to compare median and P95 stably.
    "learning_rate": 1e-4,       # Default 1e-4; shared by all paths and ensures that parameter updates are observable.
    "seed": 42,                  # Default 42; fixes the model initial values and inputs.
    "prompts": ["Explain gradient accumulation.", "Compare micro-batch and effective batch."],  # Fixed text fills the effective batch cyclically.
}
RESULTS_RELATIVE_DIR = "benchmarks/results/train_gradient_accumulation"  # Default result directory; formal results are saved per RUN_LABEL.
```

#### 5.2 Execute and save the JSON

The cell below resolves the model revision to the same immutable commit, then executes 1, 2, and 4 micro-batch accumulations respectively. Samples of different lengths restore the same global loss denominator according to the number of valid supervision tokens; each path reloads the same checkpoint and completes the same number of effective updates.

```python
from pathlib import Path
import gc
import json
import torch
from tools.project_runtime import resolve_project_root
from tools.training_mechanism_runtime import (
    cuda_hardware_snapshot, load_causal_lm, median_and_p95, move_batch, prepare_causal_lm_batch,
)

REPO_ROOT = resolve_project_root()
RESULTS_DIR = REPO_ROOT / RESULTS_RELATIVE_DIR

if RUN_MODE == "real_gpu":
    if not torch.cuda.is_available():
        raise RuntimeError('需要 CUDA GPU；无 GPU 时保持 RUN_MODE="dry_run"。')
    device = torch.device("cuda")
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    parameter_dtype = dtype_map[GPU_CONFIG["parameter_dtype"]]
    effective_batch = GPU_CONFIG["effective_batch"]
    if any(effective_batch % count != 0 for count in GPU_CONFIG["micro_batch_counts"]):
        raise ValueError("effective_batch 必须能被所有 micro_batch_counts 整除")
    torch.manual_seed(GPU_CONFIG["seed"])
    torch.cuda.manual_seed_all(GPU_CONFIG["seed"])
    prepared = prepare_causal_lm_batch(
        MODEL_ID, MODEL_REVISION, GPU_CONFIG["prompts"], effective_batch, GPU_CONFIG["seq_len"],
        local_files_only=LOCAL_FILES_ONLY,
    )
    resolved_commit = prepared.pop("resolved_model_commit")
    resolution_source = prepared.pop("revision_resolution_source")
    tokenizer_class = prepared.pop("tokenizer_class")

    def run_effective_update(model, optimizer, batch, accumulation_count):
        optimizer.zero_grad(set_to_none=True)
        chunked = {key: value.chunk(accumulation_count, dim=0) for key, value in batch.items()}
        valid_target_count = (batch["labels"][:, 1:] != -100).sum()
        effective_loss = torch.zeros((), device=batch["labels"].device)
        for chunk_index in range(accumulation_count):
            micro_batch = {key: chunks[chunk_index] for key, chunks in chunked.items()}
            micro_target_count = (micro_batch["labels"][:, 1:] != -100).sum()
            micro_loss = model(**micro_batch).loss
            loss_weight = micro_target_count / valid_target_count
            (micro_loss * loss_weight).backward()
            effective_loss += micro_loss.detach() * loss_weight
        optimizer.step()
        return float(effective_loss)

    def measure_path(accumulation_count):
        model = load_causal_lm(
            MODEL_ID, resolved_commit, device, parameter_dtype=parameter_dtype, local_files_only=LOCAL_FILES_ONLY,
        )
        model.train()
        batch = move_batch(prepared, device)
        optimizer = torch.optim.SGD(model.parameters(), lr=GPU_CONFIG["learning_rate"])
        probe_name, probe_parameter = next(
            (name, parameter)
            for name, parameter in model.named_parameters()
            if name.endswith("self_attn.q_proj.weight") and parameter.requires_grad
        )
        initial_probe = probe_parameter.detach().float().reshape(-1)[:4096].cpu().clone()
        correctness_loss = run_effective_update(model, optimizer, batch, accumulation_count)
        correctness_probe = probe_parameter.detach().float().cpu().clone()
        for _ in range(GPU_CONFIG["warmup_steps"]):
            run_effective_update(model, optimizer, batch, accumulation_count)
        step_ms = []
        peak_allocated_mb = []
        peak_incremental_mb = []
        losses = []
        for _ in range(GPU_CONFIG["repeat_steps"]):
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
            allocated_before = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            losses.append(run_effective_update(model, optimizer, batch, accumulation_count))
            end_event.record()
            torch.cuda.synchronize(device)
            step_ms.append(start_event.elapsed_time(end_event))
            peak_bytes = torch.cuda.max_memory_allocated(device)
            peak_allocated_mb.append(peak_bytes / 2**20)
            peak_incremental_mb.append((peak_bytes - allocated_before) / 2**20)
        median_ms, p95_ms = median_and_p95(step_ms)
        final_probe = probe_parameter.detach().float().reshape(-1)[:4096].cpu()
        result = {
            "accumulation_count": accumulation_count,
            "micro_batch_size": effective_batch // accumulation_count,
            "median_step_ms": median_ms,
            "p95_step_ms": p95_ms,
            "peak_allocated_mb": max(peak_allocated_mb),
            "peak_incremental_mb": max(peak_incremental_mb),
            "correctness_loss": correctness_loss,
            "final_loss": losses[-1],
            "probe_parameter": probe_name,
            "update_delta_max": (final_probe - initial_probe).abs().max().item(),
            "parameter_probe": correctness_probe,
        }
        del optimizer, model, batch
        gc.collect()
        torch.cuda.empty_cache()
        return result

    measured = [measure_path(count) for count in GPU_CONFIG["micro_batch_counts"]]
    baseline = measured[0]
    for candidate in measured:
        candidate["parameter_max_abs_diff"] = (candidate["parameter_probe"] - baseline["parameter_probe"]).abs().max().item()
        candidate["loss_abs_diff"] = abs(candidate["correctness_loss"] - baseline["correctness_loss"])

    tolerance = 2e-4 if parameter_dtype == torch.float32 else 5e-3
    correctness_passed = all(
        item["update_delta_max"] > 0.0
        and item["parameter_max_abs_diff"] <= tolerance
        and item["loss_abs_diff"] <= tolerance
        for item in measured
    )
    capacity_improved = measured[-1]["peak_allocated_mb"] < baseline["peak_allocated_mb"]
    serializable_metrics = []
    for item in measured:
        serializable_metrics.append({
            key: round(float(value), 6) if isinstance(value, float) else value
            for key, value in item.items() if key != "parameter_probe"
        })
    record = {
        "schema_version": "training-mechanism-gpu/v4",
        "semantic_id": SEMANTIC_ID,
        "profile_id": PROFILE_ID,
        "run_label": RUN_LABEL,
        "model": {"id": MODEL_ID, "requested_revision": MODEL_REVISION, "resolved_commit": resolved_commit, "resolution_source": resolution_source, "tokenizer_class": tokenizer_class},
        "workload": GPU_CONFIG,
        "hardware": cuda_hardware_snapshot(),
        "metrics": serializable_metrics,
        "correctness": {"tolerance": tolerance, "passed": correctness_passed},
        "failure": None,
        "evidence_level": "real_model_mechanism_benchmark",
        "decision": "accept" if correctness_passed and capacity_improved else ("tune" if correctness_passed else "reject"),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_PATH = RESULTS_DIR / f"{SEMANTIC_ID.lower()}_{RUN_LABEL}.json"
    RESULT_PATH.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"结果已保存：{RESULT_PATH}")
else:
    print('GPU 实验默认关闭；完成 Profile 预检后设置 RUN_MODE="real_gpu"。')
```

#### 5.3 Read the results

Read the result file of the same `RUN_LABEL` without re-running training. First check update consistency, then compare whether peak memory drops and whether step time rises as the accumulation count increases.

```python
if RUN_MODE == "real_gpu":
    result_path = RESULTS_DIR / f"{SEMANTIC_ID.lower()}_{RUN_LABEL}.json"
    if not Path(result_path).is_file():
        raise FileNotFoundError(f"未找到结果，请先运行 5.2：{result_path}")
    record = json.loads(Path(result_path).read_text(encoding="utf-8"))
    for item in record["metrics"]:
        print(
            f"accum={item['accumulation_count']} | micro_batch={item['micro_batch_size']} | "
            f"median={item['median_step_ms']:.2f} ms | p95={item['p95_step_ms']:.2f} ms | "
            f"peak={item['peak_allocated_mb']:.1f} MB | incremental={item['peak_incremental_mb']:.1f} MB | "
            f"update_delta={item['update_delta_max']:.2e} | parameter_diff={item['parameter_max_abs_diff']:.2e}"
        )
    print(f"correctness={record['correctness']} | decision={record['decision']} | evidence={record['evidence_level']}")
else:
    print("dry_run：没有读取 GPU 结果。")
```

#### 5.4 Interpret the evidence and the decision

First check `failure`, the Profile, and the effective-batch convention, then confirm that different accumulation counts produce the same update, and finally compare the absolute peak, incremental peak, and step time.

Both result sets on the RTX 5070 Ti pass update consistency: at sequence 128, gradient residency overlap is higher than the activation savings, so the peak does not drop; at sequence 256, 2 / 4 accumulations reduce the peak by about 6.7% / 17.3% respectively, but the median increases by about 21.4% / 33.5%. Gradient accumulation is therefore a capacity–time trade-off constrained by sequence length and the share of persistent state, not an unconditional memory optimization.

| Observation item | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run and convention | `failure`, `profile_id`, `workload` | `default12` / `seq256_default1`; effective batch 4; 20 repeated measurements | The two sets change only the sequence length; the model, commit, samples, and number of updates stay the same |
| Mechanism and path | `accumulation_count`, `micro_batch_size` | 1 / 2 / 4 accumulations, corresponding to micro-batches 4 / 2 / 1 | All three paths complete the same logical update |
| Correctness | `parameter_max_abs_diff`, `loss_abs_diff` | Both sets have a parameter-probe difference of 0; the maximum loss difference is `6e-6` | Far below the `2e-4` tolerance; mechanism consistency passes |
| Resources and performance | `peak_allocated_mb`, `median_step_ms`, `p95_step_ms` | Sequence 128: peak does not drop; sequence 256: peak drops by at most 17.3%, median increases by at most 33.5% | Capacity gains appear after activation pressure rises, while the serial execution cost remains |
| Evidence and decision | `evidence_level`, `decision` | Sequence 128 is `tune`; sequence 256 is `accept` | Choose the minimum necessary accumulation count for the target sequence length and re-measure in the project workload |
## Related Reading

After completing this section, you can continue with the scheduling clock, or reuse the same effective-batch convention in end-to-end fine-tuning.

- [12. Optimizer Updates and Learning Rate Scheduling](../02_PyTorch_Algorithms/12_Optimizer_Updates_and_Learning_Rate_Scheduling.md)
- [Hugging Face Accelerate: Gradient Accumulation Guide](https://huggingface.co/docs/accelerate/usage_guides/gradient_accumulation)
- [15. End-to-End Fine-Tuning Experiment](../02_PyTorch_Algorithms/15_End_to_End_Fine_Tuning_Experiment.md)
