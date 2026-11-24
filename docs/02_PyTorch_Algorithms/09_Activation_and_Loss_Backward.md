# 09. Activation and Loss Backward | 激活与损失反向传播

**Difficulty:** Medium | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `training mechanics`, `activation functions`, `loss functions`, `backpropagation` | **Audience:** training mechanics learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/09_Activation_and_Loss_Backward.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

The gradient signal in training is produced by the objective and also propagated along the model structure. The loss function determines where the error enters the computation graph, and the activation function determines how an existing gradient passes through a local transform; together they shape the update signal that the parameters finally receive.

This section first establishes the overall path from loss gradients to activation gating, then analyzes the local backward passes of ReLU and cross-entropy separately. After completing it, you will be able to check the gradient direction, the effective supervision range, and the reduction scale, and continue to analyze matrix-level backward chains such as attention.

**Keywords:** `activation`, `loss`, `gradients`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Use [`BASE-CPU`](../guide.md#base-cpu) by default, and run the [Step 4 problems and tests](#mechanism-practice).
- **Framework check:** Use [`TRAIN-CPU`](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cpu-quickstart), and run the [framework conformance check](#framework-check) after completing Step 4.

---
## Prerequisite Reading

**Overview:** First understand Autograd, the training loop, and the memory ledger; then the backward paths of activations and losses will be easier to map to formulas and to engineering phenomena.

- [P0: 07. PyTorch Autograd and Backward](../00_Prerequisites/07_PyTorch_Autograd_and_Backward.md)
- [P0: 12. PyTorch Data Interface and Training Lifecycle](../00_Prerequisites/12_PyTorch_Minimal_Training_Interface.md)

---
## Step 1: How activations and losses form the backward training signal

A training sample first follows the forward path to produce the model output and the loss, and the loss then produces the gradient at the output side; the gradient returns to earlier representations along the computational dependencies and is gated by the forward state at activation functions. Understanding this chain requires distinguishing two responsibilities: the loss decides where the training signal is produced, and the local operator decides how the existing signal continues to propagate. The main figure marks these two responsibilities with a forward path and a backward path that run in opposite directions.

![Backpropagation: how activation gating and loss gradients connect](../public/02_PyTorch_Algorithms/09_activation_loss_backward.svg)

## Step 2: How ReLU gates gradients based on the forward state

The local backward of an activation function receives the upstream gradient and then forms a local gate from the forward state. For $y=\operatorname{ReLU}(x)$, the gate can be written as $g(x)=\mathbf{1}[x>0]$, so $\frac{\partial L}{\partial x}=\frac{\partial L}{\partial y}\odot g(x)$. The positive interval preserves the sign and magnitude of the upstream gradient, the negative interval blocks the signal, and the zero point follows a consistent convention.

The gate only changes whether an existing gradient can pass through; it is not responsible for producing the task error. The three intervals in the table together determine the result of one local vector-Jacobian product.

| Forward input `x` | Local derivative of ReLU | Input gradient returned |
| --- | --- | --- |
| `x > 0` | `1` | Preserve the upstream gradient |
| `x < 0` | `0` | Gradient becomes `0` |
| `x == 0` | This section's convention is `0` | Gradient becomes `0` |

## Step 3: How cross-entropy sends the error back to logits

The loss function is responsible for turning the task objective into a training signal. Let the logits at position $i$ be $z_i$, the Softmax probability be $p_i=\operatorname{softmax}(z_i)$, the one-hot target be $y_i$, and the set of valid supervision positions be $\mathcal V$. When averaging over valid positions, the cross-entropy and its logits gradient are:

$$
L=-\frac{1}{|\mathcal V|}\sum_{i\in\mathcal V}\sum_c y_{ic}\log p_{ic},
\qquad
\frac{\partial L}{\partial z_{ic}}=
\begin{cases}
\dfrac{p_{ic}-y_{ic}}{|\mathcal V|}, & i\in\mathcal V,\\
0, & i\notin\mathcal V.
\end{cases}
$$

where $c$ denotes the class and $|\mathcal V|$ is the number of valid supervision positions. The formula specifies the target difference, the ignored positions, and the `mean` denominator at the same time; if `sum` is used, only the $|\mathcal V|$ scaling is removed.

| Stage | Computation or configuration | Effect on the backward pass |
| --- | --- | --- |
| Forward target comparison | `logits → class probability p → target distribution y → loss` | Obtains the classification error of each valid position |
| Backward target difference | $p-y$ | The gradient returns directly to logits |
| Mean or sum | Aggregate the sample-level errors | `mean` scales by the number of valid positions, `sum` keeps the accumulated amount |
| Unsupervised or padding positions | Excluded from $\mathcal V$ | Both the loss and the gradient are zero, and they do not count toward the mean denominator |

![Cross-entropy backward: how the loss sends the signal back to logits](../public/02_PyTorch_Algorithms/09_loss_gradient_path.svg)
<a id="mechanism-practice"></a>

## Step 4: Implement ReLU gating and the cross-entropy logits backward

The exercise section provides the upstream gradient, activation input, logits, labels, ignore marker, and reduction mode. Learners complete, in order, the ReLU gate, a numerically stable cross-entropy over valid supervision positions, and loss and gradient reduction consistent with the number of valid positions; the tests cover the zero-point convention, ignored positions, reduction scaling, large logits, and invalid inputs.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Build the ReLU gate<br>`relu_backward` | Use the sign of the forward input to decide whether the upstream gradient passes | `x == 0` is set to zero per this section's convention, preserving shape, dtype, and device | `test_relu_backward` compares against autograd and covers the zero point |
| TODO 2: Build the valid supervision distribution<br>`softmax_ce_loss_and_grad` | Build stable probabilities, the valid-position mask, and the target distribution | Ignored positions do not take part in the target comparison, and larger logits remain finite | `test_cross_entropy_gradient` compares against native cross-entropy |
| TODO 3: Reduce the loss and gradients<br>`softmax_ce_loss_and_grad` | Perform `mean/sum` reduction by the number of valid positions | The gradient at ignored positions is zero, and the `mean` denominator can only be the number of valid positions | `test_reduction_and_stability` covers reduction, all-ignored input, and extreme inputs |


```python
import torch
import torch.nn.functional as F

```


```python
def relu_backward(grad_out, x):
    """Hand-written backward pass of ReLU.

    Args:
        grad_out: upstream gradient, with the same shape as x.
        x: input tensor before ReLU. When x == 0, this exercise uses a gradient of 0.

    Returns:
        Gradient returned to the input x.
    """
    if grad_out.shape != x.shape:
        raise ValueError('grad_out 和 x 必须具有相同形状')
    if grad_out.device != x.device:
        raise ValueError('grad_out 和 x 必须位于同一 device')
    # ==========================================
    # TODO 1: Build the backward gating mask of ReLU
    # ==========================================
    # mask = ???  # Same shape as x; 1 in the positive interval, 0 elsewhere
    raise NotImplementedError("TODO 1: 请构造 ReLU 反向门控")
    return grad_out * mask


def softmax_ce_loss_and_grad(logits, labels, reduction="mean", ignore_index=-100):
    """Compute the cross-entropy that supports ignored positions and its logits gradient.

    Args:
        logits: unnormalized scores with shape [batch, classes].
        labels: integer class labels with shape [batch].
        reduction: either "mean" or "sum"; determines how the loss over valid positions is aggregated.
        ignore_index: label value that does not participate in the loss, the gradient, or the mean denominator.

    Returns:
        (loss, grad), the scalar loss and the gradient with the same shape as logits.

    """
    if logits.ndim != 2 or labels.ndim != 1 or logits.size(0) != labels.size(0):
        raise ValueError('logits 应为 [batch, classes]，labels 应为 [batch]')
    if logits.size(0) == 0 or logits.size(1) == 0:
        raise ValueError('batch 和 classes 必须为正数')
    if logits.device != labels.device:
        raise ValueError('logits 和 labels 必须位于同一 device')
    if reduction not in ("mean", "sum"):
        raise ValueError('reduction 只能是 mean 或 sum')
    if not logits.is_floating_point():
        raise TypeError('logits 必须是浮点张量')
    if labels.dtype not in (torch.int32, torch.int64):
        raise TypeError('labels 必须是整数类别索引')
    invalid_labels = (labels != ignore_index) & ((labels < 0) | (labels >= logits.size(1)))
    if invalid_labels.any():
        raise ValueError('labels 超出类别范围')
    # ==========================================
    # TODO 2: Build the valid-position mask, stable probabilities, and target distribution
    # ==========================================
    # valid_mask = ???  # [batch]; True means the position participates in supervision
    # safe_labels = ???  # [batch]; ignored positions are replaced with a placeholder class usable for indexing
    # log_probs = ???  # [batch, classes]; numerically stable log probabilities with finite elements
    # one_hot = ???  # [batch, classes]; valid positions hold the target distribution, and the whole row of an ignored position must be 0
    raise NotImplementedError("TODO 2: 请建立有效监督分布")
    probs = log_probs.exp()
    # ==========================================
    # TODO 3: Reduce the loss and logits gradient by the number of valid positions
    # ==========================================
    # per_sample_loss = ???  # [batch]; ignored positions are 0
    # loss = ???  # scalar; mean divides only by the number of valid positions
    # grad = ???  # Same shape as logits; the whole row of an ignored position must be 0
    raise NotImplementedError("TODO 3: 请完成 loss 与梯度归约")
    return loss, grad

```

## Test

Run the CPU mechanism tests below; they respectively check the ReLU gradient gate, the cross-entropy logits gradient, the `mean/sum` scaling, numerical stability, and the input contract.

```python
# Each test function corresponds to one mechanism or input boundary from Step 4.

def test_relu_backward():
    """Verify TODO 1: the ReLU gate and the zero-point convention match autograd."""
    x = torch.tensor([-2.0, -0.5, 0.0, 1.0, 3.0], requires_grad=True)
    upstream = torch.tensor([0.5, -1.0, 2.0, 0.25, -0.75])
    F.relu(x).backward(upstream)
    manual = relu_backward(upstream, x.detach())
    assert torch.allclose(x.grad, manual), "ReLU backward 不一致"
    assert manual[2].item() == 0.0, "x == 0 时梯度应按本题约定置零"

def test_cross_entropy_gradient():
    """Verify TODO 2: the valid supervision distribution and the ignored positions match native cross-entropy."""
    logits = torch.tensor([[1.0, 0.5, -0.2], [0.3, 0.1, -0.4], [0.2, -0.3, 1.2]], requires_grad=True)
    labels = torch.tensor([0, -100, 2])
    loss, manual_grad = softmax_ce_loss_and_grad(logits.detach(), labels)
    reference = F.cross_entropy(logits, labels, ignore_index=-100)
    reference.backward()
    assert torch.allclose(loss, reference.detach(), atol=1e-6), "CrossEntropy loss 不一致"
    assert torch.allclose(logits.grad, manual_grad, atol=1e-6), "CrossEntropy backward 不一致"
    assert torch.count_nonzero(manual_grad[1]).item() == 0, "忽略位置不应产生梯度"

def test_reduction_and_stability():
    """Verify TODO 3: the mean denominator, the sum reduction, and extreme inputs remain correct."""
    logits = torch.tensor([[1.0, 0.5, -0.2], [0.3, 0.1, -0.4], [0.2, -0.3, 1.2]])
    labels = torch.tensor([0, -100, 2])
    mean_loss, mean_grad = softmax_ce_loss_and_grad(logits, labels, reduction='mean')
    sum_loss, sum_grad = softmax_ce_loss_and_grad(logits, labels, reduction='sum')
    valid_count = (labels != -100).sum()
    assert torch.allclose(sum_loss, mean_loss * valid_count, atol=1e-6)
    assert torch.allclose(sum_grad, mean_grad * valid_count, atol=1e-6)
    edge_loss, edge_grad = softmax_ce_loss_and_grad(torch.tensor([[1000.0, 0.0, -1000.0]]), torch.tensor([0]))
    assert torch.isfinite(edge_loss) and torch.isfinite(edge_grad).all(), "极值输入产生了非有限值"

def test_activation_loss_input_contract():
    """Verify that out-of-range labels, an all-ignored batch, and shape errors are rejected explicitly."""
    invalid_cases = [
        lambda: softmax_ce_loss_and_grad(torch.zeros(1, 3), torch.tensor([3])),
        lambda: softmax_ce_loss_and_grad(torch.zeros(2, 3), torch.tensor([-100, -100])),
        lambda: relu_backward(torch.ones(2), torch.ones(3)),
    ]
    for case in invalid_cases:
        try:
            case()
        except ValueError:
            continue
        raise AssertionError("非法输入应该触发 ValueError")

test_relu_backward()
test_cross_entropy_gradient()
test_reduction_and_stability()
test_activation_loss_input_contract()
print("✅ 激活与损失的局部反向机制测试通过。")

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please first try to complete the code yourself and get the tests passing.<br>
> If you are running in Colab and are stuck without an idea, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Explanation

### Code


```python
import torch
import torch.nn.functional as F


def relu_backward(grad_out, x):
    """Hand-written backward pass of ReLU.

    Args:
        grad_out: upstream gradient, with the same shape as x.
        x: input tensor before ReLU. When x == 0, this exercise uses a gradient of 0.

    Returns:
        Gradient returned to the input x.
    """
    if grad_out.shape != x.shape:
        raise ValueError('grad_out 和 x 必须具有相同形状')
    if grad_out.device != x.device:
        raise ValueError('grad_out 和 x 必须位于同一 device')
    # TODO 1: Build the backward gating mask of ReLU
    mask = (x > 0).to(grad_out.dtype)
    return grad_out * mask


def softmax_ce_loss_and_grad(logits, labels, reduction="mean", ignore_index=-100):
    """Compute the cross-entropy that supports ignored positions and its logits gradient.

    Args:
        logits: unnormalized scores with shape [batch, classes].
        labels: integer class labels with shape [batch].
        reduction: either "mean" or "sum"; determines how the loss over valid positions is aggregated.
        ignore_index: label value that does not participate in the loss, the gradient, or the mean denominator.

    Returns:
        (loss, grad), the scalar loss and the gradient with the same shape as logits.

    """
    if logits.ndim != 2 or labels.ndim != 1 or logits.size(0) != labels.size(0):
        raise ValueError('logits 应为 [batch, classes]，labels 应为 [batch]')
    if logits.size(0) == 0 or logits.size(1) == 0:
        raise ValueError('batch 和 classes 必须为正数')
    if reduction not in ("mean", "sum"):
        raise ValueError('reduction 只能是 mean 或 sum')
    if labels.dtype not in (torch.int32, torch.int64):
        raise TypeError('labels 必须是整数类别索引')
    invalid_labels = (labels != ignore_index) & ((labels < 0) | (labels >= logits.size(1)))
    if invalid_labels.any():
        raise ValueError('labels 超出类别范围')
    if logits.device != labels.device:
        raise ValueError('logits 和 labels 必须位于同一 device')
    if not logits.is_floating_point():
        raise TypeError('logits 必须是浮点张量')
    # TODO 2: Build the valid-position mask, stable probabilities, and target distribution
    valid_mask = labels != ignore_index
    if not valid_mask.any():
        raise ValueError('至少需要一个有效监督位置')
    safe_labels = labels.masked_fill(~valid_mask, 0)
    log_probs = F.log_softmax(logits, dim=-1)
    one_hot = F.one_hot(safe_labels, num_classes=logits.size(1)).to(logits.dtype) * valid_mask.unsqueeze(1)
    probs = log_probs.exp()
    # TODO 3: Reduce the loss and logits gradient by the number of valid positions
    per_sample_loss = -(one_hot * log_probs).sum(dim=1)
    valid_count = valid_mask.sum()
    loss_sum = per_sample_loss.sum()
    loss = loss_sum / valid_count if reduction == "mean" else loss_sum
    grad = (probs - one_hot) * valid_mask.unsqueeze(1)
    if reduction == "mean":
        grad = grad / valid_count
    return loss, grad

```

### Explanation

**TODO 1: Build the ReLU gate**

- The gate is determined only by the interval that contains the forward input; `x == 0` uses the zero gradient specified by this exercise.
- `test_relu_backward` compares against autograd with the same upstream gradient and checks the zero point separately.

**TODO 2: Build the valid supervision distribution**

- Ignored labels cannot be used for class indexing and must not leave probability mass in the target distribution; build the valid positions first, then construct the stable probabilities and the target distribution.
- `test_cross_entropy_gradient` compares the loss and logits gradient with ignored positions against native cross-entropy.

**TODO 3: Reduce the loss and gradients**

- `sum` keeps the sum of the contributions from valid positions, and `mean` scales only by the number of valid positions; the whole-row gradient of an ignored position must be zero.
- `test_reduction_and_stability` checks the ratio between the two reductions, extreme inputs, and the all-ignored failure path.

<a id="framework-check"></a>

## Framework Conformance Check (Optional)

The check below compares the hand-written results of this section with the native PyTorch operators on the same set of inputs; it neither downloads a model nor updates parameters.

| Check item | Implementation in this section | Mature framework entry | Pass condition |
| --- | --- | --- | --- |
| ReLU input gradient | `relu_backward` | PyTorch Autograd | The input gradients match element by element, including the zero point |
| Cross-entropy loss | The loss returned by `softmax_ce_loss_and_grad` | `torch.nn.functional.cross_entropy` | The values match under the valid-position mean with ignored positions |
| Cross-entropy logits gradient | The gradient returned by `softmax_ce_loss_and_grad` | PyTorch Autograd | The gradients at valid positions match, and all ignored positions are zero |

```python
from importlib.metadata import version


def check_activation_loss_framework_conformance():
    """Check whether the hand-written ReLU and cross-entropy backward passes conform to the semantics of the native PyTorch operators."""
    torch.manual_seed(42)
    x = torch.tensor([[-1.5, 0.0, 2.0]], dtype=torch.float64, requires_grad=True)
    grad_out = torch.tensor([[0.3, -0.7, 1.2]], dtype=torch.float64)
    torch.relu(x).backward(grad_out)
    local_relu_grad = relu_backward(grad_out, x.detach())

    logits = torch.tensor(
        [[2.0, -1.0, 0.5], [0.2, 1.3, -0.4], [4.0, -3.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    labels = torch.tensor([0, -100, 2])
    framework_loss = F.cross_entropy(logits, labels, ignore_index=-100, reduction='mean')
    framework_loss.backward()
    local_loss, local_grad = softmax_ce_loss_and_grad(
        logits.detach(), labels, reduction='mean', ignore_index=-100
    )
    checks = {
        'relu_gradient_match': bool(torch.allclose(local_relu_grad, x.grad, atol=1e-12, rtol=1e-12)),
        'cross_entropy_loss_match': bool(torch.allclose(local_loss, framework_loss.detach(), atol=1e-12, rtol=1e-12)),
        'cross_entropy_gradient_match': bool(torch.allclose(local_grad, logits.grad, atol=1e-12, rtol=1e-12)),
        'ignored_position_zero': bool(torch.count_nonzero(local_grad[1]).item() == 0),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f'框架一致性核对失败：{failed}')
    return {
        'status': 'passed',
        'check_kind': 'framework_conformance',
        'versions': {'torch': version('torch')},
        'checks': checks,
    }


framework_check = check_activation_loss_framework_conformance()
framework_check
```

## Related Reading

After completing the local gradients, you can continue with the matrix-level Attention backward pass, or observe how checkpointing changes the way forward states are saved.

- [PyTorch CrossEntropyLoss official documentation](https://pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html)
- [PyTorch activation function documentation](https://pytorch.org/docs/stable/nn.html#non-linear-activations)
- [10. Attention Backward and Custom Autograd](../02_PyTorch_Algorithms/10_Attention_Backward_and_Custom_Autograd.md)
- [19. Activation Checkpointing](../02_PyTorch_Algorithms/19_Activation_Checkpointing.md)
