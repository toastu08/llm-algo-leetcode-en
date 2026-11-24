# 10. Attention Backward and Custom Autograd | Attention 反向传播与自定义 Autograd

**Difficulty:** Medium | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `training mechanics`, `Attention`, `Autograd`, `backpropagation` | **Audience:** training mechanics learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/10_Attention_Backward_and_Custom_Autograd.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

The forward computation of attention combines $Q$, $K$, and $V$ into the output; the backward pass follows the dependencies in the opposite direction and distributes the output gradient to Value, the probabilities, the score matrix, and Query/Key. Each branch depends on different forward states, so the gradient formulas and the saved state need to be analyzed together.

This section first establishes the complete gradient chain, then breaks down the local backward passes of matrix multiplication, Softmax, and the scaled dot product, and finally checks the capacity cost of the saved state. After completing it, you will be able to verify a hand-written backward pass with autograd and numerical gradients, and determine which intermediate states a fused implementation removes.

**Keywords:** `Autograd`, `backward`, `gradcheck`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Use [`BASE-CPU`](../guide.md#base-cpu) by default, and run the [Step 4 problems and tests](#mechanism-practice).
- **Framework check:** Use [`TRAIN-CPU`](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cpu-quickstart), and run the [framework conformance check](#framework-check) after completing Step 4.

---
## Prerequisite Reading

**Overview:** First understand how PyTorch records the computation graph, and review the Q/K/V forward dependencies of attention, before entering the backward gradient chain.

- [P0: 07. PyTorch Autograd and Backward](../00_Prerequisites/07_PyTorch_Autograd_and_Backward.md)
- [04. Attention MHA/GQA](../02_PyTorch_Algorithms/04_Attention_MHA_GQA.md)

---

## Step 1: How dO decomposes into dV, dP, dS, dQ, and dK

Treat attention as a dependency chain: in the forward stage, $Q, K, V$ form $S$, $P$, and $O$; in the backward stage, the process starts from the output gradient $dO$, splits first into $dV$ and $dP$, and then passes through $dS$ back to $dQ$ and $dK$. Here $dO$ is the starting point of this backward chain.

First align the shape and flow direction of each quantity, and then observe the gradient dependencies, the saved state, and the memory ledger on the same chain.

> **Tensor shape notes:**
> - $Q, K, V \in \mathbb{R}^{B \times N \times d}$ (batch $B$, sequence length $N$, feature dimension $d$)
> - $S, P \in \mathbb{R}^{B \times N \times N}$
> - $O \in \mathbb{R}^{B \times N \times d}$

![Autograd: forward recording and backward gradient flow](../public/02_PyTorch_Algorithms/10_attention_backward_overview.svg)
## Step 2: How Softmax, scaling, and branch gradients propagate back

First read $dO$ in the figure as the gradient that the loss function passes to the attention output $O$. Because $O = P V$, it splits into two branches: one directly yields $dV$; the other first yields $dP$, then passes through Softmax to obtain $dS$, and finally propagates back to $Q$ and $K$.

Following the two branches in the figure, derive the four results below in order.

**1. Compute $dV$**
Because $O = P V$, by the derivative rule of matrix multiplication:
$$ dV = P^T \cdot dO $$

**2. Compute $dP$ (the key link)**
Also because $O = P V$, differentiating with respect to $P$ gives:
$$ dP = dO \cdot V^T $$

**3. Compute the Softmax gradient**
The Jacobian of Softmax does not need to be expanded explicitly. For each row $i$, the chain rule can be written as:
$$ dS_{ij} = P_{ij}\left(dP_{ij} - \sum_k P_{ik}dP_{ik}\right) $$
The in-row weighted sum removes the common component along the direction of probability normalization.

**4. Compute $dQ$ and $dK$**
At this point we already have $dS$. This section consistently uses the scaled dot product $S = \frac{Q K^T}{\sqrt{d}}$, so:
$$ dQ = dS \cdot K \cdot \frac{1}{\sqrt{d}} $$
$$ dK = dS^T \cdot Q \cdot \frac{1}{\sqrt{d}} $$

![Attention backward: gradients propagate backward along the computational dependencies](../public/02_PyTorch_Algorithms/10_attention_gradient_chain.svg)


## Step 3: Saved tensors and the memory cost of the backward pass

The backward computation needs some intermediate states left behind by the forward stage. If $Q, K, V\in\mathbb R^{B\times N\times d}$ and $P\in\mathbb R^{B\times N\times N}$, and each element occupies $b$ bytes, then the saved capacity of the explicit teaching path can be estimated as:

$$
C_{saved}=b\left(3BNd+BN^2\right).
$$

where $B$ is the batch, $N$ is the sequence length, and $d$ is the head dimension; the $BN^2$ term shows that the full probability matrix grows quadratically with the sequence length. You can then use `numel × element_size` to re-check this theoretical capacity in code. This ledger explains the source of the pressure and is not equivalent to a CUDA peak. If the backward pass still needs the normalized result, consider whether the full $P$ can be avoided and enough statistics can be kept during tiled computation. FlashAttention changes how intermediate states are saved and moved through tiled computation, online softmax, and on-chip data reuse; the actual memory and speed gains still need to be measured against the GPU, sequence length, dtype, and workload.

| Forward state or strategy | Use in the backward pass | Cost to watch | Follow-up mechanism |
| --- | --- | --- | --- |
| $Q / K / V$ | Gradients back to the input projections | Saved size varies with the batch, sequence length, and head dimension | checkpointing can choose to recompute part of the state |
| $P$ | Compute $dV$ and $dP$ and pass through Softmax | The shape contains $N×N$, which may increase activation memory and HBM read/write | FlashAttention avoids explicitly saving the full $P$ |
| Save only boundaries or recompute | Restore intermediate results during the backward stage | Trade additional computation for saved space | activation checkpointing / online softmax |
| Theoretical ledger | Count the numel and dtype bytes of each state | Only shows the capacity lower bound of the saved objects | [43 Unified Training Memory Ledger](./43_Unified_Training_Memory_Ledger.md) maps it to the full step lifecycle |

<a id="mechanism-practice"></a>

## Step 4: Implement local attention gradients and a custom backward

The exercise section provides the forward pass, the saved state, and the skeleton of the custom Autograd call for scaled dot-product attention. Learners complete the two gradient branches of the matrix multiplication, the Softmax backward, and the scaled dot-product propagation respectively; the tests first compare each segment against autograd, then use `gradcheck` to verify the combined backward.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Propagate the Value branch<br>`value_gradient` | Obtain `dV` from the output gradient and the probabilities | The batch, sequence, and feature dimensions stay aligned | `test_value_gradient` compares against local autograd |
| TODO 2: Propagate the probability branch<br>`probability_gradient` | Obtain `dP` from the output gradient and Value | The output shape must match the probability matrix | `test_probability_gradient` compares against local autograd |
| TODO 3: Pass through Softmax<br>`softmax_backward` | Turn `dP` into `dS` using the in-row weighted sum | The row-wise gradient sum is close to zero, and the results stay finite | `test_softmax_backward` compares against native Softmax |
| TODO 4: Propagate to Query/Key<br>`query_key_gradients` | Propagate `dS` and the scaling factor back to Q/K | Both input branches include the same scale | `test_query_key_gradients` compares against scaled dot-product autograd |


```python
import torch
import torch.nn.functional as F
import math
```


```python
def value_gradient(p, dout):
    """Compute the Value gradient from the probability matrix and the output gradient."""
    # ==========================================
    # TODO 1: Propagate the Value branch
    # ==========================================
    # dv = ???  # Same shape as Value
    raise NotImplementedError("TODO 1: 请计算 Value 梯度")
    return dv


def probability_gradient(dout, v):
    """Compute the probability-matrix gradient from the output gradient and Value."""
    # ==========================================
    # TODO 2: Propagate the probability branch
    # ==========================================
    # dp = ???  # Same shape as the attention probability matrix
    raise NotImplementedError("TODO 2: 请计算概率梯度")
    return dp


def softmax_backward(p, dp):
    """Propagate the probability gradient back to the score matrix along the last dimension."""
    # ==========================================
    # TODO 3: Pass through Softmax
    # ==========================================
    # weighted_sum = ???  # One weighted sum per row, keeping the last dimension
    # ds = ???  # Same shape as p and dp
    raise NotImplementedError("TODO 3: 请计算 Softmax 输入梯度")
    return ds


def query_key_gradients(ds, q, k, scale):
    """Propagate the score-matrix gradient back to Query and Key."""
    # ==========================================
    # TODO 4: Propagate the two input branches of the scaled dot product
    # ==========================================
    # dq = ???  # Same shape as q, including the scale
    # dk = ???  # Same shape as k, including the scale
    raise NotImplementedError("TODO 4: 请计算 Query/Key 梯度")
    return dq, dk


class CustomAttention(torch.autograd.Function):
    """Teaching version of scaled dot-product attention without mask and without dropout.

    Both the inputs and the output use [B, N, d]; this exercise implements only the single-head path with equal-length Q/K/V.
    """
    @staticmethod
    def forward(ctx, q, k, v):
        """Compute scaled dot-product attention.

        Args:
            q, k, v: [B, N, d] tensors; device and dtype must be identical.

        Returns:
            The attention output of shape [B, N, d].
        """
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            raise ValueError('q、k、v 必须是 [batch, seq_len, head_dim] 三维张量')
        if q.shape[:2] != k.shape[:2] or k.shape[:2] != v.shape[:2]:
            raise ValueError('q、k、v 的 batch 和序列长度必须一致')
        if q.size(-1) != k.size(-1) or v.size(-1) != q.size(-1):
            raise ValueError('q、k、v 的 head_dim 必须一致')
        if q.device != k.device or k.device != v.device:
            raise ValueError('q、k、v 必须位于同一 device')
        if q.dtype != k.dtype or k.dtype != v.dtype:
            raise TypeError('q、k、v 必须使用相同 dtype')
        # 1. Scaled dot product
        d_k = q.size(-1)
        scale = 1.0 / math.sqrt(d_k)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        
        # 2. Softmax to obtain the probabilities P
        p = F.softmax(scores, dim=-1)
        
        # 3. Multiply by V to obtain the output
        out = torch.matmul(p, v)
        
        # Save the tensors needed by the backward pass
        ctx.save_for_backward(q, k, v, p)
        ctx.scale = scale
        
        return out

    @staticmethod
    def backward(ctx, dout):
        """Return the gradients of q, k, and v given the upstream output gradient.

        Args:
            dout: upstream gradient with the same shape as the forward output.

        Returns:
            dq, dk, dv, with the same shapes as q, k, v respectively.
        """
        # These tensors were saved by ctx.save_for_backward in forward, and backward reads them again.
        q, k, v, p = ctx.saved_tensors
        scale = ctx.scale
        if dout.shape != q.shape:
            raise ValueError('dout 必须与 Attention 输出具有相同形状')
        
        dv = value_gradient(p, dout)
        dp = probability_gradient(dout, v)
        ds = softmax_backward(p, dp)
        dq, dk = query_key_gradients(ds, q, k, scale)
        
        return dq, dk, dv

```

## Test

Run the CPU mechanism tests below; they check the attention forward pass, the numerical gradients of $dQ/dK/dV$ and the Softmax backward, and the input shape contract in order.

```python
# Each test function corresponds to one segment of the local gradients, and the combined test then checks the complete custom backward.

def test_value_gradient():
    """Verify TODO 1: the Value branch matches local autograd."""
    torch.manual_seed(1)
    p = torch.softmax(torch.randn(2, 4, 4, dtype=torch.double), dim=-1)
    v = torch.randn(2, 4, 6, dtype=torch.double, requires_grad=True)
    dout = torch.randn(2, 4, 6, dtype=torch.double)
    (p @ v).backward(dout)
    assert torch.allclose(value_gradient(p, dout), v.grad, atol=1e-8)

def test_probability_gradient():
    """Verify TODO 2: the probability branch matches local autograd."""
    torch.manual_seed(2)
    p = torch.randn(2, 4, 4, dtype=torch.double, requires_grad=True)
    v = torch.randn(2, 4, 6, dtype=torch.double)
    dout = torch.randn(2, 4, 6, dtype=torch.double)
    (p @ v).backward(dout)
    assert torch.allclose(probability_gradient(dout, v), p.grad, atol=1e-8)

def test_softmax_backward():
    """Verify TODO 3: the Softmax backward matches the native operator and the gradient sum of each row is zero."""
    torch.manual_seed(3)
    scores = torch.randn(2, 4, 4, dtype=torch.double, requires_grad=True)
    dp = torch.randn_like(scores)
    p = torch.softmax(scores, dim=-1)
    p.backward(dp)
    manual = softmax_backward(p.detach(), dp)
    assert torch.allclose(manual, scores.grad, atol=1e-8)
    assert torch.allclose(manual.sum(dim=-1), torch.zeros_like(manual.sum(dim=-1)), atol=1e-8)

def test_query_key_gradients():
    """Verify TODO 4: both Query/Key branches include the same scaling factor."""
    torch.manual_seed(4)
    q = torch.randn(2, 4, 6, dtype=torch.double, requires_grad=True)
    k = torch.randn(2, 4, 6, dtype=torch.double, requires_grad=True)
    ds = torch.randn(2, 4, 4, dtype=torch.double)
    scale = q.shape[-1] ** -0.5
    (q @ k.transpose(-2, -1) * scale).backward(ds)
    dq, dk = query_key_gradients(ds, q.detach(), k.detach(), scale)
    assert torch.allclose(dq, q.grad, atol=1e-8)
    assert torch.allclose(dk, k.grad, atol=1e-8)

def test_custom_attention_integration():
    """Verify that the four local mechanisms pass the forward comparison and the numerical gradient check after combination."""
    torch.manual_seed(7)
    q = torch.randn(1, 3, 4, dtype=torch.double, requires_grad=True)
    k = torch.randn(1, 3, 4, dtype=torch.double, requires_grad=True)
    v = torch.randn(1, 3, 4, dtype=torch.double, requires_grad=True)
    output = CustomAttention.apply(q, k, v)
    expected = torch.softmax((q @ k.transpose(-2, -1)) / (q.shape[-1] ** 0.5), dim=-1) @ v
    assert torch.allclose(output, expected, atol=1e-8)
    assert torch.autograd.gradcheck(CustomAttention.apply, (q, k, v), eps=1e-6, atol=1e-4)

def test_attention_input_contract():
    """Verify that mismatched sequence lengths are rejected by the forward contract."""
    q = torch.randn(2, 3, 4)
    try:
        CustomAttention.apply(q, q[:, :2], q)
    except ValueError:
        return
    raise AssertionError("不匹配的序列长度应该触发 ValueError")

test_value_gradient()
test_probability_gradient()
test_softmax_backward()
test_query_key_gradients()
test_custom_attention_integration()
test_attention_input_contract()
print("✅ Attention 反向传播的局部梯度、组合 backward 与输入契约测试通过。")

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
def value_gradient(p, dout):
    """Compute the Value gradient from the probability matrix and the output gradient."""
    # TODO 1: Propagate the Value branch
    dv = torch.matmul(p.transpose(-2, -1), dout)
    return dv


def probability_gradient(dout, v):
    """Compute the probability-matrix gradient from the output gradient and Value."""
    # TODO 2: Propagate the probability branch
    dp = torch.matmul(dout, v.transpose(-2, -1))
    return dp


def softmax_backward(p, dp):
    """Propagate the probability gradient back to the score matrix along the last dimension."""
    # TODO 3: Pass through Softmax
    weighted_sum = (dp * p).sum(dim=-1, keepdim=True)
    ds = p * (dp - weighted_sum)
    return ds


def query_key_gradients(ds, q, k, scale):
    """Propagate the score-matrix gradient back to Query and Key."""
    # TODO 4: Propagate the two input branches of the scaled dot product
    dq = torch.matmul(ds, k) * scale
    dk = torch.matmul(ds.transpose(-2, -1), q) * scale
    return dq, dk


class CustomAttention(torch.autograd.Function):
    """Teaching version of scaled dot-product attention without mask and without dropout.

    Both the inputs and the output use [B, N, d]; this exercise implements only the single-head path with equal-length Q/K/V.
    """
    @staticmethod
    def forward(ctx, q, k, v):
        """Compute scaled dot-product attention.

        Args:
            q, k, v: [B, N, d] tensors; device and dtype must be identical.

        Returns:
            The attention output of shape [B, N, d].
        """
        if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
            raise ValueError('q、k、v 必须是 [batch, seq_len, head_dim] 三维张量')
        if q.shape[:2] != k.shape[:2] or k.shape[:2] != v.shape[:2]:
            raise ValueError('q、k、v 的 batch 和序列长度必须一致')
        if q.size(-1) != k.size(-1) or v.size(-1) != q.size(-1):
            raise ValueError('q、k、v 的 head_dim 必须一致')
        if q.device != k.device or k.device != v.device:
            raise ValueError('q、k、v 必须位于同一 device')
        if q.dtype != k.dtype or k.dtype != v.dtype:
            raise TypeError('q、k、v 必须使用相同 dtype')
        d_k = q.size(-1)
        scale = 1.0 / math.sqrt(d_k)
        
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        p = F.softmax(scores, dim=-1)
        out = torch.matmul(p, v)
        
        ctx.save_for_backward(q, k, v, p)
        ctx.scale = scale
        
        return out

    @staticmethod
    def backward(ctx, dout):
        """Return the gradients of q, k, and v given the upstream output gradient.

        Args:
            dout: upstream gradient with the same shape as the forward output.

        Returns:
            dq, dk, dv, with the same shapes as q, k, v respectively.
        """
        q, k, v, p = ctx.saved_tensors
        scale = ctx.scale
        if dout.shape != q.shape:
            raise ValueError('dout 必须与 Attention 输出具有相同形状')

        dv = value_gradient(p, dout)
        dp = probability_gradient(dout, v)
        ds = softmax_backward(p, dp)
        dq, dk = query_key_gradients(ds, q, k, scale)

        return dq, dk, dv

```

### Explanation

**TODO 1: Propagate the Value branch**

- The local gradient of `O = PV` with respect to Value aggregates `dO` back to each Value position through the transpose of the probability matrix.
- `test_value_gradient` compares this result element by element against local autograd.

**TODO 2: Propagate the probability branch**

- The gradient of the same matrix multiplication with respect to the probability matrix needs to project the output features back to the Key positions, and the resulting shape must match the probability matrix.
- `test_probability_gradient` verifies this branch independently, so that the combined backward cannot hide a local error.

**TODO 3: Pass through Softmax**

- The Softmax backward first subtracts the probability-weighted common component of each row, so the row sums of `dS` should be close to zero.
- `test_softmax_backward` checks both the native operator result and the row-sum invariant.

**TODO 4: Propagate to Query/Key**

- Both input branches of `QK^T` must carry the same scaling factor, while keeping the original shapes of Q and K respectively.
- `test_query_key_gradients` checks the two local gradients, and `test_custom_attention_integration` then verifies the complete combination with numerical gradients.

<a id="framework-check"></a>

## Framework Conformance Check (Optional)

The check below compares the teaching custom Autograd with PyTorch `scaled_dot_product_attention` under the same inputs and upstream gradient.

| Check item | Implementation in this section | Mature framework entry | Pass condition |
| --- | --- | --- | --- |
| Attention output | `CustomAttention.apply` | `scaled_dot_product_attention` | The outputs match without mask and without dropout |
| Q/K/V gradients | The custom `backward` | PyTorch Autograd | Under the same upstream gradient, all three input gradients match within double-precision tolerance |

```python
from importlib.metadata import version


def check_attention_framework_conformance():
    """Check whether the output and the Q/K/V gradients of the custom attention conform to PyTorch SDPA."""
    torch.manual_seed(42)
    base = [torch.randn(2, 4, 3, dtype=torch.float64) for _ in range(3)]
    q1, k1, v1 = [tensor.clone().requires_grad_(True) for tensor in base]
    q2, k2, v2 = [tensor.clone().requires_grad_(True) for tensor in base]
    local_out = CustomAttention.apply(q1, k1, v1)
    framework_out = F.scaled_dot_product_attention(q2, k2, v2, dropout_p=0.0)
    grad_out = torch.randn_like(local_out)
    local_grads = torch.autograd.grad(local_out, (q1, k1, v1), grad_out)
    framework_grads = torch.autograd.grad(framework_out, (q2, k2, v2), grad_out)
    checks = {
        'output_match': bool(torch.allclose(local_out, framework_out, atol=1e-10, rtol=1e-10)),
        'query_gradient_match': bool(torch.allclose(local_grads[0], framework_grads[0], atol=1e-9, rtol=1e-9)),
        'key_gradient_match': bool(torch.allclose(local_grads[1], framework_grads[1], atol=1e-9, rtol=1e-9)),
        'value_gradient_match': bool(torch.allclose(local_grads[2], framework_grads[2], atol=1e-9, rtol=1e-9)),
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


framework_check = check_attention_framework_conformance()
framework_check
```

---

## Related Reading

**Overview:** After completing the local gradient chain, you can continue with the custom automatic differentiation interface and with how tiled attention changes the saving of intermediate states.

- [PyTorch Autograd official documentation](https://pytorch.org/docs/stable/autograd.html)
- [PyTorch custom `autograd.Function` documentation](https://pytorch.org/docs/stable/notes/extending.html)
- [09. Activation and Loss Backward](../02_PyTorch_Algorithms/09_Activation_and_Loss_Backward.md)
- [20. FlashAttention Simulation](../02_PyTorch_Algorithms/20_FlashAttention_Sim.md)
  
---