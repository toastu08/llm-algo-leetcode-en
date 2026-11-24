# 00. PyTorch Warmup | PyTorch 热身

**Difficulty:** Easy | **Environment:** CPU-first | **Tags:** `basic implementation`, `PyTorch`, `introductory warmup` | **Audience:** learners of basic implementation

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/00_PyTorch_Warmup.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Every decoder component in Part 02 starts from the same input state: token IDs first become continuous representations, then complete the forward computation along the model backbone; during training, the loss then passes gradients back to the parameters. Tensor axes, vocabulary indices, and the computation graph together constrain this path.

After completing this section, you will be able to rearrange tensors according to the meaning of each dimension, explain how a token id selects a vocabulary vector, and verify local backpropagation with the saved forward state.

**Keywords:** `reshape`, `Embedding`, `backpropagation`

---
## Prerequisite Reading

**Overview:** The following directly uses tensor rearrangement, Embedding, and Autograd; if you are not yet familiar with these operations, you can first use the corresponding pages to fill in a minimal example.

- [P0: 05. PyTorch Tensor Fundamentals](../00_Prerequisites/05_PyTorch_Tensor_Fundamentals.md)
- [P0: 07. PyTorch Autograd and Backward](../00_Prerequisites/07_PyTorch_Autograd_and_Backward.md)
- [P0: 09. PyTorch nn.Module Basics](../00_Prerequisites/09_PyTorch_nn_Module_Basics.md)

---
### Step 1: Organize spatial features into a sequence

The model requires not only the correct number of elements but also that each axis carries the correct semantics. When two-dimensional features enter a sequence model, spatial positions must be unrolled into the token axis in a fixed order, while the channel dimension is kept as the feature of each token; when multi-head representations return to the backbone state, the token order must likewise remain unchanged.

| Input | Target | Semantics to preserve |
| --- | --- | --- |
| `[B, C, H, W]` image features | `[B, H×W, C]` sequence features | Each spatial position still corresponds to the original `C` channel values |
| Multi-head representation `[B, H, S, D]` | `[B, S, H×D]` | Token order unchanged; only the attention heads and the head dimension are merged |

![Tensor shape flowing from basic operations to attention](../public/02_PyTorch_Algorithms/00_tensor_shape_flow.svg)
### Step 2: From tokenizer output to a continuous representation

The tokenizer maps text to vocabulary IDs. Each ID selects one row in the vocabulary matrix, producing the continuous vector of the corresponding token; these vectors keep the original input order and form the main state that subsequent model blocks read. Lookup is valid only if the IDs have an integer type, the shape matches the batch–sequence layout, and the values do not cross the vocabulary boundary.

| Object | Shape | Meaning |
| --- | --- | --- |
| `input_ids` | `[B, S]`, `torch.long` | Vocabulary IDs output by the tokenizer; must fall in `[0,V)` |
| Token embedding weight | `[V, D]` | Trainable vector table for the `V` tokens |
| Token embedding output | `[B, S, D]` | Continuous representations corresponding one-to-one with the input positions |
### Step 3: Let gradients return to the parameters along the computation graph

Training requires not only the forward output but also passing the change of the loss with respect to the output back to the inputs and parameters. A local linear transform saves the input and the weight, and an activation function saves the state that decides whether gradients can pass; backpropagation consumes these states in the reverse direction and produces the corresponding gradients. The more states are saved, the more direct the backward pass, but the higher the training memory footprint.

| Stage | Key state | Its role in subsequent computation |
| --- | --- | --- |
| Linear transform forward | Input, weight | Determines the matrix relation between the weight gradient and the input gradient |
| Activation forward | Activation gating state | Determines which positions allow gradients to continue passing |
| Backpropagation | Upstream gradient | Successively forms the input, weight, and bias gradients |

![The training loop of forward and backward propagation](../public/02_PyTorch_Algorithms/00_forward_backward_flow.svg)
### Step 4: Code design and basic contract verification

This exercise uses the completed token id input validation as a common prerequisite. You will complete tensor rearrangement, Embedding lookup, forward state saving, and local backpropagation; the tests check shape semantics, lookup equivalence, forward values, and gradient consistency respectively.

| TODO / Function | Mechanism completed by the learner | Constraint that must be satisfied | Test evidence |
|---|---|---|---|
| TODO 1: Sequence rearrangement that preserves the position–channel correspondence<br>`tensor_warmup` | Organize two-dimensional features into a sequence representation | Element count and spatial order unchanged; channels become the last dimension | The shapes and values of both rearrangements match |
| TODO 2: Verify Embedding lookup equivalence<br>`embedding_warmup` | Generate two lookup results with the same vocabulary matrix | The token id must select the same row vector | The module output matches the direct indexing result |
| TODO 3: Save local forward state<br>`LinearReLUFunction.forward` | Compute the linear transform and the activation, and save the states required for backward | Output shape correct; gating state matches the pre-activation value | Matches the PyTorch forward result |
| TODO 4: Pass gradients back by the chain rule<br>`LinearReLUFunction.backward` | Obtain the input, weight, and bias gradients from the upstream gradient | The three gradient shapes match the corresponding objects | Matches the Autograd gradients |

```python
# Import all required libraries
import torch
import torch.nn as nn
import torch.nn.functional as F
import einops
```


```python
def validate_token_ids(input_ids: torch.Tensor, vocab_size: int) -> None:
    """Check whether the tokenizer output can be used directly as the input of an Embedding."""
    is_rank_two = input_ids.ndim == 2
    is_integer_ids = input_ids.dtype == torch.long
    ids_in_vocab = vocab_size > 0 and (input_ids.numel() == 0 or (input_ids.min() >= 0 and input_ids.max() < vocab_size))
    if not (is_rank_two and is_integer_ids and ids_in_vocab):
        raise ValueError('input_ids 必须是词表范围内的二维 torch.long 张量')


def tensor_warmup(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Organize the `[B, C, H, W]` image features into a `[B, H×W, C]` sequence."""
    if x.ndim != 4:
        raise ValueError('x 必须是 [batch, channels, height, width]')
    # ==========================================
    # TODO 1: Sequence rearrangement that preserves the position–channel correspondence
    # ==========================================
    # x_native = ???  # [B, H×W, C]; spatial positions are unrolled in the original order.
    # x_einops = ???  # [B, H×W, C]; must match the native rearrangement element by element.
    raise NotImplementedError('TODO 1：请完成空间特征到序列的重排')
    return x_native, x_einops


def embedding_warmup(input_ids: torch.Tensor, vocab_size: int, hidden_dim: int):
    """Compare the lookup results of `nn.Embedding` and direct weight indexing."""
    validate_token_ids(input_ids, vocab_size)
    if hidden_dim <= 0:
        raise ValueError('hidden_dim 必须为正数')
    # ==========================================
    # TODO 2: Verify Embedding lookup equivalence
    # ==========================================
    # emb_layer = ???  # Trainable vocabulary matrix of shape [V, D].
    # out_official = ???  # [B, S, D]; lookup through the Embedding module.
    # out_manual = ???  # [B, S, D]; directly select the corresponding rows from the same weight.
    raise NotImplementedError('TODO 2：请完成 Embedding 查表对照')
    return out_official, out_manual


class LinearReLUFunction(torch.autograd.Function):
    """Implement `relu(x @ W^T + b)`, and explicitly save the states required for the ReLU backward pass."""
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
        # ==========================================
        # TODO 3: Save local forward state
        # ==========================================
        # z = ???  # [..., out_features]; pre-activation value of the linear transform.
        # y = ???  # Same shape as z; negative positions must be clipped.
        # mask = ???  # bool tensor; True means the gradient is allowed to pass.
        raise NotImplementedError('TODO 3：请实现 Linear → ReLU 前向')
        ctx.save_for_backward(x, weight, mask)
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight, mask = ctx.saved_tensors
        # ==========================================
        # TODO 4: Pass gradients back by the chain rule
        # ==========================================
        # grad_z = ???  # Same shape as grad_output; positions where the activation is off must be 0.
        # grad_x = ???  # Same shape as x.
        # grad_weight = ???  # Same shape as weight.
        # grad_bias = ???  # Same shape as bias; sum over the batch dimension.
        raise NotImplementedError('TODO 4：请实现 Linear → ReLU 反向')
        return grad_x, grad_weight, grad_bias
```


```python
# Test design: verify token ids, tensor rearrangement, Embedding lookup, and the Linear → ReLU forward/backward separately.
# Each test corresponds to one mechanism responsibility, making it easy to locate an unfinished TODO.

def test_token_id_contract():
    """Verify that legal token ids pass, and that wrong shapes, types, and out-of-range values are rejected."""
    validate_token_ids(torch.tensor([[0, 2], [1, 3]], dtype=torch.long), 4)
    for input_ids in (torch.tensor([0, 1]), torch.tensor([[0.0, 1.0]]), torch.tensor([[0, 4]], dtype=torch.long)):
        try: validate_token_ids(input_ids, 4)
        except ValueError: continue
        raise AssertionError('不合法的 tokenizer 输出应被拒绝')

def test_spatial_to_sequence_rearrangement():
    """Verify that the two rearrangements preserve the same spatial order and channel semantics."""
    x=torch.arange(2*3*4*5,dtype=torch.float32).reshape(2,3,4,5)
    native, semantic=tensor_warmup(x)
    assert native.shape == semantic.shape == (2,20,3)
    assert torch.equal(native,semantic) and torch.equal(native[0,0],x[0,:,0,0])
    try: tensor_warmup(torch.randn(2,3,4))
    except ValueError: pass
    else: raise AssertionError('非四维特征应被拒绝')

def test_embedding_lookup_equivalence():
    """Verify that the Embedding module is equivalent to direct indexing of the same weight matrix."""
    official,manual=embedding_warmup(torch.tensor([[0,3],[2,1]],dtype=torch.long),4,6)
    assert official.shape == manual.shape == (2,2,6)
    assert torch.allclose(official,manual)

def test_linear_relu_forward():
    """Verify that the custom forward matches the PyTorch linear transform plus ReLU."""
    x=torch.tensor([[1.,-2.],[.5,3.]],requires_grad=True)
    weight=torch.tensor([[1.,1.],[-1.,.5]],requires_grad=True); bias=torch.tensor([0.,-.5],requires_grad=True)
    actual=LinearReLUFunction.apply(x,weight,bias); expected=F.relu(F.linear(x,weight,bias))
    assert torch.allclose(actual,expected)
    assert torch.all(actual[F.linear(x,weight,bias)<0] == 0)

def test_linear_relu_backward():
    """Verify that the input, weight, and bias gradients match the Autograd reference results."""
    x=torch.randn(2,4,requires_grad=True); weight=torch.randn(3,4,requires_grad=True); bias=torch.randn(3,requires_grad=True)
    F.relu(F.linear(x,weight,bias)).sum().backward(); expected=(x.grad.clone(),weight.grad.clone(),bias.grad.clone())
    x.grad=weight.grad=bias.grad=None
    LinearReLUFunction.apply(x,weight,bias).sum().backward()
    assert torch.allclose(x.grad,expected[0]) and torch.allclose(weight.grad,expected[1]) and torch.allclose(bias.grad,expected[2])

def run_warmup_tests():
    """Run the four mechanism exercises and their common input contract test in order."""
    test_token_id_contract(); test_spatial_to_sequence_rearrangement(); test_embedding_lookup_equivalence(); test_linear_relu_forward(); test_linear_relu_backward()
    print('✅ Warmup：输入、重排、查表、前向与反向契约测试通过')

try: run_warmup_tests()
except NotImplementedError:
    print('请先完成 TODO 1–4，再运行测试。'); raise
```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code and pass the tests yourself first.<br>
> If you get stuck, you can continue downward to view the reference code.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
def validate_token_ids(input_ids: torch.Tensor, vocab_size: int) -> None:
    """Check whether the tokenizer output can be used directly as the input of an Embedding."""
    # Common input contract: token ids must be a two-dimensional integer tensor within the vocabulary range.
    is_rank_two = input_ids.ndim == 2
    is_integer_ids = input_ids.dtype == torch.long
    ids_in_vocab = vocab_size > 0 and (input_ids.numel() == 0 or (input_ids.min() >= 0 and input_ids.max() < vocab_size))
    if not (is_rank_two and is_integer_ids and ids_in_vocab):
        raise ValueError('input_ids 必须是词表范围内的二维 torch.long 张量')


def tensor_warmup(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Organize the `[B, C, H, W]` image features into a `[B, H×W, C]` sequence."""
    if x.ndim != 4:
        raise ValueError('x 必须是 [batch, channels, height, width]')
    # TODO 1: Sequence rearrangement that preserves the position–channel correspondence
    x_native = x.permute(0, 2, 3, 1).reshape(x.shape[0], x.shape[2] * x.shape[3], x.shape[1])
    x_einops = einops.rearrange(x, 'b c h w -> b (h w) c')
    return x_native, x_einops


def embedding_warmup(input_ids: torch.Tensor, vocab_size: int, hidden_dim: int):
    """Compare the lookup results of `nn.Embedding` and direct weight indexing."""
    validate_token_ids(input_ids, vocab_size)
    if hidden_dim <= 0:
        raise ValueError('hidden_dim 必须为正数')
    # TODO 2: Verify Embedding lookup equivalence
    emb_layer = nn.Embedding(vocab_size, hidden_dim)
    emb_layer.weight.data.normal_(0, 0.1)
    out_official = emb_layer(input_ids)
    out_manual = emb_layer.weight[input_ids]
    return out_official, out_manual


class LinearReLUFunction(torch.autograd.Function):
    """Implement `relu(x @ W^T + b)`, and explicitly save the states required for the ReLU backward pass."""
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor):
        # TODO 3: Save local forward state
        z = F.linear(x, weight, bias)
        y = F.relu(z)
        mask = z > 0
        ctx.save_for_backward(x, weight, mask)
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x, weight, mask = ctx.saved_tensors
        # TODO 4: Pass gradients back by the chain rule
        grad_z = grad_output * mask
        grad_x = grad_z @ weight
        grad_weight = grad_z.transpose(-1, -2) @ x
        grad_bias = grad_z.sum(dim=0)
        return grad_x, grad_weight, grad_bias
```

### Analysis

#### TODO 1: Sequence rearrangement that preserves the position–channel correspondence

- Spatial positions form the sequence axis and channels form the feature axis; neither the number of elements nor the position correspondence may change before and after the rearrangement.
- The answer uses native tensor operations and semantic rearrangement respectively, and the test compares the shapes, the element-wise results, and the first spatial position.

#### TODO 2: Verify Embedding lookup equivalence

- The meaning of a token id is a vocabulary row number, so both paths must read the same weight.
- The answer compares the module lookup with direct indexing, and the test verifies that the output shapes and values are exactly the same.

#### TODO 3: Save local forward state

- The pre-activation value determines the gating state of the ReLU, while the input and the weight are used to form the two kinds of matrix gradients.
- The answer saves the minimal necessary state, and the test compares the output element by element with the PyTorch reference path.

#### TODO 4: Pass gradients back by the chain rule

- The upstream gradient first passes through the activation gate, and is then projected onto the input, the weight, and the bias respectively.
- The answer keeps the three kinds of gradients in the same shape as the target objects, and the test compares them with the reference gradients produced by Autograd.
## Related Reading

The basic operators in this section can be continued in two directions: first look at PyTorch's official tensor and automatic differentiation interfaces, then put these operations back into the GPU precision and memory hierarchy.

- [PyTorch Tensor documentation](https://pytorch.org/docs/stable/tensors.html)
- [PyTorch Autograd documentation](https://pytorch.org/docs/stable/autograd.html)
- [einops open-source repository](https://github.com/arogozhnikov/einops)
- [PyTorch original paper: An Imperative Style, High-Performance Deep Learning Library](https://arxiv.org/abs/1912.01703)
- [P1: Data Formats and Mixed Precision for Large Models](../01_Hardware_Math_and_Systems/01_Data_Types_and_Precision.md)
- [P1: GPU Physical Architecture and Memory Hierarchy](../01_Hardware_Math_and_Systems/03_GPU_Architecture_and_Memory.md)
