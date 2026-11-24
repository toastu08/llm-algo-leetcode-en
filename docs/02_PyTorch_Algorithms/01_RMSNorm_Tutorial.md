# 01. RMSNorm Tutorial | RMSNorm 教程

**Difficulty:** Easy | **Environment:** CPU-first | **Tags:** `basic implementation`, `normalization`, `RMSNorm` | **Audience:** learners of basic implementation

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/01_RMSNorm_Tutorial.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

The deeper a Transformer stack gets, the more the scale of the intermediate activations keeps changing. Without normalization, the subsequent matrix multiplications and activation functions easily face unstable inputs; but standard LayerNorm also has to compute both the mean and the variance, which brings extra overhead in large models.

RMSNorm chooses a more direct approach: it no longer subtracts the mean and uses only the root mean square to control the feature scale. This section implements a minimal RMSNorm, focusing on the normalization dimension, the numerical stabilization role of `eps`, and why many LLaMA-family models adopt this lighter normalization layer. After completing it, you can connect it to the later MLP, attention, and full Transformer components.

**Keywords:** `RMSNorm`, `LayerNorm`, `normalization`

---
## Prerequisite Reading

**Overview:** First confirm the normalization dimension and the training interface of the input tensor, then compare how LayerNorm and RMSNorm handle the feature scale.

- [P0: 05. PyTorch Tensor Fundamentals](../00_Prerequisites/05_PyTorch_Tensor_Fundamentals.md)
- [P0: 13. Transformer Block Dataflow and Residual Stream](../00_Prerequisites/13_Transformer_Block_Dataflow_and_Residual_Stream.md)
- [P0: 15. Normalization Techniques](../00_Prerequisites/15_Normalization_Techniques.md)

---
### Step 1: The structural choice from LayerNorm to RMSNorm

What normalization has to solve is scale drift of the residual stream after multiple layers of transformation. LayerNorm performs re-centering and scale normalization at the same time; RMSNorm keeps only scale normalization. Modern decoders usually place normalization before the sublayer, so that the residual main path can pass directly across layers, and then use RMSNorm to provide the attention or MLP with an input whose scale is controlled.

From a geometric point of view, subtracting the mean in LayerNorm removes the component of the vector along the all-ones direction, and the result is then scaled by the variance; RMSNorm does not perform this projection and only scales by the root mean square of the vector. It is therefore not a numerical approximation of LayerNorm, but an active cancellation of the "re-centering" constraint. Whether it applies is still determined jointly by the model structure, initialization, and training results; one cannot infer quality equivalence just because the operator is shorter.

| Structure | Statistical action | Position in the Block | Main trade-off |
|---|---|---|---|
| Post-LayerNorm | Center and scale | After the sublayer and the residual are merged | Deep training relies more on stabilization techniques |
| Pre-LayerNorm | Center and scale | Before the sublayer input | The residual backbone is more direct, but the mean and variance are still computed |
| Pre-RMSNorm | Scale by the root mean square only | Before the sublayer input | The statistical path is shorter, and the output is not guaranteed to have zero mean |

![Position of RMSNorm in the Block](../public/02_PyTorch_Algorithms/01_rmsnorm_diagram.svg)

### Step 2: Formula, normalization axis, and statistical path

For the hidden vector $x\in\mathbb{R}^d$ of each token, RMSNorm computes along the last dimension

$$
\operatorname{RMS}(x)=\sqrt{\frac{1}{d}\sum_{i=1}^{d}x_i^2+\epsilon},\qquad
y=\frac{x}{\operatorname{RMS}(x)}\odot\gamma.
$$

The batch dimension and the sequence dimension remain unchanged; only the channels inside each token participate in the statistics together. The learnable parameter $\gamma\in\mathbb{R}^d$ restores the per-channel scaling capability, and $\epsilon$ prevents division by zero caused by zero vectors or extremely small inputs. When comparing with LayerNorm, you should check the statistical axis, whether the mean is subtracted, the learnable parameters, and the output data type at the same time, and not compare only the one operation missing from the formula.

| Object to check | RMSNorm contract | Common mistake |
|---|---|---|
| Statistical axis | The last dimension of the hidden state | Mixing statistics across the batch or sequence |
| Centering | Does not subtract the mean | Mistakenly written as LayerNorm |
| Learnable state | One set of per-channel scaling parameters | Using a scalar, which loses per-channel capability |
| Shape | Input and output exactly identical | The statistical axis is eliminated, so broadcasting no longer works correctly |

### Step 3: The numerical path under mixed precision

The squares, mean, and inverse square root of RMSNorm form a numerically sensitive reduction path. FP16/BF16 inputs can reduce storage and matrix computation cost, but large activations may overflow when squared, and small activations may also lose statistical precision. Promoting the reduction statistics to FP32 and then restoring the result to the data type of the model main state can protect statistical precision while keeping the interface unchanged. Single-layer numerical consistency can only verify the operator contract; deep-layer stability still needs to be compared under a fixed model, data, and training budget.

| Stage | Recommended computation type | Reason |
|---|---|---|
| Input and model main state | Model dtype | Keep the model interface and storage convention |
| Squares, mean, `rsqrt` | FP32 | Reduce overflow and accumulated error |
| Normalization and channel scaling | FP32 or the safe path specified by the implementation | Avoid premature rounding |
| Output | Restore the input data type | Keep the contract of subsequent sublayers |

![RMSNorm mixed-precision statistical path](../public/02_PyTorch_Algorithms/01_rmsnorm_statistics.svg)

### Step 4: Code design and the RMSNorm contract

The exercise area uses one minimal module to carry three mechanism responsibilities: per-feature scaling parameters, RMS statistics along the last dimension, and dtype alignment. The fixed skeleton handles the module interface; the learner only fills in the variables that determine the numerical path.

| TODO / Function | Mechanism completed by the learner | Constraint that must be satisfied | Test evidence |
|---|---|---|---|
| TODO 1: Create per-feature scaling parameters<br>`RMSNorm.__init__` | Create learnable per-feature scaling parameters | Shape is `[D]`, initial value is 1, participates in backpropagation | Parameter shape, initial value, and gradient existence are correct |
| TODO 2: Compute RMS normalization<br>`RMSNorm._norm` | Compute the root mean square in FP32 along the last dimension and normalize | Keep the statistical axis; zero input yields a finite result | Matches the explicit FP32 reference result |
| TODO 3: Restore the output contract<br>`RMSNorm.forward` | Apply per-feature scaling and restore the input data type | Output shape and data type match the input | FP16 path values, shape, and gradients are correct |

```python
import torch
import torch.nn as nn
```


```python
class RMSNorm(nn.Module):
    """Normalize along the last dimension and keep the per-feature scaling parameters."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        if hidden_size <= 0:
            raise ValueError('hidden_size 必须为正数')
        self.eps = eps
        # ==========================================
        # TODO 1: Create per-feature scaling parameters
        # ==========================================
        # self.weight = ???  # [D]; the initial value is all 1, and it participates in gradient updates.
        raise NotImplementedError('TODO 1：请创建 RMSNorm 的缩放参数')

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        """Compute RMS normalization in the FP32 path and return an FP32 result."""
        if x.ndim < 1:
            raise ValueError('x 至少需要包含一个特征维')
        # ==========================================
        # TODO 2: Compute RMS normalization
        # ==========================================
        # x_fp32 = ???  # Same shape as x; the statistical path uses FP32.
        # mean_square = ???  # [..., 1]; reduce along the last dimension and keep that axis.
        # normalized = ???  # Same shape as x; zero input must stay finite.
        raise NotImplementedError('TODO 2：请完成 RMS 统计与归一化')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scale the normalized result and restore the input dtype."""
        # ==========================================
        # TODO 3: Restore the output contract
        # ==========================================
        # weight = ???  # [D]; aligned with the input data type.
        # normalized = ???  # FP32 normalization result.
        # output = ???  # Same shape and data type as x.
        raise NotImplementedError('TODO 3：请完成缩放与 dtype 对齐')

```


```python
# Test design: locate the parameter contract, the RMS numerical path, and the dtype/gradient alignment separately.

def _rmsnorm_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Construct the reference result using explicit FP32 statistics."""
    x_fp32 = x.float()
    mean_square = x_fp32.pow(2).mean(dim=-1, keepdim=True)
    return (x_fp32 * torch.rsqrt(mean_square + eps) * weight.float()).to(x.dtype)


def test_rmsnorm_parameter_contract():
    """Verify the type, shape, and unit initial value of the scaling parameter."""
    norm = RMSNorm(hidden_size=4)
    assert isinstance(norm.weight, nn.Parameter)
    assert norm.weight.shape == (4,)
    assert torch.equal(norm.weight.detach(), torch.ones(4))


def test_rmsnorm_numeric_contract():
    """Verify the RMS numerical path for normal input and zero input."""
    x = torch.tensor([[[3.0, 4.0], [0.0, 0.0]]])
    norm = RMSNorm(hidden_size=2, eps=1e-6)
    output = norm(x)
    expected = _rmsnorm_reference(x, norm.weight, norm.eps)
    assert torch.allclose(output, expected, atol=1e-6)
    assert torch.isfinite(output).all()


def test_rmsnorm_dtype_and_gradient_contract():
    """Verify the output contract and the two kinds of gradients of low-precision input."""
    x = torch.randn(2, 3, 4, dtype=torch.float16, requires_grad=True)
    norm = RMSNorm(hidden_size=4).to(dtype=torch.float16)
    output = norm(x)
    expected = _rmsnorm_reference(x, norm.weight, norm.eps)
    assert output.shape == x.shape
    assert output.dtype == x.dtype
    assert torch.allclose(output.float(), expected.float(), rtol=1e-3, atol=1e-4)
    output.float().sum().backward()
    assert norm.weight.grad is not None
    assert x.grad is not None


def run_rmsnorm_tests():
    """Run the parameter, numerical, and data type/gradient contract tests in order."""
    test_rmsnorm_parameter_contract()
    test_rmsnorm_numeric_contract()
    test_rmsnorm_dtype_and_gradient_contract()
    print('✅ RMSNorm：参数、数值路径与 dtype/梯度契约测试通过')


run_rmsnorm_tests()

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
class RMSNorm(nn.Module):
    """Normalize along the last dimension and keep the per-feature scaling parameters."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        if hidden_size <= 0:
            raise ValueError('hidden_size 必须为正数')
        self.eps = eps
        # TODO 1: Create per-feature scaling parameters
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        """Compute RMS normalization in the FP32 path and return an FP32 result."""
        if x.ndim < 1:
            raise ValueError('x 至少需要包含一个特征维')
        # TODO 2: Compute RMS normalization
        x_fp32 = x.float()
        mean_square = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        normalized = x_fp32 * torch.rsqrt(mean_square + self.eps)
        return normalized

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Scale the normalized result and restore the input dtype."""
        # TODO 3: Restore the output contract
        weight = self.weight.to(dtype=x.dtype)
        normalized = self._norm(x)
        output = (normalized * weight).to(dtype=x.dtype)
        return output

```

### Analysis

#### TODO 1: Create per-feature scaling parameters

- Each feature channel needs to independently restore scaling capability, so the parameter shape must be `[D]`, and the unit initial value keeps the initial normalization scale.
- The answer registers an all-ones tensor as a learnable parameter; the parameter contract test checks the type, shape, and initial value, and the gradient test confirms that it participates in backpropagation.

#### TODO 2: Compute RMS normalization

- The statistics are computed only along the last dimension, and the singleton axis is kept for broadcasting; the FP32 reduction reduces the numerical risk accumulated by low-precision squares and sums.
- The answer forms the inverse root mean square from the mean square value and $\epsilon$; the numerical test compares with the explicit FP32 reference result and checks that zero input stays finite.

#### TODO 3: Restore the output contract

- After the per-feature parameters are multiplied with the normalized result, the output must restore the data type and shape of the input.
- The answer explicitly forms the output and converts the data type; the test verifies the values, the shape, the data type, and the input and parameter gradients at the same time.
## Related Reading

When you want to compare the formulas in this section with real model implementations, you can first read the original paper, then look at the normalization position in open-source decoder implementations.

- [RMSNorm original paper: Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- [LLaMA model implementation in Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)
- [02. SwiGLU Activation](../02_PyTorch_Algorithms/02_SwiGLU_Activation.md)
- [04. Multi-Head Attention and GQA](../02_PyTorch_Algorithms/04_Attention_MHA_GQA.md)
- [P1: Operator Fusion Introduction](../01_Hardware_Math_and_Systems/19_Operator_Fusion_Introduction.md)
