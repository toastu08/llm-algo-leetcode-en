# 02. SwiGLU Activation | SwiGLU 激活

**Difficulty:** Easy | **Environment:** CPU-first | **Tags:** `basic implementation`, `activation function`, `SwiGLU` | **Audience:** learners of basic implementation

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/02_SwiGLU_Activation.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

The MLP of a Transformer is not simply about projecting a vector to a higher dimension, passing it through an activation function, and then projecting it down. Large models need to learn, within the features of each token, "which information should be amplified and which information should be suppressed"; the single-path activation of ordinary ReLU/GELU can hardly express this selection process explicitly.

SwiGLU uses two parallel branches for gating: one provides candidate features, and the other decides how much passes through. This section unfolds along the single-path feed-forward network, dual-path gating, and capacity alignment, helping you judge what the gated structure changes and why the intermediate dimension needs to be reallocated.

**Keywords:** `SwiGLU`, `GLU`, `gating`

---
## Prerequisite Reading

**Overview:** First be able to read out the positions of the element-wise activation, the matrix projection, and the normalization, then compare the single-path activation of the MLP with the dual-path gating of SwiGLU.

- [P0: 05. PyTorch Tensor Fundamentals](../00_Prerequisites/05_PyTorch_Tensor_Fundamentals.md)
- [P0: 14. Activation Functions](../00_Prerequisites/14_Activation_Functions.md)
- [P0: 15. Normalization Techniques](../00_Prerequisites/15_Normalization_Techniques.md)

---
### Step 1: From the single-path FFN to dual-path gating

A normal FFN has only one nonlinear transformation path; GLU adds a gating branch, letting one set of features control another set of candidate content; SwiGLU then replaces the bounded Sigmoid gate with a smooth SiLU gate, so that each intermediate feature obtains an independent selection strength.

| Structure | Intermediate path | Selection mechanism |
| --- | --- | --- |
| FFN | `up → activation → down` | All intermediate dimensions pass through the same activation together |
| GLU | `content × sigmoid(gate) → down` | The Sigmoid gate controls the candidate features |
| SwiGLU | `up × SiLU(gate) → down` | The SiLU gate keeps a smooth, learnable selection |

![The gate / up / down three lines of SwiGLU](../public/02_PyTorch_Algorithms/02_swiglu_gate.svg)
### Step 2: Why the gated capacity needs to be realigned

SwiGLU has one more intermediate branch than the single-path FFN. If the intermediate width of the standard FFN is still used, both the parameter count and the computation amount increase noticeably, so the capacity basis must be fixed first when comparing the two types of structure. The common $8d/3$ intermediate dimension comes from the parameter budget balance between the three mappings and the two mappings of a standard FFN.

| Structure | Number of projections | Approximate parameter count | Intermediate dimension when aligned with the standard `4d` FFN |
| --- | ---: | ---: | --- |
| Standard FFN | 2 | `2dh` | `h = 4d`, about `8d²` |
| SwiGLU | 3 | `3dh` | `h ≈ 8d/3`, about `8d²` |

![Capacity alignment of the standard FFN and SwiGLU](../public/02_PyTorch_Algorithms/02_swiglu_capacity.svg)
### Step 3: Gating semantics and the model block interface

The gate values of SwiGLU come from SiLU, so they are not probabilities constrained between 0 and 1, nor a simple switch. The gate branch and the candidate branch must correspond element by element in the same intermediate feature space; the multiplied result then returns to the model hidden dimension before it can continue into the residual path.

| Mechanism relationship | Constraint that must be maintained | Easy to misunderstand |
| --- | --- | --- |
| Gate value | Produced by SiLU, can be negative, and is not limited to 1 | Cannot be interpreted as a probability or a binary mask |
| The two intermediate branches | Feature width and element-wise positions must be consistent | Not two sets of features that can be paired arbitrarily |
| MLP output | Restored to the model hidden dimension | Residual addition and normalization belong to the outer relations of the model block |
### Step 4: Code design and the SwiGLU MLP contract

The exercise area connects capacity derivation, hardware multiple alignment, dual-branch projection, and gated projection back in sequence. The fixed skeleton keeps the module interface; the learner fills in the four variables that affect the shape and the numerical results.

| TODO / Function | Mechanism completed by the learner | Constraint that must be satisfied | Test evidence |
|---|---|---|---|
| TODO 1 · `calculate_intermediate_size` | Compute the theoretical intermediate dimension of SwiGLU | Use the capacity relation of $8/3 \times hidden\_size$ | The theoretical dimension matches expectations |
| TODO 2 · `calculate_intermediate_size` | Round the intermediate dimension up to a multiple of `multiple_of` | After alignment it is not smaller than the theoretical dimension and is the specified multiple | Configurations such as `4096 → 11008` are correct |
| TODO 3 · `SwiGLU_MLP.__init__` | Define the fused gate/up projection and the down projection | The fused projection output is `2 × intermediate_size`; neither has a bias | The two branches and the projection-back dimension are correct |
| TODO 4 · `SwiGLU_MLP.forward` | Complete the SiLU gating, the element-wise multiplication, and the projection back | After `SiLU(gate) * up`, project back to the hidden dimension | The output shape is correct, and both the gate and the up branch affect the output |

```python
import torch
import torch.nn as nn
```


```python
def calculate_intermediate_size(hidden_size: int, multiple_of: int = 256) -> int:
    """Compute the aligned intermediate dimension of a LLaMA-style SwiGLU."""
    if hidden_size <= 0 or multiple_of <= 0:
        raise ValueError('hidden_size 和 multiple_of 必须为正数')
    # ==========================================
    # TODO 1: Compute the theoretical intermediate dimension by the 8/3 capacity relation.
    # ==========================================
    # theoretical_size = ???

    # ==========================================
    # TODO 2: Round up to a multiple of multiple_of.
    # ==========================================
    # aligned_size = ???
    raise NotImplementedError('TODO 1/2：请完成中间维推导与对齐')


class SwiGLU_MLP(nn.Module):
    """SwiGLU feed-forward layer using a fused gate/up projection."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        if hidden_size <= 0 or intermediate_size <= 0:
            raise ValueError('hidden_size 和 intermediate_size 必须为正数')
        # ==========================================
        # TODO 3: Construct the bias-free fused gate/up projection and down projection.
        # ==========================================
        # self.gate_up_proj = ???
        # self.down_proj = ???
        raise NotImplementedError('TODO 3：请定义 SwiGLU 投影层')

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform the gate/up split, the SiLU gating, and the down projection."""
        # ==========================================
        # TODO 4: Complete the gated forward pass.
        # ==========================================
        # gate_up = ???
        # gate, up = ???
        # gated = ???
        raise NotImplementedError('TODO 4：请完成 SwiGLU 门控前向')

```


```python
# Test design: verify capacity derivation, the projection contract, and the gated forward pass separately, rather than checking only the final shape.

def test_swiglu_intermediate_size():
    """Verify the theoretical intermediate dimension, the multiple alignment, and the rejection of illegal input."""
    assert calculate_intermediate_size(4096, multiple_of=256) == 11008
    assert calculate_intermediate_size(64, multiple_of=16) == 176
    for hidden_size, multiple_of in ((0, 16), (64, 0)):
        try:
            calculate_intermediate_size(hidden_size, multiple_of)
        except ValueError:
            continue
        raise AssertionError('非法维度参数应被拒绝')


def test_swiglu_projection_contract():
    """Verify the shape and bias contract of the fused projection and the projection back."""
    mlp = SwiGLU_MLP(hidden_size=8, intermediate_size=16)
    assert mlp.gate_up_proj.in_features == 8
    assert mlp.gate_up_proj.out_features == 32
    assert mlp.down_proj.in_features == 16
    assert mlp.down_proj.out_features == 8
    assert mlp.gate_up_proj.bias is None and mlp.down_proj.bias is None


def test_swiglu_gated_forward():
    """Verify the gated forward values, the output shape, and the gradient connectivity."""
    torch.manual_seed(7)
    mlp = SwiGLU_MLP(hidden_size=4, intermediate_size=6)
    x = torch.randn(2, 3, 4, requires_grad=True)
    output = mlp(x)
    gate, up = torch.chunk(mlp.gate_up_proj(x), 2, dim=-1)
    expected = mlp.down_proj(torch.nn.functional.silu(gate) * up)
    assert output.shape == x.shape
    assert torch.allclose(output, expected)
    output.sum().backward()
    assert x.grad is not None


def run_swiglu_tests():
    """Run the mechanism test set of SwiGLU."""
    test_swiglu_intermediate_size()
    test_swiglu_projection_contract()
    test_swiglu_gated_forward()
    print('✅ SwiGLU：容量、投影与门控前向测试通过')


run_swiglu_tests()

```

🛑 **STOP HERE** 🛑

First complete the exercise area and pass the tests, then continue to view the reference code and analysis.
## Reference Code and Analysis

### Code

```python
def calculate_intermediate_size(hidden_size: int, multiple_of: int = 256) -> int:
    """Compute the aligned intermediate dimension of a LLaMA-style SwiGLU."""
    if hidden_size <= 0 or multiple_of <= 0:
        raise ValueError('hidden_size 和 multiple_of 必须为正数')
    # TODO 1: Compute the theoretical intermediate dimension by the 8/3 capacity relation.
    theoretical_size = int(hidden_size * 8 / 3)
    # TODO 2: Round up to a multiple of multiple_of.
    aligned_size = ((theoretical_size + multiple_of - 1) // multiple_of) * multiple_of
    return aligned_size


class SwiGLU_MLP(nn.Module):
    """SwiGLU feed-forward layer using a fused gate/up projection."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        if hidden_size <= 0 or intermediate_size <= 0:
            raise ValueError('hidden_size 和 intermediate_size 必须为正数')
        # TODO 3: Construct the bias-free fused gate/up projection and down projection.
        self.gate_up_proj = nn.Linear(hidden_size, 2 * intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform the gate/up split, the SiLU gating, and the down projection."""
        # TODO 4: Complete the gated forward pass.
        gate_up = self.gate_up_proj(x)
        gate, up = torch.chunk(gate_up, 2, dim=-1)
        gated = torch.nn.functional.silu(gate) * up
        return self.down_proj(gated)

```

### Analysis

#### TODO 1: Derive the theoretical intermediate dimension

- Basis for judgment: SwiGLU has three projections, gate, up, and down, and needs to be compared with a standard `4D` FFN under a similar parameter budget.
- Implementation and evidence: the theoretical width is obtained as $8/3 \times hidden\_size$, and the test checks known configurations.

#### TODO 2: Perform the multiple alignment

- Basis for judgment: the aligned value must not be smaller than the theoretical width and must be divisible by `multiple_of`.
- Implementation and evidence: rounding up is used instead of rounding to nearest, and the test covers common dimensions and illegal parameters.

#### TODO 3: Establish the three-projection contract

- Basis for judgment: the fused projection produces the two equal-width gate/up branches at once, and the down projection then returns to the model hidden dimension.
- Implementation and evidence: the test checks the input and output dimensions and the no-bias constraint.

#### TODO 4: Complete the gated data flow

- Basis for judgment: the candidate content must be selected by `SiLU(gate) * up` before it can be projected back.
- Implementation and evidence: the test checks the reference values, the output shape, and the backward gradients at the same time.
## Related Reading

The gated activation in this section can be read further along two lines: one is the original design of the GLU family, and the other is how the three projections gate / up / down are realized in the LLaMA implementation.

- [GLU family original paper: GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- [LLaMA model implementation in Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)
- [03. RoPE Rotary Position Embedding](../02_PyTorch_Algorithms/03_RoPE_Tutorial.md)
- [04. Multi-Head Attention and GQA](../02_PyTorch_Algorithms/04_Attention_MHA_GQA.md)
- [P1: Tensor Core and Mixed Precision](../01_Hardware_Math_and_Systems/12_TensorCore_and_Mixed_Precision.md)
- [P1: Operator Fusion Introduction](../01_Hardware_Math_and_Systems/19_Operator_Fusion_Introduction.md)
