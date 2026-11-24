# 03. RoPE Tutorial | 旋转位置编码教程

**Difficulty:** Medium | **Environment:** CPU-first | **Tags:** `basic implementation`, `position encoding`, `RoPE` | **Audience:** learners of basic implementation

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/03_RoPE_Tutorial.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Attention itself only looks at the similarity between tokens and does not know who comes first and who comes later. Without position encoding, what the model sees is more like a bag of tokens; but if positions are handled too rigidly, the model can hardly generalize to longer contexts.

RoPE does not add an extra position vector to the token; instead, it writes position information into the rotation of the Query (Q) and the Key (K), so that the attention dot product perceives relative distance. This section unfolds along paired dimensions, position frequencies, relative phase, and length extrapolation, helping you judge which layer of representation the position configuration changes.

**Keywords:** `RoPE`, `position encoding`, `complex tensor`

---
## Prerequisite Reading

**Overview:** First confirm the shapes of Q/K and how the attention dot product is computed, then observe how the rotation angles and position frequencies change the relative position information.

- [P0: 05. PyTorch Tensor Fundamentals](../00_Prerequisites/05_PyTorch_Tensor_Fundamentals.md)
- [P0: 16. Attention Mechanism Intro](../00_Prerequisites/16_Attention_Mechanism_Intro.md)

---
### Step 1: Let attention perceive relative position

The Q/K similarity of attention itself does not know the order of the tokens. RoPE writes position as a rotation on two-dimensional channel pairs: the farther the positions, the larger the rotation phase difference; the inner product of two positions can therefore express the relative distance. The rotation acts only on Q/K, does not directly rewrite V, and does not change the visible range determined by the causal mask.

| Object | What RoPE changes | What RoPE is not responsible for |
|---|---|---|
| Q/K representation | Rotates paired channels according to position | Does not decide which historical positions are visible |
| Similarity | Makes the inner product carry the relative phase difference | Does not replace the content matching of attention |
| Length configuration | Determines the frequency coverage and extrapolation conditions | Does not guarantee task quality beyond the training length |

![RoPE: writing position information into the Q/K rotation](../public/02_PyTorch_Algorithms/03_rope_rotation.svg)

### Step 2: How paired dimensions represent rotation

Hidden channels form two-dimensional planes in pairs. The $i$-th channel pair uses frequency $\omega_i$, and position $m$ corresponds to angle $m\omega_i$; the same rotation acts on Q and K at the same time, so their inner product is mainly determined by the position difference rather than the absolute position. The dimension must be even, and the length of the frequency table must cover the current sequence position.

| Intermediate quantity | Shape or constraint | Mechanism meaning |
|---|---|---|
| Channel pair | `D/2` groups | Each group forms a two-dimensional rotation plane |
| Frequency | High frequency to low frequency | Perceive short-distance changes and slower position changes respectively |
| Complex rotation factor | `[S, D/2]` | Express the rotation uniformly with unit-modulus complex numbers |
| Broadcasting relation | The same position covers all batches and attention heads | Does not change the axis semantics of batch, sequence, and attention head |

### Step 3: Frequency scale, length extension, and verification evidence

RoPE assigns different frequencies to different dimension pairs. When the original frequencies are still used beyond the training length, the model encounters phase combinations that were not sufficiently covered during training; merely increasing `max_position_embeddings` does not automatically give reliable long-context capability. Extension schemes essentially adjust "how positions are mapped to rotation angles", but the object being adjusted and the side effects differ.

| Scheme type | What it changes | Main risk | Evidence that must be added |
|---|---|---|---|
| Adjusting the base frequency `theta` | Changes the rotation speed of each channel pair | The short-distance position resolution changes | Regression within the training length, quality at the target length |
| Position interpolation | Compresses longer positions back into the training position range | Adjacent positions are compressed | Short-text quality, long-distance retrieval |
| Frequency-dependent scaling | Uses different scaling for different frequencies | The configuration is strongly tied to the way the model is trained | Configuration source, length ladder, and failure samples |
| Retraining or continued training | Lets the model adapt to the new position distribution | Requires extra data and training budget | Training curve, target task, and cost |

![Frequency and length extrapolation of RoPE](../public/02_PyTorch_Algorithms/03_rope_length_scaling.svg)

### Step 4: Code design and RoPE rotation verification

The exercise area verifies the basic rotation invariants: the frequency table is jointly determined by positions and channel pairs, and Q/K keep their shape, data type, and norm after the same position rotation. Long-context extension still needs to be evaluated independently on a fixed model and task.

| TODO / Function | Mechanism completed by the learner | Constraint that must be satisfied | Test evidence |
|---|---|---|---|
| TODO 1 · `precompute_freqs_cis` | Generate the complex rotation factors corresponding to positions and paired dimensions | `head_dim` is even; the frequency table is `[S, D/2]` | The first position is not rotated, and the frequency table shape is correct |
| TODO 2 · `apply_rotary_emb` | Convert the paired real dimensions of Q/K into a complex representation | Keep the batch, sequence, and attention head axes | The paired-dimension shape and dtype are correct |
| TODO 3 · `apply_rotary_emb` | Rotate and restore to a real tensor | The Q/K output has the same shape as the input | The rotation takes effect, and the norm and input dtype are preserved |

```python
import torch
```


```python
def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0) -> torch.Tensor:
    """Generate complex rotation factors of shape `[sequence_length, head_dim // 2]`."""
    if dim <= 0 or dim % 2 != 0 or end <= 0 or theta <= 0:
        raise ValueError('dim 必须为正偶数，end 和 theta 必须为正数')
    # ==========================================
    # TODO 1: Construct the inverse frequencies of the paired dimensions, the position angles, and the unit complex rotation factors.
    # ==========================================
    # pair_indices = ???
    # inv_freq = ???
    # positions = ???
    # angles = ???
    raise NotImplementedError('TODO 1：请生成 RoPE 频率表')


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Expand the `[S, D/2]` frequency table to `[1, S, 1, D/2]`."""
    if x.ndim != 4:
        raise ValueError('复数 Q/K 必须是 [B, S, H, D/2]')
    if freqs_cis.shape != (x.shape[1], x.shape[-1]):
        raise ValueError('频率表必须与 sequence 和成对特征维对齐')
    return freqs_cis.view(1, x.shape[1], 1, x.shape[-1])


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same position rotation to the Query and the Key."""
    if xq.shape != xk.shape or xq.ndim != 4 or xq.shape[-1] % 2 != 0:
        raise ValueError('xq/xk 必须是形状相同且最后一维为偶数的四维张量')
    # ==========================================
    # TODO 2: Convert the paired real dimensions into an FP32 complex representation.
    # ==========================================
    # xq_complex = ???
    # xk_complex = ???
    raise NotImplementedError('TODO 2：请完成 Q/K 的成对维表示')

    freqs = reshape_for_broadcast(freqs_cis, xq_complex).to(xq_complex.dtype)
    # ==========================================
    # TODO 3: After the complex rotation, restore to a real tensor of the input dtype.
    # ==========================================
    # xq_out = ???
    # xk_out = ???
    raise NotImplementedError('TODO 3：请完成 RoPE 旋转与还原')

```


```python
# Test design: verify the frequency table, the paired rotation properties, and the input contract separately.

def test_rope_frequency_table():
    """Verify the frequency table shape, the zero-position rotation, and the rejection of illegal configurations."""
    freqs = precompute_freqs_cis(dim=8, end=5)
    assert freqs.shape == (5, 4)
    assert torch.allclose(freqs[0], torch.ones(4, dtype=freqs.dtype))
    for dim, end in ((7, 5), (8, 0)):
        try:
            precompute_freqs_cis(dim, end)
        except ValueError:
            continue
        raise AssertionError('非法频率表配置应被拒绝')


def test_rope_rotation_contract():
    """Verify the shapes and the vector norm invariants before and after the rotation."""
    xq = torch.randn(2, 4, 3, 8)
    xk = torch.randn(2, 4, 3, 8)
    freqs = precompute_freqs_cis(dim=8, end=4)
    q_out, k_out = apply_rotary_emb(xq, xk, freqs)
    assert q_out.shape == xq.shape and k_out.shape == xk.shape
    assert torch.allclose(torch.linalg.vector_norm(q_out, dim=-1), torch.linalg.vector_norm(xq, dim=-1), atol=1e-5)
    assert torch.allclose(torch.linalg.vector_norm(k_out, dim=-1), torch.linalg.vector_norm(xk, dim=-1), atol=1e-5)


def test_rope_position_and_dtype_contract():
    """Verify the position difference, the input data type, and the rejection of odd dimensions."""
    repeated = torch.ones(1, 3, 1, 4, dtype=torch.float16)
    freqs = precompute_freqs_cis(dim=4, end=3)
    rotated, _ = apply_rotary_emb(repeated, repeated, freqs)
    assert rotated.dtype == torch.float16
    assert torch.allclose(rotated[:, 0], repeated[:, 0])
    assert not torch.allclose(rotated[:, 1], repeated[:, 1])
    try:
        apply_rotary_emb(torch.randn(1, 2, 1, 3), torch.randn(1, 2, 1, 3), freqs[:2])
    except ValueError:
        pass
    else:
        raise AssertionError('奇数 head_dim 应被拒绝')


def run_rope_tests():
    """Run the mechanism test set of RoPE."""
    test_rope_frequency_table()
    test_rope_rotation_contract()
    test_rope_position_and_dtype_contract()
    print('✅ RoPE：频率表、旋转性质与输入契约测试通过')


run_rope_tests()

```

🛑 **STOP HERE** 🛑

First complete the exercise area and pass the tests, then continue to view the reference code and analysis.
## Reference Code and Analysis

### Code

```python
def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0) -> torch.Tensor:
    """Generate complex rotation factors of shape `[sequence_length, head_dim // 2]`."""
    if dim <= 0 or dim % 2 != 0 or end <= 0 or theta <= 0:
        raise ValueError('dim 必须为正偶数，end 和 theta 必须为正数')
    # TODO 1: Construct the inverse frequencies of the paired dimensions, the position angles, and the unit complex rotation factors.
    pair_indices = torch.arange(0, dim, 2, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (pair_indices / dim))
    positions = torch.arange(end, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    return torch.polar(torch.ones_like(angles), angles)


def reshape_for_broadcast(freqs_cis: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Expand the `[S, D/2]` frequency table to `[1, S, 1, D/2]`."""
    if x.ndim != 4:
        raise ValueError('复数 Q/K 必须是 [B, S, H, D/2]')
    if freqs_cis.shape != (x.shape[1], x.shape[-1]):
        raise ValueError('频率表必须与 sequence 和成对特征维对齐')
    return freqs_cis.view(1, x.shape[1], 1, x.shape[-1])


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same position rotation to the Query and the Key."""
    if xq.shape != xk.shape or xq.ndim != 4 or xq.shape[-1] % 2 != 0:
        raise ValueError('xq/xk 必须是形状相同且最后一维为偶数的四维张量')
    # TODO 2: Convert the paired real dimensions into an FP32 complex representation.
    xq_complex = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_complex = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))

    freqs = reshape_for_broadcast(freqs_cis, xq_complex).to(xq_complex.dtype)
    # TODO 3: After the complex rotation, restore to a real tensor of the input dtype.
    xq_out = torch.view_as_real(xq_complex * freqs).flatten(-2).to(xq.dtype)
    xk_out = torch.view_as_real(xk_complex * freqs).flatten(-2).to(xk.dtype)
    return xq_out, xk_out

```

### Analysis

#### TODO 1: Generate the position frequency table

- Basis for judgment: each channel pair has an independent inverse frequency, and the outer product of positions and inverse frequencies gives the rotation angle.
- Implementation and evidence: construct the unit-modulus complex factors; the test checks the `[S, D/2]` shape and that position 0 is not rotated.

#### TODO 2: Establish the paired-dimension representation

- Basis for judgment: two adjacent components of the last dimension together form one two-dimensional rotation plane.
- Implementation and evidence: first convert to an FP32 complex representation, while keeping the batch, sequence, and attention head axes.

#### TODO 3: Rotate and restore to a real tensor

- Basis for judgment: multiplication by a unit complex number changes the direction but preserves the norm of each two-dimensional channel pair.
- Implementation and evidence: Q/K use the same position factors and are then restored to the input data type; the test checks the shape, the norm, and the position difference.
## Related Reading

RoPE explains how positions are written into Q/K; if you continue to study long context, you should next compare how the access range limits or propagates long-range information.

- [RoFormer original paper: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- [LLaMA model implementation in Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)
- [04. Multi-Head Attention and GQA](../02_PyTorch_Algorithms/04_Attention_MHA_GQA.md)
- [44. Local, Sliding Window and Sparse Attention](../02_PyTorch_Algorithms/44_Local_Sliding_and_Sparse_Attention.md)
- [LLM Architecture Evolution · RoPE and position encoding](../topic_discussion/llm_architecture_evolution/05_rope_position_encoding.md)
