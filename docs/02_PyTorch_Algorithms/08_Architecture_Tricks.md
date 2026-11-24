# 08. Architecture Tricks | 模型配置与参数归属

**Difficulty:** Easy | **Environment:** CPU-first | **Tags:** `model structure`, `architecture tricks`, `Transformer` | **Audience:** model structure learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/08_Architecture_Tricks.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

This section focuses on two local choices at the configuration level: whether the input token embedding and the language model output head (LM Head) share parameters, and how the scaling parameter of RMSNorm is initialized. They do not change the main path of the decoder block, but they do affect the parameter ledger, gradient ownership, and the numerical behavior in the early stage of training.

**Keywords:** `Qwen`, `Gemma`, `Tie Embeddings`

---
## Prerequisite Reading

**Overview:** First understand where RMSNorm scales inside the decoder block, and what roles the token embedding, the LM Head, and the residual main path each play in a decoder layer; then map the local configuration to parameter ownership and audit fields.

- [01. RMSNorm Tutorial](../02_PyTorch_Algorithms/01_RMSNorm_Tutorial.md)
- [05. LLaMA3 Block Tutorial](../02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.md)
- Optional review: [P0: 09. PyTorch nn.Module Basics](../00_Prerequisites/09_PyTorch_nn_Module_Basics.md) (use it when you need to understand `Parameter` and module attributes)

### Step 1: How configuration choices land on the model structure

A model configuration records not only the layer count and hidden width but also who holds the parameters, how the residual is scaled, which layers use different components, and whether a checkpoint can be loaded as expected. When reading a real model, you should map the configuration declarations to module objects, the parameter ledger, and the state interface, instead of just extracting a field name.

| Configuration category | Representative choice | Actual object to verify | Direct consequence |
|---|---|---|---|
| Parameter ownership | Whether the token embedding / LM Head are shared | Parameter identity and gradient ownership | Parameter count, update path, and checkpoint semantics |
| Numerical convention | Normalization type, `eps`, scale initialization | Normalization module in each block | Initial scale and loading compatibility |
| Residual and depth | Residual scaling, layer pattern | Block update and layer index | Deep activation and gradient stability |
| Attention / MLP | KV heads, latent state, dense/MoE | Projection, router, and expert modules | State capacity, routing, and execution path |

![Architecture configuration: tracing from declarations to modules and system consequences](../public/02_PyTorch_Algorithms/08_architecture_tricks.svg)

### Step 2: Parameter ledger and gradient path of weight tying

Weight tying makes the input token embedding and the output LM Head share the same $W\in\mathbb{R}^{V\times d}$. The input side looks up the table through $W$, while the output side uses the same parameter to project the main state back to the vocabulary; the backward pass accumulates the gradients of both paths into the same parameter. Two copies with identical values do not equal parameter sharing.

| Check item | Tied | Untied |
|---|---|---|
| Parameter storage | Both modules point to the same matrix | Two independent matrices |
| Parameter ledger | One `V × D` copy | Two `V × D` copies |
| Gradient ownership | Both paths update the same parameter | The two paths update separately |
| Identity relation | Both locations reference the same parameter | Each location holds its own parameter |

![Weight tying: parameter ownership and gradient path](../public/02_PyTorch_Algorithms/08_parameter_ownership.svg)

### Step 3: From local fields to a reviewable structure audit

A structure audit has to answer three things: what structure the configuration claims, what structure the model actually uses, and which parameters, states, or execution conditions this choice changes. Only after a local field enters this evidence chain can it be used to compare model architectures. This section chooses weight sharing and normalization scaling as two runnable examples; other structures follow the same audit method and move on to the corresponding mechanism pages and project pages.

| Audit object | Configuration declaration | Structural fact | Structural consequence and follow-up verification |
|---|---|---|---|
| Weight sharing | Whether input and output are shared | Parameter identity and gradient ownership | Vocabulary parameter ledger, loading semantics |
| Normalization variant | Class, `eps`, initialization | Normalization module in the block | Scale path and deep-layer stability |
| Residual policy | Scaling, layer pattern | Block update formula | Activation/gradient behavior with depth |
| Attention representation | Query heads, KV heads, latent state fields | Q/K/V projections and cache interface | Representation capacity, reconstruction, and backend execution conditions |
| Dense / MoE | Experts, Top-K, shared experts | Router and expert modules | Activation capacity, capacity overflow, and communication |
| Layer hybridization | Layer type arrangement | Actual module type of each layer | Allocation of memory responsibilities such as attention / SSM |

### Step 4: Code design and structure configuration audit

This exercise uses a small RMSNorm, token embedding, and LM Head to reproduce how configuration changes real modules. The skeleton already provides the module interfaces, input checks, and configuration audit; learners complete the scaling, parameter tying, and parameter ledger. The tests cover initial values and data types, parameter and gradient identity, valid and invalid ledgers, and inconsistent configuration declarations.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
|---|---|---|---|
| TODO 1: Apply Gemma scaling<br>`GemmaRMSNorm.forward` | Multiply the normalized state by the learnable `1 + weight` | Output shape and dtype match the input; zero initialization does not change the normalized result | `test_gemma_rmsnorm_scale` covers zero/non-zero scaling and FP16 output |
| TODO 2: Tie shared parameters<br>`QwenTieEmbeddings.__init__` | Make the LM Head and the token embedding reference the same parameter | Both modules share the same `Parameter`, with synchronized updates and gradients | `test_tied_parameter_identity_and_gradient` covers parameter, update, and gradient identity |
| TODO 3: Compute the vocabulary parameter ledger<br>`summarize_parameter_layout` | Compute the parameter count for tied and untied configurations | The token embedding is `V × D`; when untied, the LM Head holds one additional copy | `test_parameter_layout` covers both configurations and invalid dimensions |

```python
import torch
import torch.nn as nn
```


```python
class GemmaRMSNorm(nn.Module):
    """A minimal RMSNorm that uses `1 + weight` as the channel scaling."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Preserve the input shape and dtype; compute the RMS in FP32 internally."""
        x_f32 = x.float()
        variance = x_f32.pow(2).mean(-1, keepdim=True)
        x_norm = x_f32 * torch.rsqrt(variance + self.eps)

        # ==========================================
        # TODO 1: Apply Gemma scaling
        # output = ???  # Same shape as x_norm; stays finite after applying the per-channel `1 + weight`
        # ==========================================
        raise NotImplementedError("TODO 1：请应用 Gemma 缩放")
        return output.type_as(x)


class QwenTieEmbeddings(nn.Module):
    """Build the vocabulary embedding and the LM Head, and tie the same parameter in the TODO."""

    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # ==========================================
        # TODO 2: Tie shared parameters
        # shared_weight = ???  # Must be the Parameter currently held by embed_tokens, not a numeric copy
        # ==========================================
        raise NotImplementedError("TODO 2：请绑定共享参数")
        self.lm_head.weight = shared_weight

    def forward_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward_lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)


def summarize_parameter_layout(vocab_size: int, hidden_size: int, tied: bool) -> dict:
    """Return the embedding, LM Head, total, and saved vocabulary parameter counts."""
    if vocab_size <= 0 or hidden_size <= 0:
        raise ValueError("vocab_size 和 hidden_size 必须为正数")

    # ==========================================
    # TODO 3: Compute the vocabulary parameter ledger
    # embedding_params = ???  # Parameter count of one [vocab_size, hidden_size] vocabulary matrix
    # lm_head_params = ???  # 0 when tied; one independent vocabulary matrix when untied
    # ==========================================
    raise NotImplementedError("TODO 3：请计算词表参数账本")
    return {
        'embedding_params': embedding_params,
        'lm_head_params': lm_head_params,
        'total_params': embedding_params + lm_head_params,
        'saved_params': embedding_params if tied else 0,
    }


def audit_model_config(model: nn.Module, config: dict) -> dict:
    """Compare the configuration declarations with the actual module state using the fixed skeleton."""
    declared_tied = config.get('tie_word_embeddings')
    actual_tied = model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()
    norm_scale_init = config.get('norm_scale_init')
    if declared_tied is None or norm_scale_init is None:
        status = 'needs_checkpoint_review'
    elif bool(declared_tied) != actual_tied:
        status = 'config_mismatch'
    else:
        status = 'consistent'
    return {
        'status': status,
        'declared_tied': declared_tied,
        'actual_tied': actual_tied,
        'norm_scale_init': norm_scale_init,
    }
```


```python
# Test design: separately verify the scaling semantics, shared Parameter, parameter ledger, and configuration audit.
# Each test corresponds to a single structure choice, which makes an unfinished or wrong TODO easy to locate.


def test_gemma_rmsnorm_scale():
    """Verify the initial value, non-zero weight, and output dtype of the Gemma-style scaling."""
    hidden_size = 16
    norm = GemmaRMSNorm(hidden_size)
    x = torch.randn(2, 3, hidden_size)
    expected = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + norm.eps)).to(x.dtype)
    assert torch.allclose(norm(x), expected, atol=1e-4, rtol=1e-3)

    with torch.no_grad():
        norm.weight.fill_(0.1)
    assert not torch.allclose(norm(x), expected, atol=1e-4)
    assert norm(x.half()).dtype == torch.float16


def test_tied_parameter_identity_and_gradient():
    """Verify that the token embedding and the LM Head share parameter storage and gradients."""
    model = QwenTieEmbeddings(vocab_size=32, hidden_size=8)
    assert model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()

    before = model.embed_tokens.weight.detach().clone()
    with torch.no_grad():
        model.embed_tokens.weight.add_(1.0)
    assert torch.allclose(model.lm_head.weight, before + 1.0)

    input_ids = torch.randint(0, 32, (2, 4))
    loss = model.forward_lm_head(model.forward_embed(input_ids)).sum()
    loss.backward()
    assert model.embed_tokens.weight.grad is not None
    assert model.embed_tokens.weight.grad.data_ptr() == model.lm_head.weight.grad.data_ptr()


def test_parameter_layout():
    """Verify the vocabulary parameter ledger for tied and untied configurations."""
    tied = summarize_parameter_layout(vocab_size=1000, hidden_size=64, tied=True)
    untied = summarize_parameter_layout(vocab_size=1000, hidden_size=64, tied=False)
    assert tied == {
        'embedding_params': 64000, 'lm_head_params': 0,
        'total_params': 64000, 'saved_params': 64000,
    }
    assert untied == {
        'embedding_params': 64000, 'lm_head_params': 64000,
        'total_params': 128000, 'saved_params': 0,
    }
    for vocab_size, hidden_size in [(0, 64), (1000, 0)]:
        try:
            summarize_parameter_layout(vocab_size, hidden_size, tied=True)
        except ValueError:
            continue
        raise AssertionError('非法词表或 hidden size 应被拒绝')


def test_config_audit():
    """Verify the consistency classification between configuration declarations and the actual shared state of the modules."""
    model = QwenTieEmbeddings(vocab_size=32, hidden_size=8)
    consistent = audit_model_config(model, {'tie_word_embeddings': True, 'norm_scale_init': 0.0})
    mismatch = audit_model_config(model, {'tie_word_embeddings': False, 'norm_scale_init': 0.0})
    incomplete = audit_model_config(model, {'tie_word_embeddings': True})
    assert consistent['status'] == 'consistent'
    assert mismatch['status'] == 'config_mismatch'
    assert incomplete['status'] == 'needs_checkpoint_review'


def run_architecture_trick_tests():
    """Run the mechanism tests for the three TODOs and the fixed configuration audit in order."""
    test_gemma_rmsnorm_scale()
    test_tied_parameter_identity_and_gradient()
    test_parameter_layout()
    test_config_audit()
    print('✅ 结构配置：缩放、参数共享、账本和审计测试通过')


try:
    run_architecture_trick_tests()
except NotImplementedError:
    print('请先完成 TODO 1–3，再运行测试。')
    raise
```

---

🛑 **STOP HERE** 🛑

Please finish the exercise section and pass the tests before continuing to the reference code and explanation.

---
## Reference Code and Explanation

### Code


```python
class GemmaRMSNorm(nn.Module):
    """A minimal RMSNorm that uses `1 + weight` as the channel scaling."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Preserve the input shape and dtype; compute the RMS in FP32 internally."""
        x_f32 = x.float()
        variance = x_f32.pow(2).mean(-1, keepdim=True)
        x_norm = x_f32 * torch.rsqrt(variance + self.eps)

        # TODO 1: Apply Gemma scaling
        output = x_norm * (1 + self.weight)
        return output.type_as(x)


class QwenTieEmbeddings(nn.Module):
    """Build the vocabulary embedding and the LM Head, and tie the same parameter in the TODO."""

    def __init__(self, vocab_size: int, hidden_size: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # TODO 2: Tie shared parameters
        shared_weight = self.embed_tokens.weight
        self.lm_head.weight = shared_weight

    def forward_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward_lm_head(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)


def summarize_parameter_layout(vocab_size: int, hidden_size: int, tied: bool) -> dict:
    """Return the embedding, LM Head, total, and saved vocabulary parameter counts."""
    if vocab_size <= 0 or hidden_size <= 0:
        raise ValueError("vocab_size 和 hidden_size 必须为正数")

    # TODO 3: Compute the vocabulary parameter ledger
    embedding_params = vocab_size * hidden_size
    lm_head_params = 0 if tied else embedding_params
    return {
        'embedding_params': embedding_params,
        'lm_head_params': lm_head_params,
        'total_params': embedding_params + lm_head_params,
        'saved_params': embedding_params if tied else 0,
    }


def audit_model_config(model: nn.Module, config: dict) -> dict:
    """Compare the configuration declarations with the actual module state using the fixed skeleton."""
    declared_tied = config.get('tie_word_embeddings')
    actual_tied = model.embed_tokens.weight.data_ptr() == model.lm_head.weight.data_ptr()
    norm_scale_init = config.get('norm_scale_init')
    if declared_tied is None or norm_scale_init is None:
        status = 'needs_checkpoint_review'
    elif bool(declared_tied) != actual_tied:
        status = 'config_mismatch'
    else:
        status = 'consistent'
    return {
        'status': status,
        'declared_tied': declared_tied,
        'actual_tied': actual_tied,
        'norm_scale_init': norm_scale_init,
    }
```

### Explanation

#### TODO 1: Apply Gemma scaling

- Compute the RMS in FP32 first, then multiply `x_norm` by `1 + weight`, and finally restore the input dtype.
- Therefore, with `weight=0` the output is exactly the RMS-normalized result without extra scaling; only a non-zero weight produces a per-channel adjustment.

#### TODO 2: Tie shared parameters

- Both modules must reference the same `Parameter`, not copy a tensor with identical values.
- `data_ptr()` together with the gradient pointer verifies that both storage and the backward pass are genuinely shared.

#### TODO 3: Compute the vocabulary parameter ledger

- The token embedding always holds one `V × D` vocabulary matrix; when untied, the LM Head adds another matrix of the same size.
- Thus `saved_params` for the tied scheme is exactly one `V × D`; the parameter ledger test checks both configurations and invalid dimensions.

#### Fixed audit function: compare declarations with actual objects

- `audit_model_config` returns the configuration declarations, the parameter pointer relationship, and the audit status together.
- When the configuration is missing a field, it returns `needs_checkpoint_review`; when the declaration contradicts the actual sharing relationship, it returns `config_mismatch`.
## Related Reading

After completing this section, you can compare the configuration and module objects of real models, and then bring these fields into the architecture audit project.

- [LLaMA model implementation in Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)
- [Qwen3 open-source repository](https://github.com/QwenLM/Qwen3)
- [Gemma open-source repository](https://github.com/google-deepmind/gemma)
- [61. Model Architecture Exploration](../02_PyTorch_Algorithms/61_Model_Architecture_Exploration.md)
- [Norm Evolution: Architecture Topic](../topic_discussion/llm_architecture_evolution/03_norm_evolution.md)
- [Representative Models: Architecture Topic](../topic_discussion/llm_architecture_evolution/08_representative_models.md)
