# 05. LLaMA3 Block Tutorial | LLaMA3 Block 教程

**Difficulty:** Medium | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `model structure`, `Transformer`, `LLaMA Block` | **Audience:** learners familiar with attention and feed-forward networks

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

The preceding RMSNorm, SwiGLU, RoPE, and GQA handle scale, nonlinearity, position, and context respectively; once we move into model structure, they must work together in the same decoder layer. Only by understanding this combination order can you read how modern decoder-only models update the main state layer by layer.

This section tracks the component combination order along a LLaMA-style decoder layer: two pre-normalizations (Pre-Norm), two transformation branches, and two residual updates. After studying it, you should be able to trace the input, output, and shape of each step along "main state → attention update → MLP update", and judge which path a change to a component would affect.

**Keywords:** `LLaMA3`, `Transformer Block`, `Decoder Layer`

---
<a id="runtime-environment"></a>

## Runtime Environment

The basic exercises use [BASE-CPU](../guide.md#base-cpu) and do not require a GPU.

## Prerequisite Reading

Before entering this section, first be able to point out what role RMSNorm, RoPE, GQA, and SwiGLU each play in the decoder layer, then combine them in execution order.

- [01. RMSNorm Tutorial](../02_PyTorch_Algorithms/01_RMSNorm_Tutorial.md)
- [02. SwiGLU Activation](../02_PyTorch_Algorithms/02_SwiGLU_Activation.md)
- [04. Attention MHA GQA](../02_PyTorch_Algorithms/04_Attention_MHA_GQA.md)


---
## Step 1: Composition, state flow, and layer stacking of the decoder block

The main state is the current hidden vector of each token; the residual stream is the path along which it is continuously passed between layers and receives increments. A decoder-only model first converts a token into the main state, then lets multiple decoder blocks update the same residual stream in sequence. A single block contains two kinds of transformations: attention exchanges information between tokens, and the feed-forward network (MLP) reorganizes channels within each token; normalization controls the input scale of the sublayers, and the residual connection preserves the main state and receives incremental updates.

| Component | What it reads | What it writes back | Significance across multiple blocks |
|---|---|---|---|
| Pre-normalization | The current main state | Scale-controlled sublayer input | Prevents each layer from directly receiving an uncontrolled scale |
| Attention | The current token and the visible context | Context update | Expands and reorganizes information between tokens layer by layer |
| MLP / SwiGLU | The channels of a single token | Channel update | Adds per-token nonlinear capacity |
| Residual backbone | The block input and the two updates | The main state for the next block | Preserves a continuous information and gradient path for deep networks |

![LLaMA3 Decoder Block and the multi-layer residual backbone](../public/02_PyTorch_Algorithms/05_llama_block.svg)

## Step 2: The two pre-normalization residual updates

Let the block input $h$ have shape $[B,S,C]$, where $B$ is the batch size, $S$ is the number of tokens, and $C$ is the hidden width; $h'$ is the state after the first residual update, and $h_{next}$ is the block output. A block performs "normalization → sublayer transformation → residual addition" twice in sequence. Attention and the MLP solve different problems, so the two updates cannot be merged into one unordered sum; the second pre-normalization must read the state that already includes the attention update.

$$
h' = h + \operatorname{Attention}(\operatorname{Norm}_1(h)),\qquad
h_{next}=h' + \operatorname{MLP}(\operatorname{Norm}_2(h')).
$$

| Path | Input state | Update source | Invariant that must be preserved |
|---|---|---|---|
| Attention update | `h` | Context between tokens | The output shape matches `h` |
| MLP update | `h'` | Channel transformation within a token | Must read the state after the first residual |
| Block output | The state after both residuals | Composed of the backbone and the increments | Can be used directly as input to the next block |

![The two Pre-Norm residual updates](../public/02_PyTorch_Algorithms/05_prenorm_residual_updates.svg)

## Step 3: How component replacement preserves the input/output and residual interfaces

Multi-head attention (MHA), grouped-query attention (GQA), and latent attention (MLA) use different head organizations or historical state representations; mixture of experts (MoE) instead selects feed-forward branches per token. Architecture evolution frequently replaces attention, normalization, or the MLP, but outside the block the shape, data type, and residual interface of the main state must still be maintained. A local component being able to produce a same-shaped output only shows that the interface can be connected; increasing depth also amplifies the interactions among initialization, residual scale, normalization placement, and gradient propagation.

| Structural change | What must be preserved inside the block | What to observe after stacking |
|---|---|---|
| MHA → GQA / MLA | The attention output still returns to the hidden width | State capacity, quality, and execution backend path |
| Dense MLP → MoE | The token output still returns to the original position and channel | Routing concentration, capacity overflow, and communication |
| LayerNorm → RMSNorm | The normalized input and output shapes are unchanged | Activation scale, gradient scale, and convergence |
| Residual scaling or initialization changes | The order of the two updates is unchanged | Deep activation growth, gradient decay, or explosion |

## Step 4: Code design and decoder block assembly

This problem uses the per-channel scaling of `StructureNormStub` and the linear mapping of `AttentionUpdateStub` as structural stand-ins, each providing a same-shaped output; they are not RMSNorm or real attention. SwiGLU retains the gated feed-forward computation. The problem focuses on the composition responsibilities of the decoder block: write back the two residual updates in sequence, and let multiple blocks update the same main state in order.

| TODO / Function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|---|---|---|---|
| TODO 1 · `LlamaDecoderLayer.forward` | Write back the attention residual update | Normalize first, then add the context increment back to the main state | The MLP receives the state after the first update |
| TODO 2 · `LlamaDecoderLayer.forward` | Write back the MLP residual update | Must read the state after the first update | Output shape, call order, and gradient connectivity are correct |
| TODO 3 · `DecoderStack.forward` | Let multiple blocks update the main state in order | The later layer reads the output of the previous layer and must not overwrite it in parallel | Constant increments accumulate layer by layer, and the final shape is unchanged |

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
```


```python
class StructureNormStub(nn.Module):
    """Structural stand-in that records where Pre-Norm is called.

    It keeps only the shape and a trainable scaling interface, and does not implement RMSNorm's root-mean-square statistics;
    the numerical mechanism of RMSNorm is verified in section 01.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return x * self.scale


class AttentionUpdateStub(nn.Module):
    """Produce a same-shaped context update, used to verify Block assembly.

    Does not implement the causal mask, RoPE, MHA, or GQA; those mechanisms are verified in sections 03 and 04 respectively.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.proj(x)


class LlamaMLP(nn.Module):
    """Provide a minimal SwiGLU channel update as a fixed dependency."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


class LlamaDecoderLayer(nn.Module):
    """Assemble a minimal Pre-Norm Decoder Block to verify the order of the two residual updates."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.norm_1 = StructureNormStub(hidden_size)
        self.attention_update = AttentionUpdateStub(hidden_size)
        self.norm_2 = StructureNormStub(hidden_size)
        self.mlp = LlamaMLP(hidden_size, intermediate_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return a Decoder Block output with the same shape as the input.

        Args:
            hidden_states: The main state of shape `[batch, seq_len, hidden_size]`.
        """
        # ==========================================
        # TODO 1: Write back the Attention residual update.
        # ==========================================
        # attention_delta = ???  # a same-shaped context update produced after normalization
        # hidden_states = ???     # the original main state plus the context update
        raise NotImplementedError("请先完成 TODO 1：Attention 残差更新。")

        # ==========================================
        # TODO 2: Write back the MLP residual update.
        # ==========================================
        # mlp_delta = ???       # produce a channel update based on the state after the first update
        # hidden_states = ???   # the current main state plus the channel update
        # return ???


class DecoderStack(nn.Module):
    """Let multiple Decoder Blocks update the same hidden state in sequence."""

    def __init__(self, hidden_size: int, intermediate_size: int, num_layers: int):
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers 必须为正整数")
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(hidden_size, intermediate_size) for _ in range(num_layers)]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the final hidden state in layer order."""
        # ==========================================
        # TODO 3: Make each layer read the output of the previous layer.
        # ==========================================
        # for layer in ???:
        #     hidden_states = ???  # the current layer reads the output of the previous layer
        # return hidden_states
        raise NotImplementedError("请先完成 TODO 3：Decoder Block 顺序堆叠。")

```

## Tests

Structural stand-ins that record their inputs are used to check the read order of the two residuals, then gradient connectivity and multi-layer accumulation are checked.

```python
# Test design: verify the order of the two residuals, gradient connectivity, and multi-layer stacking separately.


class ConstantUpdate(nn.Module):
    """Provide an identifiable, same-shaped constant update for the residual order test."""

    def __init__(self, value: float):
        super().__init__()
        self.value = value
        self.seen_input = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_input = x.detach().clone()
        return torch.full_like(x, self.value)


def test_residual_update_order():
    """Verify that the MLP reads the state after the Attention update and that the two updates accumulate in order."""
    layer = LlamaDecoderLayer(hidden_size=4, intermediate_size=6)
    layer.norm_1 = nn.Identity()
    layer.attention_update = ConstantUpdate(2.0)
    layer.norm_2 = nn.Identity()
    layer.mlp = ConstantUpdate(3.0)
    x = torch.ones(1, 2, 4)

    out = layer(x)
    first_update = x + 2.0
    assert torch.allclose(layer.mlp.seen_input, first_update), "MLP 必须接收第一次残差更新后的状态"
    assert torch.allclose(out, x + 5.0), "两次残差更新必须按 Attention → MLP 的顺序累加"


def test_block_shape_calls_and_gradients():
    """Verify the shape, component call counts, and parameter gradients of a single Block."""
    torch.manual_seed(1)
    layer = LlamaDecoderLayer(hidden_size=8, intermediate_size=12)
    x = torch.randn(2, 3, 8, requires_grad=True)
    out = layer(x)
    assert out.shape == x.shape
    assert layer.norm_1.calls == 1 and layer.attention_update.calls == 1 and layer.norm_2.calls == 1
    out.sum().backward()
    assert all(param.grad is not None for param in layer.parameters())



class AdditiveBlock(nn.Module):
    """Provide an identifiable constant increment for the layer stacking test."""

    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states + self.value


def test_decoder_stack_order():
    """Verify that the outputs of multiple Blocks are passed layer by layer rather than overwritten in parallel."""
    stack = DecoderStack(hidden_size=4, intermediate_size=6, num_layers=3)
    stack.layers = nn.ModuleList([AdditiveBlock(1.0), AdditiveBlock(2.0), AdditiveBlock(3.0)])
    x = torch.zeros(1, 2, 4)
    assert torch.allclose(stack(x), torch.full_like(x, 6.0))


def run_tests():
    """Run the Decoder Block assembly and layer stacking tests."""
    test_residual_update_order()
    test_block_shape_calls_and_gradients()
    test_decoder_stack_order()
    print("✅ Decoder Block：残差顺序、梯度连通与层堆叠测试通过")


try:
    run_tests()
except NotImplementedError:
    print("请先按 TODO 1–3 完成 Block 组装，再运行测试。")
    raise

```

🛑 **STOP HERE** 🛑

Please finish the problem area and pass the tests before continuing to the reference code and explanation.
## Reference Code and Explanation

### Code

```python
class StructureNormStub(nn.Module):
    """Structural stand-in that records where Pre-Norm is called.

    It keeps only the shape and a trainable scaling interface, and does not implement RMSNorm's root-mean-square statistics;
    the numerical mechanism of RMSNorm is verified in section 01.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return x * self.scale


class AttentionUpdateStub(nn.Module):
    """Produce a same-shaped context update, used to verify Block assembly.

    Does not implement the causal mask, RoPE, MHA, or GQA; those mechanisms are verified in sections 03 and 04 respectively.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)
        self.calls = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        return self.proj(x)


class LlamaMLP(nn.Module):
    """A minimal MLP that retains the real SwiGLU gated computation."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        # Fixed dependency: the three bias-free projections of SwiGLU.
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Fixed dependency: compute the gated channel update first, then return to hidden_size.
        gate = F.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)


class LlamaDecoderLayer(nn.Module):
    """Assemble a minimal Pre-Norm Decoder Block to verify the order of the two residual updates."""

    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.norm_1 = StructureNormStub(hidden_size)
        self.attention_update = AttentionUpdateStub(hidden_size)
        self.norm_2 = StructureNormStub(hidden_size)
        self.mlp = LlamaMLP(hidden_size, intermediate_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return a Decoder Block output with the same shape as the input.

        Args:
            hidden_states: The main state of shape `[batch, seq_len, hidden_size]`.
        """
        # TODO 1: Compute the Attention update first, and write it back to the original hidden_states.
        attention_delta = self.attention_update(self.norm_1(hidden_states))
        hidden_states = hidden_states + attention_delta

        # TODO 2: Compute the MLP update based on hidden_states after the first update, and write it back.
        mlp_delta = self.mlp(self.norm_2(hidden_states))
        hidden_states = hidden_states + mlp_delta
        return hidden_states


class DecoderStack(nn.Module):
    """Let multiple Decoder Blocks update the same hidden state in sequence."""

    def __init__(self, hidden_size: int, intermediate_size: int, num_layers: int):
        super().__init__()
        if num_layers <= 0:
            raise ValueError("num_layers 必须为正整数")
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(hidden_size, intermediate_size) for _ in range(num_layers)]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the final hidden state in layer order."""
        # TODO 3: Make each layer read the output of the previous layer.
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        return hidden_states

```

### Explanation

#### TODO 1: Write back the attention residual update

- The context branch reads the normalized input, but the update must be added back to the original main state.
- Generate a same-shaped attention increment and complete the first addition; the order test records the input that the MLP actually sees.

#### TODO 2: Write back the MLP residual update

- The second pre-normalization must read the intermediate state that already includes the attention update.
- Generate a channel increment and complete the second addition; the tests check the output shape, call counts, and gradient connectivity.

#### TODO 3: Stack multiple blocks in sequence

- The input of layer $l+1$ must be the complete output of layer $l$.
- Overwrite the current hidden state layer by layer; the constant increment test checks that all layers accumulate in order.
## Optional CPU Extension: Connect one block to a minimal language model

Token ids first become hidden vectors through the embedding layer (Embedding); after passing through the decoder block, the language model output layer (LM Head) produces a score (logits) for each token in the vocabulary, which is then used to compute the loss with the target token. Below, random weights are used on the CPU to check whether this dataflow and the gradients are connected.

```python
from typing import Optional
class TinyLlamaLM(nn.Module):
    """
        Minimal LLaMA language model, used only to verify the structural correctness of DecoderLayer.

        Structure: Embedding → 1 × DecoderLayer → LM Head
        Note: this implementation is for teaching verification only and is not a production-grade model.
    """
    def __init__(self, vocab_size: int, hidden_size: int, intermediate_size: int):
        super().__init__()
        # The minimal LM keeps only three layers: Embedding -> Decoder Layer -> LM Head
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.decoder = LlamaDecoderLayer(hidden_size, intermediate_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # 1) Map token ids to hidden states
        hidden_states = self.embed_tokens(input_ids)
        # 2) Pass through the LLaMA-3 Decoder Layer assembled earlier
        hidden_states = self.decoder(hidden_states)
        # 3) Project to the vocabulary dimension to obtain next-token logits
        logits = self.lm_head(hidden_states)
        return logits


def build_toy_batch(
    batch_size: int = 2,
    seq_len: int = 4,
    vocab_size: int = 16,
    device: torch.device = None,
    ):
    """
    Build a toy batch for minimal training-loop verification.

    Args:
        batch_size: Batch size
        seq_len: Sequence length
        vocab_size: Vocabulary size; the generated token ids fall within [0, vocab_size-1]
        device: Device where the tensors reside

    Returns:
        input_ids: [batch_size, seq_len]
        labels: [batch_size, seq_len]
    """
    # A tiny next-token toy batch used to demonstrate the minimal training loop.
    # input_ids are the model inputs
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
    # labels are a simple right-shifted version of input_ids
    labels = torch.roll(input_ids, shifts=-1, dims=1)
    # Set the label at the last position to 0 (to avoid out-of-range; real training would mask it out)
    labels[:, -1] = 0
    return input_ids, labels


def train_one_step(
    model: nn.Module, 
    batch: tuple[torch.Tensor, torch.Tensor],
    optimizer: torch.optim.Optimizer,
    )-> tuple[torch.Tensor, torch.Tensor]:
    """
    Perform one training step.

    Args:
        model: The model to train
        batch: (input_ids, labels)
        optimizer: The optimizer

    Returns:
        loss: The loss of the current step
        logits: The model output logits
    """
    input_ids, labels = batch
    # Forward: obtain the next-token logits at each position
    logits = model(input_ids)

    # Predict the t+1 token (causal language modeling)
    shift_logits = logits[:, :-1].reshape(-1, logits.size(-1))
    shift_labels = labels[:, 1:].reshape(-1)

    # Keep only the next-token supervision relation: predict the token at t+1
    loss = F.cross_entropy(shift_logits, shift_labels)

    # The standard three training steps: clear gradients -> backward pass -> update parameters
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss, logits


def run_minimal_validation(
    vocab_size: int = 16,
    hidden_size: int = 32,
    intermediate_size: int = 80,
    batch_size: int = 2,
    seq_len: int = 4,
    num_steps: int = 10,
    lr: float = 1e-3,
    device: Optional[torch.device] = None,
) -> None:
    """
    Run the minimal training-loop verification.

    Args:
        vocab_size: Vocabulary size
        hidden_size: Hidden layer dimension
        intermediate_size: SwiGLU intermediate layer dimension
        batch_size: Batch size
        seq_len: Sequence length
        num_steps: Number of training steps
        lr: Learning rate
        device: Device where the tensors reside
    """
    print("=== 最小训练闭环验证 ===")
    print(f"配置: vocab_size={vocab_size}, hidden_size={hidden_size}, "
          f"intermediate_size={intermediate_size}, batch_size={batch_size}, "
          f"seq_len={seq_len}, num_steps={num_steps}")

    torch.manual_seed(42)

    model = TinyLlamaLM(vocab_size, hidden_size, intermediate_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    batch = build_toy_batch(batch_size, seq_len, vocab_size)

    losses = []

    for step in range(num_steps):
        loss, logits = train_one_step(model, batch, optimizer)
        losses.append(float(loss))
        if step % 2 == 0 or step == num_steps - 1:
            print(f"  Step {step+1:2d}: loss = {loss.item():.6f}")

    # Verification
    assert logits.shape == (batch_size, seq_len, vocab_size), \
        f"Expected logits shape {(batch_size, seq_len, vocab_size)}, got {logits.shape}"
    assert torch.isfinite(loss), f"Loss is not finite: {loss.item()}"

    # Verify that the loss is decreasing
    if losses[0] > losses[-1]:
        print(f"✅ Loss 下降: {losses[0]:.6f} → {losses[-1]:.6f}")
    else:
        print(f"⚠️ Loss 未明显下降: {losses[0]:.6f} → {losses[-1]:.6f}")

    print("✅ 最小数据逻辑与训练循环通过\n")

if __name__ == "__main__":
    # Run verification
    run_minimal_validation()

```

## Related Reading

After completing the minimal block assembly, you can first compare with a real model implementation, then follow the residual main path and MoE extensions to understand which components get replaced and which interfaces stay unchanged.

- [LLaMA model implementation in Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)
- [LLaMA original paper: LLaMA](https://arxiv.org/abs/2302.13971)
- [Block and residual path: architecture topic](../topic_discussion/llm_architecture_evolution/06_block_residual_path.md)
- [06. MoE Router](../02_PyTorch_Algorithms/06_MoE_Router.md)
- [08. Architecture Tricks](../02_PyTorch_Algorithms/08_Architecture_Tricks.md)