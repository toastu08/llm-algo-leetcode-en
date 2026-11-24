# 19. Activation Checkpointing | 激活检查点

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `memory optimization`, `activation values`, `Checkpointing` | **Audience:** memory optimization learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/19_Activation_Checkpointing.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

When training large models, parameters are only part of the memory ledger; as training scale and context length change, intermediate states produced during computation also create resource pressure. Starting from the question “which intermediate states does backpropagation need”, this section walks you through what costs direct storage and recomputation change respectively.

This section follows the forward—backward chain of one training step and compares two paths: “store activation values directly” and “store boundaries, recompute in the backward pass”. The learning focus is to determine which states still need to be stored, which computations will be replayed, and how checkpoint granularity jointly changes capacity and computational cost.

**Keywords:** `activation checkpointing`, `recompute`

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Use [`BASE-CPU`](../guide.md#base-cpu) by default, and run the [Step 4 problems and tests](#mechanism-practice).
- **Framework check:** Use [`TRAIN-CPU`](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cpu-quickstart), and run the [framework conformance check](#framework-check) after completing Step 4.
- **GPU experiment:** Use `TRAIN-CUDA-MECHANISM`, and configure and run it as described in [Step 5](#gpu-experiment).

---
## Prerequisite Reading

**Overview:** Before reading this section, first confirm that you can explain the relationship between the forward pass, loss, and backward pass in one training step, and why activations are used during the backward stage; then turn the need to “store activations” into the implementation question of “store boundaries and recompute on demand”.

- [09. Activation and Loss Backward](../02_PyTorch_Algorithms/09_Activation_and_Loss_Backward.md): understand how activations participate in the backward propagation of the loss.
- [P0: 12. PyTorch Data Interface and Training Lifecycle](../00_Prerequisites/12_PyTorch_Minimal_Training_Interface.md): if you are not yet familiar with the training loop, first review the order of the forward pass, loss, backward pass, and parameter update.
---
## Step 1: Which states Checkpoint stores and which computations it recomputes in the backward pass

A training step first performs the forward computation, then the backward propagation. The forward pass produces activations, and the backward pass needs to use these intermediate states to compute gradients; as sequence length, batch, or the number of layers increases, activations can become a source of memory pressure. Activation checkpointing (referred to below as checkpoint) is a storage strategy for the forward stage: it changes “retain the activations inside a segment” into “retain the boundaries and recompute the segment during the backward pass”, trading additional computation for less activation residency.

Here, a model Block refers to a sequentially executable computational unit, for example the Transformer Decoder Layer in [05. LLaMA3 Block Tutorial](../02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.md), not a CUDA thread block. Let a contiguous segment receive the boundary state $h_{in}$, internally produce several intermediate activations in sequence, and finally output $h_{out}$; the normal path retains these intermediate states, while the checkpoint path retains only the boundary states needed for recomputation and re-executes the segment during the backward stage.

| Comparison stage | Normal storage path | Checkpoint path | Main observed quantities |
| --- | --- | --- | --- |
| Forward stage | Store the intermediate states inside the segment | Store only the segment boundaries needed for recomputation | Activation residency and peak memory |
| Backward stage | Read the stored intermediate states directly | Re-execute the segment forward pass, then read the recomputed results | Recompute count, step time, and throughput |
| Mechanism verification | Outputs and gradients serve as the comparison baseline | Outputs and gradients should match the normal path | Output, input gradients, parameter gradients, and random state |

![Checkpoint training path: storing boundaries, backward recomputation, and consistency verification](../public/02_PyTorch_Algorithms/19_checkpoint_overview.svg)

## Step 2: Why recomputation should still produce the same gradients
When entering the backward pass, checkpoint re-executes the segment forward pass from the stored segment boundary, restoring the intermediate states needed for the local backward pass. Let the segment function be $f_\theta$; the normal path and the recomputation path must satisfy

$$
f_\theta^{save}(h_{in})=f_\theta^{recompute}(h_{in}),\qquad
\nabla_{h_{in},\theta}L_{save}=\nabla_{h_{in},\theta}L_{recompute}.
$$

where $\theta$ is the segment parameter; the first term constrains the output, and the second constrains the input and parameter gradients. To obtain these equivalent results, recomputation must replay a computational context equivalent to the original forward pass.

Stochastic layers show why this condition is necessary: if the segment contains Dropout and recomputation uses a different random state, the new activations may differ, and the gradients obtained afterward can no longer align with the normal path. External side effects can likewise break this premise.

| Consistency object | What must be preserved during recomputation | What may happen if it is not preserved | How this section verifies it |
| --- | --- | --- | --- |
| Segment input and execution order | Re-run from the same boundary state in the same Block order | Recomputed activations deviate from the original forward pass | Compare outputs and input gradients |
| Parameters and random state | Use the same parameters; restore the corresponding random state for stochastic layers | Random results such as Dropout change, and gradients mismatch | Compare parameter gradients; check the random state |
| No external side effects | Do not read external state that may change between the two executions | The second execution produces different results | Keep the recomputation function as a replayable forward computation |

## Step 3: How segment boundaries and granularity affect memory and recompute count

Checkpoint granularity determines how many contiguous model Blocks each recomputation segment covers. Let the model have $L$ Blocks in total and each segment cover $g$ of them; the number of segments is approximately $N_{seg}=\lceil L/g\rceil$; when the tail has fewer than $g$ Blocks, it still forms a complete segment. A smaller $g$ produces more boundaries and shorter per-recompute work, while a larger $g$ reduces boundaries but expands the scope of each recomputation.

The comparison below only describes how execution is organized: granularity does not yield a fixed memory-saving ratio. Parameters, gradients, and optimizer state are still in the training ledger, and the actual benefit must be measured under a fixed model, input shape, and runtime environment.

| Segment granularity | Change in stored boundaries | Scope of backward recomputation | Results that must be measured |
| --- | --- | --- | --- |
| Each Block forms its own segment | More boundaries | Recompute only one Block each time | Peak memory, recompute count, and step time |
| Multiple contiguous Blocks form a segment | Fewer boundaries | Recompute one contiguous segment each time | Memory—time trade-off versus the fine-grained scheme |
| The entire contiguous path forms one segment | Only the outer boundaries are retained | The largest scope for a single recomputation | Whether the memory and time budgets are still met |

![Checkpoint boundaries and granularity](../public/02_PyTorch_Algorithms/19_checkpoint_granularity.svg)

<a id="mechanism-practice"></a>

## Step 4: Implement segment recomputation and check outputs and gradients

Now put the recomputation mechanism above into practice in three steps: first establish a checkpoint path for a single Block, then plan the segment boundaries for contiguous Blocks, and finally apply that boundary plan to segmented checkpointing. The problem area only requires completing these three mechanisms; the closure binding, the normal forward baseline, and the loop skeleton are already provided.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `run_with_checkpointing` | Apply checkpoint to the current Block | The input is the current `x`; use `use_reentrant=False` | Outputs, input gradients, and parameter gradients match; the number of Block calls during the backward stage increases |
| TODO 2 · `build_checkpoint_segments` | Generate segment boundaries | `[start, end)` is contiguous, non-overlapping, and covers the tail; an invalid granularity raises an error | Tail segment, empty sequence, `segment_size=1`, and invalid input |
| TODO 3 · `run_with_segment_checkpointing` | Apply checkpoint to the current segment | Use the already-bound `segment_forward`; update the current `x` | The segmented path matches the baseline; `segment_size=1` is equivalent to the per-Block path |



```python
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
```


```python
class SimpleTransformerBlock(nn.Module):
    """A simplified residual FFN Block that provides forward activations.

    This section uses it only to observe activation storage and recomputation; it does not represent a complete Transformer Block.
    """
    def __init__(self, dim):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, dim)
        )
        self.norm = nn.LayerNorm(dim)
        
    def forward(self, x):
        # out represents an in-segment activation that the backward pass may need to read.
        out = self.ffn(self.norm(x))
        return x + out

def run_without_checkpointing(blocks: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
    """Normal forward baseline that executes all Blocks in order without using checkpoint.

    It keeps the same input and output interface as the two checkpoint paths and serves as the output and gradient reference.

    Args:
        blocks: List of Blocks arranged in order that can receive the hidden state.
        x: Input hidden state, usually of shape [batch, seq, dim], and must be compatible with the Block dimensions.

    Returns:
        The hidden state after all Blocks have executed.
    """
    for block in blocks:
        x = block(x)
    return x

def run_with_checkpointing(blocks: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
    """Enable gradient checkpoint separately for each Block.

    Args:
        blocks: List of Blocks arranged in order that can receive the hidden state.
        x: Input hidden state, usually of shape [batch, seq, dim]; the tests make it participate in gradient computation.

    Returns:
        The output hidden state after per-Block checkpointing.

    Note:
        Uses use_reentrant=False; in-segment activations are recomputed on demand during the backward stage.
    """
    for block in blocks:
        # ==========================================
        # TODO 1: Establish a per-Block recomputation boundary
        # Effect: execute the current block through checkpoint and write the result back to the hidden state.
        # Note: use use_reentrant=False, and the input is still the current x.
        # x = ???  # checkpoint output of the current Block
        # ==========================================
        raise NotImplementedError("TODO 1：请用 checkpoint 更新 x")
    return x

def build_checkpoint_segments(num_blocks: int, segment_size: int) -> list[tuple[int, int]]:
    """Convert checkpoint granularity into an executable contiguous interval plan.

    The intervals cover `[0, num_blocks)` and do not overlap; the segmented path uses them to determine storage boundaries and recomputation scope.

    Args:
        num_blocks: Total number of contiguous model Blocks (for example, the number of Transformer Block layers), not a CUDA thread block; must be non-negative.
        segment_size: Number of contiguous model Blocks covered by each checkpoint segment, must be positive.

    Returns:
        A list of `(start, end)`; empty when `num_blocks=0`, and the tail segment is still retained.
    """
    if num_blocks < 0:
        raise ValueError("num_blocks must be non-negative")
    if segment_size <= 0:
        raise ValueError("segment_size must be positive")

    # ==========================================
    # TODO 2: Generate contiguous checkpoint segments
    # Effect: cover [0, num_blocks) with half-open intervals, and retain a tail segment shorter than segment_size.
    # ranges = ???  # list of contiguous and non-overlapping (start, end)
    # ==========================================
    raise NotImplementedError("TODO 2：请生成 ranges")
    return ranges

def run_with_segment_checkpointing(
    blocks: nn.ModuleList, x: torch.Tensor, segment_size: int = 2
) -> torch.Tensor:
    """Enable checkpoint for contiguous Blocks according to the segment boundary plan.

    Each segment uses the already-bound `segment_forward`; `segment_size` changes the storage boundaries and the scope of a single recomputation.

    Args:
        blocks: List of Blocks arranged in order that can receive the hidden state.
        x: Input hidden state, usually of shape [batch, seq, dim], and must be compatible with the Block dimensions.
        segment_size: Number of contiguous model Blocks covered by each checkpoint segment, must be positive;
            the default value 2 is only used to demonstrate segmentation and the tail segment: 5 Blocks yield `(0, 2)`, `(2, 4)`, `(4, 5)`;
            it is not a general performance recommendation, and the last segment may be smaller than this size.

    Returns:
        The output hidden state after segmented checkpointing.

    Note:
        `segment_size=1` corresponds to per-Block granularity; larger values expand the scope of a single recomputation.
    """
    if segment_size <= 0:
        raise ValueError("segment_size must be positive")

    for start, end in build_checkpoint_segments(len(blocks), segment_size):
        segment = blocks[start:end]

        # The current segment has been bound through a default argument so that backward recomputation does not read the segment from a later loop iteration.
        def segment_forward(hidden, blocks=segment):
            return run_without_checkpointing(blocks, hidden)


        # ==========================================
        # TODO 3: Establish a segmented recomputation boundary
        # Effect: execute the already-bound segment_forward through checkpoint and update the hidden state.
        # Note: use use_reentrant=False to avoid changing the backward semantics of this section.
        # x = ???  # checkpoint output of the current segment
        # ==========================================
        raise NotImplementedError("TODO 3：请对 segment_forward 应用 checkpoint")
    return x

```

## Test

Run the CPU mechanism test below to check segment boundaries, the consistency of results and gradients between the checkpoint paths and the normal path, and whether backward actually triggers recomputation. GPU memory and time measurements are in Step 5.

```python
# Each path uses independent Block copies with identical initial weights, so the comparison is not affected by shared state.
import copy

class CountingBlock(SimpleTransformerBlock):
    """Record the number of forward calls to distinguish the normal forward pass from backward recomputation."""
    def __init__(self, dim):
        super().__init__(dim)
        self.forward_calls = 0

    def forward(self, x):
        self.forward_calls += 1
        return super().forward(x)

def _forward_calls(blocks):
    return sum(block.forward_calls for block in blocks)

def _parameter_grads(blocks):
    return [parameter.grad.detach().clone() for parameter in blocks.parameters()]

def _run_and_collect(runner, blocks, x):
    """Run one path and collect numeric, gradient, and recomputation evidence.

    Using `output.sum()` is only to construct the backward pass uniformly; it does not represent a training loss.
    """
    output = runner(blocks, x)
    calls_before_backward = _forward_calls(blocks)
    output.sum().backward()
    return {
        "output": output.detach(),
        "input_grad": x.grad.detach().clone(),
        "parameter_grads": _parameter_grads(blocks),
        "calls_before_backward": calls_before_backward,
        "calls_after_backward": _forward_calls(blocks),
    }

def _assert_matches_baseline(label, baseline, checkpoint_evidence):
    assert torch.allclose(baseline["output"], checkpoint_evidence["output"], atol=1e-5, rtol=1e-4), \
        f"{label}：输出与 baseline 不一致"
    assert torch.allclose(baseline["input_grad"], checkpoint_evidence["input_grad"], atol=1e-5, rtol=1e-4), \
        f"{label}：输入梯度与 baseline 不一致"
    assert len(baseline["parameter_grads"]) == len(checkpoint_evidence["parameter_grads"]), \
        f"{label}：参数数量与 baseline 不一致"
    for baseline_grad, checkpoint_grad in zip(baseline["parameter_grads"], checkpoint_evidence["parameter_grads"]):
        assert torch.allclose(baseline_grad, checkpoint_grad, atol=1e-5, rtol=1e-4), \
            f"{label}：参数梯度与 baseline 不一致"

def _assert_recomputed(label, evidence):
    assert evidence["calls_after_backward"] > evidence["calls_before_backward"], \
        f"{label}：backward 中没有重新执行 Block"

def _assert_segment_plan(num_layers):
    expected_two_block_segments = [
        (start, min(start + 2, num_layers)) for start in range(0, num_layers, 2)
    ]
    assert build_checkpoint_segments(num_layers, segment_size=2) == expected_two_block_segments, \
        "segment 边界应覆盖尾段且不重叠"
    assert build_checkpoint_segments(num_layers, segment_size=1) == [(i, i + 1) for i in range(num_layers)]
    assert build_checkpoint_segments(num_layers, segment_size=num_layers + 1) == [(0, num_layers)]
    assert build_checkpoint_segments(0, segment_size=2) == []
    for invalid_num_blocks, invalid_segment_size in [(num_layers, 0), (-1, 2)]:
        try:
            build_checkpoint_segments(invalid_num_blocks, invalid_segment_size)
        except ValueError:
            continue
        raise AssertionError("非法 segment 参数应被拒绝")

def test_activation_checkpointing_mechanism():
    """Verify the segment plan, numeric consistency, parameter gradients, and backward recomputation."""
    torch.manual_seed(42)
    dim = 128
    num_layers = 5  # Deliberately make the last segment incomplete
    _assert_segment_plan(num_layers)

    template_blocks = nn.ModuleList([CountingBlock(dim) for _ in range(num_layers)])
    x_template = torch.randn(2, 32, dim)
    normal_blocks = copy.deepcopy(template_blocks)
    baseline = _run_and_collect(
        run_without_checkpointing, normal_blocks, x_template.detach().clone().requires_grad_(True)
    )
    assert baseline["calls_after_backward"] == num_layers, \
        "普通路径不应在 backward 中重算 Block"

    checkpoint_paths = {
        "逐 Block checkpoint": (run_with_checkpointing, copy.deepcopy(template_blocks)),
        "分段 checkpoint": (
            lambda blocks, x: run_with_segment_checkpointing(blocks, x, segment_size=2),
            copy.deepcopy(template_blocks),
        ),
        "细粒度 segment": (
            lambda blocks, x: run_with_segment_checkpointing(blocks, x, segment_size=1),
            copy.deepcopy(template_blocks),
        ),
        "单段 checkpoint": (
            lambda blocks, x: run_with_segment_checkpointing(blocks, x, segment_size=num_layers + 1),
            copy.deepcopy(template_blocks),
        ),
    }

    evidence = {}
    for label, (runner, blocks) in checkpoint_paths.items():
        evidence[label] = _run_and_collect(
            runner, blocks, x_template.detach().clone().requires_grad_(True)
        )
        assert evidence[label]["calls_before_backward"] == num_layers, \
            f"{label}：前向阶段不应重复执行 Block"
        _assert_matches_baseline(label, baseline, evidence[label])
        _assert_recomputed(label, evidence[label])

    _assert_matches_baseline("segment_size=1 与逐 Block 路径", evidence["逐 Block checkpoint"], evidence["细粒度 segment"])
    print("✅ CPU mechanism 测试通过：边界、输出、输入/参数梯度与 backward 重算均符合预期。")

def run_checkpointing_test():
    try:
        test_activation_checkpointing_mechanism()

    except NotImplementedError:
        print("请先完成 TODO 部分的代码！")
        raise
    except Exception as e:
        print(f"❌ 实现或机制测试失败: {e}")
        raise


run_checkpointing_test()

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
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

class SimpleTransformerBlock(nn.Module):
    """A simplified residual FFN Block that provides forward activations.

    This section uses it only to observe activation storage and recomputation; it does not represent a complete Transformer Block.
    """
    def __init__(self, dim):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, dim)
        )
        self.norm = nn.LayerNorm(dim)
        
    def forward(self, x):
        out = self.ffn(self.norm(x))
        return x + out

def run_without_checkpointing(blocks: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
    """Normal forward baseline that executes all Blocks in order without using checkpoint.

    It keeps the same input and output interface as the two checkpoint paths and serves as the output and gradient reference.

    Args:
        blocks: List of Blocks arranged in order that can receive the hidden state.
        x: Input hidden state, usually of shape [batch, seq, dim], and must be compatible with the Block dimensions.

    Returns:
        The hidden state after all Blocks have executed.
    """
    for block in blocks:
        x = block(x)
    return x

def run_with_checkpointing(blocks: nn.ModuleList, x: torch.Tensor) -> torch.Tensor:
    """
    Enable gradient checkpoint separately for each Block.

    Args:
        blocks: List of Blocks arranged in order that can receive the hidden state.
        x: Input hidden state, usually of shape [batch, seq, dim]; the tests make it participate in gradient computation.

    Returns:
        The output hidden state after per-Block checkpointing.

    Note:
        Uses use_reentrant=False; in-segment activations are recomputed on demand during the backward stage.
    """
    for block in blocks:
        # TODO 1: Per-Block checkpoint, updating the current hidden state.
        x = checkpoint(block, x, use_reentrant=False)
    return x

def build_checkpoint_segments(num_blocks: int, segment_size: int) -> list[tuple[int, int]]:
    """Convert checkpoint granularity into an executable contiguous interval plan.

    The intervals cover `[0, num_blocks)` and do not overlap; the segmented path uses them to determine storage boundaries and recomputation scope.

    Args:
        num_blocks: Total number of contiguous model Blocks (for example, the number of Transformer Block layers), not a CUDA thread block; must be non-negative.
        segment_size: Number of contiguous model Blocks covered by each checkpoint segment, must be positive.

    Returns:
        A list of `(start, end)`; empty when `num_blocks=0`, and the tail segment is still retained.
    """
    if num_blocks < 0:
        raise ValueError("num_blocks must be non-negative")
    if segment_size <= 0:
        raise ValueError("segment_size must be positive")

    # TODO 2: Generate half-open intervals covering the complete Block sequence.
    ranges = [(start, min(start + segment_size, num_blocks)) for start in range(0, num_blocks, segment_size)]
    return ranges

def run_with_segment_checkpointing(
    blocks: nn.ModuleList, x: torch.Tensor, segment_size: int = 2
) -> torch.Tensor:
    """Enable checkpoint for contiguous Blocks according to the segment boundary plan.

    Each segment uses the already-bound `segment_forward`; `segment_size` changes the storage boundaries and the scope of a single recomputation.

    Args:
        blocks: List of Blocks arranged in order that can receive the hidden state.
        x: Input hidden state, usually of shape [batch, seq, dim], and must be compatible with the Block dimensions.
        segment_size: Number of contiguous model Blocks covered by each checkpoint segment, must be positive;
            the default value 2 is only used to demonstrate segmentation and the tail segment: 5 Blocks yield `(0, 2)`, `(2, 4)`, `(4, 5)`;
            it is not a general performance recommendation, and the last segment may be smaller than this size.

    Returns:
        The output hidden state after segmented checkpointing.

    Note:
        `segment_size=1` corresponds to per-Block granularity; larger values expand the scope of a single recomputation.
    """
    if segment_size <= 0:
        raise ValueError("segment_size must be positive")

    for start, end in build_checkpoint_segments(len(blocks), segment_size):
        segment = blocks[start:end]

        def segment_forward(hidden, blocks=segment):
            return run_without_checkpointing(blocks, hidden)

        # TODO 3: Enable checkpoint for the current segment and update the hidden state.
        x = checkpoint(segment_forward, x, use_reentrant=False)
    return x

```

### Explanation

#### TODO 1: Per-Block checkpoint

- Use `checkpoint(block, x, use_reentrant=False)` to update the current hidden state.
- It establishes a recomputation boundary for a single model Block, reducing the long-term residency of some in-segment activations.

#### TODO 2: Generate segment boundaries

- Use contiguous half-open intervals `[start, end)` to cover the complete Block sequence.
- The final segment is retained even when it is shorter than `segment_size`; an empty sequence returns an empty plan.

#### TODO 3: Segmented checkpoint

- Bind the current segment with `blocks=segment`, then call checkpoint on `segment_forward`.
- In this way, the backward pass recomputes the current contiguous Block segment rather than the last segment after the loop ends.
<a id="framework-check"></a>

## Framework Conformance Check (Optional)

Below, directly check the outputs, gradients, and recomputation behavior of PyTorch's non-reentrant checkpoint; the memory—time trade-off is still measured in Step 5.

| Check object | Implementation in this section | Mature framework entry point | Pass condition |
| --- | --- | --- | --- |
| Forward output | Normal Blocks executed in order | `torch.utils.checkpoint.checkpoint` | Outputs match under the same parameters and inputs |
| Input and parameter gradients | Normal-path backward | Non-reentrant checkpoint backward | Input gradients and all parameter gradients match |
| Backward recomputation | Call count on the normal path | Call count on the checkpoint path | The checkpoint path re-executes the segment during the backward stage |

```python
from importlib.metadata import version


def check_checkpoint_framework_conformance():
    """Check the output, gradient, and backward recomputation behavior of PyTorch checkpoint."""
    torch.manual_seed(42)

    class CountedBlock(SimpleTransformerBlock):
        def __init__(self, dim):
            super().__init__(dim)
            self.calls = 0

        def forward(self, x):
            self.calls += 1
            return super().forward(x)

    direct = CountedBlock(8)
    recompute = CountedBlock(8)
    recompute.load_state_dict(direct.state_dict())
    x_direct = torch.randn(2, 3, 8, requires_grad=True)
    x_recompute = x_direct.detach().clone().requires_grad_(True)
    direct_out = run_without_checkpointing(torch.nn.ModuleList([direct]), x_direct)
    checkpoint_out = run_with_checkpointing(torch.nn.ModuleList([recompute]), x_recompute)
    direct_out.square().mean().backward()
    checkpoint_out.square().mean().backward()
    checks = {
        'output_match': bool(torch.allclose(direct_out, checkpoint_out, atol=1e-6, rtol=1e-6)),
        'input_gradient_match': bool(torch.allclose(x_direct.grad, x_recompute.grad, atol=1e-6, rtol=1e-6)),
        'parameter_gradients_match': all(
            torch.allclose(left.grad, right.grad, atol=1e-6, rtol=1e-6)
            for left, right in zip(direct.parameters(), recompute.parameters())
        ),
        'backward_recomputed_segment': recompute.calls > direct.calls,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f'框架一致性核对失败：{failed}')
    return {
        'status': 'passed',
        'check_kind': 'framework_conformance',
        'versions': {'torch': version('torch')},
        'checks': checks,
        'direct_calls': direct.calls,
        'checkpoint_calls': recompute.calls,
    }


framework_check = check_checkpoint_framework_conformance()
framework_check
```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment — Checkpoint memory—time comparison

The CPU problems confirm storage, recomputation, and segment boundaries; the GPU experiment further compares the outputs, gradients, peak memory, and training step time of the normal path and per-Block checkpointing.

| Learning question | Confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| Whether activation checkpointing can lower the real training peak with acceptable recomputation time | Checkpoint boundaries, the segment plan, and backward recomputation semantics | Whether outputs/gradients match, and the memory benefit and time cost under the current shape; the result can feed into a combined-strategy re-measurement |

#### 5.1 Environment and fixed workload

This experiment uses `TRAIN-CUDA-MECHANISM`. For the first run, first complete the [topic Quickstart](../topic_discussion/backpropagation_training_mechanism/quickstart.md#train-cuda-mechanism-quickstart); an existing environment must first pass the Profile preflight with the same name. This page downloads a fixed Qwen2.5-0.5B checkpoint and constructs training batches from fixed text without downloading an external dataset.

| Configuration layer | Fixed protocol in this section | Modification rule |
| --- | --- | --- |
| Runtime environment | A single CUDA GPU; `TRAIN-CUDA-MECHANISM` | Stop the experiment if the Profile preflight does not return `status=ok` |
| Resource tier | At least 8 GiB recommended; the baseline peak on an RTX 5070 Ti is about 4.22 GiB | Both baseline and checkpoint must succeed; if memory is insufficient, reduce the sequence length and batch in turn and use a new label |
| Workload | `Qwen/Qwen2.5-0.5B`; batch 2; sequence length 512 | Use a new run label after changing the model, commit, length, or repeat count |
| Paired variable | Normal training graph → native Transformers gradient checkpointing | Share the checkpoint, Tokens, dtype, loss, and random seed |
| Measurement method | Difference in loss/global gradient norm; step median/P95; allocated/reserved peak | Pass the correctness gate first, then interpret the capacity—time trade-off |
| Result asset | `benchmarks/results/train_activation_checkpointing/<semantic_id>_<run_label>.json` | Formal re-measurements use a unique label and retain old results |


```python
RUN_MODE = "dry_run"  # Default dry_run: only check the configuration; change to real_gpu to execute the real GPU matrix.
RUN_LABEL = "default"  # Default default; formal re-measurements use a unique label; the validated result uses b2s512_default2.
PROFILE_ID = "TRAIN-CUDA-MECHANISM"  # Default environment Profile; this section does not support mixing with other topic environments.
SEMANTIC_ID = "TRAIN-CHECKPOINT"  # Default stable mechanism ID; result aggregation and cross-page references both use this value.
MODEL_ID = "Qwen/Qwen2.5-0.5B"  # Default real model; the four sections share the same checkpoint.
MODEL_REVISION = "main"  # By default, request the main branch; 5.2 resolves and records the immutable commit.
LOCAL_FILES_ONLY = False  # Default False: allow the first download; change to True after confirming that the same commit is cached.
GPU_CONFIG = {
    "dtype": "bfloat16", # Default bfloat16; reduces the overflow risk of a direct FP16 backward pass.
    "batch_size": 2,      # Value for this run: 2; together with sequence 512, amplifies activation pressure.
    "seq_len": 512,       # Value for this run: 512 Tokens; used to verify whether the capacity benefit crosses the gate.
    "warmup": 1,          # Default 1; number of warmup rounds not included in the statistics.
    "repeats": 20,        # Default 20; used to compare median and P95 stably.
    "min_memory_reduction_mb": 32.0,  # Reduce by at least 32 MB to exclude small allocator fluctuations.
    "min_memory_reduction_ratio": 0.01, # A reduction of at least 1% is required to count as a usable capacity benefit.
    "seed": 42,           # Default 42; fixes model initialization and inputs.
    "prompts": ["Explain why activation checkpointing trades compute for memory."],  # Fixed training text.
}
RESULTS_RELATIVE_DIR = "benchmarks/results/train_activation_checkpointing"  # Default result directory; formal results are saved in separate files by RUN_LABEL.

```

#### 5.2 Execute and save JSON

Running the cell below loads the normal path and the native Transformers gradient checkpointing path separately from the same Qwen checkpoint, first checks the loss and global gradient norm, and then saves the model commit, configuration, and resource metrics as a result JSON.


```python
from pathlib import Path
import gc
import json
import torch
from tools.project_runtime import resolve_project_root
from tools.training_mechanism_runtime import (
    cuda_hardware_snapshot, gradient_l2_norm, load_causal_lm, median_and_p95, move_batch, prepare_causal_lm_batch,
)

REPO_ROOT = resolve_project_root()
RESULTS_DIR = REPO_ROOT / RESULTS_RELATIVE_DIR

if RUN_MODE == "real_gpu":
    if not torch.cuda.is_available():
        raise RuntimeError('需要 CUDA GPU；无 GPU 时保持 RUN_MODE="dry_run"。')
    DEVICE = torch.device("cuda")
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    DTYPE = dtype_map[GPU_CONFIG["dtype"]]
    if DTYPE == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("当前 GPU 不支持 BF16；请改用 float16 或 float32。")
    torch.manual_seed(GPU_CONFIG["seed"])
    torch.cuda.manual_seed_all(GPU_CONFIG["seed"])
    prepared = prepare_causal_lm_batch(
        MODEL_ID, MODEL_REVISION, GPU_CONFIG["prompts"], GPU_CONFIG["batch_size"], GPU_CONFIG["seq_len"],
        local_files_only=LOCAL_FILES_ONLY,
    )
    resolved_commit = prepared.pop("resolved_model_commit")
    resolution_source = prepared.pop("revision_resolution_source")
    tokenizer_class = prepared.pop("tokenizer_class")

    def _run_gpu_step(model, batch):
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(DEVICE)
        torch.cuda.reset_peak_memory_stats(DEVICE)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        loss = model(**batch).loss
        loss.backward()
        end.record()
        torch.cuda.synchronize(DEVICE)
        peak_allocated_mb = torch.cuda.max_memory_allocated(DEVICE) / 2**20
        peak_reserved_mb = torch.cuda.max_memory_reserved(DEVICE) / 2**20
        gradient_norm = gradient_l2_norm(model.parameters())
        return {
            "loss": float(loss.detach()),
            "gradient_l2_norm": gradient_norm,
            "gradient_is_finite": bool(torch.isfinite(torch.tensor(gradient_norm)).item()),
            "step_ms": start.elapsed_time(end),
            "peak_allocated_mb": peak_allocated_mb,
            "peak_reserved_mb": peak_reserved_mb,
        }

    def _measure_gpu_path(label, use_checkpoint):
        model = load_causal_lm(
            MODEL_ID, resolved_commit, DEVICE, parameter_dtype=DTYPE, local_files_only=LOCAL_FILES_ONLY,
        )
        if use_checkpoint:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_disable()
        model.train()
        batch = move_batch(prepared, DEVICE)
        for _ in range(GPU_CONFIG["warmup"]):
            _run_gpu_step(model, batch)
        samples = [_run_gpu_step(model, batch) for _ in range(GPU_CONFIG["repeats"])]
        last = samples[-1]
        median_ms, p95_ms = median_and_p95([sample["step_ms"] for sample in samples])
        result = {
            "label": label,
            "step_median_ms": median_ms,
            "step_p95_ms": p95_ms,
            "peak_allocated_mb": max(sample["peak_allocated_mb"] for sample in samples),
            "peak_reserved_mb": max(sample["peak_reserved_mb"] for sample in samples),
            "loss": last["loss"],
            "gradient_l2_norm": last["gradient_l2_norm"],
            "gradient_is_finite": last["gradient_is_finite"],
            "checkpoint_enabled": bool(model.is_gradient_checkpointing),
        }
        del model, batch
        gc.collect(); torch.cuda.empty_cache()
        return result

    GPU_RESULTS = {
        "普通路径": _measure_gpu_path("普通路径", use_checkpoint=False),
        "原生 checkpoint": _measure_gpu_path("原生 checkpoint", use_checkpoint=True),
    }

    baseline, checkpoint_result = GPU_RESULTS["普通路径"], GPU_RESULTS["原生 checkpoint"]
    loss_abs_diff = abs(baseline["loss"] - checkpoint_result["loss"])
    gradient_norm_abs_diff = abs(baseline["gradient_l2_norm"] - checkpoint_result["gradient_l2_norm"])

    for result in GPU_RESULTS.values():
        print(
            f"{result['label']}: median={result['step_median_ms']:.2f} ms, p95={result['step_p95_ms']:.2f} ms, "
            f"allocated={result['peak_allocated_mb']:.1f} MB, reserved={result['peak_reserved_mb']:.1f} MB"
        )
    print(
        f"checkpoint - baseline: allocated={checkpoint_result['peak_allocated_mb'] - baseline['peak_allocated_mb']:.1f} MB, "
        f"median={checkpoint_result['step_median_ms'] - baseline['step_median_ms']:.2f} ms"
    )

    def _checkpoint_metrics(result):
        float_keys = ("step_median_ms", "step_p95_ms", "peak_allocated_mb", "peak_reserved_mb", "loss", "gradient_l2_norm")
        metrics = {key: round(float(result[key]), 6) for key in float_keys}
        metrics["gradient_is_finite"] = result["gradient_is_finite"]
        metrics["checkpoint_enabled"] = result["checkpoint_enabled"]
        return metrics

    memory_reduction_mb = baseline["peak_allocated_mb"] - checkpoint_result["peak_allocated_mb"]
    memory_reduction_ratio = memory_reduction_mb / max(baseline["peak_allocated_mb"], 1e-12)
    resource_gate_passed = (
        memory_reduction_mb >= GPU_CONFIG["min_memory_reduction_mb"]
        and memory_reduction_ratio >= GPU_CONFIG["min_memory_reduction_ratio"]
    )
    gradient_norm_relative_diff = gradient_norm_abs_diff / max(abs(baseline["gradient_l2_norm"]), 1e-12)
    correctness_passed = (
        baseline["gradient_is_finite"]
        and checkpoint_result["gradient_is_finite"]
        and loss_abs_diff <= 5e-3
        and gradient_norm_relative_diff <= 1e-3
    )
    record = {
        "schema_version": "training-mechanism-gpu/v4",
        "semantic_id": SEMANTIC_ID,
        "profile_id": PROFILE_ID,
        "run_label": RUN_LABEL,
        "model": {"id": MODEL_ID, "requested_revision": MODEL_REVISION, "resolved_commit": resolved_commit, "resolution_source": resolution_source, "tokenizer_class": tokenizer_class},
        "workload": GPU_CONFIG,
        "hardware": cuda_hardware_snapshot(),
        "metrics": {"baseline": _checkpoint_metrics(baseline), "candidate": _checkpoint_metrics(checkpoint_result)},
        "correctness": {"loss_abs_diff": loss_abs_diff, "gradient_norm_abs_diff": gradient_norm_abs_diff, "gradient_norm_relative_diff": gradient_norm_relative_diff, "passed": correctness_passed},
        "resource_gate": {"memory_reduction_mb": memory_reduction_mb, "memory_reduction_ratio": memory_reduction_ratio, "passed": resource_gate_passed},
        "failure": None,
        "evidence_level": "real_model_mechanism_benchmark",
        "decision": "accept" if resource_gate_passed and correctness_passed else ("tune" if correctness_passed else "reject"),
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_PATH = RESULTS_DIR / f"{SEMANTIC_ID.lower()}_{RUN_LABEL}.json"
    RESULT_PATH.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(f"结果已保存：{RESULT_PATH}")
else:
    print('GPU 实验默认关闭；完成 Profile 预检后设置 RUN_MODE="real_gpu"。')

```

#### 5.3 Read the results

Read the stable result file for the same `RUN_LABEL`; this cell does not re-execute the model. First check the evidence level and numeric consistency, then compare the peak memory and training step time of checkpointing.


```python
if RUN_MODE == "real_gpu":
    result_path = RESULTS_DIR / f"{SEMANTIC_ID.lower()}_{RUN_LABEL}.json"
    if not Path(result_path).is_file():
        raise FileNotFoundError(f"未找到结果，请先运行 5.2：{result_path}")
    record = json.loads(Path(result_path).read_text(encoding="utf-8"))
    baseline_metrics = record["metrics"]["baseline"]
    candidate_metrics = record["metrics"]["candidate"]
    print(f"baseline: median={baseline_metrics['step_median_ms']:.2f} ms, p95={baseline_metrics['step_p95_ms']:.2f} ms, {baseline_metrics['peak_allocated_mb']:.1f} MB")
    print(f"checkpoint: median={candidate_metrics['step_median_ms']:.2f} ms, p95={candidate_metrics['step_p95_ms']:.2f} ms, {candidate_metrics['peak_allocated_mb']:.1f} MB")
    print(f"correctness={record['correctness']} | resource_gate={record['resource_gate']}")
    print(f"decision={record['decision']} | evidence={record['evidence_level']}")
else:
    print("dry_run：没有读取 GPU 结果。")

```

#### 5.4 Interpret the evidence and decision

`b2s512_default2` has completed a paired re-measurement on an RTX 5070 Ti Laptop GPU. The loss and global gradient norm of the normal path and native checkpointing are exactly consistent; the candidate peak allocated memory drops from 4221.73 MB to 2799.57 MB, crossing the dual resource gate of 32 MB and 1%.

Checkpointing increases the median step time from 139.56 ms to 166.42 ms, a cost of about 19.2%, but obtains about a 33.7% reduction in the allocated peak, so this workload is judged as `accept`. This conclusion only shows that the capacity—time trade-off holds; it does not mean that checkpointing improves training throughput.

| Observation item | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run and protocol | `failure`, `profile_id`, `workload` | No failure; Qwen2.5-0.5B, batch 2 × 512, BF16 | Use a new label after changing the model, shape, dtype, or random seed |
| Mechanism and path | baseline / candidate, native checkpoint state | Normal path → native gradient checkpointing | The candidate indeed enables the per-Block recomputation path |
| Correctness | `loss_abs_diff`, `gradient_norm_relative_diff` | Both are 0; the check passes | No semantic drift is observed under the current deterministic workload |
| Resources and performance | allocated peak, step median/P95 | Peak −33.7%; median +19.2%; P95 +12.4% | The capacity benefit is significant, at the cost of backward recomputation time |
| Evidence and decision | `evidence_level`, `decision` | `real_model_mechanism_benchmark`; `accept` | Can proceed to a combined checkpoint / offload project re-measurement |

## Related Reading

The core idea of Checkpoint is to trade recomputation for less activation residency. The mechanism, single-strategy re-measurement, and multi-strategy decision can be extended in the following order.

- [P0: 18. Memory Accounting and Runtime Evidence](../00_Prerequisites/18_Memory_Profiling_and_Optimization.md): place parameters, gradients, optimizer state, and activations into the same training memory ledger.
- [Training Deep Nets with Sublinear Memory Cost original paper](https://arxiv.org/abs/1604.06174)
- [PyTorch `torch.utils.checkpoint` official documentation](https://pytorch.org/docs/stable/checkpoint.html)
- [42. Activation Offload](../02_PyTorch_Algorithms/42_Activation_Offload.md): understand the other strategy of moving activations off the device.
- [74. Profiling and Evidence Closure](../02_PyTorch_Algorithms/74_Profiling_Driven_End_to_End_Optimization.md): learn to use traces and metrics to explain training-side bottlenecks.
- [76. Checkpoint and Offload Comparison Project](../02_PyTorch_Algorithms/76_Activation_Checkpoint_Offload_Benchmark.md): compare multiple memory strategies under a fixed budget and form a decision.
