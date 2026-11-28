# 20. Triton Llama3 Block Project | LLaMA 风格 Block 接入 Triton Attention

**Difficulty:** Advanced | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `Attention`, `Block integration` | **Audience:** learners who understand attention and decoder block structure

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/20_Triton_Llama3_Block_Project.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

When an attention kernel's result is close to the reference, does placing it into a Block with projections, position encoding, and a residual still preserve the same computation? How do intermediate layout changes and the subsequent operations affect the final output?

The input first passes through normalization, projection, and the position transform, then enters attention, and afterward goes through the output projection, the residual, and the feed-forward network. This section replaces only the attention in the same decoder block, tracks how each head's result is connected back into the subsequent computation, and checks the final output.


<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA PyTorch, and Triton.
- **Standalone experiment (optional):** run [Step 5](#gpu-experiment); the environment and fixed workload are described in [5.1](#gpu-experiment-setup).

**Execution condition:** complete the repository runtime registration as described in the Quickstart so that the current interpreter can import the tools module used by this page.

## Prerequisite Reading

First understand the blockwise state inside attention, then review its projections, position transform, and residual relations within the decoder block.

- [11 Triton Flash Attention](./11_Triton_Flash_Attention.md): the tiled forward pass, online softmax, and the causal condition.
- [Part02·05 LLaMA-Style Block](../02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.md): the combination of normalization, attention, residual, and MLP.

## Step 1: How the input to a LLaMA-style Block becomes the attention output

The input hidden states are arranged as "batch, sequence position, features"; this layout, with the batch on the first dimension, is called batch-first. Q/K/V are query, key, and value respectively; after projection, the feature dimension is split into "number of attention heads, features per head" and then arranged as "batch, head, sequence position, features per head". The position encoding acts on the query and the key, and after each head's attention output is merged back into sequence features, it continues into the output projection and the residual branch.

For example, an input shape of [2,73,256] means 2 sequences, 73 positions per sequence, and 256 features per position. After splitting into 4 heads, each head has 64 features, and the attention input is [2,4,73,64]; the output is then restored to [2,73,256]. Merging preserves each head's original feature order, so that each column of the output projection can read the corresponding component. PyTorch's scaled dot-product attention interface is abbreviated SDPA (Scaled Dot Product Attention); the interface can select different backends depending on the input and the environment, so SDPA is not the same as one fixed kernel. The two branches in the figure use the same inputs and weights and replace only the attention computation.

![Same-weight component boundary of the attention replacement](../public/03_Triton_Kernels/20_attention_replacement_boundary.svg)

## Step 2: Where the replacement boundary of the attention subgraph lies

Attention receives the already projected Q/K with the position transform applied, and the projected V, and produces a weighted result per head. Its mathematical boundary is the scaled dot product over the same Q/K/V, normalization over valid positions, and weighting of V; replacing this subgraph with another implementation does not require changing the preceding weights or the subsequent output projection at the same time.

Outside the subgraph boundary, the layout still has to be restored from per-head outputs to sequence features, and then pass through the output projection and the residual. Concatenating the same elements along the wrong dimension may still produce the same tensor shape, but it sends components of different heads into the wrong projection columns. The key to a local replacement is to preserve the data meaning on both sides of the boundary, not merely to make the function callable.

![Restoring the feature order of the same position after swapping the head and position dimensions](../public/03_Triton_Kernels/20_head_merge_order.svg)

## Step 3: How local error continues to propagate through the residual and the MLP

In causal attention, the current position reads only itself and the keys and values of earlier positions; when future positions are perturbed, the historical output should stay unchanged. A replacement implementation needs to preserve this visibility relation, the position transform, and the score scaling at the same time.

The attention output then passes through a linear projection, the residual, normalization, and the feed-forward network (MLP). Small differences caused by finite precision propagate through these operations, so the output error of the local attention and of the full Block must be observed separately. Only a comparison that uses the same weights and inputs can attribute a change to the replaced computation. The current comparison checks only the forward replacement; when used for training, backpropagation still needs separate confirmation.

<a id="mechanism-practice"></a>

## Step 4: Connect attention and restore the component layout

Normalization, Q/K/V projection, RoPE, the residual, and the MLP are provided by the skeleton; complete the four mechanism points: head splitting, contiguous-layout adaptation, the causal attention call, and head merging. The two models use the same weights and switch only the attention implementation. The input is CUDA FP16, the position table matches the sequence and head dimensions, and the shared kernel is used for forward inference.

First use numbered CPU tensors to check head splitting and head merging separately, making clear which head a position's features enter; then use three non-contiguous CUDA inputs to check the attention adaptation on its own. Finally, check Q/K/V, the raw attention output, the restored layout, and the full Block output under five component shapes, and localize differences together with the unchanged inputs, the causal prefix, and the target device events. When the GPU is unavailable, report only the layout check results and record the component checks as not run.

| TODO / Function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `split_heads` | Produce `heads`, split the features, and swap the head and sequence dimensions | [B,S,D] becomes contiguous [B,H,S,d], preserving each head's feature ownership | Per-head slice comparison of numbered tensors, non-contiguous projection inputs |
| TODO 2 / `apply_attention` | Produce `q_ready`, `k_ready`, `v_ready` | All three layouts are contiguous, with values, types, device, and order unchanged | Per-path comparison of non-contiguous Q/K/V and the call boundary |
| TODO 3 / `apply_attention` | Produce `attn_output` and connect the shared causal computation | Pass the same Q/K/V, make the causal condition explicit, and actually call the target implementation | Independent adapter comparison with SDPA, the interface call and CUDA entry point, future perturbation |
| TODO 4 / `merge_heads` | Produce `restored` and restore the sequence features | First swap the head and sequence dimensions, then concatenate the head features in the original order | Concatenation of independent head markers, the restored projection input, and the full component output |


```python
import hashlib
import io
import json
import math
import statistics
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch
import torch.nn as nn
from tools.project_runtime import resolve_project_root, save_json_record_once
from tools.triton_attention_runtime import triton_flash_attention

```


```python
def rmsnorm_reference(x, weight, eps=1e-5):
    """RMSNorm reference implementation used by the teaching decoder block."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


def rope_reference(q, k, cos, sin):
    """RoPE reference implementation that applies paired dimensions to Q and K."""
    cos = cos.to(device=q.device, dtype=q.dtype)[None, None, :, :]
    sin = sin.to(device=q.device, dtype=q.dtype)[None, None, :, :]

    def rotate(x):
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    return rotate(q), rotate(k)


def swiglu_reference(x, gate_weight, up_weight, down_weight):
    """Compute the SwiGLU reference projections used by the block."""
    gate = x @ gate_weight.T
    up = x @ up_weight.T
    return (torch.nn.functional.silu(gate) * up) @ down_weight.T


class LlamaBlockWithAttention(nn.Module):
    """Same-weight forward component that switches only the causal attention computation."""
    def __init__(self, dim, hidden_dim, n_heads, attention_backend):
        """Create the shared projections, normalization parameters, and MLP."""
        super().__init__()
        if any(type(value) is not int or value <= 0 for value in (dim, hidden_dim, n_heads)):
            raise ValueError("维度与头数须为正整数")
        if dim % n_heads:
            raise ValueError("dim must be divisible by n_heads")
        if attention_backend not in {"torch_sdpa", "triton"}:
            raise ValueError("attention_backend must be torch_sdpa or triton")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.attention_backend = attention_backend
        self.attn_q = nn.Linear(dim, dim, bias=False)
        self.attn_k = nn.Linear(dim, dim, bias=False)
        self.attn_v = nn.Linear(dim, dim, bias=False)
        self.attn_o = nn.Linear(dim, dim, bias=False)
        self.mlp_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.mlp_up = nn.Linear(dim, hidden_dim, bias=False)
        self.mlp_down = nn.Linear(hidden_dim, dim, bias=False)
        self.norm1_weight = nn.Parameter(torch.ones(dim))
        self.norm2_weight = nn.Parameter(torch.ones(dim))

    def split_heads(self, projected):
        """Split the [B,S,D] projection into a contiguous [B,H,S,d], preserving the feature-to-head correspondence."""
        if projected.ndim != 3 or projected.shape[-1] != self.n_heads * self.head_dim:
            raise ValueError("投影必须为[B,S,D]且D与头数、头维匹配")
        batch_size, seq_len, _ = projected.shape
        # TODO 1: Split the heads, swap the sequence and head dimensions, and finally make the storage contiguous.
        # heads = ???  # Use projected, batch_size, seq_len, n_heads, and head_dim.
        heads = None
        if heads is None:
            raise NotImplementedError("TODO 1：填写 heads")
        return heads

    def apply_attention(self, q, k, v):
        """Connect the causal computation over the same Q/K/V and adapt to the contiguous layout of the shared kernel."""
        if self.attention_backend == "triton":
            # TODO 2: Arrange the three layouts, preserving each path's values, types, device, and dimension meaning.
            # q_ready, k_ready, v_ready = ???  # All three must be contiguous; do not swap Q/K/V.
            q_ready, k_ready, v_ready = None, None, None
            if any(tensor is None for tensor in (q_ready, k_ready, v_ready)):
                raise NotImplementedError("TODO 2：填写 q_ready、k_ready、v_ready")
            # TODO 3: Call the shared attention, explicitly preserving the causal visibility relation of the current Block.
            # attn_output = ???  # Use the three ready tensors and triton_flash_attention.
            attn_output = None
            if attn_output is None:
                raise NotImplementedError("TODO 3：填写 attn_output")
            return attn_output
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

    def merge_heads(self, head_output):
        """Restore [B,H,S,d] to a contiguous [B,S,D], concatenating the head features of the same position in order."""
        if (head_output.ndim != 4 or head_output.shape[1] != self.n_heads
                or head_output.shape[-1] != self.head_dim):
            raise ValueError("注意力输出必须为[B,H,S,d]且头数、头维匹配")
        batch_size, _, seq_len, _ = head_output.shape
        # TODO 4: First restore the sequence-first order, then concatenate each position's head features.
        # restored = ???  # Use head_output, batch_size, seq_len, and the head-dimension information.
        restored = None
        if restored is None:
            raise NotImplementedError("TODO 4：填写 restored")
        return restored

    def forward(self, x, cos, sin):
        """Keep the normalization, projection, position-transform, and residual skeleton, connecting only the adaptation steps to be implemented."""
        h = rmsnorm_reference(x, self.norm1_weight)
        q, k, v = (self.split_heads(layer(h)) for layer in (self.attn_q, self.attn_k, self.attn_v))
        q, k = rope_reference(q, k, cos, sin)
        attn_output = self.apply_attention(q, k, v)
        restored = self.merge_heads(attn_output)
        h = x + self.attn_o(restored)
        normalized = rmsnorm_reference(h, self.norm2_weight)
        mlp_output = swiglu_reference(normalized, self.mlp_gate.weight, self.mlp_up.weight, self.mlp_down.weight)
        return h + mlp_output


def prepare_block_case(batch, seq, dim, hidden_dim, heads):
    """Independently build the same-weight components, inputs, and position encodings shared by the correctness tests and the microbenchmark."""
    reference = LlamaBlockWithAttention(dim, hidden_dim, heads, "torch_sdpa").cuda().half().eval()
    candidate = LlamaBlockWithAttention(dim, hidden_dim, heads, "triton").cuda().half().eval()
    candidate.load_state_dict(reference.state_dict())
    x = torch.randn(batch, seq, dim, device="cuda", dtype=torch.float16)
    phase = torch.arange(seq, device="cuda", dtype=torch.float32)[:, None] / 1000
    freq = torch.arange(dim // heads // 2, device="cuda", dtype=torch.float32)[None, :] + 1
    return reference, candidate, x, torch.cos(phase * freq), torch.sin(phase * freq)

```

## Correctness Tests


```python
def test_block_layouts():
    """Check head splitting and merging against independent slice expectations, covering non-contiguous storage and illegal dimensions."""
    cases = [(1, 1, 8, 2), (2, 3, 12, 3), (1, 7, 16, 4), (2, 5, 8, 1)]
    for batch, seq, dim, heads in cases:
        block = LlamaBlockWithAttention(dim, dim * 2, heads, "torch_sdpa")
        projected = torch.arange(batch * seq * dim, dtype=torch.float32).reshape(batch, seq, dim)
        head_dim = dim // heads
        expected_heads = torch.stack(
            [projected[..., h * head_dim:(h + 1) * head_dim] for h in range(heads)], dim=1)
        independent_heads = torch.arange(batch * heads * seq * head_dim, dtype=torch.float32).reshape(
            batch, heads, seq, head_dim)
        expected_merged = torch.cat([independent_heads[:, h] for h in range(heads)], dim=-1)
        for strided in (False, True):
            source = projected.repeat_interleave(2, dim=-1)[..., ::2] if strided else projected
            head_source = independent_heads.repeat_interleave(2, dim=-1)[..., ::2] if strided else independent_heads
            for actual, expected in ((block.split_heads(source), expected_heads),
                                     (block.merge_heads(head_source), expected_merged)):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                assert actual.is_contiguous() and actual.dtype == expected.dtype
                assert actual.device == expected.device
            torch.testing.assert_close(source, projected, atol=0, rtol=0)
            torch.testing.assert_close(head_source, independent_heads, atol=0, rtol=0)
    block = LlamaBlockWithAttention(8, 16, 2, "torch_sdpa")
    invalid = [(block.split_heads, torch.zeros(2, 8)),
               (block.split_heads, torch.zeros(1, 3, 7)),
               (block.merge_heads, torch.zeros(1, 3, 2, 4)),
               (block.merge_heads, torch.zeros(1, 2, 3, 5))]
    for operation, tensor in invalid:
        try:
            operation(tensor)
        except ValueError:
            continue
        raise AssertionError(f"{operation.__name__}没有拒绝shape={tuple(tensor.shape)}")
    print({"cpu_layout_cases": 8, "invalid_layout_cases": len(invalid)})


def test_attention_adapter():
    """Non-contiguous Q/K/V must be made contiguous with their values preserved and actually handed to the causal Triton path."""
    block = LlamaBlockWithAttention(48, 96, 3, "triton")
    inputs = tuple(torch.randn(2, 7, 3, 16, device="cuda", dtype=torch.float16).transpose(1, 2)
                   for _ in range(3))
    originals = tuple(tensor.clone() for tensor in inputs)
    assert all(not tensor.is_contiguous() for tensor in inputs)
    real_attention = globals()["triton_flash_attention"]
    calls = []

    def checked_attention(q, k, v, *, is_causal=False):
        """Check the identity and values of the three adapted tensors, then execute the real kernel."""
        assert is_causal, "缺少因果掩码"
        for tensor, expected in zip((q, k, v), originals):
            assert tensor.is_contiguous() and tensor.dtype == expected.dtype and tensor.device == expected.device
            torch.testing.assert_close(tensor, expected, atol=0, rtol=0)
        calls.append(True)
        return real_attention(q, k, v, is_causal=is_causal)

    globals()["triton_flash_attention"] = checked_attention
    try:
        with torch.inference_mode():
            actual = block.apply_attention(*inputs)
            expected = torch.nn.functional.scaled_dot_product_attention(*originals, is_causal=True)
            torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
        assert len(calls) == 1, "候选绕过了共享Triton接口"
        for tensor, original in zip(inputs, originals):
            torch.testing.assert_close(tensor, original, atol=0, rtol=0)
    finally:
        globals()["triton_flash_attention"] = real_attention


def test_attention_block_matches_reference():
    """Check Q/K/V, attention, head merging, and the full Block stage by stage, and verify causality and the device entry point."""
    test_block_layouts()
    if not torch.cuda.is_available():
        print("SKIPPED: CPU布局已核对；注意力适配与完整Block仍需NVIDIA GPU。")
        return {"status": "skipped"}
    torch.manual_seed(42)
    test_attention_adapter()
    if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("缺少CUDA profiler，不能登记设备路径通过")
    cases = [(1, 1, 128, 256, 4), (2, 33, 128, 256, 4),
             (1, 64, 256, 512, 4), (2, 73, 256, 512, 4),
             (1, 129, 128, 256, 2)]
    real_attention = globals()["triton_flash_attention"]
    for case in cases:
        reference, candidate, x, cos, sin = prepare_block_case(*case)
        original = x.clone()
        captured = []
        restored_inputs = []

        def observed_attention(q, k, v, *, is_causal=False):
            """Save the actual interface inputs and the real kernel output for stage-by-stage checking."""
            assert is_causal and all(tensor.is_contiguous() for tensor in (q, k, v))
            output = real_attention(q, k, v, is_causal=is_causal)
            captured.append((q.clone(), k.clone(), v.clone(), output.clone()))
            return output

        def observe_restored(module, args):
            """Record the merged-head tensor actually fed into the output projection."""
            restored_inputs.append(args[0].clone())

        hook = candidate.attn_o.register_forward_pre_hook(observe_restored)
        globals()["triton_flash_attention"] = observed_attention
        try:
            with torch.inference_mode():
                normalized = rmsnorm_reference(x, reference.norm1_weight)
                projections = [layer(normalized) for layer in (reference.attn_q, reference.attn_k, reference.attn_v)]
                heads = case[4]
                head_dim = case[2] // heads
                q, k, v = [torch.stack([p[..., h * head_dim:(h + 1) * head_dim]
                                       for h in range(heads)], dim=1) for p in projections]
                q, k = rope_reference(q, k, cos, sin)
                expected_attention = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
                expected_restored = torch.cat([expected_attention[:, h] for h in range(heads)], dim=-1)
                expected = reference(x, cos, sin)
                actual = candidate(x, cos, sin)
                assert len(captured) == len(restored_inputs) == 1, f"目标调用次数错误：{case}"
                comparisons = list(zip(("Q", "K", "V"), captured[0][:3], (q, k, v)))
                comparisons += [("Attention", captured[0][3], expected_attention),
                                ("合头", restored_inputs[0], expected_restored), ("Block", actual, expected)]
                for stage, observed, target in comparisons:
                    torch.testing.assert_close(observed, target, atol=1e-2, rtol=1e-2,
                                               msg=lambda message: f"{case} / {stage}: {message}")
                assert actual.shape == x.shape and actual.dtype == x.dtype and actual.device == x.device
                torch.testing.assert_close(x, original, atol=0, rtol=0)
                if case[1] > 1:
                    changed = x.clone()
                    prefix = case[1] // 2
                    changed[:, prefix:] += 0.5
                    changed_output = candidate(changed, cos, sin)
                    torch.testing.assert_close(changed_output[:, :prefix], actual[:, :prefix], atol=1e-2, rtol=1e-2)
                with torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
                    candidate(x, cos, sin)
                    torch.cuda.synchronize()
                device_names = [event.name for event in profile.events()
                                if event.device_type == torch.autograd.DeviceType.CUDA]
                assert any("flash_attn_fwd_kernel" in name for name in device_names), (case, device_names)
        finally:
            hook.remove()
            globals()["triton_flash_attention"] = real_attention
    report = {"status": "passed", "cpu_layout_cases": 8, "invalid_layout_cases": 4,
              "noncontiguous_adapter": "passed", "component_shape_cases": len(cases),
              "stage_comparison": "Q/K/V, Attention, merge, Block",
              "causal_prefix": "passed", "cuda_target_event_cases": len(cases)}
    print(report)
    return report


test_attention_block_matches_reference()

```

---

🛑 **STOP HERE** 🛑

Complete the problems and run the tests first, then look at the reference implementation.

---

## Reference Code and Analysis
### Code

```python
def rmsnorm_reference(x, weight, eps=1e-5):
    """RMSNorm reference implementation used by the teaching decoder block."""
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * weight


def rope_reference(q, k, cos, sin):
    """RoPE reference implementation that applies paired dimensions to Q and K."""
    cos = cos.to(device=q.device, dtype=q.dtype)[None, None, :, :]
    sin = sin.to(device=q.device, dtype=q.dtype)[None, None, :, :]

    def rotate(x):
        even, odd = x[..., ::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

    return rotate(q), rotate(k)


def swiglu_reference(x, gate_weight, up_weight, down_weight):
    """Compute the SwiGLU reference projections used by the block."""
    gate = x @ gate_weight.T
    up = x @ up_weight.T
    return (torch.nn.functional.silu(gate) * up) @ down_weight.T


class LlamaBlockWithAttention(nn.Module):
    """Same-weight forward component that switches only the causal attention computation."""
    def __init__(self, dim, hidden_dim, n_heads, attention_backend):
        """Create the shared projections, normalization parameters, and MLP."""
        super().__init__()
        if any(type(value) is not int or value <= 0 for value in (dim, hidden_dim, n_heads)):
            raise ValueError("维度与头数须为正整数")
        if dim % n_heads:
            raise ValueError("dim must be divisible by n_heads")
        if attention_backend not in {"torch_sdpa", "triton"}:
            raise ValueError("attention_backend must be torch_sdpa or triton")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.attention_backend = attention_backend
        self.attn_q = nn.Linear(dim, dim, bias=False)
        self.attn_k = nn.Linear(dim, dim, bias=False)
        self.attn_v = nn.Linear(dim, dim, bias=False)
        self.attn_o = nn.Linear(dim, dim, bias=False)
        self.mlp_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.mlp_up = nn.Linear(dim, hidden_dim, bias=False)
        self.mlp_down = nn.Linear(hidden_dim, dim, bias=False)
        self.norm1_weight = nn.Parameter(torch.ones(dim))
        self.norm2_weight = nn.Parameter(torch.ones(dim))

    def split_heads(self, projected):
        """Split the [B,S,D] projection into a contiguous [B,H,S,d], preserving the feature-to-head correspondence."""
        if projected.ndim != 3 or projected.shape[-1] != self.n_heads * self.head_dim:
            raise ValueError("投影必须为[B,S,D]且D与头数、头维匹配")
        batch_size, seq_len, _ = projected.shape
        # TODO 1: Split the heads, swap the sequence and head dimensions, and finally make the storage contiguous.
        # heads = ???  # Use projected, batch_size, seq_len, n_heads, and head_dim.
        heads = projected.reshape(batch_size, seq_len, self.n_heads, self.head_dim).transpose(1, 2).contiguous()
        if heads is None:
            raise NotImplementedError("TODO 1：填写 heads")
        return heads

    def apply_attention(self, q, k, v):
        """Connect the causal computation over the same Q/K/V and adapt to the contiguous layout of the shared kernel."""
        if self.attention_backend == "triton":
            # TODO 2: Arrange the three layouts, preserving each path's values, types, device, and dimension meaning.
            # q_ready, k_ready, v_ready = ???  # All three must be contiguous; do not swap Q/K/V.
            q_ready, k_ready, v_ready = q.contiguous(), k.contiguous(), v.contiguous()
            if any(tensor is None for tensor in (q_ready, k_ready, v_ready)):
                raise NotImplementedError("TODO 2：填写 q_ready、k_ready、v_ready")
            # TODO 3: Call the shared attention, explicitly preserving the causal visibility relation of the current Block.
            # attn_output = ???  # Use the three ready tensors and triton_flash_attention.
            attn_output = triton_flash_attention(q_ready, k_ready, v_ready, is_causal=True)
            if attn_output is None:
                raise NotImplementedError("TODO 3：填写 attn_output")
            return attn_output
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)

    def merge_heads(self, head_output):
        """Restore [B,H,S,d] to a contiguous [B,S,D], concatenating the head features of the same position in order."""
        if (head_output.ndim != 4 or head_output.shape[1] != self.n_heads
                or head_output.shape[-1] != self.head_dim):
            raise ValueError("注意力输出必须为[B,H,S,d]且头数、头维匹配")
        batch_size, _, seq_len, _ = head_output.shape
        # TODO 4: First restore the sequence-first order, then concatenate each position's head features.
        # restored = ???  # Use head_output, batch_size, seq_len, and the head-dimension information.
        restored = head_output.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        if restored is None:
            raise NotImplementedError("TODO 4：填写 restored")
        return restored

    def forward(self, x, cos, sin):
        """Keep the normalization, projection, position-transform, and residual skeleton, connecting only the adaptation steps to be implemented."""
        h = rmsnorm_reference(x, self.norm1_weight)
        q, k, v = (self.split_heads(layer(h)) for layer in (self.attn_q, self.attn_k, self.attn_v))
        q, k = rope_reference(q, k, cos, sin)
        attn_output = self.apply_attention(q, k, v)
        restored = self.merge_heads(attn_output)
        h = x + self.attn_o(restored)
        normalized = rmsnorm_reference(h, self.norm2_weight)
        mlp_output = swiglu_reference(normalized, self.mlp_gate.weight, self.mlp_up.weight, self.mlp_down.weight)
        return h + mlp_output


def prepare_block_case(batch, seq, dim, hidden_dim, heads):
    """Independently build the same-weight components, inputs, and position encodings shared by the correctness tests and the microbenchmark."""
    reference = LlamaBlockWithAttention(dim, hidden_dim, heads, "torch_sdpa").cuda().half().eval()
    candidate = LlamaBlockWithAttention(dim, hidden_dim, heads, "triton").cuda().half().eval()
    candidate.load_state_dict(reference.state_dict())
    x = torch.randn(batch, seq, dim, device="cuda", dtype=torch.float16)
    phase = torch.arange(seq, device="cuda", dtype=torch.float32)[:, None] / 1000
    freq = torch.arange(dim // heads // 2, device="cuda", dtype=torch.float32)[None, :] + 1
    return reference, candidate, x, torch.cos(phase * freq), torch.sin(phase * freq)

```

### Analysis

#### TODO 1: Determine the attention head from the feature position

- Split each position's D features into heads by adjacent d elements, then move the head dimension before the sequence dimension; the dimension swap preserves the original feature grouping inside each position.
- The numbered tensors build independent expectations from per-head slices, and both contiguous and non-contiguous inputs are checked value by value; interpreting the storage directly as [B,H,S,d] would expose interleaved positions and heads before entering attention.

#### TODO 2: Preserve the meaning of Q/K/V and arrange a contiguous layout

- The shared kernel requires all three inputs to be contiguous; arrange Q, K, and V separately and preserve each one's values and dimension meaning; inputs that are already contiguous can be reused.
- The adapter test passes three non-contiguous views, and the observer checks contiguity, type, device, and values for each path before the actual kernel call. Leaving out one path or swapping Q/K is caught at this step.

#### TODO 3: Connect the causal attention over the same inputs

- Hand the same Q/K/V to the shared implementation and preserve the causal condition under which the current position reads only itself and history; SDPA on the fixed inputs provides the local numeric reference.
- Call observation and CUDA events check the target path, a future-input perturbation checks that the historical prefix is unchanged, and stage-by-stage comparisons of Q/K/V, the attention result, the merged heads, and the full output then localize which layer the difference appears in.

#### TODO 4: Concatenate each position's head features back in the original order

- First restore the [B,S,H,d] axis order, then merge H and d into D, so that each column of the output projection connects back to the corresponding head features.
- Head merging builds its expectation from independent head markers concatenated by head; checking it separately from the head-splitting test can expose two opposite errors canceling each other out. A pre-projection hook also checks the tensor actually fed into the subsequent computation.

<a id="gpu-experiment"></a>

## Step 5: Can attention replacement shorten the full Block call (optional)

The problem area has already checked the layout adaptation and the component outputs; this experiment further compares the SDPA automatic backend and the hand-written Triton attention on the same-weight Block. The measurement keeps the complete normalization, projection, RoPE, attention, residual, and MLP, and does not treat the local attention time as a component gain.

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

Use the [Triton environment of the operator optimization Quickstart](../topic_discussion/operator_optimization/quickstart.md#triton-environment); for the correctness scope and the existing terminal scope, see the [experiment asset table](../topic_discussion/operator_optimization/experiment_assets.md). Reading does not start the GPU, but importing the whole page still requires PyTorch, Triton, and the repository runtime.

Fixed batch 1, feature 256, MLP intermediate dimension 512, 4 heads, 64 dimensions per head, and FP16. All lengths reuse the same set of model weights and prefixes of the longest input and switch only the attention implementation; the absolute and relative tolerances are both 0.01, determined before the run and not adjusted according to the measurement results.

| Configuration / protocol | Default values and purpose | Modification rule |
| --- | --- | --- |
| mode, label, and path | plan only shows the plan; measure measures; read checks an existing record | measurement uses a unique label and a new path and refuses to overwrite |
| lengths and seed | 33/128/257, seed 42 | save separately after changes; do not combine with an old matrix into one round |
| repeat strategy | warm up 3 rounds, 10 calls per window, 6 rounds of AB/BA | the round count must be a positive even number; preparation and profiler do not enter timing |


```python
RUN_MODE = "plan"  # By default plan only shows the scheme; measure measures and saves, and read reads an existing JSON.
RUN_LABEL = "replace_with_unique_label"  # Change to a unique label before measuring; use only letters, digits, underscores, or hyphens.
RESULT_PATH = f"benchmarks/results/block_attention_{RUN_LABEL}.json"  # Path relative to the repository root; change to an existing file when reading.
LENGTHS = (33, 128, 257)  # Three default sequence lengths; the same model and prefixes of the same longest input; save separately after changes.
SEED = 42  # Fixed random seed for the model and inputs; save separately after changes.
WARMUP = 3  # Warm up 3 rounds per shape by default, excluded from timing.
ITERATIONS = 10  # Call the full Block 10 times per window by default; increasing it lengthens the measurement.
REPEATS = 6  # Default 6 rounds; must be a positive even number so that both orders appear equally often.

```

### 5.2 Execute and save the results

measure first rejects an existing file, then executes as in 5.1. For each length it first checks the output, the shared interface call, and the real CUDA entry point, then removes the observer and uses the same candidate component for alternating pairing; if the check fails, the exception is kept and no success record is saved.

Timing uses CUDA events around multiple full-Block calls and records the completion window on the device stream, which may include gaps where the device waits for the host to submit; it is not the pure attention kernel duration or the serving wall-clock latency. Input generation, compilation, numeric checks, H2D, and the profiler are all outside the window; this round does not measure the preparation cost. The memory record is the incremental peak of each path while both models and the test input are resident together, not the total memory required to deploy one model independently. Samples slower than the baseline are also saved.


```python
def benchmark_block_attention_path(lengths, seed, repeats, warmup, iterations):
    """Compare the full Block across lengths with one set of weights; the checks, the profiler, and the preparation are all outside timing."""
    if (not lengths or len(set(lengths)) != len(lengths)
            or any(type(v) is not int or v <= 0 for v in lengths)):
        raise ValueError("长度须为互异正整数")
    if any(type(v) is not int or v <= 0 for v in (repeats, warmup, iterations)) or repeats % 2:
        raise ValueError("预热、窗口次数须为正整数；轮数须为正偶数")
    if type(seed) is not int or not 0 <= seed < 2 ** 32:
        raise ValueError("种子须为[0,2**32)整数")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU不可用，未测量也不保存结果")
    if torch.profiler.ProfilerActivity.CUDA not in torch.profiler.supported_activities():
        raise RuntimeError("缺少CUDA profiler，无法核对当前形状的执行路径")
    torch.manual_seed(seed)
    reference, candidate, full_x, full_cos, full_sin = prepare_block_case(1, max(lengths), 256, 512, 4)
    weights = io.BytesIO()
    torch.save(reference.state_dict(), weights)
    weights_sha256 = hashlib.sha256(weights.getvalue()).hexdigest()
    models = {"torch_sdpa": reference, "triton": candidate}
    rows = []
    with torch.inference_mode():
        for seq in lengths:
            x = full_x[:, :seq].contiguous()
            cos, sin = full_cos[:seq], full_sin[:seq]
            original = x.clone()
            expected = reference(x, cos, sin)
            calls = []
            real_attention = globals()["triton_flash_attention"]

            def observed_attention(q, k, v, *, is_causal=False):
                """Confirm the target interface inputs for this shape, then hand them to the real shared implementation."""
                assert is_causal and all(t.is_contiguous() for t in (q, k, v))
                assert all(tuple(t.shape) == (1, 4, seq, 64) for t in (q, k, v))
                calls.append(tuple(q.shape))
                return real_attention(q, k, v, is_causal=is_causal)

            globals()["triton_flash_attention"] = observed_attention
            try:
                actual = candidate(x, cos, sin)
                assert len(calls) == 1, "候选未调用目标接口"
                torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)
                assert actual.shape == x.shape and actual.dtype == x.dtype and actual.device == x.device
                max_abs_error = (actual - expected).abs().max().item()
                with torch.profiler.profile(activities=[
                        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
                    candidate(x, cos, sin)
                    torch.cuda.synchronize()
                assert len(calls) == 2
                events = sorted({event.name for event in profile.events()
                                 if event.device_type == torch.autograd.DeviceType.CUDA})
                assert any("flash_attn_fwd_kernel" in event for event in events)
            finally:
                globals()["triton_flash_attention"] = real_attention
            # The observer and profiler are removed before pairing; timing consumes the same candidate and shared implementation.
            del actual, expected
            for _ in range(warmup):
                for model in models.values():
                    model(x, cos, sin)
            torch.cuda.synchronize()
            pairs = []
            for repeat in range(repeats):
                order = ("torch_sdpa", "triton") if repeat % 2 == 0 else ("triton", "torch_sdpa")
                pair = {"repeat": repeat + 1, "order": list(order)}
                for backend in order:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    allocated_before = torch.cuda.memory_allocated()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    for _ in range(iterations):
                        models[backend](x, cos, sin)
                    end.record()
                    end.synchronize()
                    pair[backend + "_ms"] = start.elapsed_time(end) / iterations
                    pair[backend + "_incremental_peak_bytes"] = max(
                        0, torch.cuda.max_memory_allocated() - allocated_before)
                assert all(math.isfinite(pair[name + "_ms"]) and pair[name + "_ms"] > 0 for name in models)
                pair["speedup"] = pair["torch_sdpa_ms"] / pair["triton_ms"]
                pairs.append(pair)
            torch.testing.assert_close(x, original, atol=0, rtol=0)
            rows.append({"sequence": seq, "correctness": "passed", "max_abs_error": max_abs_error,
                         "target_call_count": len(calls), "device_events": events,
                         "median_ms": {name: statistics.median(p[name + "_ms"] for p in pairs) for name in models},
                         "median_paired_speedup": statistics.median(p["speedup"] for p in pairs),
                         "pairs": pairs})
    return {
        "schema_version": "block-attention-paired/v1", "status": "measured",
        "evidence_scope": "same_weight_block_forward",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": torch.cuda.get_device_name(), "torch": torch.__version__,
        "torch_cuda": torch.version.cuda, "triton": version("triton"),
        "device_capability": list(torch.cuda.get_device_capability()),
        "shape": {"batch": 1, "dim": 256, "hidden_dim": 512, "heads": 4, "head_dim": 64},
        "dtype": "torch.float16", "causal": True, "autograd": "inference_mode",
        "weights_scope": "one_shared_state_across_lengths", "weights_sha256": weights_sha256,
        "input_scope": "prefixes_of_one_max_length_input",
        "seed": seed, "lengths": list(lengths), "atol": 1e-2, "rtol": 1e-2,
        "warmup": warmup, "iterations": iterations, "repeats": repeats,
        "timing": "cuda_event_window_per_full_block_call",
        "memory_scope": "incremental_peak_with_both_models_resident",
        "excludes": ["preparation", "compilation", "h2d", "profiling", "numeric_checks"],
        "rows": rows,
    }


def block_result_path(relative):
    """Reject absolute paths, parent-directory jumps, and save locations outside the root benchmarks/results."""
    path = Path(relative)
    root = resolve_project_root()
    if not (root / "03_Triton_Kernels").is_dir():
        raise RuntimeError("未定位到仓库，请按Quickstart注册运行时")
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("结果路径须为仓库内相对路径")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to((root / "benchmarks/results").resolve()) or resolved.suffix != ".json":
        raise ValueError("结果须为根benchmarks/results内的JSON文件")
    return resolved


if RUN_MODE not in {"plan", "read", "measure"}:
    raise ValueError("RUN_MODE仅支持plan、read、measure")
result_path = block_result_path(RESULT_PATH)
if RUN_MODE == "measure":
    if (RUN_LABEL == "replace_with_unique_label" or not RUN_LABEL
            or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in RUN_LABEL)):
        raise ValueError("测量前请填写唯一RUN_LABEL")
    if result_path.exists():
        raise FileExistsError(f"已有结果不可覆盖：{result_path}")
    measured = benchmark_block_attention_path(LENGTHS, SEED, REPEATS, WARMUP, ITERATIONS)
    measured.update(run_label=RUN_LABEL, source_notebook="03_Triton_Kernels/20_Triton_Llama3_Block_Project.ipynb")
    save_json_record_once(result_path, measured)
    print(f"已保存：{result_path}")
elif RUN_MODE == "plan":
    print({"status": "planned", "lengths": LENGTHS, "seed": SEED, "repeats": REPEATS,
           "warmup": WARMUP, "iterations": ITERATIONS, "result_path": str(result_path),
           "gpu_measurement_executed": False})
else:
    print(f"不测量，进入5.3读取：{result_path}")

```

### 5.3 Read and check the results

After running the import cell and the 5.1 configuration, you can run this cell directly to read the selected JSON independently; it does not require running 5.2 first or measuring again. The check uses the record's own lengths, round counts, order, and digests, and does not rewrite historical fields with the current configuration. Old terminal outputs do not contain the complete JSON of this protocol and cannot be read as records of the new format.


```python
def read_block_record(relative):
    """Read the record independently and check the matrix, the per-round order, and the digests against the record's own protocol."""
    path = Path(relative)
    root = resolve_project_root()
    if (path.is_absolute() or ".." in path.parts
            or not (root / "03_Triton_Kernels").is_dir()):
        raise ValueError("须使用有效仓库内相对路径")
    path = (root / path).resolve()
    if not path.is_relative_to((root / "benchmarks/results").resolve()) or path.suffix != ".json":
        raise ValueError("结果须位于根benchmarks/results")
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["schema_version"] == "block-attention-paired/v1" and record["status"] == "measured"
    assert record["source_notebook"] == "03_Triton_Kernels/20_Triton_Llama3_Block_Project.ipynb"
    assert record["run_label"] and record["evidence_scope"] == "same_weight_block_forward"
    assert record["shape"] == {"batch": 1, "dim": 256, "hidden_dim": 512, "heads": 4, "head_dim": 64}
    assert record["dtype"] == "torch.float16" and record["causal"] is True
    assert record["autograd"] == "inference_mode"
    assert record["weights_scope"] == "one_shared_state_across_lengths"
    assert len(record["weights_sha256"]) == 64 and all(c in "0123456789abcdef" for c in record["weights_sha256"])
    assert record["input_scope"] == "prefixes_of_one_max_length_input"
    assert record["timing"] == "cuda_event_window_per_full_block_call"
    assert record["memory_scope"] == "incremental_peak_with_both_models_resident"
    assert record["excludes"] == ["preparation", "compilation", "h2d", "profiling", "numeric_checks"]
    assert (record["atol"], record["rtol"]) == (1e-2, 1e-2)
    assert type(record["seed"]) is int and 0 <= record["seed"] < 2 ** 32
    assert all(record[key] for key in ("device", "torch", "torch_cuda", "triton"))
    datetime.fromisoformat(record["created_at_utc"])
    for key in ("warmup", "iterations", "repeats"):
        assert type(record[key]) is int and record[key] > 0
    assert record["repeats"] % 2 == 0
    lengths = record["lengths"]
    assert lengths and all(type(v) is int and v > 0 for v in lengths) and len(set(lengths)) == len(lengths)
    assert [row["sequence"] for row in record["rows"]] == lengths
    for row in record["rows"]:
        assert row["correctness"] == "passed" and row["target_call_count"] == 2
        assert math.isfinite(row["max_abs_error"]) and row["max_abs_error"] >= 0
        assert any("flash_attn_fwd_kernel" in event for event in row["device_events"])
        pairs = row["pairs"]
        assert len(pairs) == record["repeats"]
        for index, pair in enumerate(pairs):
            assert pair["repeat"] == index + 1
            expected_order = ["torch_sdpa", "triton"] if index % 2 == 0 else ["triton", "torch_sdpa"]
            assert pair["order"] == expected_order
            for name in ("torch_sdpa", "triton"):
                value = pair[name + "_ms"]
                assert type(value) in (int, float) and math.isfinite(value) and value > 0
                peak = pair[name + "_incremental_peak_bytes"]
                assert type(peak) is int and peak >= 0
            assert math.isclose(pair["speedup"], pair["torch_sdpa_ms"] / pair["triton_ms"], rel_tol=1e-12)
        for name in ("torch_sdpa", "triton"):
            assert math.isclose(row["median_ms"][name], statistics.median(p[name + "_ms"] for p in pairs), rel_tol=1e-12)
        assert math.isclose(row["median_paired_speedup"], statistics.median(p["speedup"] for p in pairs), rel_tol=1e-12)
    print(json.dumps({"status": "record_checked", "run_label": record["run_label"],
                     "device": record["device"], "torch": record["torch"], "triton": record["triton"],
                     "shape": record["shape"], "dtype": record["dtype"],
                     "warmup": record["warmup"], "iterations": record["iterations"], "repeats": record["repeats"],
                     "rows": [{"sequence": r["sequence"], "median_ms": r["median_ms"],
                               "median_paired_speedup": r["median_paired_speedup"],
                               "median_incremental_peak_bytes": {name: statistics.median(
                                   p[name + "_incremental_peak_bytes"] for p in r["pairs"])
                                   for name in ("torch_sdpa", "triton")}} for r in record["rows"]]},
                     ensure_ascii=False, indent=2))
    return record


if RUN_MODE in {"read", "measure"}:
    checked_record = read_block_record(RESULT_PATH)
elif RUN_MODE == "plan":
    print("plan未生成实测记录；有JSON后可直接以read模式运行5.3，无需执行5.2。")
else:
    raise ValueError("RUN_MODE仅支持plan、read、measure")

```

### 5.4 Interpret the results and applicable conditions

What is currently complete is the pre-experiment preparation for the new protocol; there is no measured JSON for this version yet, so no speedup is registered. The previous three-length terminal microbenchmark is kept in the experiment asset table; it recreates the model per length, which differs from the new protocol of this section that fixes the weights across lengths.

After reading, first look at the ratio of each round and its median: an SDPA/Triton value greater than 1 means the candidate is faster in the current full-Block window, and a value less than 1 means it is slower; then combine the length and the incremental peak to judge the applicable conditions. If the tolerance or the target path does not pass, do not proceed to the performance adoption decision; the local component gain still needs to be re-measured in the full model and the actual workload.

## Related Reading

Continue by checking the framework interface, the gradient conventions, and the specific options of the reference attention.

- [19 PyTorch Operator Integration](./19_Triton_PyTorch_Op_Integration.md): registration, gradients, and compilation compatibility.
- [PyTorch 2.11: SDPA interface](https://docs.pytorch.org/docs/2.11/generated/torch.nn.functional.scaled_dot_product_attention.html): check the causal option, the input layout, and the optional implementations, and avoid treating the interface name as a fixed backend.
