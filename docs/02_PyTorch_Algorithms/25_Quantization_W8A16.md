# 25. Quantization W8A16 | W8A16 量化
**Difficulty:** Medium | **Environment:** [CPU-first, GPU optional](#runtime-environment) | **Tags:** `quantization compression`, `W8A16`, `granularity` | **Audience:** readers who understand linear layers and numerical precision

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/25_Quantization_W8A16.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

After the same set of weights is changed to INT8, why can it not be substituted directly into the original matrix multiplication? Quantization does not only change the data type: the system must also store a scale, store a zero point when necessary, and specify whether these parameters are shared by the whole tensor, each output channel, or each group. Different granularities simultaneously change the restoration error, metadata, and the read pattern of the compute kernel.

This section uses the W8A16 linear layer as an example: it first establishes symmetric and asymmetric quantized representations, then compares per-tensor, per-channel, and per-group granularity, and finally determines how low-bit storage translates into compute gains. Here, W8 means the weights are stored in 8 bits, and A16 means the activations use a 16-bit format; this name describes the representation convention and is not automatically equivalent to pure integer execution.

**Keywords:** `W8A16`, `scale`, `zero point`, `granularity`, `dequantization`

---

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises and framework check:** Uses [`BASE-CPU`](../guide.md#base-cpu), runs [Step 4](#mechanism-practice), and then continues with the [framework consistency check](#framework-check).
- **Real GPU measurement:** Uses `Q-CUDA-MECHANISM`; for the experiment environment, run configuration, and fixed workload, see [Step 5](#gpu-experiment).

---
## Prerequisite Reading

First understand floating-point data types and integer mapping, and then observe how the weight representation, granularity, and execution path change the cost.

- [Part 01 · 01 Data Types and Precision](../01_Hardware_Math_and_Systems/01_Data_Types_and_Precision.md)
- [Part 01 · 21 Quantization Theory](../01_Hardware_Math_and_Systems/21_Quantization_Theory_and_INT4_INT8.md)

---

## Step 1: How integer codes, scales, and zero points represent weights

Quantized state contains at least an integer code and a scale; asymmetric quantization also needs a zero point to indicate which integer code the real number zero falls on. Let $x_i$ be a floating-point value, $q_i$ an integer code, $s>0$ a scale, $z$ a zero point, and $[q_{\min},q_{\max}]$ the integer code range. Symmetric quantization commonly takes $z=0$:

$$
s=\frac{\max_i|x_i|}{q_{\max}},\qquad
q_i=\operatorname{clip}\left(\operatorname{round}\frac{x_i}{s},q_{\min},q_{\max}\right),\qquad
\hat{x}_i=sq_i.
$$

Asymmetric quantization uses a range that includes real zero: $x_{\min}=\min(0,\min_i x_i)$, $x_{\max}=\max(0,\max_i x_i)$, and then computes $s$ and $z$. If only the endpoints of all-positive or all-negative data are used, clipping the zero point may saturate values at the ends; for all-zero input, a positive lower bound protects the scale. The relation for restoring the approximate value $\hat{x}_i$ is:

$$
s=\frac{x_{\max}-x_{\min}}{q_{\max}-q_{\min}},\quad
z=\operatorname{clip}\left(\operatorname{round}\left(q_{\min}-\frac{x_{\min}}s\right),q_{\min},q_{\max}\right),
$$

$$
q_i=\operatorname{clip}\left(\operatorname{round}\frac{x_i}{s}+z,q_{\min},q_{\max}\right),\qquad
\hat{x}_i=s(q_i-z).
$$

| Representation | Applicable condition | Advantage | Cost |
|:---|:---|:---|:---|
| Symmetric quantization | Distribution roughly centered on zero | Simpler mapping and compute kernel | A shifted distribution may waste code points |
| Asymmetric quantization | Distribution has an obvious offset | Covers the observed range more fully | Requires storing and handling the zero point |
| W8A16 | Weights 8-bit, activations 16-bit | Reduces weight storage and read cost | Does not guarantee the matrix multiply uses a pure integer kernel |

![W8A16 quantization pipeline diagram](../public/02_PyTorch_Algorithms/25_quantization_pipeline_cn.svg)

## Step 2: How quantization granularity changes error and metadata

Granularity determines how many weights share one set of quantization parameters. The larger the sharing range, the fewer scales there are, but outliers more easily compress the effective code points of other values; the smaller the range, the lower the local error is usually, but it increases the cost of scales, zero points, and kernel indexing. When comparing granularities, the quantized values, scales, zero points, and tail groups must all enter the byte ledger. This problem distinguishes the theoretical minimum metadata from the actually stored tensors: a symmetric representation does not mathematically need a zero point, but the teaching state still stores a zero-point tensor, so the actual bytes must not be undercounted; the temporary floating-point weights produced by restoration are also not persistent state.

| Granularity | Parameter sharing range | Number of scales | Typical trade-off |
|---|---|---:|---|
| Per-tensor | The entire weight tensor | 1 | Least metadata, easily affected by global outliers |
| Per-channel | Each output channel | `out_features` | Commonly used by Linear, with a more balanced error and implementation complexity |
| Per-group | A fixed-length group within each output channel | `out_features × ceil(in_features / group_size)` | Lower local error, with more metadata and compute-kernel constraints |

## Step 3: Where dequantization happens, and why it affects real performance

Weight-only quantization describes "weights are stored in low bits", not "the entire linear layer uses integer arithmetic". Dequantization can happen before the operator call, or be fused with the matrix multiply; the location determines whether intermediate weights land in memory and whether the low-bit representation can translate into real memory-access and latency gains.

| Execution path | Dequantization location | What it can prove | What cannot be inferred directly |
|---|---|---|---|
| eager dequantization | Explicitly restore floating-point weights before the general matrix multiply | Representation, error, and state ledger | Quantized compute-kernel speedup |
| fused dequant + matmul | Restore when the compute kernel reads low-bit weights | Fewer intermediate weights and memory accesses | End-to-end serving gain |
| integer / low-precision compute kernel | The target compute unit directly consumes the supported format | Real low-precision execution | Gains for other shapes, hardware, and workloads |

![W8A16 dequantization and compute paths](../public/02_PyTorch_Algorithms/25_dequantization_paths_cn.svg)

<a id="mechanism-practice"></a>

## Step 4: Implement quantization parameters, granularity state, and the W8A16 forward pass

The problem area uses a two-dimensional weight and a teaching Linear to reproduce the W8A16 representation chain. The skeleton already provides the granularity loop, state saving, general dequantization, and the granularity comparison summary; you need to complete the symmetric and asymmetric quantization parameters, the tail-group count, and the explicit dequantization forward pass separately. After completion, `compare_granularity_tradeoffs` converts the three granularities into an error and byte ledger under the same convention.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Compute symmetric quantization parameters<br>`calculate_qparams` | Generate a symmetric scale and zero point from the absolute maximum | The scale is finite and positive, and `zero_point=0` | Positive and negative ranges and an all-zero tensor |
| TODO 2: Compute asymmetric quantization parameters<br>`calculate_qparams` | Generate an asymmetric scale and zero point from the minimum and maximum | First include real zero in the range, then compute a positive scale and a valid zero point | All-positive / all-negative, constant, and mixed ranges |
| TODO 3: Partition quantization tail groups<br>`quantize_weight` | Compute the number of groups along the last dimension | Round up and do not drop a tail shorter than one group | State shapes of the three granularities and tail-group restoration |
| TODO 4: Restore weights and execute the forward pass<br>`W8A16Linear.forward` | Restore weights with the same data type as the input and execute the linear forward pass | Do not modify the persistent INT8 state, and keep the bias consistent with the input type | FP32/FP16 shapes, data types, and explicit reference results |


```python
from math import isfinite
import torch
import torch.nn as nn
import torch.nn.functional as F
```


```python
def calculate_qparams(
    values: torch.Tensor, *, symmetric: bool, eps: float = 1e-8
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Return the scale, zero point, qmin, and qmax."""
    if values.numel() == 0 or not values.is_floating_point():
        raise ValueError("values must be a non-empty floating tensor")
    if not isfinite(eps) or eps <= 0 or not bool(torch.isfinite(values).all()):
        raise ValueError('eps 必须为有限正数，量化输入必须有限')
    qmin, qmax = (-127, 127) if symmetric else (-128, 127)
    if symmetric:
        # TODO 1 (symmetric quantization parameters): use absmax to cover the positive and negative range and keep the zero point at zero.
        # Note: an all-zero Tensor must also get a positive scale, and the statistics process must not retain the computation graph.
        # absmax = ???      # Absolute maximum of the floating-point weights.
        # scale = ???       # Finite and positive scale.
        # zero_point = ???  # Zero-valued Tensor on the same device as the scale.
        raise NotImplementedError("TODO 1: calculate symmetric qparams")
    # TODO 2 (asymmetric quantization parameters): use min/max to cover the integer interval and clip the zero point to a valid code value.
    # Note: a constant Tensor must not produce a zero scale.
    # minimum = ???     # Minimum after including 0 in the range.
    # maximum = ???     # Maximum after including 0 in the range.
    # scale = ???       # Positive scale covering the full integer interval.
    # zero_point = ???  # Integer zero point clipped to [qmin, qmax].
    raise NotImplementedError("TODO 2: calculate asymmetric qparams")


def _quantize_chunk(chunk: torch.Tensor, *, symmetric: bool):
    """Generate integer codes and the parameters required for restoration based on the local range."""
    scale, zero_point, qmin, qmax = calculate_qparams(chunk, symmetric=symmetric)
    quantized = torch.clamp(torch.round(chunk / scale + zero_point), qmin, qmax).to(torch.int8)
    return quantized, scale, zero_point


def quantize_weight(
    weight: torch.Tensor, *, granularity: str = "per_channel",
    group_size: int | None = None, symmetric: bool = True,
) -> dict[str, torch.Tensor | str | int]:
    """Build per-tensor, per-channel, or per-group weight quantization state along the last dimension."""
    if weight.ndim != 2 or weight.numel() == 0 or not weight.is_floating_point() or not bool(torch.isfinite(weight).all()):
        raise ValueError("weight must be a 2D floating tensor")
    if granularity not in {"per_tensor", "per_channel", "per_group"}:
        raise ValueError("unsupported granularity")

    out_features, in_features = weight.shape
    if granularity == "per_tensor":
        quantized, scale, zero_point = _quantize_chunk(weight, symmetric=symmetric)
        return {
            "quantized": quantized,
            "scale": scale.reshape(1, 1),
            "zero_point": zero_point.reshape(1, 1),
            "granularity": granularity,
            "group_size": in_features * out_features,
        }

    effective_group_size = in_features if granularity == "per_channel" else group_size
    if type(effective_group_size) is not int or effective_group_size <= 0:
        raise ValueError("per_group quantization requires a positive group_size")
    # TODO 3 (granularity partition): compute the number of groups needed along the last dimension; a tail shorter than one group must also occupy one group.
    # n_groups = ???  # Number of groups after rounding in_features up.
    raise NotImplementedError("TODO 3: count groups without dropping the tail")
    quantized = torch.empty_like(weight, dtype=torch.int8)
    scales = torch.empty((out_features, n_groups), dtype=torch.float32, device=weight.device)
    zero_points = torch.empty((out_features, n_groups), dtype=torch.float32, device=weight.device)
    for row in range(out_features):
        for group in range(n_groups):
            start = group * effective_group_size
            end = min(start + effective_group_size, in_features)
            q, scale, zero_point = _quantize_chunk(weight[row, start:end], symmetric=symmetric)
            quantized[row, start:end] = q
            scales[row, group] = scale
            zero_points[row, group] = zero_point
    return {
        "quantized": quantized,
        "scale": scales,
        "zero_point": zero_points,
        "granularity": granularity,
        "group_size": effective_group_size,
    }


def dequantize_weight(state: dict[str, torch.Tensor | str | int], dtype: torch.dtype) -> torch.Tensor:
    """Restore approximate floating-point weights according to the granularity in the state."""
    quantized = state["quantized"]
    scale = state["scale"]
    zero_point = state["zero_point"]
    granularity = state["granularity"]
    if granularity == "per_tensor":
        return ((quantized.float() - zero_point) * scale).to(dtype)

    group_size = int(state["group_size"])
    restored = torch.empty_like(quantized, dtype=torch.float32)
    for row in range(quantized.shape[0]):
        for group in range(scale.shape[1]):
            start = group * group_size
            end = min(start + group_size, quantized.shape[1])
            restored[row, start:end] = (quantized[row, start:end].float() - zero_point[row, group]) * scale[row, group]
    return restored.to(dtype)


def compare_granularity_tradeoffs(
    weight: torch.Tensor, inputs: torch.Tensor, *, group_sizes: tuple[int, ...] = (32, 64, 128),
    symmetric: bool = True,
) -> list[dict[str, float | int | str]]:
    """Summarize the granularity's qparams, state bytes, and restoration error on the same weights and inputs."""
    if inputs.shape[-1] != weight.shape[1]:
        raise ValueError("inputs last dimension must match weight in_features")
    specs = [("per_tensor", None), ("per_channel", None)]
    specs.extend(("per_group", size) for size in group_sizes)
    reference_output = F.linear(inputs, weight)
    rows = []
    for granularity, group_size in specs:
        state = quantize_weight(
            weight, granularity=granularity, group_size=group_size, symmetric=symmetric
        )
        restored = dequantize_weight(state, weight.dtype)
        candidate_output = F.linear(inputs, restored)
        scale = state["scale"]
        zero_point = state["zero_point"]
        quantized = state["quantized"]
        qparam_count = scale.numel() + (0 if symmetric else zero_point.numel())
        qparam_bytes = scale.numel() * scale.element_size()
        if not symmetric:
            qparam_bytes += zero_point.numel() * zero_point.element_size()
        stored_qparam_bytes = scale.numel() * scale.element_size() + zero_point.numel() * zero_point.element_size()
        delta = candidate_output.float() - reference_output.float()
        rows.append({
            "granularity": granularity,
            "group_size": int(state["group_size"]),
            "qparam_count": int(qparam_count),
            "qparam_bytes": int(qparam_bytes),
            "quantized_weight_bytes": int(quantized.numel() * quantized.element_size()),
            "minimum_state_bytes": int(quantized.numel() * quantized.element_size() + qparam_bytes),
            "stored_qparam_bytes": int(stored_qparam_bytes),
            "total_state_bytes": int(quantized.numel() * quantized.element_size() + stored_qparam_bytes),
            "weight_mse": float((restored.float() - weight.float()).square().mean()),
            "output_mse": float(delta.square().mean()),
            "output_cosine": float(F.cosine_similarity(
                candidate_output.float().flatten(), reference_output.float().flatten(), dim=0
            )),
        })
    return rows


class W8A16Linear(nn.Module):
    """Store INT8 weights and per-channel quantization parameters, and execute the teaching forward pass with high-precision activations."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_int8", torch.zeros((out_features, in_features), dtype=torch.int8))
        self.register_buffer("scale", torch.ones((out_features, 1), dtype=torch.float32))
        self.register_buffer("zero_point", torch.zeros((out_features, 1), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def from_float(self, linear_layer: nn.Linear):
        """Convert a floating-point Linear into symmetric per-channel W8A16 state."""
        if linear_layer.weight.shape != self.weight_int8.shape:
            raise ValueError("linear layer shape does not match")
        state = quantize_weight(linear_layer.weight.detach(), granularity="per_channel", symmetric=True)
        with torch.no_grad():
            self.weight_int8.copy_(state["quantized"])
            self.scale.copy_(state["scale"])
            self.zero_point.copy_(state["zero_point"])
            if linear_layer.bias is not None:
                self.bias.copy_(linear_layer.bias)
            else:
                self.bias.zero_()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Explicitly dequantize the weights, then execute the high-precision activation path."""
        state = {"quantized": self.weight_int8, "scale": self.scale,
                 "zero_point": self.zero_point, "granularity": "per_channel",
                 "group_size": self.in_features}
        # TODO 4 (dequantization forward pass): restore weights with the same data type as the input, then perform the linear computation.
        # Note: the bias must also be converted to the input data type; do not modify the persistent INT8 state.
        # weight = ???  # Restored weights matching the input data type.
        # output = ???  # Linear layer output using the restored weights and a bias of the same data type.
        raise NotImplementedError("TODO 4: dequantize weights and run linear")

```

## Test

The tests respectively verify quantization parameters, granularity state, tail groups, and the W8A16 forward contract; each mechanism TODO has an independent test entry.

```python
# Mechanism tests: quantization parameters, granularity state, tail groups, and the W8A16 dequantization forward pass.
def test_symmetric_qparams_contract():
    """TODO 1: Symmetric quantization keeps the zero point at zero and handles an all-zero range."""
    symmetric = calculate_qparams(torch.tensor([-2.0, 1.0]), symmetric=True)
    assert symmetric[1].item() == 0
    assert symmetric[2:] == (-127, 127)
    assert torch.isfinite(calculate_qparams(torch.zeros(4), symmetric=True)[0])


def test_asymmetric_qparams_contract():
    """TODO 2: Asymmetric quantization covers the offset range and handles a constant Tensor."""
    asymmetric = calculate_qparams(torch.tensor([1.0, 3.0]), symmetric=False)
    constant = calculate_qparams(torch.ones(4), symmetric=False)
    assert asymmetric[1].item() != 0
    assert asymmetric[2:] == (-128, 127)
    assert constant[0].item() > 0 and torch.isfinite(constant[0])


def test_granularity_state_shapes():
    """TODO 3: The three granularities produce different numbers of quantization parameters while preserving the weight shape."""
    weight = torch.tensor([[1.0, -2.0, 3.0, -4.0, 5.0], [0.5, 0.25, -0.75, 1.5, -2.0]])
    tensor_state = quantize_weight(weight, granularity="per_tensor")
    channel_state = quantize_weight(weight, granularity="per_channel")
    group_state = quantize_weight(weight, granularity="per_group", group_size=2)
    assert tensor_state["scale"].shape == (1, 1)
    assert channel_state["scale"].shape == (2, 1)
    assert group_state["scale"].shape == (2, 3)
    assert group_state["quantized"].shape == weight.shape


def test_tail_group_and_dequantization():
    """A non-divisible tail group is not lost, and the restored result remains finite."""
    weight = torch.arange(10, dtype=torch.float32).reshape(2, 5) - 4
    state = quantize_weight(weight, granularity="per_group", group_size=3, symmetric=False)
    restored = dequantize_weight(state, torch.float32)
    assert state["scale"].shape == (2, 2)
    assert restored.shape == weight.shape
    assert torch.isfinite(restored).all()


def test_granularity_tradeoff_matrix():
    """The granularity matrix reports the minimum qparam bytes, total state bytes, and error together."""
    weight = torch.tensor([[0.1, 0.2, 5.0, 6.0], [-0.2, -0.1, -4.0, -5.0]])
    inputs = torch.tensor([[1.0, -1.0, 0.5, -0.5]])
    rows = compare_granularity_tradeoffs(weight, inputs, group_sizes=(2,))
    assert [row["qparam_count"] for row in rows] == [1, 2, 4]
    assert rows[0]["qparam_bytes"] < rows[1]["qparam_bytes"] < rows[2]["qparam_bytes"]
    assert all(torch.isfinite(torch.tensor(row["weight_mse"])) for row in rows)
    assert all(row["total_state_bytes"] >= row["quantized_weight_bytes"] for row in rows)
    assert all(-1.0 <= row["output_cosine"] <= 1.0 for row in rows)


def test_w8a16_linear_contract():
    """TODO 4: The teaching forward pass matches the explicit per-channel dequantization reference result."""
    torch.manual_seed(42)
    fp_linear = nn.Linear(8, 4)
    quantized = W8A16Linear(8, 4).from_float(fp_linear)
    x = torch.randn(2, 8)
    state = {"quantized": quantized.weight_int8, "scale": quantized.scale,
             "zero_point": quantized.zero_point, "granularity": "per_channel", "group_size": 8}
    reference = F.linear(x, dequantize_weight(state, x.dtype), quantized.bias)
    assert torch.allclose(quantized(x), reference, atol=1e-6)
    assert quantized.weight_int8.dtype == torch.int8


def test_fp16_activation_contract():
    """The A16 path keeps activations and outputs in FP16."""
    layer = W8A16Linear(8, 4).from_float(nn.Linear(8, 4))
    output = layer(torch.randn(2, 8, dtype=torch.float16))
    assert output.dtype == torch.float16 and output.shape == (2, 4)


def test_asymmetric_range_and_constant_reconstruction():
    """The range includes zero; one-sided distributions and constants must not saturate after zero-point clipping."""
    for values in (torch.tensor([[1.0, 3.0]]), torch.tensor([[-3.0, -1.0]]),
                   torch.ones(1, 4), -torch.ones(1, 4), torch.zeros(1, 4)):
        state = quantize_weight(values, granularity='per_tensor', symmetric=False)
        restored = dequantize_weight(state, torch.float32)
        assert torch.allclose(restored, values, atol=float(state['scale'].item()) / 2 + 1e-6, rtol=0)


def test_actual_state_bytes_and_bias_reset():
    """The actual state includes an allocated zero point, and repeated conversion must not leave the previous layer's bias behind."""
    weight = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    rows = compare_granularity_tradeoffs(weight, torch.ones(1, 4), group_sizes=(2,))
    for row in rows:
        assert row['total_state_bytes'] == row['quantized_weight_bytes'] + row['stored_qparam_bytes']
        assert row['stored_qparam_bytes'] == 2 * row['qparam_bytes']
        assert row['total_state_bytes'] > row['minimum_state_bytes']
    source = nn.Linear(4, 2)
    with torch.no_grad():
        source.bias.fill_(3)
    layer = W8A16Linear(4, 2).from_float(source)
    layer.from_float(nn.Linear(4, 2, bias=False))
    assert torch.count_nonzero(layer.bias) == 0


def test_invalid_quantization_inputs():
    """Non-finite inputs, an invalid scale lower bound, and a non-integer group must fail explicitly."""
    calls = [lambda: calculate_qparams(torch.tensor([float('nan')]), symmetric=False),
             lambda: calculate_qparams(torch.ones(2), symmetric=True, eps=0),
             lambda: quantize_weight(torch.empty(0, 3)),
             lambda: quantize_weight(torch.ones(2, 3), granularity='per_group', group_size=1.5)]
    for call in calls:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError('应拒绝非法量化输入')


for test in (
    test_symmetric_qparams_contract,
    test_asymmetric_qparams_contract,
    test_granularity_state_shapes,
    test_tail_group_and_dequantization,
    test_granularity_tradeoff_matrix,
    test_w8a16_linear_contract,
    test_fp16_activation_contract,
    test_asymmetric_range_and_constant_reconstruction,
    test_actual_state_bytes_and_bias_reset,
    test_invalid_quantization_inputs,
):
    test()
print("✅ W8A16 机制测试通过：qparams、粒度、尾组与反量化前向均已验证。")

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code yourself and get the tests passing first.<br>
> If you run into difficulties, scroll down to view the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
def calculate_qparams(
    values: torch.Tensor, *, symmetric: bool, eps: float = 1e-8
) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Return the scale, zero point, qmin, and qmax."""
    if values.numel() == 0 or not values.is_floating_point():
        raise ValueError("values must be a non-empty floating tensor")
    if not isfinite(eps) or eps <= 0 or not bool(torch.isfinite(values).all()):
        raise ValueError('eps 必须为有限正数，量化输入必须有限')
    qmin, qmax = (-127, 127) if symmetric else (-128, 127)
    # TODO 1 (symmetric quantization parameters): use absmax to cover the positive and negative range and keep the zero point at zero.
    # Note: an all-zero Tensor must also get a positive scale, and the statistics process must not retain the computation graph.
    # absmax = ???      # Absolute maximum of the floating-point weights.
    # scale = ???       # Finite and positive scale.
    # zero_point = ???  # Zero-valued Tensor on the same device as the scale.
    if symmetric:
        absmax = values.detach().float().abs().max().clamp_min(eps)
        scale = absmax / qmax
        zero_point = torch.zeros_like(scale)
        return scale, zero_point, qmin, qmax
    # TODO 2 (asymmetric quantization parameters): use min/max to cover the integer interval and clip the zero point to a valid code value.
    # Note: a constant Tensor must not produce a zero scale.
    # minimum = ???     # Minimum after including 0 in the range.
    # maximum = ???     # Maximum after including 0 in the range.
    # scale = ???       # Positive scale covering the full integer interval.
    # zero_point = ???  # Integer zero point clipped to [qmin, qmax].
    zero = values.new_zeros((), dtype=torch.float32)
    minimum = torch.minimum(values.detach().float().min(), zero)
    maximum = torch.maximum(values.detach().float().max(), zero)
    scale = ((maximum - minimum) / (qmax - qmin)).clamp_min(eps)
    zero_point = torch.clamp(torch.round(qmin - minimum / scale), qmin, qmax)
    return scale, zero_point, qmin, qmax


def _quantize_chunk(chunk: torch.Tensor, *, symmetric: bool):
    """Generate integer codes and the parameters required for restoration based on the local range."""
    scale, zero_point, qmin, qmax = calculate_qparams(chunk, symmetric=symmetric)
    quantized = torch.clamp(torch.round(chunk / scale + zero_point), qmin, qmax).to(torch.int8)
    return quantized, scale, zero_point


def quantize_weight(
    weight: torch.Tensor, *, granularity: str = "per_channel",
    group_size: int | None = None, symmetric: bool = True,
) -> dict[str, torch.Tensor | str | int]:
    """Build per-tensor, per-channel, or per-group weight quantization state along the last dimension."""
    if weight.ndim != 2 or weight.numel() == 0 or not weight.is_floating_point() or not bool(torch.isfinite(weight).all()):
        raise ValueError("weight must be a 2D floating tensor")
    if granularity not in {"per_tensor", "per_channel", "per_group"}:
        raise ValueError("unsupported granularity")

    out_features, in_features = weight.shape
    if granularity == "per_tensor":
        quantized, scale, zero_point = _quantize_chunk(weight, symmetric=symmetric)
        return {
            "quantized": quantized,
            "scale": scale.reshape(1, 1),
            "zero_point": zero_point.reshape(1, 1),
            "granularity": granularity,
            "group_size": in_features * out_features,
        }

    effective_group_size = in_features if granularity == "per_channel" else group_size
    if type(effective_group_size) is not int or effective_group_size <= 0:
        raise ValueError("per_group quantization requires a positive group_size")
    # TODO 3 (granularity partition): compute the number of groups needed along the last dimension; a tail shorter than one group must also occupy one group.
    # n_groups = ???  # Number of groups after rounding in_features up.
    n_groups = (in_features + effective_group_size - 1) // effective_group_size
    quantized = torch.empty_like(weight, dtype=torch.int8)
    scales = torch.empty((out_features, n_groups), dtype=torch.float32, device=weight.device)
    zero_points = torch.empty((out_features, n_groups), dtype=torch.float32, device=weight.device)
    for row in range(out_features):
        for group in range(n_groups):
            start = group * effective_group_size
            end = min(start + effective_group_size, in_features)
            q, scale, zero_point = _quantize_chunk(weight[row, start:end], symmetric=symmetric)
            quantized[row, start:end] = q
            scales[row, group] = scale
            zero_points[row, group] = zero_point
    return {
        "quantized": quantized,
        "scale": scales,
        "zero_point": zero_points,
        "granularity": granularity,
        "group_size": effective_group_size,
    }


def dequantize_weight(state: dict[str, torch.Tensor | str | int], dtype: torch.dtype) -> torch.Tensor:
    """Restore approximate floating-point weights according to the granularity in the state."""
    quantized = state["quantized"]
    scale = state["scale"]
    zero_point = state["zero_point"]
    granularity = state["granularity"]
    if granularity == "per_tensor":
        return ((quantized.float() - zero_point) * scale).to(dtype)

    group_size = int(state["group_size"])
    restored = torch.empty_like(quantized, dtype=torch.float32)
    for row in range(quantized.shape[0]):
        for group in range(scale.shape[1]):
            start = group * group_size
            end = min(start + group_size, quantized.shape[1])
            restored[row, start:end] = (quantized[row, start:end].float() - zero_point[row, group]) * scale[row, group]
    return restored.to(dtype)


def compare_granularity_tradeoffs(
    weight: torch.Tensor, inputs: torch.Tensor, *, group_sizes: tuple[int, ...] = (32, 64, 128),
    symmetric: bool = True,
) -> list[dict[str, float | int | str]]:
    """Summarize the granularity's qparams, state bytes, and restoration error on the same weights and inputs."""
    if inputs.shape[-1] != weight.shape[1]:
        raise ValueError("inputs last dimension must match weight in_features")
    specs = [("per_tensor", None), ("per_channel", None)]
    specs.extend(("per_group", size) for size in group_sizes)
    reference_output = F.linear(inputs, weight)
    rows = []
    for granularity, group_size in specs:
        state = quantize_weight(
            weight, granularity=granularity, group_size=group_size, symmetric=symmetric
        )
        restored = dequantize_weight(state, weight.dtype)
        candidate_output = F.linear(inputs, restored)
        scale = state["scale"]
        zero_point = state["zero_point"]
        quantized = state["quantized"]
        qparam_count = scale.numel() + (0 if symmetric else zero_point.numel())
        qparam_bytes = scale.numel() * scale.element_size()
        if not symmetric:
            qparam_bytes += zero_point.numel() * zero_point.element_size()
        stored_qparam_bytes = scale.numel() * scale.element_size() + zero_point.numel() * zero_point.element_size()
        delta = candidate_output.float() - reference_output.float()
        rows.append({
            "granularity": granularity,
            "group_size": int(state["group_size"]),
            "qparam_count": int(qparam_count),
            "qparam_bytes": int(qparam_bytes),
            "quantized_weight_bytes": int(quantized.numel() * quantized.element_size()),
            "minimum_state_bytes": int(quantized.numel() * quantized.element_size() + qparam_bytes),
            "stored_qparam_bytes": int(stored_qparam_bytes),
            "total_state_bytes": int(quantized.numel() * quantized.element_size() + stored_qparam_bytes),
            "weight_mse": float((restored.float() - weight.float()).square().mean()),
            "output_mse": float(delta.square().mean()),
            "output_cosine": float(F.cosine_similarity(
                candidate_output.float().flatten(), reference_output.float().flatten(), dim=0
            )),
        })
    return rows


class W8A16Linear(nn.Module):
    """Store INT8 weights and per-channel quantization parameters, and execute the teaching forward pass with high-precision activations."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_int8", torch.zeros((out_features, in_features), dtype=torch.int8))
        self.register_buffer("scale", torch.ones((out_features, 1), dtype=torch.float32))
        self.register_buffer("zero_point", torch.zeros((out_features, 1), dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(out_features))

    def from_float(self, linear_layer: nn.Linear):
        """Convert a floating-point Linear into symmetric per-channel W8A16 state."""
        if linear_layer.weight.shape != self.weight_int8.shape:
            raise ValueError("linear layer shape does not match")
        state = quantize_weight(linear_layer.weight.detach(), granularity="per_channel", symmetric=True)
        with torch.no_grad():
            self.weight_int8.copy_(state["quantized"])
            self.scale.copy_(state["scale"])
            self.zero_point.copy_(state["zero_point"])
            if linear_layer.bias is not None:
                self.bias.copy_(linear_layer.bias)
            else:
                self.bias.zero_()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Explicitly dequantize the weights, then execute the high-precision activation path."""
        # TODO 4 (dequantization forward pass): restore weights with the same data type as the input, then perform the linear computation.
        # Note: the bias must also be converted to the input data type; do not modify the persistent INT8 state.
        # weight = ???  # Restored weights matching the input data type.
        # output = ???  # Linear layer output using the restored weights and a bias of the same data type.
        state = {"quantized": self.weight_int8, "scale": self.scale,
                 "zero_point": self.zero_point, "granularity": "per_channel",
                 "group_size": self.in_features}
        weight = dequantize_weight(state, x.dtype)
        output = F.linear(x, weight, self.bias.to(x.dtype))
        return output

```

### Analysis

#### TODO 1: Compute symmetric quantization parameters

- The symmetric representation uses the absolute maximum to cover the positive and negative range and fixes `zero_point=0`; an all-zero range must still produce a positive scale.
- The answer uses `eps` to bound the range from below; the positive/negative input and all-zero input tests respectively prove that the mapping relation and the zero-range boundary hold.

#### TODO 2: Compute asymmetric quantization parameters

- First expand the observed range to include real zero, then compute the scale and a valid zero point; all-positive, all-negative, and constant inputs should also retain their endpoints.
- The answer first computes a positive scale, then rounds and clips the zero point; the restoration error tests for one-sided distributions and positive/negative constants prevent endpoint saturation.

#### TODO 3: Partition quantization tail groups

- The group count must round up the last dimension; otherwise weights shorter than one group would lose their quantization state.
- The answer uses ceiling division to generate the group count; the three-granularity and non-divisible tail-group tests check the state shapes, restoration shapes, and the difference between the theoretical minimum bytes and the actual tensor bytes.

#### TODO 4: Restore weights and execute the forward pass

- The teaching forward pass must make the restored weights and bias match the input data type while keeping the persistent INT8 state unchanged.
- The answer explicitly dequantizes and then performs the linear operation; the FP32, FP16, and explicit reference tests prove that the shapes, types, and numerical results agree.

<a id="framework-check"></a>

## Framework Consistency Check (Optional)

Use PyTorch's `MinMaxObserver` and the per-tensor fake-quantization operator to check the parameters and restoration results. Both sides use the same code-value range and scale lower bound, covering a symmetric mixed distribution as well as asymmetric all-positive, all-negative, constant, and all-zero inputs respectively; this checks the numerical mapping rather than the low-bit compute kernel.

| Item checked | Step 4 teaching implementation | Mature framework CPU path | Shared input and passing condition |
| --- | --- | --- | --- |
| Scale and zero point | `calculate_qparams` | `MinMaxObserver` | Same code-value range, scale lower bound, and input; parameters agree |
| Post-quantization restoration | `quantize_weight` and `dequantize_weight` | PyTorch per-tensor fake quantization | Same input; element-wise error within tolerance |
| Persistent state | Integer code, scale, and zero-point tensors | Corresponding Observer parameters | Code-value range is valid, and state shape and granularity agree |


```python
from torch.ao.quantization.observer import MinMaxObserver


def check_w8a16_framework_conformance():
    """Check this section's symmetric quantization mapping against PyTorch Observer and fake-quantization semantics."""
    values = torch.tensor([-3.0, -0.7, 0.0, 0.9, 2.4], dtype=torch.float32)
    local_scale, local_zero_point, qmin, qmax = calculate_qparams(values, symmetric=True)

    observer = MinMaxObserver(
        dtype=torch.qint8,
        qscheme=torch.per_tensor_symmetric,
        quant_min=-127,
        quant_max=127,
    )
    observer(values)
    framework_scale, framework_zero_point = observer.calculate_qparams()

    state = quantize_weight(values.reshape(1, -1), granularity="per_tensor", symmetric=True)
    local_restored = dequantize_weight(state, torch.float32).reshape(-1)
    framework_restored = torch.fake_quantize_per_tensor_affine(
        values, float(framework_scale.item()), int(framework_zero_point.item()), -127, 127
    )
    checks = {
        "scale_match": bool(torch.isclose(local_scale, framework_scale[0], atol=1e-7, rtol=1e-6)),
        "zero_point_match": int(local_zero_point.item()) == int(framework_zero_point.item()) == 0,
        "reconstruction_match": bool(torch.allclose(local_restored, framework_restored, atol=1e-7, rtol=1e-6)),
        "int8_state": state["quantized"].dtype == torch.int8,
        "code_range_valid": int(state["quantized"].min()) >= qmin and int(state["quantized"].max()) <= qmax,
        "qparam_shape_valid": tuple(state["scale"].shape) == (1, 1),
    }
    for name, sample in {
        'positive': torch.tensor([1.0, 3.0]),
        'negative': torch.tensor([-3.0, -1.0]),
        'positive_constant': torch.ones(4),
        'negative_constant': -torch.ones(4),
        'zero': torch.zeros(4),
    }.items():
        eps = 1e-8
        local_s, local_z, low, high = calculate_qparams(sample, symmetric=False, eps=eps)
        affine = MinMaxObserver(dtype=torch.qint8, qscheme=torch.per_tensor_affine,
                                quant_min=low, quant_max=high, eps=eps)
        affine(sample)
        framework_s, framework_z = affine.calculate_qparams()
        local_state = quantize_weight(sample.reshape(1, -1), granularity='per_tensor', symmetric=False)
        actual = dequantize_weight(local_state, torch.float32).reshape(-1)
        expected = torch.fake_quantize_per_tensor_affine(sample, float(framework_s.item()),
                                                        int(framework_z.item()), low, high)
        checks[f'{name}_scale'] = bool(torch.isclose(local_s, framework_s[0], atol=1e-7, rtol=1e-6))
        checks[f'{name}_zero_point'] = int(local_z.item()) == int(framework_z.item())
        checks[f'{name}_restored'] = bool(torch.allclose(actual, expected, atol=1e-7, rtol=1e-6))
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"框架一致性核对失败：{failed}")
    return {
        "status": "passed",
        "versions": {"torch": torch.__version__},
        "checks": checks,
        "scale": float(local_scale.item()),
        "max_abs_error": float((local_restored - values).abs().max()),
    }


framework_check = check_w8a16_framework_conformance()
framework_check
```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment — comparing FP16 and W8A16 with torchao

The CPU problems confirm the integer code, scale, quantization granularity, and dequantization error; the GPU experiment converts the same model layer into a torchao INT8 weight-only representation and separately measures the physical state, output deviation, and execution time under different Token loads. This separates three conclusions: "smaller weights", "results still trustworthy", and "faster under the current load".

| Learning question | Confirmed on CPU | To confirm on GPU |
|---|---|---|
| Whether the W8A16 representation and execution gain agree | Quantization parameters, granularity state, and explicit dequantization | Whether the real quantized state shrinks, whether outputs stay consistent, and which layers and Token loads gain execution benefit |

### 5.1 Environment, real layer roles, and the Token load matrix

This experiment uses `Q-CUDA-MECHANISM`. On the first run, complete the [Quantization Mechanism GPU Environment Quickstart](../topic_discussion/quantization_compression/quickstart.md#q-cuda-mechanism-quickstart) first; for an existing environment, just activate it, run the Profile pre-check, and start JupyterLab from the same interpreter. If the pre-check confirms ROS, system Python, or user-directory contamination, then see [Environment Isolation Troubleshooting](../gpu_environment_assets.md#environment-isolation-troubleshooting); a normal environment does not need `PYTHONPATH` changes.

| Configuration layer | Fixed convention in this section | Modification rule |
|---|---|---|
| Runtime environment | `Q-CUDA-MECHANISM`; a single NVIDIA GPU; reference memory 8 GiB | Do not co-install with vLLM/SGLang environments; fix the environment first if the pre-check fails |
| Workload | `Qwen/Qwen2.5-0.5B-Instruct`; `q_proj`, `gate_proj`, `down_proj`; Token counts 1, 32, 256 | Create a new workload version after changing the model, layer roles, or length matrix |
| Paired variable | FP16 Linear → torchao INT8 weight-only quantization | baseline and candidate share the weight source and random inputs, changing only the weight representation |
| Measurement method | Physical state after unpacking the tensor subclass; CUDA Event chunked timing; output error | Do not infer compressed bytes from logical shapes, and do not judge tiny Kernels with a single host-side timing |
| Result asset | `benchmarks/results/25_torchao_w8a16_layer_microbenchmark_<run_label>.json` | Formal re-measurements pin the model commit hash and use a unique run label |

This workload does not download a dataset or load a tokenizer; it downloads only the model weights and constructs fixed random activations. `dry_run` checks the configuration, and `real_gpu` executes the real matrix; the run switch does not install dependencies or repair the environment.


```python
# This cell sets the run mode, result label, model, and fixed workload; the Q-CUDA-MECHANISM pre-check must pass before running.
# Learner entry point: an ordinary re-measurement usually changes only these two items.
RUN_MODE = "dry_run"  # Default dry_run: only registers the plan; change to real_gpu to execute the real GPU matrix.
RUN_LABEL = "default"  # Default default; formal re-measurement uses a unique label to avoid overwriting same-named results.

# Model source: main is automatically resolved in 5.2 and recorded as the commit actually used by this run.
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # Source of the real layers; results cannot be merged directly after changing the model.
MODEL_REVISION = "main"  # Requested Hub revision; a branch, tag, or commit hash can be provided.

# Fixed workload: increment the protocol version after changing layer roles, input shapes, or the Token matrix.
ENVIRONMENT_PROFILE = "Q-CUDA-MECHANISM"  # Fixed environment identity; must first pass the same-named Profile pre-check.
WORKLOAD_ID = "quant-w8a16-layer"  # Stable workload identity; do not encode the version redundantly in the ID.
WORKLOAD_VERSION = "v3"  # v3 uses dual median/P95 thresholds to identify speedup candidates.
TARGET_LAYERS = ("q_proj", "gate_proj", "down_proj")  # Covers Attention and both types of MLP projections.
TOKEN_COUNTS = (1, 32, 256)  # Covers Token loads from Decode to larger Prefill-like loads.

# Fixed measurement protocol: keep unchanged for ordinary re-measurement; update WORKLOAD_VERSION after modification.
WARMUP_STEPS = 10  # Number of warmup iterations; excluded from statistics.
REPEAT_STEPS = 20  # Number of independent timing blocks; used to compute the median and P95.
INNER_LOOPS = 100  # Number of forward passes within each timing block; used to reduce timing noise for tiny Kernels.
MEANINGFUL_MEDIAN_RATIO = 0.90  # The candidate median latency must drop by at least 10% to become a speedup candidate.
STABLE_P95_RATIO = 0.95  # The candidate P95 must drop by at least 5%, excluding jitter that only improves the median.
SEED = 42  # Fixed random activations; after changing it, save a separate run record.

# Derived output: the path is determined only by RUN_LABEL and does not need separate modification.
OUTPUT_RELATIVE_PATH = f"benchmarks/results/25_torchao_w8a16_layer_microbenchmark_{RUN_LABEL}.json"  # Repository-relative result path; anchored to the repository root by 5.2.

```

### 5.2 Execute the layer-role × Token-load paired experiment

The execution cell copies FP16 layers and INT8 weight-only candidates from the same model checkpoint, reusing the same inputs for each layer role and Token load. Physical state is measured from the internal tensors of the TorchAO tensor subclass, execution time is measured with CUDA Event chunks, and capacity, error, latency, and failure state are finally written into the same JSON.


```python
# 5.2 reads the single configuration from 5.1, executes the layer-role × Token-load paired experiment, and saves JSON.
from tools.notebook_runtime import package_version, resolve_model_commit
from tools.project_runtime import resolve_project_root
from tools.quantization_runtime import tensor_storage_components

import copy
import importlib.metadata
import json
import os
import platform
import statistics
from pathlib import Path

import torch


REPO_ROOT = resolve_project_root()
OUTPUT_PATH = REPO_ROOT / OUTPUT_RELATIVE_PATH


def measure(module, inputs):
    """Use CUDA Event chunks to measure single-forward latency and incremental peak memory."""
    with torch.inference_mode():
        for _ in range(WARMUP_STEPS):
            module(inputs)
        torch.cuda.synchronize()
        allocated_before = int(torch.cuda.memory_allocated())
        torch.cuda.reset_peak_memory_stats()
        timings_ms = []
        output = None
        for _ in range(REPEAT_STEPS):
            started = torch.cuda.Event(enable_timing=True)
            finished = torch.cuda.Event(enable_timing=True)
            started.record()
            for _ in range(INNER_LOOPS):
                output = module(inputs)
            finished.record()
            finished.synchronize()
            timings_ms.append(started.elapsed_time(finished) / INNER_LOOPS)
        peak_increment = max(
            0, int(torch.cuda.max_memory_allocated()) - allocated_before
        )
    ordered = sorted(timings_ms)
    p95_index = min(len(ordered) - 1, int(0.95 * len(ordered)))
    return output, {
        "median_latency_ms": statistics.median(timings_ms),
        "p95_latency_ms": ordered[p95_index],
        "incremental_peak_bytes": peak_increment,
    }


result = {
    "schema_version": "quantization-mechanism-gpu/v5",
    "chapter": "25",
    "environment_profile": ENVIRONMENT_PROFILE,
    "run_mode": RUN_MODE,
    "run_label": RUN_LABEL,
    "framework": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": package_version("transformers"),
        "torchao": package_version("torchao"),
    },
    "hardware": {
        "cuda_available": torch.cuda.is_available(),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "total_memory_bytes": (
            int(torch.cuda.get_device_properties(0).total_memory)
            if torch.cuda.is_available()
            else None
        ),
    },
    "workload": {
        "id": WORKLOAD_ID,
        "version": WORKLOAD_VERSION,
        "model_id": MODEL_ID,
        "requested_model_revision": MODEL_REVISION,
        "resolved_model_commit": None,
        "loader_revision": None,
        "revision_resolution_source": None,
        "revision_is_pinned": False,
        "target_layers": list(TARGET_LAYERS),
        "token_counts": list(TOKEN_COUNTS),
        "warmup_steps": WARMUP_STEPS,
        "repeat_steps": REPEAT_STEPS,
        "inner_loops": INNER_LOOPS,
        "meaningful_median_ratio": MEANINGFUL_MEDIAN_RATIO,
        "stable_p95_ratio": STABLE_P95_RATIO,
        "seed": SEED,
    },
    "baseline": {"name": "fp16_linear"},
    "candidate": {
        "name": "torchao_int8_weight_only",
        "config": "Int8WeightOnlyConfig",
    },
    "measurement_matrix": [],
    "summary": None,
    "failure": None,
    "evidence_level": "dry_run",
    "decision": "not_measured",
}

execution_stage = "environment_preflight"

if RUN_MODE == "real_gpu":
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("RUN_MODE=real_gpu，但 CUDA 不可用")
        if torch.version.cuda != "12.8":
            raise RuntimeError(
                f"本实验要求 cu128 基线，当前 torch.version.cuda={torch.version.cuda}"
            )

        from torch import nn
        from torch.nn import functional as F
        from torchao.quantization import Int8WeightOnlyConfig, quantize_
        from torchao.utils import get_model_size_in_bytes
        from transformers import AutoModelForCausalLM

        execution_stage = "model_revision_resolution"
        model_cache_dir = os.getenv("HF_HUB_CACHE") or None
        local_files_only = os.getenv("HF_HUB_OFFLINE") == "1"
        resolved_model_commit, revision_resolution_source = resolve_model_commit(
            MODEL_ID,
            MODEL_REVISION,
            model_cache_dir,
            local_files_only,
        )
        loader_revision = resolved_model_commit
        result["workload"].update({
            "resolved_model_commit": resolved_model_commit,
            "loader_revision": loader_revision,
            "revision_resolution_source": revision_resolution_source,
            "revision_is_pinned": True,
        })

        execution_stage = "model_and_layer_loading"
        torch.manual_seed(SEED)
        # Keep the model on CPU and copy only the current paired layer to GPU, avoiding whole-model residency that would interfere with local memory evidence.
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            revision=loader_revision,
            cache_dir=model_cache_dir,
            local_files_only=local_files_only,
            dtype=torch.float16,
        ).eval()
        layer = model.model.layers[0]
        sources = {
            "q_proj": layer.self_attn.q_proj,
            "gate_proj": layer.mlp.gate_proj,
            "down_proj": layer.mlp.down_proj,
        }

        execution_stage = "paired_layer_measurement"
        for layer_name in TARGET_LAYERS:
            source = sources[layer_name]
            baseline_module = nn.Sequential(copy.deepcopy(source)).to("cuda").eval()
            candidate_module = nn.Sequential(copy.deepcopy(source)).to("cuda").eval()
            quantize_(candidate_module, Int8WeightOnlyConfig())

            baseline_bytes = int(get_model_size_in_bytes(baseline_module))
            candidate_bytes = int(get_model_size_in_bytes(candidate_module))
            candidate_weight = candidate_module[0].weight
            storage_components = tensor_storage_components(candidate_weight)

            for token_count in TOKEN_COUNTS:
                generator = torch.Generator(device="cuda").manual_seed(
                    SEED + token_count
                )
                inputs = torch.randn(
                    (1, token_count, source.in_features),
                    generator=generator,
                    device="cuda",
                    dtype=torch.float16,
                )
                baseline_output, baseline_metrics = measure(baseline_module, inputs)
                candidate_output, candidate_metrics = measure(candidate_module, inputs)
                cosine = F.cosine_similarity(
                    baseline_output.float().flatten(),
                    candidate_output.float().flatten(),
                    dim=0,
                ).item()
                mse = torch.mean(
                    (baseline_output.float() - candidate_output.float()) ** 2
                ).item()
                result["measurement_matrix"].append({
                    "layer": layer_name,
                    "token_count": token_count,
                    "input_shape": list(inputs.shape),
                    "baseline": {**baseline_metrics, "state_bytes": baseline_bytes},
                    "candidate": {
                        **candidate_metrics,
                        "state_bytes": candidate_bytes,
                        "weight_type": type(candidate_weight).__name__,
                        "storage_components": storage_components,
                    },
                    "state_storage_reduction_ratio": 1.0 - (
                        candidate_bytes / max(1, baseline_bytes)
                    ),
                    "latency_ratio_candidate_over_baseline": (
                        candidate_metrics["median_latency_ms"]
                        / max(1e-9, baseline_metrics["median_latency_ms"])
                    ),
                    "p95_latency_ratio_candidate_over_baseline": (
                        candidate_metrics["p95_latency_ms"]
                        / max(1e-9, baseline_metrics["p95_latency_ms"])
                    ),
                    "output_mse": mse,
                    "output_cosine_similarity": cosine,
                })
                del baseline_output, candidate_output, inputs
                torch.cuda.empty_cache()

            del baseline_module, candidate_module
            torch.cuda.empty_cache()

        matrix = result["measurement_matrix"]
        storage_ok = all(
            item["state_storage_reduction_ratio"] > 0.35 for item in matrix
        )
        quality_ok = all(
            item["output_cosine_similarity"] > 0.99 for item in matrix
        )
        raw_faster_cases = sum(
            item["latency_ratio_candidate_over_baseline"] < 1.0 for item in matrix
        )
        speedup_candidates = [
            {"layer": item["layer"], "token_count": item["token_count"]}
            for item in matrix
            if item["latency_ratio_candidate_over_baseline"]
            <= MEANINGFUL_MEDIAN_RATIO
            and item["p95_latency_ratio_candidate_over_baseline"]
            <= STABLE_P95_RATIO
        ]
        result["summary"] = {
            "storage_check_passed": storage_ok,
            "quality_check_passed": quality_ok,
            "raw_faster_cases": raw_faster_cases,
            "meaningful_faster_cases": len(speedup_candidates),
            "speedup_candidates": speedup_candidates,
            "total_cases": len(matrix),
        }
        result["evidence_level"] = "local_mechanism_benchmark"
        if storage_ok and quality_ok and speedup_candidates:
            result["decision"] = "accept_for_capacity_with_speedup_candidates"
        elif storage_ok and quality_ok:
            result["decision"] = "accept_for_capacity_only"
        elif not quality_ok:
            result["decision"] = "reject_quality"
        else:
            result["decision"] = "tune_measurement_or_config"
        del model
        torch.cuda.empty_cache()
    except Exception as exc:
        result.update({
            "failure": {
                "stage": execution_stage,
                "type": type(exc).__name__,
                "message": str(exc),
            },
            "evidence_level": "failed_real_gpu_attempt",
            "decision": "reject_until_environment_fixed",
        })

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(result, ensure_ascii=False, indent=2))

```

### 5.3 Read the paired experiment results

The reading cell summarizes the physical state reduction, output cosine similarity, and candidate/baseline latency ratio for each layer role and Token load. A raw latency ratio below 1 only means this statistical run is ahead; only a median latency ratio no higher than 0.90 and a P95 latency ratio no higher than 0.95 are recorded as speedup candidates. A stable performance conclusion requires same-convention results from at least two independent run labels; records with different workload versions, model commits, or measurement methods must not be merged for comparison.


```python
# 5.3 only reads the JSON saved in 5.2, without re-downloading the model or running quantization.
if OUTPUT_PATH.exists():
    saved = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    matrix = saved.get("measurement_matrix", saved.get("measurements", []))
    overview = {
        key: saved.get(key)
        for key in (
            "schema_version",
            "framework",
            "hardware",
            "workload",
            "summary",
            "failure",
            "evidence_level",
            "decision",
        )
    }
    print(json.dumps(overview, ensure_ascii=False, indent=2))
    print("\n层角色 × Token 负载摘要")
    for item in matrix:
        print({
            "layer": item.get("layer"),
            "token_count": item.get("token_count"),
            "storage_reduction": round(
                item.get("state_storage_reduction_ratio", 0.0), 4
            ),
            "cosine": round(item.get("output_cosine_similarity", 0.0), 6),
            "median_latency_ratio": round(
                item.get("latency_ratio_candidate_over_baseline", 0.0), 4
            ),
            "p95_latency_ratio": round(
                item.get("p95_latency_ratio_candidate_over_baseline", 0.0), 4
            ),
        })
else:
    print(f"等待 W8A16 配对实验结果：{OUTPUT_PATH}")

```

### 5.4 Interpret capacity, error, and execution cost

First check `failure` and `evidence_level`, then judge in the order "physical state → numerical quality → execution time". Capacity is measured by unpacking the integer data and scales inside the quantized tensor; speed holds only for the current layer shapes, Token loads, and GPU. Weight-only quantization can save capacity, but it does not guarantee that every load is faster.

In the local RTX 5070 Ti re-measurement of Qwen2.5-0.5B, all three real layer types achieve about 50% physical state reduction, and the local output cosine similarity is above 0.9999 in all cases; among the 9 load groups, only `q_proj × 32 Token` passes both the median and P95 thresholds. This candidate still needs an independent re-measurement, and it cannot be used to claim that W8A16 has achieved a stable speedup. The default model stays at 0.5B to verify the representation, quality, and local execution mechanism at lower download and memory cost.

`accept_for_capacity_only` means the compressed state and local numerical quality have passed, but the current microbenchmark has not formed a significant speed candidate. `accept_for_capacity_with_speedup_candidates` also only means that some layers and loads pass both the median/P95 thresholds; only after re-measurement with at least two independent run labels can the candidate be upgraded to a stable performance conclusion. Neither result can directly replace an end-to-end throughput test.

| Observation item | Field read | Question judged |
|---|---|---|
| Shape and load | `layer`, `input_shape`, `token_count` | Whether the gain appears only for specific layers or Token counts |
| Representation path | `candidate.weight_type`, `candidate.storage_components` | Whether a quantized tensor and its physical components such as integer data and scales are generated |
| Capacity gain | `baseline.state_bytes`, `candidate.state_bytes`, `state_storage_reduction_ratio` | Whether the INT8 weight-only state actually shrinks rather than only changing the logical dtype |
| Numerical impact | `output_mse`, `output_cosine_similarity` | Whether the capacity change still preserves acceptable local output consistency |
| Execution cost | `median_latency_ms`, `p95_latency_ms`, both `latency_ratio` values | Whether the median and P95 both reach the speedup-candidate thresholds |
| Temporary state | `incremental_peak_bytes` | Whether candidate execution introduces more incremental workspace |
| Evidence and decision | `summary`, `failure`, `evidence_level`, `decision` | Whether the conclusion is usable capacity, a speedup candidate, or a configuration that needs adjustment |

## Related Reading

After understanding the representation and actual storage, continue by comparing how calibration methods change the candidate and confirming the execution paths supported by the target backend.

- [Transformers: torchao quantization](https://huggingface.co/docs/transformers/main/quantization/torchao)
- [torchao: Quantization API](https://docs.pytorch.org/ao/stable/api_reference/api_ref_quantization.html)
- [52. Quantization Calibration and Error](./52_Quantization_Calibration_and_Error.md)
- [40. GPTQ and AWQ Weight Quantization](./40_GPTQ_and_AWQ_Weight_Quantization.md)
- [53. Activation Quantization and SmoothQuant](./53_Activation_Quantization_and_SmoothQuant.md)
