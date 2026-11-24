# 40. GPTQ and AWQ Weight Quantization | GPTQ 与 AWQ 权重量化
**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `quantization compression`, `GPTQ`, `AWQ`, `artifact` | **Audience:** readers who understand quantized representation and calibration input

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/40_GPTQ_and_AWQ_Weight_Quantization.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

W8A16 established the foundation of integer codes, quantization parameters, and granularity; as compression continues to 4 bits, the difference in how different channels affect the layer output becomes more important. GPTQ uses calibration activations to approximate second-order sensitivity and reduce the effect of quantization error on the layer output; AWQ uses activation statistics to identify salient channels, then searches scales to mitigate the quantization loss of these channels.

This section analyzes both methods along the path "calibration statistics → group candidates → layer output error → quantized artifact". It first uses calibration statistics to explain which errors are more important, then distinguishes the teaching proxy from the real algorithm: the CPU path observes sensitivity and protection masks, while full GPTQ error compensation and the AWQ scale search are executed by mature frameworks.

**Keywords:** `GPTQ`, `AWQ`, Hessian diagonal proxy, activation statistics, quantized artifact

---

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) and runs [the Step 4 problems and tests](#mechanism-practice).
- **Framework interface:** Uses [`Q-CPU`](../topic_discussion/quantization_compression/quickstart.md#q-cpu-quickstart) and runs the [framework interface probe](#framework-check).
- **Real GPU measurement:** Uses `Q-CUDA-MECHANISM`; see [Step 5](#gpu-experiment) for the experiment environment, run configuration, and fixed workload.

---
## Prerequisite Reading

First master the independent calibration protocol and the per-group representation, then compare how GPTQ and AWQ use calibration activations differently.

- [52. Quantization Calibration and Error](./52_Quantization_Calibration_and_Error.md)
- [25. W8A16 Quantization](./25_Quantization_W8A16.md)

---

## Step 1: How calibration statistics become a weight quantization artifact

A weight quantization artifact is more than a packed weight file. Generating a candidate requires fixing the source model revision identifier, calibration samples, bit width, and group size; saving it must also record scale factors, the zero point or symmetric convention, the packing layout, the target modules, and method-specific statistics. Without this information, even an existing weight file cannot be reliably restored or handed to a loader.

Calibration activations are the runtime values produced by the target layer on representative inputs. The channel root mean square (RMS) summarizes magnitude, while second-order statistics describe the effect of weight error along different input directions; calibration samples are used to choose the representation, and independent evaluation samples are used to check the quality after that choice.

| Stage | Input | State produced | Condition to enter the next stage |
|---|---|---|---|
| Calibration | Independent calibration samples, floating-point weights | Activation RMS, Hessian approximation, or salient channels | Statistics dimensions match the target layer |
| Group quantization | bit, group size, method configuration | qweight, scale factors, protection/compensation state | The tail group is complete and the error is bounded |
| Layer output review | The same calibration input and floating-point output | Weight error, weighted error, layer output error | Passes the local candidate gate |
| Quantized artifact generation | Quantization state and model identity | Weight file, configuration, and manifest | Metadata is complete and restorable by the target loader |

![Weight quantization statistics, artifact, and verification path](../public/02_PyTorch_Algorithms/40_quantization_landscape_cn.svg)

## Step 2: How GPTQ uses activation statistics to approximate output sensitivity

The linear layer output is `Y = XWᵀ`. A weight error of the same magnitude causes a larger output shift if it falls along directions where the input is often active. GPTQ uses the calibration matrix to construct second-order information; the per-channel mean square can serve as the Hessian diagonal proxy, giving errors along different input directions different weights. Mean squared error (MSE) is the average of squared errors; it does not distinguish channel importance, whereas the weighted proxy uses input statistics.

Let $X\in\mathbb R^{N\times d}$ be the calibration input, $W$ the floating-point weight, and $\Delta W=\widehat W-W$ the quantization perturbation. The layer output perturbation is $\Delta Y=X\Delta W^{\mathsf T}$; when $H=X^{\mathsf T}X/N$ denotes the second-order proxy along input directions, the local error can be written as

$$
\frac1N\lVert\Delta Y\rVert_F^2
=\operatorname{tr}(\Delta W H\Delta W^{\mathsf T}).
$$

Therefore, two candidates with the same ordinary weight MSE may still produce different output errors. The diagonal proxy ignores channel correlations; using it only to score already-quantized weights does not perform GPTQ's stepwise quantization and error compensation. The current CPU gptq option is exactly "per-group direct rounding plus sensitivity evaluation", so a change in the score cannot be interpreted as the algorithm having improved the code values.

| Statistic or configuration | Mechanism meaning | What to check |
|---|---|---|
| Calibration matrix `X` | Layer input representing the target workload | Sample isolation, shape, and coverage |
| `XᵀX / N` or the diagonal approximation | Describes local sensitivity along input directions | Numerical stability and channel correspondence |
| `group_size` | Limits the weight range that shares a scale factor | Error, metadata, and compute kernel support |
| Weighted reconstruction error | Estimates the effect of weight error on the layer output | Still requires independent task quality review |

## Step 3: How AWQ uses activation statistics to protect salient channels

AWQ focuses on channels whose input activations have larger magnitude, because the weight errors corresponding to these channels are more likely to affect the output. The channel root mean square (RMS) describes the input magnitude and can be used to rank salient channels. Real AWQ protects these channels through a scale search rather than permanently bypassing a copy of high-precision weights; for ease of observation, the CPU proxy explicitly keeps the floating-point values at the protected positions, so it cannot directly serve as a compressed artifact.

Let $a_j=\sqrt{\frac1N\sum_{n=1}^NX_{nj}^2}$ be the activation RMS of the $j$-th input channel. Sorting by $a_j$ reveals salience; combined with the weight column norm, it also forms the teaching salience proxy $I_j=a_j\lVert W_{:j}\rVert_2$. This proxy explains "which channels are more sensitive", while real AWQ still needs its scale search and the target backend to generate an artifact. The teaching integer code uses an INT8 container; even when 4-bit code values are used, no two-code packing is performed; the floating-point bypass and the mask also increase storage.

| Method | Calibration signal | Decision focus | What the artifact must record |
|---|---|---|---|
| GPTQ | Hessian or its approximation | How quantization error affects the layer output | bit, group size, scale factors, packing, and method configuration |
| AWQ | Activation magnitude and salient channels | Which channels need scaling or protection | Scale factors, salience/scale configuration, and packing |
| Common part | Independent calibration input | Produce a reproducible per-group weight state | Model revision identifier, target modules, and calibration summary |

![Calibration signals of GPTQ and AWQ](../public/02_PyTorch_Algorithms/40_gptq_awq_map_cn.svg)

<a id="mechanism-practice"></a>

## Step 4: Implement calibration statistics, salient channels, and the quantized artifact contract

The problem area implements three mechanisms: derive the RMS and the Hessian diagonal approximation from calibration activations; mark salient channels for the AWQ teaching proxy; and generate a safe scale factor for each group. The group loop, restoration, weighted error, and artifact manifest are provided by the skeleton, so the tests can check statistics, method differences, and artifact metadata.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Collect calibration statistics<br>`WeightQuantizerSim._collect_statistics` | Compute the RMS and the Hessian diagonal proxy from calibration activations | Both statistics share the input-channel semantics, and the RMS is the square root of the diagonal proxy | Shape, square relation, and channel alignment |
| TODO 2: Mark AWQ salient channels<br>`WeightQuantizerSim._awq_protection_mask` | Write the within-group salient channel indices into a boolean mask | The protection scope does not cross groups; the sensitivity evaluation branch creates no protection bits | Protection ratio, local indices, and method differences |
| TODO 3: Compute the group scale factor<br>`WeightQuantizerSim.fit` | Compute a scale factor for the unprotected weights in the current group | All-zero groups and the tail group still produce a finite positive scale factor, and code values stay in range | All-zero group, tail group, and INT4 range |


```python
from math import isfinite
import torch
import torch.nn as nn
import torch.nn.functional as F

```


```python
class WeightQuantizerSim(nn.Module):
    """Compare the GPTQ sensitivity proxy with the AWQ salient-channel strategy in a teaching setting."""

    def __init__(self, bits: int = 4, group_size: int = 32, method: str = "gptq",
                 protect_ratio: float = 0.05, eps: float = 1e-8):
        super().__init__()
        if type(bits) is not int or not 2 <= bits <= 8 or type(group_size) is not int or group_size <= 0:
            raise ValueError('INT8 教学容器支持 2–8 位码值，group_size 必须为正整数')
        if not isfinite(eps) or eps <= 0:
            raise ValueError('eps 必须为有限正数')
        if method.lower() not in {"gptq", "awq"}:
            raise ValueError("method must be gptq or awq")
        if not 0.0 <= protect_ratio <= 1.0:
            raise ValueError("protect_ratio must be in [0, 1]")
        self.bits, self.group_size = bits, group_size
        self.method, self.protect_ratio, self.eps = method.lower(), protect_ratio, eps
        self.qmax = 2 ** (bits - 1) - 1
        self.register_buffer("qweight", torch.empty(0, dtype=torch.int8), persistent=False)
        self.register_buffer("scales", torch.empty(0), persistent=False)
        self.register_buffer("protected_weight", torch.empty(0), persistent=False)
        self.register_buffer("protected_mask", torch.empty(0, dtype=torch.bool), persistent=False)
        self.register_buffer("activation_rms", torch.empty(0), persistent=False)
        self.register_buffer("hessian_diag", torch.empty(0), persistent=False)
        self.weight_shape = None

    def _collect_statistics(self, activations: torch.Tensor, in_features: int):
        """Return the activation RMS and the Hessian diagonal approximation for each input channel."""
        if activations.ndim < 2 or activations.numel() == 0 or not activations.is_floating_point() or not bool(torch.isfinite(activations).all()):
            raise ValueError('校准激活必须是非空、有限的浮点张量，并具有输入通道维度')
        flat = activations.detach().float().reshape(-1, activations.shape[-1])
        if flat.shape[-1] != in_features:
            raise ValueError("calibration activation dim does not match weight")
        # TODO 1 (calibration statistics): mean(X²) is the Hessian diagonal proxy, and the RMS is its square root.
        # hessian_diag = ???  # mean(X²) with shape [in_features].
        # activation_rms = ???  # RMS with shape [in_features].
        raise NotImplementedError("TODO 1: collect activation RMS and Hessian diagonal proxy")

    def _awq_protection_mask(self, importance: torch.Tensor) -> torch.Tensor:
        """Mark the channels to protect within the current group by activation RMS."""
        mask = torch.zeros_like(importance, dtype=torch.bool)
        if self.method != "awq" or importance.numel() == 0 or self.protect_ratio == 0:
            return mask
        count = min(importance.numel(), max(1, int(round(importance.numel() * self.protect_ratio))))
        topk = torch.topk(importance, k=count, largest=True).indices
        # TODO 2 (AWQ salient channels): write the local topk indices into the boolean mask.
        # mask[topk] = ???
        raise NotImplementedError("请完成 TODO 2：mask[topk]")
        return mask

    def fit(self, weight: torch.Tensor, activations: torch.Tensor) -> "WeightQuantizerSim":
        """Build the teaching state for direct rounding or salient-channel protection without executing full GPTQ/AWQ."""
        if weight.ndim != 2 or weight.numel() == 0 or not weight.is_floating_point() or not bool(torch.isfinite(weight).all()):
            raise ValueError('weight 必须是非空、有限的二维浮点权重')
        w = weight.detach().float()
        if w.ndim != 2:
            raise ValueError("weight must be a 2D Linear weight")
        out_features, in_features = w.shape
        self.weight_shape = (out_features, in_features)
        self.activation_rms, self.hessian_diag = self._collect_statistics(activations, in_features)
        n_groups = (in_features + self.group_size - 1) // self.group_size
        qweight = torch.zeros_like(w, dtype=torch.int8)
        scales = torch.zeros((out_features, n_groups), dtype=w.dtype, device=w.device)
        protected_weight = torch.zeros_like(w)
        protected_mask = torch.zeros_like(w, dtype=torch.bool)

        for row in range(out_features):
            for group in range(n_groups):
                start, end = group * self.group_size, min((group + 1) * self.group_size, in_features)
                chunk = w[row, start:end]
                mask = self._awq_protection_mask(self.activation_rms[start:end])
                protected_mask[row, start:end] = mask
                protected_weight[row, start:end] = chunk * mask.to(chunk.dtype)
                quantized_source = chunk[~mask] if (~mask).any() else chunk
                # TODO 3 (group scale factor): generate a safe scale factor from the absmax of the unprotected weights.
                # scale = ???
                raise NotImplementedError("请完成 TODO 3：scale")
                q_chunk = torch.zeros_like(chunk, dtype=torch.int8)
                q_chunk[~mask] = torch.clamp(torch.round(chunk[~mask] / scale), -self.qmax, self.qmax).to(torch.int8)
                qweight[row, start:end] = q_chunk
                scales[row, group] = scale

        self.qweight, self.scales = qweight, scales
        self.protected_weight, self.protected_mask = protected_weight, protected_mask
        return self

    def dequantize(self) -> torch.Tensor:
        """Restore weights per group and backfill the teaching AWQ protected positions."""
        if self.weight_shape is None:
            raise RuntimeError("Call fit() before dequantize().")
        out_features, in_features = self.weight_shape
        restored = torch.zeros((out_features, in_features), dtype=self.scales.dtype, device=self.scales.device)
        for row in range(out_features):
            for group in range(self.scales.shape[1]):
                start, end = group * self.group_size, min((group + 1) * self.group_size, in_features)
                chunk = self.qweight[row, start:end].to(self.scales.dtype) * self.scales[row, group]
                mask = self.protected_mask[row, start:end]
                chunk[mask] = self.protected_weight[row, start:end][mask]
                restored[row, start:end] = chunk
        return restored

    def mse(self, weight: torch.Tensor) -> torch.Tensor:
        """Compare the restored weights with the floating-point weights by ordinary mean squared error."""
        return torch.mean((weight.float() - self.dequantize().float()) ** 2)

    def weighted_reconstruction_error(self, weight: torch.Tensor) -> torch.Tensor:
        """Weight the weight error of each input channel by the Hessian diagonal proxy."""
        error = (weight.float() - self.dequantize().float()).square()
        return torch.mean(error * self.hessian_diag.reshape(1, -1))

    def artifact_manifest(self) -> dict[str, object]:
        """Return the teaching state manifest, noting the proxy implementation and the unpacked container; it is not a backend loadable artifact."""
        if self.weight_shape is None:
            raise RuntimeError("Call fit() before artifact_manifest().")
        return {
            "schema_version": "weight-quant-artifact/v1",
            "method": self.method,
            "bits": self.bits,
            "group_size": self.group_size,
            "weight_shape": list(self.weight_shape),
            "scale_shape": list(self.scales.shape),
            "symmetric": True,
            "packing_layout": "teaching_int8_container",
            "implementation_scope": 'rtn_with_diagonal_error_proxy' if self.method == 'gptq' else 'salient_float_sidecar_proxy',
            "packed_low_bit_weights": False,
            "calibration_statistics": ["activation_rms", "hessian_diag"],
            "protected_count": int(self.protected_mask.sum()),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Explicitly restore the weights first, then execute the floating-point linear layer."""
        return F.linear(x, self.dequantize().to(x.dtype))

```

## Test

The tests verify calibration statistics, the tail group, AWQ salient channels, the GPTQ weighted error, and the artifact manifest separately; each mechanism TODO has its own verification entry.

```python
# Mechanism tests: calibration statistics, group boundaries, AWQ salient channels, the GPTQ error proxy, and the quantized artifact contract.
def test_calibration_statistics_contract():
    """The RMS and the Hessian diagonal proxy keep the channel shape and the square relation."""
    acts = torch.randn(3, 5, 8)
    rms, hessian = WeightQuantizerSim()._collect_statistics(acts, 8)
    assert rms.shape == hessian.shape == (8,)
    assert torch.allclose(rms.square(), hessian, atol=1e-6)


def test_group_partition_and_tail_contract():
    """An input dimension that does not divide evenly still keeps the tail group."""
    weight, acts = torch.randn(4, 10), torch.randn(16, 10)
    sim = WeightQuantizerSim(bits=4, group_size=4, method="gptq").fit(weight, acts)
    assert sim.scales.shape == (4, 3)
    assert sim.qweight.shape == weight.shape


def test_awq_protection_contract():
    """The salient-channel proxy protects high-activation channels, and the sensitivity evaluation branch creates no protection state."""
    weight = torch.randn(4, 8)
    acts = torch.ones(16, 8)
    acts[:, 3] = 20
    gptq = WeightQuantizerSim(group_size=4, method="gptq").fit(weight, acts)
    awq = WeightQuantizerSim(group_size=4, method="awq", protect_ratio=0.25).fit(weight, acts)
    assert not gptq.protected_mask.any()
    assert awq.protected_mask[:, 3].all()


def test_weighted_error_contract():
    """Both ordinary MSE and the Hessian-weighted error are comparable and stay finite."""
    weight, acts = torch.randn(4, 8), torch.randn(16, 8)
    sim = WeightQuantizerSim(group_size=4, method="gptq").fit(weight, acts)
    assert torch.isfinite(sim.mse(weight))
    assert torch.isfinite(sim.weighted_reconstruction_error(weight))


def test_artifact_manifest_contract():
    """The artifact manifest keeps the metadata required for weight restoration and loader compatibility checks."""
    sim = WeightQuantizerSim(bits=4, group_size=4, method="awq", protect_ratio=0.25)
    sim.fit(torch.randn(4, 8), torch.randn(16, 8))
    manifest = sim.artifact_manifest()
    required = {"method", "bits", "group_size", "weight_shape", "scale_shape",
                "symmetric", "packing_layout", "calibration_statistics"}
    assert required <= set(manifest)
    assert manifest["method"] == "awq" and manifest["scale_shape"] == [4, 2]


def test_proxy_scope_and_weighted_error():
    """A calibration change only alters the sensitivity score; it is not misrepresented as the current proxy having executed GPTQ compensation."""
    weight = torch.tensor([[0.1, 0.3, 1.0, -2.0]])
    first = WeightQuantizerSim(group_size=4, method='gptq').fit(weight, torch.eye(4))
    second = WeightQuantizerSim(group_size=4, method='gptq').fit(weight, 2 * torch.eye(4))
    assert torch.equal(first.qweight, second.qweight) and torch.equal(first.scales, second.scales)
    assert torch.allclose(second.weighted_reconstruction_error(weight), 4 * first.weighted_reconstruction_error(weight))
    assert first.artifact_manifest()['implementation_scope'] == 'rtn_with_diagonal_error_proxy'
    assert first.artifact_manifest()['packed_low_bit_weights'] is False
    protected = WeightQuantizerSim(group_size=4, method='awq', protect_ratio=1).fit(weight, torch.eye(4))
    assert protected.protected_mask.all() and torch.equal(protected.dequantize(), weight)


def test_group_zero_range_and_input_guards():
    """Zero ranges, the tail group, and the code-value cap are valid; container overflow and empty calibration are rejected."""
    sim = WeightQuantizerSim(bits=4, group_size=2).fit(torch.zeros(2, 3), torch.ones(4, 3))
    assert sim.scales.shape == (2, 2) and torch.all(sim.scales > 0)
    assert torch.count_nonzero(sim.qweight) == 0
    assert sim.qweight.abs().max() <= 7
    calls = [lambda: WeightQuantizerSim(bits=9), lambda: WeightQuantizerSim(group_size=1.5),
             lambda: WeightQuantizerSim(eps=0),
             lambda: WeightQuantizerSim().fit(torch.ones(2, 3), torch.empty(0, 3)),
             lambda: WeightQuantizerSim().fit(torch.ones(2, 3), torch.full((2, 3), float('nan')))]
    for call in calls:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError('应拒绝非法量化配置或校准输入')


for test in (
    test_calibration_statistics_contract,
    test_group_partition_and_tail_contract,
    test_awq_protection_contract,
    test_weighted_error_contract,
    test_artifact_manifest_contract,
    test_proxy_scope_and_weighted_error,
    test_group_zero_range_and_input_guards,
):
    test()
print("✅ GPTQ/AWQ 机制测试通过：统计、分组、显著通道、误差代理与 artifact 均已验证。")

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code yourself and get the tests passing first.<br>
> If you run into difficulties, then scroll down to the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Analysis

### Code

```python
class WeightQuantizerSim(nn.Module):
    """Compare the GPTQ sensitivity proxy with the AWQ salient-channel strategy in a teaching setting."""

    def __init__(self, bits: int = 4, group_size: int = 32, method: str = "gptq",
                 protect_ratio: float = 0.05, eps: float = 1e-8):
        super().__init__()
        if type(bits) is not int or not 2 <= bits <= 8 or type(group_size) is not int or group_size <= 0:
            raise ValueError('INT8 教学容器支持 2–8 位码值，group_size 必须为正整数')
        if not isfinite(eps) or eps <= 0:
            raise ValueError('eps 必须为有限正数')
        if method.lower() not in {"gptq", "awq"}:
            raise ValueError("method must be gptq or awq")
        if not 0.0 <= protect_ratio <= 1.0:
            raise ValueError("protect_ratio must be in [0, 1]")
        self.bits, self.group_size = bits, group_size
        self.method, self.protect_ratio, self.eps = method.lower(), protect_ratio, eps
        self.qmax = 2 ** (bits - 1) - 1
        self.register_buffer("qweight", torch.empty(0, dtype=torch.int8), persistent=False)
        self.register_buffer("scales", torch.empty(0), persistent=False)
        self.register_buffer("protected_weight", torch.empty(0), persistent=False)
        self.register_buffer("protected_mask", torch.empty(0, dtype=torch.bool), persistent=False)
        self.register_buffer("activation_rms", torch.empty(0), persistent=False)
        self.register_buffer("hessian_diag", torch.empty(0), persistent=False)
        self.weight_shape = None

    def _collect_statistics(self, activations: torch.Tensor, in_features: int):
        """Return the activation RMS and the Hessian diagonal approximation for each input channel."""
        if activations.ndim < 2 or activations.numel() == 0 or not activations.is_floating_point() or not bool(torch.isfinite(activations).all()):
            raise ValueError('校准激活必须是非空、有限的浮点张量，并具有输入通道维度')
        flat = activations.detach().float().reshape(-1, activations.shape[-1])
        if flat.shape[-1] != in_features:
            raise ValueError("calibration activation dim does not match weight")
        # TODO 1 (calibration statistics): mean(X²) is the Hessian diagonal proxy, and the RMS is its square root.
        hessian_diag = flat.square().mean(dim=0)
        activation_rms = hessian_diag.sqrt()
        return activation_rms, hessian_diag

    def _awq_protection_mask(self, importance: torch.Tensor) -> torch.Tensor:
        """Mark the channels to protect within the current group by activation RMS."""
        mask = torch.zeros_like(importance, dtype=torch.bool)
        if self.method != "awq" or importance.numel() == 0 or self.protect_ratio == 0:
            return mask
        count = min(importance.numel(), max(1, int(round(importance.numel() * self.protect_ratio))))
        topk = torch.topk(importance, k=count, largest=True).indices
        # TODO 2 (AWQ salient channels): write the local topk indices into the boolean mask.
        mask[topk] = True
        return mask

    def fit(self, weight: torch.Tensor, activations: torch.Tensor) -> "WeightQuantizerSim":
        """Build the teaching state for direct rounding or salient-channel protection without executing full GPTQ/AWQ."""
        if weight.ndim != 2 or weight.numel() == 0 or not weight.is_floating_point() or not bool(torch.isfinite(weight).all()):
            raise ValueError('weight 必须是非空、有限的二维浮点权重')
        w = weight.detach().float()
        if w.ndim != 2:
            raise ValueError("weight must be a 2D Linear weight")
        out_features, in_features = w.shape
        self.weight_shape = (out_features, in_features)
        self.activation_rms, self.hessian_diag = self._collect_statistics(activations, in_features)
        n_groups = (in_features + self.group_size - 1) // self.group_size
        qweight = torch.zeros_like(w, dtype=torch.int8)
        scales = torch.zeros((out_features, n_groups), dtype=w.dtype, device=w.device)
        protected_weight = torch.zeros_like(w)
        protected_mask = torch.zeros_like(w, dtype=torch.bool)

        for row in range(out_features):
            for group in range(n_groups):
                start, end = group * self.group_size, min((group + 1) * self.group_size, in_features)
                chunk = w[row, start:end]
                mask = self._awq_protection_mask(self.activation_rms[start:end])
                protected_mask[row, start:end] = mask
                protected_weight[row, start:end] = chunk * mask.to(chunk.dtype)
                quantized_source = chunk[~mask] if (~mask).any() else chunk
                # TODO 3 (group scale factor): generate a safe scale factor from the absmax of the unprotected weights.
                scale = (quantized_source.abs().max() / self.qmax).clamp_min(self.eps)
                q_chunk = torch.zeros_like(chunk, dtype=torch.int8)
                q_chunk[~mask] = torch.clamp(torch.round(chunk[~mask] / scale), -self.qmax, self.qmax).to(torch.int8)
                qweight[row, start:end] = q_chunk
                scales[row, group] = scale

        self.qweight, self.scales = qweight, scales
        self.protected_weight, self.protected_mask = protected_weight, protected_mask
        return self

    def dequantize(self) -> torch.Tensor:
        """Restore weights per group and backfill the teaching AWQ protected positions."""
        if self.weight_shape is None:
            raise RuntimeError("Call fit() before dequantize().")
        out_features, in_features = self.weight_shape
        restored = torch.zeros((out_features, in_features), dtype=self.scales.dtype, device=self.scales.device)
        for row in range(out_features):
            for group in range(self.scales.shape[1]):
                start, end = group * self.group_size, min((group + 1) * self.group_size, in_features)
                chunk = self.qweight[row, start:end].to(self.scales.dtype) * self.scales[row, group]
                mask = self.protected_mask[row, start:end]
                chunk[mask] = self.protected_weight[row, start:end][mask]
                restored[row, start:end] = chunk
        return restored

    def mse(self, weight: torch.Tensor) -> torch.Tensor:
        """Compare the restored weights with the floating-point weights by ordinary mean squared error."""
        return torch.mean((weight.float() - self.dequantize().float()) ** 2)

    def weighted_reconstruction_error(self, weight: torch.Tensor) -> torch.Tensor:
        """Weight the weight error of each input channel by the Hessian diagonal proxy."""
        error = (weight.float() - self.dequantize().float()).square()
        return torch.mean(error * self.hessian_diag.reshape(1, -1))

    def artifact_manifest(self) -> dict[str, object]:
        """Return the teaching state manifest, noting the proxy implementation and the unpacked container; it is not a backend loadable artifact."""
        if self.weight_shape is None:
            raise RuntimeError("Call fit() before artifact_manifest().")
        return {
            "schema_version": "weight-quant-artifact/v1",
            "method": self.method,
            "bits": self.bits,
            "group_size": self.group_size,
            "weight_shape": list(self.weight_shape),
            "scale_shape": list(self.scales.shape),
            "symmetric": True,
            "packing_layout": "teaching_int8_container",
            "implementation_scope": 'rtn_with_diagonal_error_proxy' if self.method == 'gptq' else 'salient_float_sidecar_proxy',
            "packed_low_bit_weights": False,
            "calibration_statistics": ["activation_rms", "hessian_diag"],
            "protected_count": int(self.protected_mask.sum()),
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Explicitly restore the weights first, then execute the floating-point linear layer."""
        return F.linear(x, self.dequantize().to(x.dtype))

```

### Analysis

#### TODO 1: Collect calibration statistics

- The mean square serves as the teaching proxy for the Hessian diagonal, and its square root is the per-channel RMS; both must share the input-channel semantics.
- The answer computes the mean square and its square root on the flattened calibration activations; the shape and square-relation tests prove that channel alignment and the numerical relation hold.

#### TODO 2: Mark AWQ salient channels

- Salience ranking takes effect only within the current group, and the protection state must not propagate across groups.
- The answer writes the highest-salience indices within the group into a boolean mask; the protection-ratio, local-index, and two-proxy difference tests prove that the mask semantics are correct.

#### TODO 3: Compute the group scale factor

- When unprotected weights exist, their local range determines the scale; when the whole group is protected, the floating-point bypass restores it and the scale still keeps a finite positive placeholder. The tail group and an all-zero range must also be valid.
- The answer generates the scale factor from the absolute maximum of the unprotected weights; the all-zero, tail-group, and INT4 code-value tests prove that the restoration range and boundaries hold.

<a id="framework-check"></a>

## Framework Interface Probe (Optional)

Using the same source weights and calibration input, the following checks whether LLM Compressor's `GPTQModifier` can complete calibration, create quantization state, and execute a forward pass. The current assertions check that the state exists, values are finite, and the result changes after quantization; they do not compare GPTQ's compensation process or the intermediate values on either side, so this is an interface probe, not an algorithm consistency verification.

| Probe target | Teaching proxy | Framework path | What this unit actually checks |
| --- | --- | --- | --- |
| Input and calibration | Compute channel statistics from captured layer inputs | Same-source tiny model and calibration tokens | Input dimensions match and statistics are finite |
| Quantization state | Code values after direct rounding, scales, and the error proxy | GPTQModifier produces the quantization scheme and parameters | Framework state exists, scales are finite, and weights change |
| Forward | Execute the linear layer after restoring the proxy weights | The framework-quantized tiny model | Outputs on both sides are finite and change relative to their own floating-point reference |


```python
import importlib.metadata
import tempfile

from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from llmcompressor import oneshot, reset_session
from llmcompressor.modifiers.gptq import GPTQModifier


def check_gptq_framework_conformance():
    """Probe the calibration, quantization state, and forward interface under same-source input, without claiming GPTQ mechanism equivalence."""
    torch.manual_seed(1)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1}, unk_token="[UNK]")),
        unk_token="[UNK]", pad_token="[PAD]",
    )
    config = LlamaConfig(
        vocab_size=128, hidden_size=128, intermediate_size=256,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4,
        max_position_embeddings=32,
    )
    source_model = LlamaForCausalLM(config).eval()
    input_ids = torch.randint(0, config.vocab_size, (2, 8))
    captured_inputs = []
    hook = source_model.model.layers[0].self_attn.q_proj.register_forward_pre_hook(
        lambda _module, args: captured_inputs.append(args[0].detach())
    )
    with torch.no_grad():
        source_logits = source_model(input_ids=input_ids).logits.detach()
    hook.remove()
    source_weight = source_model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    layer_inputs = torch.cat(captured_inputs, dim=0)
    local_quantizer = WeightQuantizerSim(bits=4, group_size=128, method="gptq").fit(
        source_weight, layer_inputs
    )
    local_output = local_quantizer(layer_inputs)
    local_reference = torch.nn.functional.linear(layer_inputs, source_weight)

    calibration_loader = DataLoader([
        {"input_ids": row, "attention_mask": torch.ones_like(row)}
        for row in input_ids
    ], batch_size=1)
    try:
        with tempfile.TemporaryDirectory(prefix="qcpu-gptq-") as model_dir:
            source_model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
            quantized_model = oneshot(
                model=model_dir, processor=tokenizer,
                recipe=[GPTQModifier(
                    targets="Linear", scheme="W4A16", ignore=["lm_head"], block_size=64
                )],
                dataset=calibration_loader, num_calibration_samples=2,
                max_seq_length=8, save_compressed=False,
            ).eval()
            framework_layer = quantized_model.model.layers[0].self_attn.q_proj
            framework_weight = framework_layer.weight.detach()
            with torch.no_grad():
                framework_logits = quantized_model(input_ids=input_ids).logits.detach()
    finally:
        reset_session()

    checks = {
        "local_statistics_match_input_channels": local_quantizer.hessian_diag.shape == (config.hidden_size,),
        "local_scales_are_finite": bool(torch.isfinite(local_quantizer.scales).all()),
        "local_forward_is_finite_and_changed": bool(torch.isfinite(local_output).all()) and not torch.equal(local_output, local_reference),
        "framework_weight_was_quantized": not torch.equal(source_weight, framework_weight),
        "framework_quantization_state_exists": all(hasattr(framework_layer, name) for name in ("quantization_scheme", "weight_scale", "weight_zero_point")),
        "framework_scales_are_finite": bool(torch.isfinite(framework_layer.weight_scale).all()),
        "framework_forward_is_finite_and_changed": bool(torch.isfinite(framework_logits).all()) and not torch.equal(source_logits, framework_logits),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"框架一致性核对失败：{failed}")
    return {
        "status": "passed",
        "check_kind": "interface_probe",
        "mechanism_equivalence_claimed": False,
        "versions": {
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
            "llmcompressor": importlib.metadata.version("llmcompressor"),
        },
        "checks": checks,
        "awq_cpu_scope": "not_claimed_in_locked_llmcompressor_version",
    }


framework_check = check_gptq_framework_conformance()
framework_check
```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment — generate GPTQ / AWQ artifacts with LLM Compressor

The CPU problem compares calibration statistics, group error, and salient-channel protection; the GPU experiment generates three kinds of W4A16 artifacts — RTN, GPTQ, and AWQ — from the same BF16 checkpoint, and compares quality and calibration cost on an independent evaluation set. The experiment answers "whether an additional calibration algorithm improves the compressed artifact"; it does not directly prove that a deployment backend can obtain a throughput gain.

| Learning question | Confirmed on CPU | To confirm on GPU |
|---|---|---|
| Whether a calibration algorithm can improve a real weight quantization artifact | Calibration statistics, group error, and the protection strategy | RTN/GPTQ/AWQ artifacts, independent-evaluation NLL, calibration cost, and artifact completeness |

### 5.1 Fixed environment, data split, and candidate matrix

This experiment uses `Q-CUDA-MECHANISM`. On the first run, complete the [quantization mechanism GPU environment Quickstart](../topic_discussion/quantization_compression/quickstart.md#q-cuda-mechanism-quickstart); for an existing environment, run the Profile preflight before starting JupyterLab. If a download fails or environment contamination is detected, then consult the [GPU environment asset table](../gpu_environment_assets.md).

RTN, GPTQ, and AWQ use the same model commit, W4A16 representation, calibration samples, evaluation samples, and random seed throughout. The calibration set only produces compression statistics, and validation only compares candidate quality; before an artifact enters Serving, it still needs acceptance by an independent test set and the target loader.

| Configuration layer | Fixed convention in this section | Modification rule |
|---|---|---|
| Environment | `Q-CUDA-MECHANISM`; a single NVIDIA GPU; BF16 baseline | Do not install together with a vLLM/SGLang environment |
| Model and data | `Qwen/Qwen2.5-0.5B-Instruct`; WikiText-2 train/validation | Create a new run record after the model or data changes |
| Workload | 64 calibration items, 64 evaluation items, maximum length 256 tokens | Use a new run label after the sample count or length changes |
| Paired variable | BF16 → RTN, GPTQ, AWQ; unified W4A16 and target modules | Change only the calibration algorithm each time, without mixing in bit-width or granularity changes |
| Measurement metrics | Token-weighted NLL, perplexity, calibration time, incremental peak | Absolute memory in a shared process does not participate in candidate ranking |
| Result assets | JSON and three independent artifact directories | Formal re-measurement uses a unique `RUN_LABEL` |

```python
# This cell sets the run mode, result label, model, and fixed workload; dry_run neither downloads the model nor occupies the GPU.
# Learner entry point: an ordinary re-measurement usually changes only these two items.
RUN_MODE = "dry_run"  # Default dry_run: only register the plan; switch to real_gpu to execute the full artifact matrix.
RUN_LABEL = "default"  # Default default; change to a unique label for a formal re-measurement so old artifacts are not overwritten.

# Model source: main is automatically resolved in 5.2 to the immutable commit used by this run.
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # Single-GPU mechanism baseline; do not merge old results after switching models.
MODEL_REVISION = "main"  # A branch, tag, or commit hash can be entered.

# Fixed experiment identity: increment the version when the protocol changes, and do not encode the version into the stable ID.
ENVIRONMENT_PROFILE = "Q-CUDA-MECHANISM"  # The same-named Profile preflight must pass before running.
WORKLOAD_ID = "quant-weight-ptq"  # RTN / GPTQ / AWQ weight quantization candidate matrix.
WORKLOAD_VERSION = "v4"  # v4 uses token-weighted NLL, an immutable commit, and a complete artifact manifest.

# Data protocol: the calibration set produces compression statistics, and the evaluation set only compares candidate quality.
DATA_SOURCE = "huggingface"  # huggingface uses Hub data; local_jsonl uses a registered offline copy.
DATASET_ID = "Salesforce/wikitext"  # Fixed dataset identity.
DATASET_CONFIG = "wikitext-2-raw-v1"  # Use the raw text configuration.
DATASET_REVISION = "f776294184f13b8ff2337b3841cf9269a6216d1e"  # Fixed Hub commit.
CALIBRATION_SPLIT = "train"  # Only produces compression statistics.
EVALUATION_SPLIT = "validation"  # Does not participate in generating quantization parameters.
CALIBRATION_SAMPLES = 64  # Number of calibration texts; increasing it improves coverage and adds compression time.
EVALUATION_SAMPLES = 64  # Number of texts for token-weighted NLL.
GENERATION_SAMPLES = 8  # Number of samples for greedy prefix agreement, used only as supporting diagnostics.
DATA_SEED = 42  # Fixed sampling of non-empty texts; the result saves a hash of the sample IDs.
LOCAL_DATA_FILES = None  # Fill in the split-to-JSONL mapping only when DATA_SOURCE=local_jsonl.

# Candidate and decision protocol: unchanged for an ordinary re-measurement.
MAX_SEQ_LENGTH = 256  # Tokenization truncation cap, in tokens.
MAX_NEW_TOKENS = 32  # Only affects the compute cost of the generation agreement rate.
SCHEME = "W4A16"  # The 4-bit weight, 16-bit activation representation shared by the three candidates.
MAX_NLL_RATIO_VS_BF16 = 1.10  # Acceptance cap for candidate NLL / BF16 NLL.
SEED = 42  # Fix the random state of PyTorch and the compression process.

# Result assets: 5.1 only declares repository-relative paths, and 5.2 locates the repository and creates directories.
ARTIFACT_RELATIVE_PATH = f"benchmarks/artifacts/40_gptq_awq/{RUN_LABEL}"  # Root directory of each candidate's quantized artifact.
OUTPUT_RELATIVE_PATH = f"benchmarks/results/40_llmcompressor_gptq_awq_{RUN_LABEL}.json"  # Candidate matrix JSON for this round.
```

### 5.2 Generate RTN / GPTQ / AWQ artifacts and run independent evaluation

The execution cell first resolves the immutable model commit and the fixed data samples, then generates the three kinds of candidates separately from the same BF16 checkpoint. Each candidate records token-weighted NLL, calibration time, incremental peak, and the complete artifact manifest; failure results also save the stage where they occurred, making it easier to distinguish download, dependency, compression, and evaluation problems.

```python
# 5.2 Generate RTN / GPTQ / AWQ quantized artifacts with LLM Compressor and evaluate them on independent text.
from tools.notebook_runtime import hash_ids, package_version, proxy_transport_status, resolve_model_commit, stable_sample
from tools.project_runtime import resolve_project_root
from tools.quantization_runtime import (
    artifact_manifest, build_candidate_bundle, mean_prefix_agreement, save_candidate_bundle,
)

import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import random
import time
from pathlib import Path

import torch


REPO_ROOT = resolve_project_root()
ARTIFACT_ROOT = REPO_ROOT / ARTIFACT_RELATIVE_PATH
OUTPUT_PATH = REPO_ROOT / OUTPUT_RELATIVE_PATH


network_status = proxy_transport_status()
model_cache_dir = os.getenv("HF_HUB_CACHE") or None
data_cache_dir = os.getenv("HF_DATASETS_CACHE") or None
local_files_only = os.getenv("HF_HUB_OFFLINE") == "1"
execution_stage = "environment_preflight"

result = {
    "schema_version": "quantization-mechanism-gpu/v5",
    "chapter": "40",
    "environment_profile": ENVIRONMENT_PROFILE,
    "run_mode": RUN_MODE,
    "run_label": RUN_LABEL,
    "framework": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": package_version("transformers"),
        "llmcompressor": package_version("llmcompressor"),
        "compressed_tensors": package_version("compressed-tensors"),
        "datasets": package_version("datasets"),
    },
    "network": network_status,
    "hardware": {
        "cuda_available": torch.cuda.is_available(),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory) if torch.cuda.is_available() else None,
        "compute_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False,
    },
    "dataset": {
        "source": DATA_SOURCE,
        "dataset_id": DATASET_ID,
        "config": DATASET_CONFIG,
        "revision": DATASET_REVISION,
        "calibration_split": CALIBRATION_SPLIT,
        "evaluation_split": EVALUATION_SPLIT,
        "calibration_samples": CALIBRATION_SAMPLES,
        "evaluation_samples": EVALUATION_SAMPLES,
        "generation_samples": GENERATION_SAMPLES,
        "selection_seed": DATA_SEED,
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
        "max_seq_length": MAX_SEQ_LENGTH,
        "max_new_tokens": MAX_NEW_TOKENS,
        "scheme": SCHEME,
        "max_nll_ratio_vs_bf16": MAX_NLL_RATIO_VS_BF16,
        "seed": SEED,
        "run_label": RUN_LABEL,
    },
    "baseline": {"name": "bf16"},
    "candidates": {},
    "mechanism_metrics": None,
    "failure": None,
    "evidence_level": "environment_preflight",
    "decision": "ready_to_measure",
}

if RUN_MODE == "real_gpu":
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("RUN_MODE=real_gpu 但 CUDA 不可用")
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("本实验使用 BF16 基线，但当前 GPU 不支持 BF16")

        execution_stage = "download_preflight"
        if (
            network_status["proxy_scheme"] in {"socks", "socks4", "socks4a", "socks5", "socks5h"}
            and not network_status["socks_support_available"]
        ):
            raise ModuleNotFoundError(
                "检测到 SOCKS ALL_PROXY，但当前环境缺少 socksio。"
                "请安装 requirements/quantization.txt 后重启 Jupyter；"
                "如果不需要 SOCKS，可使用 `env -u all_proxy -u ALL_PROXY python -m jupyter lab` 启动。"
            )
        if ARTIFACT_ROOT.exists():
            raise FileExistsError(f"产物目录已存在：{ARTIFACT_ROOT}；请修改 RUN_LABEL 后复测")

        execution_stage = "dependency_import"
        from datasets import load_dataset
        from llmcompressor import oneshot, reset_session
        from llmcompressor.modifiers.gptq import GPTQModifier
        from llmcompressor.modifiers.quantization import QuantizationModifier
        from llmcompressor.modifiers.transform.awq import AWQModifier
        from torch.nn import functional as F
        from torch.utils.data import DataLoader, Dataset as TorchDataset
        from transformers import AutoModelForCausalLM, AutoTokenizer

        execution_stage = "model_revision_resolution"
        resolved_commit, resolution_source = resolve_model_commit(
            MODEL_ID, MODEL_REVISION, model_cache_dir, local_files_only
        )
        result["workload"].update({
            "resolved_model_commit": resolved_commit,
            "loader_revision": resolved_commit,
            "revision_resolution_source": resolution_source,
            "revision_is_pinned": True,
        })

        execution_stage = "model_and_dataset_download"
        torch.manual_seed(SEED)
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            revision=resolved_commit,
            cache_dir=model_cache_dir,
            local_files_only=local_files_only,
            use_fast=True,
        )
        if DATA_SOURCE == "huggingface":
            raw = load_dataset(
                DATASET_ID,
                DATASET_CONFIG,
                revision=DATASET_REVISION,
                cache_dir=str(data_cache_dir) if data_cache_dir else None,
            )
        elif DATA_SOURCE == "local_jsonl":
            if not LOCAL_DATA_FILES:
                raise ValueError("DATA_SOURCE=local_jsonl 时必须配置 LOCAL_DATA_FILES")
            raw = load_dataset("json", data_files=LOCAL_DATA_FILES)
        else:
            raise ValueError(f"未知 DATA_SOURCE：{DATA_SOURCE}")

        calibration_rows, calibration_ids = stable_sample(
            raw[CALIBRATION_SPLIT], CALIBRATION_SAMPLES, DATA_SEED
        )
        evaluation_rows, evaluation_ids = stable_sample(
            raw[EVALUATION_SPLIT], EVALUATION_SAMPLES, DATA_SEED + 1
        )
        result["dataset"].update({
            "calibration_ids_hash": hash_ids(calibration_ids),
            "evaluation_ids_hash": hash_ids(evaluation_ids),
            "filter": "non_empty_text",
            "evaluation_shuffle": False,
        })
        calibration = calibration_rows.map(
            lambda row: tokenizer(
                row["text"], padding=False, truncation=True,
                max_length=MAX_SEQ_LENGTH, add_special_tokens=False,
            ),
            remove_columns=["text"],
        )

        class EvaluationTextDataset(TorchDataset):
            """Provide identically ordered independent evaluation text for all candidates."""

            def __init__(self, texts):
                self.texts = list(texts)

            def __len__(self):
                return len(self.texts)

            def __getitem__(self, index):
                return self.texts[index]

        evaluation_loader = DataLoader(
            EvaluationTextDataset(evaluation_rows["text"]),
            batch_size=1,
            shuffle=False,
            collate_fn=lambda batch: batch,
        )

        def load_model():
            """Load each candidate independently from the same BF16 commit."""
            return AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                revision=resolved_commit,
                cache_dir=model_cache_dir,
                local_files_only=local_files_only,
                dtype=torch.bfloat16,
                device_map="auto",
            ).eval()

        def model_device(model):
            """Return the device of the model's first parameter."""
            return next(model.parameters()).device

        def evaluate_model(model):
            """Return the token-weighted NLL, perplexity, and greedy outputs of a fixed subset."""
            total_nll = 0.0
            total_tokens = 0
            generated = []
            for index, text_batch in enumerate(evaluation_loader):
                batch = tokenizer(
                    text_batch[0], return_tensors="pt",
                    truncation=True, max_length=MAX_SEQ_LENGTH,
                )
                batch = {key: value.to(model_device(model)) for key, value in batch.items()}
                with torch.inference_mode():
                    logits = model(**batch).logits
                    shift_logits = logits[:, :-1, :].float()
                    shift_labels = batch["input_ids"][:, 1:]
                    token_mask = batch["attention_mask"][:, 1:].bool()
                    token_losses = F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.shape[-1]),
                        shift_labels.reshape(-1), reduction="none",
                    ).reshape_as(shift_labels)
                    total_nll += float(token_losses[token_mask].sum())
                    total_tokens += int(token_mask.sum())
                    if index < GENERATION_SAMPLES:
                        output = model.generate(
                            **batch, max_new_tokens=MAX_NEW_TOKENS,
                            do_sample=False, pad_token_id=tokenizer.eos_token_id,
                        )
                        generated.append(
                            output[0, batch["input_ids"].shape[1]:].detach().cpu().tolist()
                        )
            mean_nll = total_nll / max(1, total_tokens)
            return {
                "token_weighted_nll": mean_nll,
                "perplexity": math.exp(min(20.0, mean_nll)),
                "evaluated_tokens": total_tokens,
                "greedy_outputs": generated,
            }

        gc.collect()
        torch.cuda.empty_cache()
        baseline_before = int(torch.cuda.memory_allocated())
        torch.cuda.reset_peak_memory_stats()
        baseline_model = load_model()
        baseline_eval = evaluate_model(baseline_model)
        baseline_peak = int(torch.cuda.max_memory_allocated())
        del baseline_model
        gc.collect()
        torch.cuda.empty_cache()
        result["baseline"].update({
            "memory_isolation": "shared_process",
            "memory_comparison_valid": False,
            "allocated_before_bytes": baseline_before,
            "peak_allocated_bytes": baseline_peak,
            "peak_incremental_bytes": max(0, baseline_peak - baseline_before),
            "allocated_after_cleanup_bytes": int(torch.cuda.memory_allocated()),
            "token_weighted_nll": baseline_eval["token_weighted_nll"],
            "perplexity": baseline_eval["perplexity"],
            "evaluated_tokens": baseline_eval["evaluated_tokens"],
        })

        candidate_specs = ("rtn", "gptq", "awq")
        metrics = {}
        for name in candidate_specs:
            if name == "rtn":
                recipe = [QuantizationModifier(targets="Linear", scheme=SCHEME, ignore=["lm_head"])]
            elif name == "gptq":
                recipe = [GPTQModifier(targets="Linear", scheme=SCHEME, ignore=["lm_head"])]
            else:
                recipe = [
                    AWQModifier(),
                    QuantizationModifier(targets="Linear", scheme=SCHEME, ignore=["lm_head"]),
                ]

            artifact_dir = ARTIFACT_ROOT / name
            gc.collect()
            torch.cuda.empty_cache()
            allocated_before = int(torch.cuda.memory_allocated())
            torch.cuda.reset_peak_memory_stats()
            model = load_model()
            started = time.perf_counter()
            oneshot(
                model=model,
                tokenizer=tokenizer,
                dataset=calibration,
                recipe=recipe,
                num_calibration_samples=CALIBRATION_SAMPLES,
                shuffle_calibration_samples=False,
                max_seq_length=MAX_SEQ_LENGTH,
                output_dir=str(artifact_dir),
                clear_sparse_session=True,
            )
            calibration_seconds = time.perf_counter() - started
            candidate_eval = evaluate_model(model)
            manifest = artifact_manifest(artifact_dir)
            peak_allocated = int(torch.cuda.max_memory_allocated())
            metrics[name] = {
                "calibration_seconds": calibration_seconds,
                "memory_isolation": "shared_process",
                "memory_comparison_valid": False,
                "allocated_before_bytes": allocated_before,
                "peak_allocated_bytes": peak_allocated,
                "peak_incremental_bytes": max(0, peak_allocated - allocated_before),
                "artifact_path": str(artifact_dir),
                "artifact_manifest": manifest,
                "token_weighted_nll": candidate_eval["token_weighted_nll"],
                "perplexity": candidate_eval["perplexity"],
                "evaluated_tokens": candidate_eval["evaluated_tokens"],
                "nll_ratio_vs_bf16": candidate_eval["token_weighted_nll"] / max(
                    1e-9, baseline_eval["token_weighted_nll"]
                ),
                "mean_greedy_prefix_agreement": mean_prefix_agreement(
                    baseline_eval["greedy_outputs"], candidate_eval["greedy_outputs"]
                ),
            }
            reset_session()
            del model, recipe
            gc.collect()
            torch.cuda.empty_cache()
            metrics[name]["allocated_after_cleanup_bytes"] = int(torch.cuda.memory_allocated())

        manifests_complete = all(
            item["artifact_manifest"]["has_config"]
            and item["artifact_manifest"]["has_weight_file"]
            and item["artifact_manifest"]["quantization_config"] is not None
            for item in metrics.values()
        )
        quality_candidates = {
            name: item for name, item in metrics.items()
            if item["nll_ratio_vs_bf16"] <= MAX_NLL_RATIO_VS_BF16
        }
        selected_name = min(
            quality_candidates or metrics,
            key=lambda name: (quality_candidates or metrics)[name]["token_weighted_nll"],
        )
        decision = (
            "accept_weight_ptq_candidate"
            if manifests_complete and selected_name in quality_candidates
            else "tune_or_reject_candidates"
        )
        result.update({
            "candidates": metrics,
            "mechanism_metrics": {
                "selected_candidate": selected_name,
                "selected_nll_ratio_vs_bf16": metrics[selected_name]["nll_ratio_vs_bf16"],
                "quality_candidates": sorted(quality_candidates),
                "artifact_manifests_complete": manifests_complete,
                "candidate_matrix_complete": len(metrics) == len(candidate_specs),
            },
            "evidence_level": "artifact_generation",
            "decision": decision,
        })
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

# Generate a candidate bundle only for the best-quality candidate that passes the gate; the other candidates keep their original artifacts and metrics.
result["handoff"] = {"status": "not_created", "candidate_bundle_path": None, "failure": None}
if result.get("decision") == "accept_weight_ptq_candidate":
    selected_candidate = result["mechanism_metrics"]["selected_candidate"]
    selected_artifact_dir = ARTIFACT_ROOT / selected_candidate
    try:
        candidate_bundle = build_candidate_bundle(
            result,
            candidate_name=selected_candidate,
            artifact_dir=selected_artifact_dir,
            project_root=REPO_ROOT,
            source_result_path=OUTPUT_PATH,
        )
        candidate_bundle_path = save_candidate_bundle(
            selected_artifact_dir / "candidate_bundle.json", candidate_bundle
        )
        result["handoff"] = {
            "status": "ready",
            "candidate": selected_candidate,
            "artifact_id": candidate_bundle["artifact_id"],
            "candidate_bundle_path": str(candidate_bundle_path),
            "consumer": "QUANT-ARTIFACT-GATE",
            "failure": None,
        }
    except Exception as exc:
        result["handoff"] = {
            "status": "failed",
            "candidate_bundle_path": None,
            "failure": {"type": type(exc).__name__, "message": str(exc)},
        }

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))

```

### 5.3 Read the candidate matrix

The read cell summarizes the model snapshot, data hashes, candidate quality, and artifact completeness, and displays the `candidate_bundle.json` of the candidate selected in this round. The candidate bundle centralizes the model identity, quantization configuration, quality metrics, and artifact location; reading the results does not download the model again or run compression.

```python
# 5.3 Only read the JSON saved in 5.2, and present it in layers by run identity, candidate matrix, and artifact status.
if OUTPUT_PATH.exists():
    saved = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    workload = saved.get("workload", {})
    dataset = saved.get("dataset", {})
    identity = {
        "run_mode": saved.get("run_mode"),
        "run_label": saved.get("run_label"),
        "model_id": workload.get("model_id"),
        "resolved_model_commit": workload.get("resolved_model_commit"),
        "calibration_ids_hash": dataset.get("calibration_ids_hash"),
        "evaluation_ids_hash": dataset.get("evaluation_ids_hash"),
        "failure": saved.get("failure"),
        "evidence_level": saved.get("evidence_level"),
        "decision": saved.get("decision"),
    }
    print("运行身份与决策")
    print(json.dumps(identity, ensure_ascii=False, indent=2))
    candidates = saved.get("candidates", {})
    print(f"\nRTN / GPTQ / AWQ 候选摘要（{len(candidates)} 个）")
    if not candidates:
        print("尚未生成候选；请结合 run_mode、failure.stage 与 decision 判断原因。")
    for name, metrics in candidates.items():
        manifest = metrics.get("artifact_manifest", {})
        print({
            "candidate": name,
            "token_weighted_nll": metrics.get("token_weighted_nll"),
            "nll_ratio_vs_bf16": metrics.get("nll_ratio_vs_bf16"),
            "greedy_prefix_agreement": metrics.get("mean_greedy_prefix_agreement"),
            "calibration_seconds": metrics.get("calibration_seconds"),
            "peak_incremental_bytes": metrics.get("peak_incremental_bytes"),
            "memory_comparison_valid": metrics.get("memory_comparison_valid"),
            "artifact_bytes": manifest.get("total_bytes"),
            "artifact_complete": bool(
                manifest.get("has_config")
                and manifest.get("has_weight_file")
                and manifest.get("quantization_config") is not None
            ),
        })
    mechanism_metrics = saved.get("mechanism_metrics", {})
    print("\n产物与显存证据")
    print({
        "selected_candidate": mechanism_metrics.get("selected_candidate"),
        "candidate_matrix_complete": mechanism_metrics.get("candidate_matrix_complete"),
        "artifact_manifests_complete": mechanism_metrics.get("artifact_manifests_complete"),
        "memory_comparison_valid": mechanism_metrics.get("memory_comparison_valid"),
    })
    print({"handoff": saved.get("handoff", {})})
else:
    print(f"等待 RTN / GPTQ / AWQ 产物结果：{OUTPUT_PATH}")

```

### 5.4 Interpret the calibration algorithm and the artifact evidence

First check the model commit, the data split hashes, and the three artifact manifests, then compare token-weighted NLL. RTN is the direct-quantization baseline; GPTQ or AWQ can only show that additional calibration statistics bring observable value if they achieve lower NLL under the same W4A16 representation. Greedy prefix agreement only serves as small-sample supporting evidence and cannot replace independent task quality. The best candidate that passes the gate generates a `quantization-artifact-candidate/v1` candidate bundle; the current evidence covers artifact generation and local quality, while loader compatibility, weight round-trip, and quantized kernels need to be verified in the target inference backend.

`default11` on an RTX 5070 Ti Laptop GPU, Qwen2.5-0.5B, and the fixed WikiText-2 split produced: BF16 token-weighted NLL of 3.393920; NLL ratios of 1.039188, 1.058645, and 1.094336 for GPTQ, AWQ, and RTN, with calibration times of about 9.21, 22.12, and 2.67 seconds. All three artifact manifests are complete, so GPTQ is the preferred candidate for loader compatibility and backend execution checks. This conclusion only covers quality and calibration cost under the same W4A16 convention; quantized kernels and Serving acceleration need separate measurement.

This experiment generates the candidates sequentially in the same Jupyter process, so `memory_comparison_valid=false`. The incremental peak and the post-cleanup residency are only used to diagnose the compression process and cannot serve as an absolute memory ranking among RTN, GPTQ, and AWQ. To compare calibration memory strictly, each candidate should be placed in a separate process.

| Observation item | Field read | Local conclusion | Cannot be extrapolated to |
|---|---|---|---|
| Identity and data | `resolved_model_commit`, the two `ids_hash` | The three candidates share the model snapshot and the fixed data split | Other models, corpora, or length distributions |
| Algorithm value | `token_weighted_nll`, `nll_ratio_vs_bf16` | GPTQ offers better local quality than AWQ and RTN | Final quality on an independent task set |
| Calibration cost | `calibration_seconds`, `peak_incremental_bytes` | GPTQ is slower than RTN but below this run's AWQ time | Absolute memory ranking in separate processes |
| Artifact contract | `artifact_manifest`, `artifact_manifests_complete` | The three configurations, quantization metadata, and weight files are complete | Loader compatibility and quantized kernel hits |
| Quality supporting evidence | `perplexity`, `mean_greedy_prefix_agreement`, `evaluated_tokens` | Perplexity and NLL support candidate ranking; prefix agreement is only supporting evidence | Open-ended generation quality and business accuracy |
| Decision | `selected_candidate`, `failure`, `evidence_level`, `decision` | GPTQ proceeds to target loader and backend execution checks | Serving throughput, latency, and deployment readiness |
## Related Reading

Use the original papers to fill in error compensation and the scale search, then check whether the generated artifact can be recognized by the target loader.

- [GPTQ original paper](https://arxiv.org/abs/2210.17323)
- [AWQ original paper](https://arxiv.org/abs/2306.00978)
- [LLM Compressor: GPTQ W4A16 example](https://github.com/vllm-project/llm-compressor/tree/main/examples/quantization_w4a16)
- [LLM Compressor: AWQ documentation and examples](https://github.com/vllm-project/llm-compressor/tree/main/examples/awq)
- [82. Quantization Artifact Evaluation Project](./82_Quantization_Artifact_Evaluation_Project.md)
