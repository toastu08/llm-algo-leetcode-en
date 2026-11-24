# 53. Activation Quantization and SmoothQuant | 激活量化与 SmoothQuant

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `quantization`, `activation`, `SmoothQuant` | **Audience:** readers who understand linear layers and quantization scaling

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/53_Activation_Quantization_and_SmoothQuant.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

When a whole layer's weights are represented with INT8, the error is small; why can the output error grow noticeably once the activations are also turned into INT8? In W8A8, W8 means 8-bit weights and A8 means 8-bit activations; it lowers the bit width on both sides at the same time, but the two value distributions are not symmetric: weights are usually fairly stable, while activations may show outliers in a few channels that are far larger than those in the other channels. SmoothQuant moves part of the quantization difficulty from the activations to the weights through a channel transform that keeps the linear-layer output unchanged.

This section compares the quantization error of outlier channels, equivalent smoothing, and different `alpha`, and judges whether range migration lowers the W8A8 output error or merely moves the error from the activation side to the weight side.

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) and runs [the Step 4 problems and tests](#mechanism-practice).
- **Framework check:** Uses [`Q-CPU`](../topic_discussion/quantization_compression/quickstart.md#q-cpu-quickstart) and runs [the framework function preservation check](#framework-check).
- **GPU measurement:** Uses `Q-CUDA-MECHANISM`; see [Step 5](#gpu-experiment) for the experiment environment, run configuration, and fixed workload.

---

## Prerequisite Reading

First understand quantized values, scale factors, and dequantization, then move on to the question "why are activations harder to quantize than weights".

- [52. Quantization Calibration and Error Control](./52_Quantization_Calibration_and_Error.md)
- [25. W8A16 Quantization](./25_Quantization_W8A16.md)

## Step 1: Identify the activation outlier channels that block W8A8

An activation is an intermediate value that the model produces for the current input. In the linear layer `Y = XWᵀ`, the last dimension of `X` and the input dimension of `W` denote the same set of channels. If the absolute-value range of a few activation channels is far larger than that of the remaining channels, per-tensor quantization uses one shared scale factor for the whole tensor; this activation scale factor must cover these outliers, so the integer code points available to ordinary channels shrink accordingly. To judge whether SmoothQuant is needed, compare per-channel ranges first rather than only the maximum of the whole tensor.

| Observation target | Statistic to record | Effect on W8A8 |
|---|---|---|
| Activation channels | Absolute maximum (`absmax`) on the calibration samples and its magnitude relative to ordinary channels | Determines the dynamic range of activation quantization |
| Weight input channels | `absmax` of each input channel | Determines how much range pressure can be absorbed |
| Linear-layer output | Error between the float output and the quantized output | Judges whether range migration is really effective |

![SmoothQuant global relationships](../public/02_PyTorch_Algorithms/53_smoothquant_overview.svg)

## Step 2: Migrate the quantization difficulty with an equivalent transform

Align the last dimension of $X$ with the input dimension of $W$, and choose $s_j>0$ for each input channel. Let $D_s=\operatorname{diag}(s)$; then

$$
XW^{\mathsf T}=(XD_s^{-1})(WD_s)^{\mathsf T}.
$$

This equality shows that smoothing only migrates the dynamic range and does not change the float linear-layer output. If $a_j=\max|X_{:j}|$ and $w_j=\max|W_{:j}|$, the common candidate is

$$
s_j=\frac{a_j^{\alpha}}{w_j^{1-\alpha}},\qquad 0\le\alpha\le1.
$$

$\alpha$ controls how the two sides share the range: ignoring the positive lower bound, the channel ranges after smoothing are $(a_jw_j)^{1-\alpha}$ and $(a_jw_j)^{\alpha}$ respectively. Therefore changing the strength does not guarantee that the absolute ranges of all channels move in the same direction, and it does not guarantee that the output error decreases monotonically either. Zero-range channels use a positive lower bound to protect the division; once the smoothing factor is determined, the same factor is reused on independent samples.

| `alpha` position | Change on the activation side | Change on the weight side | What to watch during calibration |
|---|---|---|---|
| Close to 0 | Keeps more of the product of the two ranges | Input-channel range approaches 1 | Whether activation outliers still dominate the error |
| Middle region | Both sides share the range | Both sides change together | Whether the end-to-end output error is the lowest |
| Close to 1 | Input-channel range approaches 1 | Absorbs more of the product of the two ranges | Whether the weight quantization error overtakes it |

![SmoothQuant equivalent smoothing mechanism](../public/02_PyTorch_Algorithms/53_smoothquant_mechanism.svg)

## Step 3: Check float equivalence, quantization error, and actual execution separately

The float output stays equivalent before and after smoothing, which shows that the channel transform did not change the linear function; it does not guarantee that the output error after rounding must be smaller. The respective reconstruction errors of the activations and the weights help locate the change, but in the end the linear-layer output still has to be compared: once the errors of both sides enter the multiplication they propagate together, so you cannot require both sides to decrease.

After selecting the smoothing strength on the calibration samples, fix the per-channel factor and check the output error on independent samples. The tutorial comparison restores the INT8 values to floating point and then runs the matrix multiplication; compressed-artifact generation, in turn, shows that the parameters and configuration can be saved. Real W8A8 speedup still needs the integer compute path of the target backend and timing of the complete call.

| Evidence | Question it answers | What to do on failure |
|---|---|---|
| Float equivalence error | Whether the linear function is preserved before and after the transform on the same input | Fix the broadcast dimension or the scaling direction |
| Reconstruction error on both sides and output error | Whether the output meets the preset tolerance after the error migration | Adjust the smoothing strength or granularity |
| Independent-sample error with a fixed factor | Whether the calibration choice applies to new inputs | Expand representative calibration inputs or keep high precision |
| Real execution and complete-call time | Whether the integer path is used and whether scaling and conversion cancel out the gain | Check the kernel, the fusion, and the target workload |

<a id="mechanism-practice"></a>

## Step 4: Implement channel smoothing and `alpha` calibration

The problem area keeps three mechanism decisions: compute the scale factor from the per-channel ranges, perform the range migration that keeps the linear layer equivalent, and select the `alpha` with the lowest output error from the candidate set. Quantization and dequantization are provided by the skeleton, so that the exercise stays focused on SmoothQuant itself.

| TODO / function | Mechanism to implement | Constraint that must hold | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Compute the per-channel smoothing factor<br>`SmoothQuantSimulator.channel_scale` | Generate the smoothing factor from the input-channel ranges of the activations and the weights | The two kinds of range must align to the same input channel, and the scale factor must be finite and positive | Shape, finite values, and outlier-channel response |
| TODO 2: Perform the equivalent range migration<br>`SmoothQuantSimulator.smooth` | Complete the activation division and the weight multiplication on the same input channel | The float linear-layer output must be equivalent before and after the transform | Broadcast shape and float output equivalence |
| TODO 3: Select the `alpha` with the lowest error<br>`SmoothQuantSimulator.select_alpha` | Select the `alpha` with the lowest W8A8 output error from the candidate set | Keep the complete records and the factor, and reuse the factor in the independent evaluation; an empty candidate set fails | Best candidate, invalid candidates, and error records |


```python
from math import isfinite
import torch
```


```python
# Problem area: complete the range migration and alpha calibration; quantization, dequantization, and result recording are provided by the skeleton.
class SmoothQuantSimulator:
    """Run SmoothQuant equivalent smoothing on input channels with a teaching W8A8 comparison.

    The last dimension of `activations` matches the input dimension of `weight`; `weight` has shape
    `[out_features, in_features]`. The output compares range migration and quantization error; floating point is restored before computing, and no integer kernel is executed. Step 5 generates the calibration artifact, and kernel evidence must be verified separately on the target backend.
    """

    def __init__(self, qmax: int = 127, eps: float = 1e-8):
        if type(qmax) is not int or not 1 <= qmax <= 127:
            raise ValueError('qmax must be an integer in [1, 127] for the INT8 container.')
        if not isfinite(eps) or eps <= 0:
            raise ValueError('eps must be finite and positive.')
        self.qmax = qmax
        self.eps = eps

    @staticmethod
    def _validate_inputs(activations, weight):
        """Check the input channels, the device, and the finite range required by the FP32 teaching computation."""
        if activations.ndim < 1 or weight.ndim != 2 or activations.numel() == 0 or weight.numel() == 0:
            raise ValueError('activations must be nonempty and weight must be a nonempty matrix.')
        if activations.shape[-1] != weight.shape[-1] or activations.device != weight.device:
            raise ValueError('inputs must share input channels and device.')
        for tensor in (activations, weight):
            if not tensor.is_floating_point() or not bool(torch.isfinite(tensor.float()).all()):
                raise ValueError('inputs must be floating point and finite in FP32.')

    def channel_scale(self, activations: torch.Tensor, weight: torch.Tensor, alpha: float):
        """Compute the smoothing scale factor from the per-input-channel ranges of the calibration activations and the weights."""
        self._validate_inputs(activations, weight)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError('alpha must be in [0, 1].')

        # TODO 1 (channel ranges): measure the input-channel absmax along the sample dimension and the output dimension respectively,
        # then compute s = act_max**alpha / weight_max**(1-alpha).
        # act_max = ???     # Absolute maximum of the activations for each input channel.
        # weight_max = ???  # Absolute maximum of the weights for each input channel.
        # scale = ???       # Smoothing factor that corresponds one-to-one to the input channels.
        raise NotImplementedError("TODO 1: compute channel ranges and smoothing scale")

    def smooth(self, activations: torch.Tensor, weight: torch.Tensor, alpha: float):
        """Return X/s, W*s, and s; the float linear-layer output must stay consistent before and after the transform."""
        scale = self.channel_scale(activations, weight, alpha)

        # TODO 2 (equivalent migration): divide the activations by the per-channel scale factor, and multiply the weights by the same scale factor along the input-channel dimension.
        # smooth_activations = ???
        # smooth_weight = ???
        raise NotImplementedError("TODO 2: smooth_activations, smooth_weight")
        return smooth_activations, smooth_weight, scale

    def _quantize_dequantize_per_tensor(self, tensor: torch.Tensor):
        """Run symmetric per-tensor INT8 quantization and immediately restore the tensor to floating point."""
        absmax = tensor.detach().float().abs().max().clamp_min(self.eps)
        scale = absmax / self.qmax
        quantized = torch.clamp(
            torch.round(tensor.float() / scale), -self.qmax, self.qmax
        ).to(torch.int8)
        return quantized.float() * scale

    def compare(self, activations: torch.Tensor, weight: torch.Tensor, alpha: float):
        """Return the float equivalence error and the teaching W8A8 output error for one alpha."""
        smooth_x, smooth_w, channel_scale = self.smooth(activations, weight, alpha)
        return self._record(activations, weight, smooth_x, smooth_w, channel_scale, alpha)

    def evaluate(self, activations: torch.Tensor, weight: torch.Tensor, channel_scale: torch.Tensor):
        """Reuse the calibration factor on independent samples, without re-measuring per-channel ranges or selecting alpha."""
        self._validate_inputs(activations, weight)
        if channel_scale.shape != (weight.shape[-1],) or channel_scale.device != weight.device:
            raise ValueError('scale must match input channels and device.')
        if not bool(torch.isfinite(channel_scale).all()) or not bool((channel_scale > 0).all()):
            raise ValueError('scale must be finite and positive.')
        smooth_x = activations.float() / channel_scale
        smooth_w = weight.float() * channel_scale.unsqueeze(0)
        return self._record(activations, weight, smooth_x, smooth_w, channel_scale, alpha=None)

    def _record(self, activations, weight, smooth_x, smooth_w, channel_scale, alpha):
        """Compute the reconstruction error; the matrix multiplication uses the restored FP32 values."""
        if not bool(torch.isfinite(smooth_x).all()) or not bool(torch.isfinite(smooth_w).all()):
            raise ValueError('smoothing exceeds the finite FP32 range.')
        reference = activations.float() @ weight.float().t()
        smooth_float = smooth_x.float() @ smooth_w.float().t()
        restored_x = self._quantize_dequantize_per_tensor(smooth_x)
        restored_w = self._quantize_dequantize_per_tensor(smooth_w)
        quantized_output = restored_x @ restored_w.t()
        return {
            'alpha': None if alpha is None else float(alpha),
            'channel_scale': channel_scale,
            'reference': reference,
            'smooth_float': smooth_float,
            'quantized_output': quantized_output,
            'equivalence_mse': float(torch.mean((reference - smooth_float) ** 2)),
            'activation_reconstruction_mse': float(torch.mean((smooth_x - restored_x) ** 2)),
            'weight_reconstruction_mse': float(torch.mean((smooth_w - restored_w) ** 2)),
            'quantized_mse': float(torch.mean((reference - quantized_output) ** 2)),
            'activation_absmax': float(smooth_x.abs().max()),
            'weight_absmax': float(smooth_w.abs().max()),
        }

    def select_alpha(self, activations: torch.Tensor, weight: torch.Tensor, candidates):
        """Compare candidate alphas and return the result with the lowest W8A8 output error together with all calibration records."""
        candidates = list(candidates)
        if not candidates:
            raise ValueError('candidates must not be empty.')

        records = [self.compare(activations, weight, alpha) for alpha in candidates]
        # TODO 3 (calibration selection): select the candidate with the lowest W8A8 output error from the existing records.
        # best = ???  # Complete candidate record with the smallest `quantized_mse`.
        raise NotImplementedError("TODO 3: select the record with the lowest quantized_mse")
        return {'best': best, 'records': records}

```

## Test

The tests do not judge whether a certain `alpha` is best for all models; they only verify the mechanism contract of the channel scale factor, the equivalent transform, and the quantization reconstruction.


```python
# Mechanism tests: cover per-channel ranges, equivalent migration, outlier response, and alpha calibration.
def make_smoothquant_fixture():
    """Build a fixed calibration sample that contains a conspicuous activation outlier channel."""
    activations = torch.tensor([
        [1.0, 120.0, 0.5, -1.0],
        [2.0, -90.0, -0.5, 0.5],
        [-1.0, 80.0, 1.5, 2.0],
    ])
    weight = torch.tensor([
        [1.0, 0.25, -2.0, 0.5],
        [-0.5, 0.50, 1.0, -1.5],
    ])
    return activations, weight


def test_channel_scale_contract_and_outlier_response():
    """Every input channel should get a positive scale factor, and the outlier activation channel should be smoothed more strongly."""
    activations, weight = make_smoothquant_fixture()
    scale = SmoothQuantSimulator().channel_scale(activations, weight, alpha=0.5)
    assert scale.shape == (activations.shape[-1],)
    assert torch.isfinite(scale).all() and torch.all(scale > 0)
    assert scale[1] > scale[0]


def test_smoothing_preserves_float_product():
    """XWᵀ and (X/s)(W*s)ᵀ should be equivalent on the float path."""
    torch.manual_seed(0)
    activations, weight = torch.randn(2, 3, 6), torch.randn(4, 6)
    result = SmoothQuantSimulator().compare(activations, weight, alpha=0.6)
    assert result['equivalence_mse'] < 1e-10


def test_smoothing_reduces_activation_peak_for_outlier_fixture():
    """A larger alpha should push down the activation peak of the fixed sample while allowing the weight range to rise."""
    activations, weight = make_smoothquant_fixture()
    sim = SmoothQuantSimulator()
    weak = sim.compare(activations, weight, alpha=0.0)
    strong = sim.compare(activations, weight, alpha=0.8)
    assert strong['activation_absmax'] < weak['activation_absmax']
    assert strong['weight_absmax'] > weak['weight_absmax']


def test_alpha_selection_returns_lowest_error_candidate():
    """The best candidate must come from the given set and have the lowest W8A8 output error in that set."""
    activations, weight = make_smoothquant_fixture()
    selection = SmoothQuantSimulator().select_alpha(activations, weight, [0.0, 0.5, 0.8])
    errors = [record['quantized_mse'] for record in selection['records']]
    assert selection['best']['alpha'] in {0.0, 0.5, 0.8}
    assert selection['best']['quantized_mse'] == min(errors)


def test_invalid_alpha_candidates_are_rejected():
    """Both an empty candidate set and an out-of-range alpha should raise an explicit error."""
    activations, weight = make_smoothquant_fixture()
    sim = SmoothQuantSimulator()
    try:
        sim.select_alpha(activations, weight, [])
        raise AssertionError('empty candidates should fail')
    except ValueError:
        pass
    try:
        sim.channel_scale(activations, weight, alpha=1.1)
        raise AssertionError('alpha outside [0, 1] should fail')
    except ValueError:
        pass


def test_frozen_scale_on_independent_inputs():
    """The factor is fixed after selection; independent inputs must not trigger a refit."""
    calibration, weight = make_smoothquant_fixture()
    sim = SmoothQuantSimulator()
    best = sim.select_alpha(calibration, weight, [0.0, 0.5, 0.8])['best']
    scale = best['channel_scale'].clone()
    held_out = torch.tensor([[3.0, -20.0, 1.0, 0.25]])
    result = sim.evaluate(held_out, weight, scale)
    assert torch.equal(scale, best['channel_scale'])
    torch.testing.assert_close(result['smooth_float'], held_out @ weight.T)
    assert result['alpha'] is None and result['quantized_mse'] >= 0
    assert result['activation_reconstruction_mse'] >= 0 and result['weight_reconstruction_mse'] >= 0
    assert not torch.allclose(scale, sim.channel_scale(held_out, weight, best['alpha']))


def test_zero_channels_and_invalid_inputs():
    """Zero channels stay equivalent; invalid INT8 containers, shapes, and finite ranges fail explicitly."""
    sim = SmoothQuantSimulator()
    for alpha in (0.0, 0.5, 1.0):
        result = sim.compare(torch.zeros(2, 3), torch.zeros(4, 3), alpha)
        assert result['equivalence_mse'] == 0 and result['quantized_mse'] == 0
    calls = [lambda: SmoothQuantSimulator(qmax=0), lambda: SmoothQuantSimulator(qmax=128),
             lambda: SmoothQuantSimulator(qmax=1.5), lambda: SmoothQuantSimulator(eps=float('nan')),
             lambda: sim.compare(torch.empty(0, 3), torch.ones(2, 3), .5),
             lambda: sim.compare(torch.ones(2, 3), torch.ones(3), .5),
             lambda: sim.compare(torch.full((1, 3), float('nan')), torch.ones(2, 3), .5),
             lambda: sim.compare(torch.ones(2, 3), torch.ones(2, 3), float('nan')),
             lambda: sim.evaluate(torch.ones(1, 3), torch.ones(2, 3), torch.zeros(3))]
    for call in calls:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError('invalid smoothing inputs should fail')


def run_smoothquant_tests():
    """Run the seven groups of SmoothQuant mechanism tests."""
    tests = (
        test_channel_scale_contract_and_outlier_response,
        test_smoothing_preserves_float_product,
        test_smoothing_reduces_activation_peak_for_outlier_fixture,
        test_alpha_selection_returns_lowest_error_candidate,
        test_invalid_alpha_candidates_are_rejected,
        test_frozen_scale_on_independent_inputs,
        test_zero_channels_and_invalid_inputs,
    )
    for test in tests:
        test()
    print('✅ SmoothQuant 机制测试通过：范围统计、等价迁移、误差转移与 alpha 选择均已验证。')


run_smoothquant_tests()

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please first try to complete the code yourself and get the tests passing.<br>
> If you run into difficulties, then scroll down to view the reference code and analysis.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Analysis

### Code


```python
# Reference answer: implement the range migration and alpha calibration; quantization, dequantization, and result recording are provided by the skeleton.
class SmoothQuantSimulator:
    """Run SmoothQuant equivalent smoothing on input channels with a teaching W8A8 comparison.

    The last dimension of `activations` matches the input dimension of `weight`; `weight` has shape
    `[out_features, in_features]`. The output compares range migration and quantization error; floating point is restored before computing, and no integer kernel is executed. Step 5 generates the calibration artifact, and kernel evidence must be verified separately on the target backend.
    """

    def __init__(self, qmax: int = 127, eps: float = 1e-8):
        if type(qmax) is not int or not 1 <= qmax <= 127:
            raise ValueError('qmax must be an integer in [1, 127] for the INT8 container.')
        if not isfinite(eps) or eps <= 0:
            raise ValueError('eps must be finite and positive.')
        self.qmax = qmax
        self.eps = eps

    @staticmethod
    def _validate_inputs(activations, weight):
        """Check the input channels, the device, and the finite range required by the FP32 teaching computation."""
        if activations.ndim < 1 or weight.ndim != 2 or activations.numel() == 0 or weight.numel() == 0:
            raise ValueError('activations must be nonempty and weight must be a nonempty matrix.')
        if activations.shape[-1] != weight.shape[-1] or activations.device != weight.device:
            raise ValueError('inputs must share input channels and device.')
        for tensor in (activations, weight):
            if not tensor.is_floating_point() or not bool(torch.isfinite(tensor.float()).all()):
                raise ValueError('inputs must be floating point and finite in FP32.')

    def channel_scale(self, activations: torch.Tensor, weight: torch.Tensor, alpha: float):
        """Compute the smoothing scale factor from the per-input-channel ranges of the calibration activations and the weights."""
        self._validate_inputs(activations, weight)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError('alpha must be in [0, 1].')

        # TODO 1 (channel ranges): measure the input-channel absmax along the sample dimension and the output dimension respectively,
        # then compute s = act_max**alpha / weight_max**(1-alpha).
        act_max = activations.detach().float().abs().reshape(-1, activations.shape[-1]).amax(dim=0).clamp_min(self.eps)
        weight_max = weight.detach().float().abs().amax(dim=0).clamp_min(self.eps)
        scale = (act_max.pow(alpha) / weight_max.pow(1.0 - alpha)).clamp_min(self.eps)
        if not bool(torch.isfinite(scale).all()) or not bool((scale > 0).all()):
            raise ValueError('smoothing scale must be finite and positive.')
        return scale

    def smooth(self, activations: torch.Tensor, weight: torch.Tensor, alpha: float):
        """Return X/s, W*s, and s; the float linear-layer output must stay consistent before and after the transform."""
        scale = self.channel_scale(activations, weight, alpha)

        # TODO 2 (equivalent migration): divide the activations by the per-channel scale factor, and multiply the weights by the same scale factor along the input-channel dimension.
        smooth_activations = activations.float() / scale
        smooth_weight = weight.float() * scale.unsqueeze(0)
        return smooth_activations, smooth_weight, scale

    def _quantize_dequantize_per_tensor(self, tensor: torch.Tensor):
        """Run symmetric per-tensor INT8 quantization and immediately restore the tensor to floating point."""
        absmax = tensor.detach().float().abs().max().clamp_min(self.eps)
        scale = absmax / self.qmax
        quantized = torch.clamp(
            torch.round(tensor.float() / scale), -self.qmax, self.qmax
        ).to(torch.int8)
        return quantized.float() * scale

    def compare(self, activations: torch.Tensor, weight: torch.Tensor, alpha: float):
        """Return the float equivalence error and the teaching W8A8 output error for one alpha."""
        smooth_x, smooth_w, channel_scale = self.smooth(activations, weight, alpha)
        return self._record(activations, weight, smooth_x, smooth_w, channel_scale, alpha)

    def evaluate(self, activations: torch.Tensor, weight: torch.Tensor, channel_scale: torch.Tensor):
        """Reuse the calibration factor on independent samples, without re-measuring per-channel ranges or selecting alpha."""
        self._validate_inputs(activations, weight)
        if channel_scale.shape != (weight.shape[-1],) or channel_scale.device != weight.device:
            raise ValueError('scale must match input channels and device.')
        if not bool(torch.isfinite(channel_scale).all()) or not bool((channel_scale > 0).all()):
            raise ValueError('scale must be finite and positive.')
        smooth_x = activations.float() / channel_scale
        smooth_w = weight.float() * channel_scale.unsqueeze(0)
        return self._record(activations, weight, smooth_x, smooth_w, channel_scale, alpha=None)

    def _record(self, activations, weight, smooth_x, smooth_w, channel_scale, alpha):
        """Compute the reconstruction error; the matrix multiplication uses the restored FP32 values."""
        if not bool(torch.isfinite(smooth_x).all()) or not bool(torch.isfinite(smooth_w).all()):
            raise ValueError('smoothing exceeds the finite FP32 range.')
        reference = activations.float() @ weight.float().t()
        smooth_float = smooth_x.float() @ smooth_w.float().t()
        restored_x = self._quantize_dequantize_per_tensor(smooth_x)
        restored_w = self._quantize_dequantize_per_tensor(smooth_w)
        quantized_output = restored_x @ restored_w.t()
        return {
            'alpha': None if alpha is None else float(alpha),
            'channel_scale': channel_scale,
            'reference': reference,
            'smooth_float': smooth_float,
            'quantized_output': quantized_output,
            'equivalence_mse': float(torch.mean((reference - smooth_float) ** 2)),
            'activation_reconstruction_mse': float(torch.mean((smooth_x - restored_x) ** 2)),
            'weight_reconstruction_mse': float(torch.mean((smooth_w - restored_w) ** 2)),
            'quantized_mse': float(torch.mean((reference - quantized_output) ** 2)),
            'activation_absmax': float(smooth_x.abs().max()),
            'weight_absmax': float(smooth_w.abs().max()),
        }

    def select_alpha(self, activations: torch.Tensor, weight: torch.Tensor, candidates):
        """Compare candidate alphas and return the result with the lowest W8A8 output error together with all calibration records."""
        candidates = list(candidates)
        if not candidates:
            raise ValueError('candidates must not be empty.')

        # TODO 3 (calibration selection): call compare one by one, and select the best candidate by quantized_mse.
        records = [self.compare(activations, weight, alpha) for alpha in candidates]
        best = min(records, key=lambda record: record['quantized_mse'])
        return {'best': best, 'records': records}

```

### Analysis

#### TODO 1: Compute the per-channel smoothing factor

- The activation range and the weight range must correspond to the same input channel, and the smoothing factor must be finite and positive.
- The answer aggregates the activation sample dimension and the weight output dimension respectively; the shape, finite-value, and outlier-channel tests prove that the channel semantics agree.

#### TODO 2: Perform the equivalent range migration

- After the activations are divided by the smoothing factor and the weight input channels are multiplied by the same factor, the float linear-layer output must stay unchanged.
- The answer completes the transform on both sides along the same input channel; the broadcast-shape and float-output tests prove that the range migration did not change the function.

#### TODO 3: Select the `alpha` with the lowest error

- Every candidate must keep a quantization-error record, and in the end the candidate with the lowest error on the current calibration samples is selected; the selected factor is used as a fixed factor on independent inputs.
- The answer evaluates the complete candidate set and then takes the minimum; the best-candidate test checks that the minimum is taken, and the independent-input test checks that the original factor is reused rather than refitted.

<a id="framework-check"></a>

## Framework Function Preservation Check (Optional)

The teaching linear layer and the miniature Llama from LLM Compressor each check the function preservation before and after smoothing. Both sides share the smoothing strength, but the model, the calibration activations, and the scale mapping differ, so the results cannot be interpreted as equality of per-channel factors or of the algorithm implementation.

| Check path | Controlled input | Comparison target | Pass condition |
|:---|:---|:---|:---|
| Teaching linear layer | Fixed random activations and weights, `alpha=0.5` | Float output before and after the transform | Outputs on the same input agree within tolerance |
| LLM Compressor miniature Llama | Fixed random seed and two calibration sequences, `alpha=0.5` | Target weights and logits before and after the transform | The weights change and are finite, and the logits of the same Token agree within tolerance |


```python
import importlib.metadata
import tempfile

from torch.utils.data import DataLoader
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from llmcompressor import oneshot, reset_session
from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier


def check_smoothquant_framework_conformance():
    """Check the function preservation of the teaching linear layer and of the framework model separately, without claiming that the two factors are equivalent."""
    torch.manual_seed(0)
    alpha = 0.5
    activations = torch.randn(4, 8)
    activations[:, 0] *= 12.0
    weight = torch.randn(6, 8)
    smooth_x, smooth_w, _ = SmoothQuantSimulator().smooth(activations, weight, alpha)
    local_before = activations @ weight.T
    local_after = smooth_x @ smooth_w.T

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "[PAD]": 1}, unk_token="[UNK]")),
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    config = LlamaConfig(
        vocab_size=64, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
        max_position_embeddings=32,
    )
    source_model = LlamaForCausalLM(config).eval()
    input_ids = torch.randint(0, config.vocab_size, (2, 8))
    with torch.no_grad():
        framework_before = source_model(input_ids=input_ids).logits.detach()
    calibration_loader = DataLoader([
        {"input_ids": row, "attention_mask": torch.ones_like(row)}
        for row in input_ids
    ], batch_size=1)
    original_weight = source_model.model.layers[0].self_attn.q_proj.weight.detach().clone()

    try:
        with tempfile.TemporaryDirectory(prefix="qcpu-smoothquant-") as model_dir:
            source_model.save_pretrained(model_dir)
            tokenizer.save_pretrained(model_dir)
            transformed_model = oneshot(
                model=model_dir, processor=tokenizer,
                recipe=[SmoothQuantModifier(smoothing_strength=alpha)],
                dataset=calibration_loader, num_calibration_samples=2,
                max_seq_length=8, save_compressed=False,
            ).eval()
            transformed_weight = transformed_model.model.layers[0].self_attn.q_proj.weight.detach()
            with torch.no_grad():
                framework_after = transformed_model(input_ids=input_ids).logits.detach()
    finally:
        reset_session()

    checks = {
        "local_transform_is_equivalent": bool(torch.allclose(local_before, local_after, atol=1e-5, rtol=1e-5)),
        "framework_weight_was_transformed": not torch.equal(original_weight, transformed_weight),
        "framework_weight_is_finite": bool(torch.isfinite(transformed_weight).all()),
        "framework_logits_are_preserved": bool(torch.allclose(framework_before, framework_after, atol=1e-5, rtol=1e-4)),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"框架函数保持检查失败：{failed}")
    return {
        "status": "passed",
        "check_kind": "independent_function_preservation",
        "cross_implementation_equivalence_claimed": False,
        "versions": {
            "torch": torch.__version__,
            "transformers": importlib.metadata.version("transformers"),
            "llmcompressor": importlib.metadata.version("llmcompressor"),
        },
        "checks": checks,
        "max_framework_logit_delta": float((framework_before - framework_after).abs().max()),
    }


framework_check = check_smoothquant_framework_conformance()
framework_check
```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment — verify SmoothQuant with LLM Compressor

The CPU problems explain activation outliers, range migration, and the role of `alpha`; the GPU experiment converts the same BF16 checkpoint into unsmoothed W8A8 and several SmoothQuant W8A8 artifacts, and compares token-weighted NLL, real layer input ranges, calibration cost, and artifact metadata.

### 5.1 Fix the experimental conditions and define the candidate matrix

This experiment uses `Q-CUDA-MECHANISM`. On the first run, first complete the [quantization mechanism GPU environment Quickstart](../topic_discussion/quantization_compression/quickstart.md#q-cuda-mechanism-quickstart); on an existing environment, run the Profile preflight before starting JupyterLab. Only when the preflight confirms environment contamination do you go to [environment isolation troubleshooting](../gpu_environment_assets.md#environment-isolation-troubleshooting).

The actual execution contains three categories and six paths. All paths fix the model and tokenizer revision, the WikiText-2 revision, the sample-drawing seed, the maximum sequence length, the BF16 baseline, the W8A8 scheme, the GPU, and the software environment; every quantization candidate is reloaded from the same BF16 checkpoint. The calibration set is fixed to 64 samples from train, candidate comparison is fixed to 64 samples from validation in the same order, and the sample ID hashes are saved with the results. The only independent variables are whether SmoothQuant is enabled and, when it is, `alpha`.

The four `alpha` values control the same kind of range allocation. `0.5` lets both sides share it, while `0.7`, `0.8`, and `0.9` gradually push the activation range of the input channels toward 1 and let the weights absorb more of the range product; the absolute range change also depends on the original channel statistics, and quality is not guaranteed to improve monotonically. Keep the other conditions fixed when comparing this set of candidates; to extend the search, modify `SMOOTHQUANT_ALPHA_CANDIDATES` in 5.1 and use a new run label and workload version.

`MODEL_REVISION="main"` means requesting the current main branch; 5.2 automatically resolves the actual commit once before the first load and lets the tokenizer, BF16, and all quantization candidates share that immutable snapshot. A formal re-measurement only needs a unique `RUN_LABEL`, and the JSON saves both the requested revision and the resolved commit. The validation results in this section are used to screen candidates and do not replace an independent test or Serving backend acceptance.

| Category | Result name | Smoothing setting | Low-precision setting | Role of this group |
|---|---|---|---|---|
| Float baseline | `bf16` | None | None | Establish the baseline for token-weighted NLL, generation output, and real layer input ranges |
| Unsmoothed quantization | `w8a8` | None | W8A8 PTQ | Expose the quality change when activation outliers enter W8A8 directly |
| SmoothQuant candidates | `smoothquant_alpha_0.5/0.7/0.8/0.9` | `0.5` balanced anchor → `0.7` moderate → `0.8` stronger → `0.9` aggressive | The same W8A8 PTQ as the unsmoothed group | Find the balance point between activation error and weight error along the same strength axis |


```python
# This cell sets the run mode, result label, model, and fixed workload; dry_run does not download the model or occupy the GPU.
# Learner entry point: an ordinary re-measurement usually only changes these two items.
RUN_MODE = "dry_run"  # Default dry_run: only register the plan; switch to real_gpu to download assets and run the complete candidate matrix.
RUN_LABEL = "default"  # Default default; a formal re-measurement changes it to a unique label and creates a separate artifact directory and JSON.

# Model source: main is resolved automatically in 5.2 and recorded as the commit actually used by this run.
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # Fixed model for the mechanism matrix; after changing it, results must not be merged directly.
MODEL_REVISION = "main"  # Requested Hub revision; a branch, tag, or commit hash may be filled in.

# Fixed experiment identity: an ordinary re-measurement keeps it unchanged, and only WORKLOAD_VERSION is incremented when the protocol changes.
ENVIRONMENT_PROFILE = "Q-CUDA-MECHANISM"  # Fixed environment identity; the Profile preflight with the same name must pass first.
WORKLOAD_ID = "quant-smoothquant-w8a8"  # Stable workload identity; the version is not encoded again in the ID.
WORKLOAD_VERSION = "v4"  # v4 builds the recipe temporarily per candidate and explicitly releases the compression session.

# Data protocol: the calibration set generates the quantization statistics, and the evaluation set compares candidate quality.
DATA_SOURCE = "huggingface"  # huggingface uses fixed Hub data; local_jsonl uses a registered offline copy.
DATASET_ID = "Salesforce/wikitext"  # Stable dataset identity; after changing it, a new experiment record must be created.
DATASET_CONFIG = "wikitext-2-raw-v1"  # WikiText-2 raw text configuration; determines the fields and the sample set.
DATASET_REVISION = "f776294184f13b8ff2337b3841cf9269a6216d1e"  # Fixed Hub commit to avoid sample drift.
CALIBRATION_SPLIT = "train"  # Only collects PTQ statistics and does not directly form a final quality conclusion.
EVALUATION_SPLIT = "validation"  # Fixed candidate comparison set; calibration statistics must not be written back into it.
CALIBRATION_SAMPLES = 64  # Number of calibration texts; a larger value improves statistical coverage and increases artifact generation time.
EVALUATION_SAMPLES = 64  # Number of token-weighted NLL samples; a larger value improves stability and increases execution time.
GENERATION_SAMPLES = 8  # Number of greedy prefix agreement samples; only an auxiliary diagnostic for NLL.
RANGE_AUDIT_SAMPLES = 8  # Number of input-range audit samples; only explains range migration and does not participate in alpha selection.
DATA_SEED = 42  # Fixed non-empty text sampling; the sample ID hash is saved with the results.
LOCAL_DATA_FILES = None  # Fill in JSONL paths or a split mapping only when DATA_SOURCE=local_jsonl.

# Candidate and decision protocol: the four values are ordered candidates of the same alpha hyperparameter, not four independent variables.
MAX_SEQ_LENGTH = 256  # tokenizer truncation limit, in units of Token; a larger value increases memory use and execution time.
MAX_NEW_TOKENS = 32  # Maximum new Token per generated sample; only affects the greedy agreement cost.
SMOOTHQUANT_ALPHA_CANDIDATES = (0.5, 0.7, 0.8, 0.9)  # Balanced→moderate→stronger→aggressive range migration strength.
MAX_NLL_RATIO_VS_BF16 = 1.10  # Upper limit of candidate NLL / BF16 NLL; the candidate is not accepted when it is exceeded.
MAX_NLL_RATIO_VS_W8A8 = 0.995  # Upper limit of SmoothQuant / ordinary W8A8 NLL, requiring an improvement of at least 0.5%.
RANGE_AUDIT_MODULES = (  # Fixed range audit modules; the module names must be checked as well when the model changes.
    "model.layers.0.self_attn.q_proj",  # Input range of the Attention Query projection.
    "model.layers.0.mlp.gate_proj",  # Input range of the MLP Gate projection.
    "model.layers.0.mlp.down_proj",  # Input range of the MLP Down projection and whether the transform covers it.
)
SEED = 42  # Fixes the PyTorch random state and the generation process; a formal re-measurement keeps it unchanged.

# Result assets: 5.1 only declares repository-relative paths; 5.2 locates the repository and creates the directories.
ARTIFACT_RELATIVE_PATH = f"benchmarks/artifacts/53_smoothquant/{RUN_LABEL}"  # Root directory of the quantized artifact for each alpha candidate.
OUTPUT_RELATIVE_PATH = f"benchmarks/results/53_llmcompressor_smoothquant_{RUN_LABEL}.json"  # JSON of this round's alpha matrix.

```

### 5.2 Run the BF16 / W8A8 / SmoothQuant alpha matrix

Each candidate is loaded independently from the same BF16 checkpoint and shares the calibration samples, the evaluation samples, and the range audit samples. The experiment first generates the unsmoothed W8A8 and then iterates over the four alphas; quality uses token-weighted NLL, and the generation agreement rate serves only as auxiliary small-sample evidence. The output saves the range summary, the calibration cost, and the quantized artifact manifest; these results cover range migration and local quality, while Serving throughput must be measured in the target inference backend.


```python
# 5.2 uses LLM Compressor to run real calibration, range audit, and compressed artifact generation.
from tools.notebook_runtime import hash_ids, package_version, proxy_transport_status, resolve_model_commit, stable_sample
from tools.project_runtime import resolve_project_root
from tools.quantization_runtime import artifact_manifest, mean_prefix_agreement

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
    "chapter": "53",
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
        "total_memory_bytes": (
            int(torch.cuda.get_device_properties(0).total_memory)
            if torch.cuda.is_available() else None
        ),
        "compute_capability": (
            list(torch.cuda.get_device_capability(0))
            if torch.cuda.is_available() else None
        ),
        "bf16_supported": (
            bool(torch.cuda.is_bf16_supported())
            if torch.cuda.is_available() else False
        ),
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
        "range_audit_samples": RANGE_AUDIT_SAMPLES,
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
        "smoothquant_alpha_candidates": list(SMOOTHQUANT_ALPHA_CANDIDATES),
        "max_nll_ratio_vs_bf16": MAX_NLL_RATIO_VS_BF16,
        "max_nll_ratio_vs_w8a8": MAX_NLL_RATIO_VS_W8A8,
        "range_audit_modules": list(RANGE_AUDIT_MODULES),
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
            network_status["proxy_scheme"]
            in {"socks", "socks4", "socks4a", "socks5", "socks5h"}
            and not network_status["socks_support_available"]
        ):
            raise ModuleNotFoundError(
                "检测到 SOCKS ALL_PROXY，但当前环境缺少 socksio。"
                "请安装 requirements/quantization.txt 后重启 Jupyter；"
                "如果不需要 SOCKS，可使用 "
                "`env -u all_proxy -u ALL_PROXY python -m jupyter lab` 启动。"
            )

        if ARTIFACT_ROOT.exists():
            raise FileExistsError(
                f"artifact 目录已存在：{ARTIFACT_ROOT}；请修改 RUN_LABEL 后复测"
            )

        execution_stage = "dependency_import"
        from datasets import load_dataset
        from llmcompressor import oneshot, reset_session
        from llmcompressor.modifiers.gptq import GPTQModifier
        from llmcompressor.modifiers.transform.smoothquant import SmoothQuantModifier
        from torch.nn import functional as F
        from torch.utils.data import DataLoader, Dataset as TorchDataset
        from transformers import AutoModelForCausalLM, AutoTokenizer

        execution_stage = "model_revision_resolution"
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

        execution_stage = "model_and_dataset_download"
        torch.manual_seed(SEED)
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            revision=loader_revision,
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

        execution_stage = "candidate_generation_and_evaluation"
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
                row["text"],
                padding=False,
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
                add_special_tokens=False,
            ),
            remove_columns=["text"],
        )

        class EvaluationTextDataset(TorchDataset):
            """Provide independent evaluation texts in the same order for all candidates."""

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
            """Load every candidate independently from the same BF16 checkpoint."""
            return AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                revision=loader_revision,
                cache_dir=model_cache_dir,
                local_files_only=local_files_only,
                dtype=torch.bfloat16,
                device_map="auto",
            ).eval()

        def model_device(model):
            """Return the device of the model's first parameter; in a 0.5B single-GPU experiment it should be CUDA."""
            return next(model.parameters()).device

        def collect_input_ranges(model):
            """Aggregate the channel ranges of the specified Linear inputs using the fixed evaluation texts."""
            modules = dict(model.named_modules())
            missing = [name for name in RANGE_AUDIT_MODULES if name not in modules]
            if missing:
                raise KeyError(f"范围审计模块不存在：{missing}")
            channel_maxima = {}
            hooks = []

            def make_hook(name):
                def hook(_module, args):
                    values = args[0].detach().float().abs()
                    dims = tuple(range(values.ndim - 1))
                    current = values.amax(dim=dims).cpu()
                    previous = channel_maxima.get(name)
                    channel_maxima[name] = (
                        current if previous is None else torch.maximum(previous, current)
                    )
                return hook

            for name in RANGE_AUDIT_MODULES:
                hooks.append(modules[name].register_forward_pre_hook(make_hook(name)))
            try:
                for index, text_batch in enumerate(evaluation_loader):
                    if index >= RANGE_AUDIT_SAMPLES:
                        break
                    batch = tokenizer(
                        text_batch[0],
                        return_tensors="pt",
                        truncation=True,
                        max_length=MAX_SEQ_LENGTH,
                    )
                    batch = {
                        key: value.to(model_device(model)) for key, value in batch.items()
                    }
                    with torch.inference_mode():
                        model(**batch)
            finally:
                for hook in hooks:
                    hook.remove()
            summary = {}
            for name, values in channel_maxima.items():
                summary[name] = {
                    "channels": int(values.numel()),
                    "absmax": float(values.max()),
                    "channel_absmax_median": float(values.median()),
                    "channel_absmax_p99": float(torch.quantile(values, 0.99)),
                }
            return summary

        def evaluate_model(model):
            """Return the token-weighted NLL, perplexity, and the greedy outputs of the fixed subset."""
            total_nll = 0.0
            total_tokens = 0
            generated = []
            for index, text_batch in enumerate(evaluation_loader):
                batch = tokenizer(
                    text_batch[0],
                    return_tensors="pt",
                    truncation=True,
                    max_length=MAX_SEQ_LENGTH,
                )
                batch = {
                    key: value.to(model_device(model)) for key, value in batch.items()
                }
                with torch.inference_mode():
                    logits = model(**batch).logits
                    shift_logits = logits[:, :-1, :].float()
                    shift_labels = batch["input_ids"][:, 1:]
                    token_mask = batch["attention_mask"][:, 1:].bool()
                    token_losses = F.cross_entropy(
                        shift_logits.reshape(-1, shift_logits.shape[-1]),
                        shift_labels.reshape(-1),
                        reduction="none",
                    ).reshape_as(shift_labels)
                    total_nll += float(token_losses[token_mask].sum())
                    total_tokens += int(token_mask.sum())
                    if index < GENERATION_SAMPLES:
                        output = model.generate(
                            **batch,
                            max_new_tokens=MAX_NEW_TOKENS,
                            do_sample=False,
                            pad_token_id=tokenizer.eos_token_id,
                        )
                        generated.append(
                            output[0, batch["input_ids"].shape[1]:]
                            .detach().cpu().tolist()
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
        baseline_allocated_before = int(torch.cuda.memory_allocated())
        torch.cuda.reset_peak_memory_stats()
        baseline_model = load_model()
        baseline_ranges = collect_input_ranges(baseline_model)
        baseline_evaluation = evaluate_model(baseline_model)
        baseline_peak_allocated = int(torch.cuda.max_memory_allocated())
        del baseline_model
        gc.collect()
        torch.cuda.empty_cache()
        baseline_allocated_after_cleanup = int(torch.cuda.memory_allocated())
        result["baseline"].update({
            "memory_isolation": "shared_process",
            "memory_comparison_valid": False,
            "allocated_before_bytes": baseline_allocated_before,
            "peak_allocated_bytes": baseline_peak_allocated,
            "peak_incremental_bytes": max(
                0, baseline_peak_allocated - baseline_allocated_before
            ),
            "allocated_after_cleanup_bytes": baseline_allocated_after_cleanup,
            "token_weighted_nll": baseline_evaluation["token_weighted_nll"],
            "perplexity": baseline_evaluation["perplexity"],
            "evaluated_tokens": baseline_evaluation["evaluated_tokens"],
            "input_range_audit": baseline_ranges,
        })

        # Keep only the candidate parameters and do not hold executed Modifier/recipe objects across rounds.
        candidate_specs = [("w8a8", None)] + [
            (f"smoothquant_alpha_{alpha:.1f}", alpha)
            for alpha in SMOOTHQUANT_ALPHA_CANDIDATES
        ]

        candidate_metrics = {}
        for name, alpha in candidate_specs:
            recipe = [
                GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"])
            ]
            if alpha is not None:
                recipe.insert(
                    0,
                    SmoothQuantModifier(smoothing_strength=alpha),
                )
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
            candidate_ranges = collect_input_ranges(model)
            candidate_evaluation = evaluate_model(model)
            nll = candidate_evaluation["token_weighted_nll"]
            nll_ratio = nll / max(
                1e-9, baseline_evaluation["token_weighted_nll"]
            )
            range_ratios = {
                module_name: {
                    "absmax_ratio_vs_bf16": (
                        candidate_ranges[module_name]["absmax"]
                        / max(1e-12, baseline_ranges[module_name]["absmax"])
                    ),
                    "p99_ratio_vs_bf16": (
                        candidate_ranges[module_name]["channel_absmax_p99"]
                        / max(
                            1e-12,
                            baseline_ranges[module_name]["channel_absmax_p99"],
                        )
                    ),
                }
                for module_name in RANGE_AUDIT_MODULES
            }
            manifest = artifact_manifest(artifact_dir)
            peak_allocated = int(torch.cuda.max_memory_allocated())
            candidate_metrics[name] = {
                "calibration_seconds": calibration_seconds,
                "memory_isolation": "shared_process",
                "memory_comparison_valid": False,
                "allocated_before_bytes": allocated_before,
                "peak_allocated_bytes": peak_allocated,
                "peak_incremental_bytes": max(0, peak_allocated - allocated_before),
                "artifact_path": str(artifact_dir),
                "artifact_manifest": manifest,
                "token_weighted_nll": nll,
                "perplexity": candidate_evaluation["perplexity"],
                "evaluated_tokens": candidate_evaluation["evaluated_tokens"],
                "nll_ratio_vs_bf16": nll_ratio,
                "mean_greedy_prefix_agreement": mean_prefix_agreement(
                    baseline_evaluation["greedy_outputs"],
                    candidate_evaluation["greedy_outputs"],
                ),
                "input_range_audit": candidate_ranges,
                "input_range_ratio_vs_bf16": range_ratios,
            }
            # oneshot resets once according to clear_sparse_session; it is reset explicitly again here,
            # and then the model and recipe of this round are deleted to avoid Modifier state persisting across candidates.
            reset_session()
            del model, recipe
            gc.collect()
            torch.cuda.empty_cache()
            candidate_metrics[name]["allocated_after_cleanup_bytes"] = int(
                torch.cuda.memory_allocated()
            )

        unsmoothed = candidate_metrics["w8a8"]
        for name, metrics in candidate_metrics.items():
            metrics["nll_ratio_vs_w8a8"] = (
                metrics["token_weighted_nll"]
                / max(1e-9, unsmoothed["token_weighted_nll"])
            )
        smooth_candidates = {
            name: metrics for name, metrics in candidate_metrics.items()
            if name.startswith("smoothquant_alpha_")
        }
        feasible_smooth = {
            name: metrics for name, metrics in smooth_candidates.items()
            if metrics["nll_ratio_vs_bf16"] <= MAX_NLL_RATIO_VS_BF16
        }
        selected_pool = feasible_smooth or smooth_candidates
        selected_name = min(
            selected_pool,
            key=lambda name: selected_pool[name]["token_weighted_nll"],
        )
        selected = smooth_candidates[selected_name]
        smooth_vs_w8a8 = selected["nll_ratio_vs_w8a8"]
        smooth_quality_ok = (
            selected["nll_ratio_vs_bf16"] <= MAX_NLL_RATIO_VS_BF16
        )
        unsmoothed_quality_ok = (
            unsmoothed["nll_ratio_vs_bf16"] <= MAX_NLL_RATIO_VS_BF16
        )
        smooth_beats_w8a8 = smooth_vs_w8a8 <= MAX_NLL_RATIO_VS_W8A8
        manifests_complete = all(
            metrics["artifact_manifest"]["has_config"]
            and metrics["artifact_manifest"]["has_weight_file"]
            and metrics["artifact_manifest"]["quantization_config"] is not None
            for metrics in candidate_metrics.values()
        )

        if not manifests_complete:
            decision = "tune_or_reject_candidates"
        elif smooth_quality_ok and (smooth_beats_w8a8 or not unsmoothed_quality_ok):
            decision = "accept_smoothquant_candidate"
        elif unsmoothed_quality_ok:
            decision = "prefer_unsmoothed_w8a8_candidate"
        else:
            decision = "tune_or_reject_candidates"

        result.update({
            "candidates": candidate_metrics,
            "mechanism_metrics": {
                "selected_smoothquant_candidate": selected_name,
                "selected_nll_ratio_vs_bf16": selected["nll_ratio_vs_bf16"],
                "selected_nll_ratio_vs_unsmoothed_w8a8": smooth_vs_w8a8,
                "smoothquant_quality_check_passed": smooth_quality_ok,
                "unsmoothed_w8a8_quality_check_passed": unsmoothed_quality_ok,
                "smoothquant_improvement_check_passed": smooth_beats_w8a8,
                "artifact_manifests_complete": manifests_complete,
                "candidate_matrix_complete": len(candidate_metrics)
                == 1 + len(SMOOTHQUANT_ALPHA_CANDIDATES),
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

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(result, ensure_ascii=False, indent=2))

```

### 5.3 Read the W8A8 and alpha candidate matrix

The read cell first shows the environment, the data split, and the final decision, and then lists the token-weighted NLL, the quality ratios, the range changes, and the artifact completeness of the unsmoothed W8A8 and the four SmoothQuant candidates item by item, without reloading the model.


```python
# 5.3 only reads the JSON saved by 5.2 and does not download the model or run compression again.
if OUTPUT_PATH.exists():
    saved = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    overview = {
        key: saved.get(key)
        for key in (
            "schema_version",
            "run_mode",
            "run_label",
            "framework",
            "network",
            "hardware",
            "dataset",
            "workload",
            "baseline",
            "mechanism_metrics",
            "failure",
            "evidence_level",
            "decision",
        )
    }
    print(json.dumps(overview, ensure_ascii=False, indent=2))
    candidates = saved.get("candidates", {})
    print(f"\nW8A8 / SmoothQuant 候选摘要（{len(candidates)} 个）")
    if not candidates:
        print("尚未生成候选；请结合 run_mode、failure.stage 与 decision 判断原因。")
    for name, metrics in candidates.items():
        manifest = metrics.get("artifact_manifest", {})
        print({
            "candidate": name,
            "token_weighted_nll": metrics.get("token_weighted_nll"),
            "nll_ratio_vs_bf16": metrics.get("nll_ratio_vs_bf16"),
            "nll_ratio_vs_w8a8": metrics.get("nll_ratio_vs_w8a8"),
            "greedy_prefix_agreement": metrics.get("mean_greedy_prefix_agreement"),
            "peak_incremental_bytes": metrics.get("peak_incremental_bytes"),
            "allocated_after_cleanup_bytes": metrics.get(
                "allocated_after_cleanup_bytes"
            ),
            "memory_comparison_valid": metrics.get(
                "memory_comparison_valid"
            ),
            "artifact_bytes": manifest.get("total_bytes"),
            "artifact_complete": bool(
                manifest.get("has_config")
                and manifest.get("has_weight_file")
                and manifest.get("quantization_config") is not None
            ),
            "range_ratio_vs_bf16": metrics.get("input_range_ratio_vs_bf16"),
        })
else:
    print(f"等待 W8A8 / SmoothQuant alpha 矩阵结果：{OUTPUT_PATH}")

```

### 5.4 Interpret range migration, quantized artifacts, and quality proxies

First confirm that the data split hashes, the candidate matrix, and the artifact manifest are complete, then compare the token-weighted NLL of the unsmoothed W8A8 and of each `alpha`. SmoothQuant is accepted as a candidate artifact only when it meets the BF16 quality ceiling and reaches the preset improvement over the unsmoothed W8A8; the real layer range ratios explain where the improvement comes from, and the greedy prefix agreement rate serves only as auxiliary small-sample evidence.

The local v4 result selects `smoothquant_alpha_0.5`: its NLL ratio against BF16 is about 1.0022, and against the unsmoothed W8A8 about 0.9903. The input ranges of `q_proj` and `gate_proj` shrink noticeably, while `down_proj` stays essentially unchanged, which shows that range migration differs by module. The greedy prefix agreement rate of the selected candidate is about 0.1289, far more sensitive than NLL, so it cannot be used alone as a quality gate.

The memory fields in a shared process serve a diagnostic purpose and do not participate in alpha selection. In the local v4 re-measurement, `peak_incremental_bytes` is about 1.38 GB for all five candidates, but `allocated_after_cleanup_bytes` still grows by about 0.99 GB per round; temporarily building the recipe, `reset_session()`, garbage collection, and `empty_cache()` all fail to release every live tensor reference. This shows that what grows is state left over across rounds by the compression execution chain, not that a larger alpha needs more memory. `empty_cache()` can only return cache blocks that no live tensor references, so it cannot fix this kind of residue. To compare candidate peak memory strictly, each candidate should run in a separate process; this section only uses the incremental peak to describe the cost of generating one round and uses the post-cleanup residency to check whether the shared process accumulates state. Final quality, Serving throughput, and latency still need independent data and a compatible backend for re-measurement.

| Observation | Field read | Question judged |
|---|---|---|
| Data isolation | `calibration_ids_hash`, `evaluation_ids_hash` | Whether calibration and evaluation use fixed and mutually exclusive sample sets |
| alpha selection | `selected_smoothquant_candidate`, `selected_nll_ratio_vs_bf16` | Which alpha achieves the lowest token-weighted NLL within the BF16 quality constraint |
| Relative gain | `nll_ratio_vs_w8a8`, `selected_nll_ratio_vs_unsmoothed_w8a8` | Whether each alpha and the selected candidate beat the unsmoothed W8A8 |
| Range migration | `input_range_audit`, `input_range_ratio_vs_bf16` | Whether the input absolute range of the real Attention/MLP layers changes as expected |
| Quality auxiliary evidence | `perplexity`, `mean_greedy_prefix_agreement`, `evaluated_tokens` | Whether the NLL improvement comes with an observable change in generation |
| Single-round generation cost | `calibration_seconds`, `peak_incremental_bytes` | How much time and peak memory the current candidate adds on top of the existing process state; not the peak of a separate process |
| Shared-process residue | `allocated_before_bytes`, `allocated_after_cleanup_bytes`, `memory_isolation`, `memory_comparison_valid` | Whether the live memory keeps growing after cleanup; if marked as not comparable, absolute peaks cannot be compared across candidates |
| Artifact contract | `artifact_manifest`, `artifact_manifests_complete` | Whether the configuration, the quantization metadata, and the weight files are complete |
| Decision | `decision` | Accept the SmoothQuant candidate, keep the unsmoothed W8A8 candidate, or continue tuning and reject |

## Related Reading

- [SmoothQuant original paper](https://arxiv.org/abs/2211.10438)
- [LLM Compressor: oneshot entry point](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/entrypoints/oneshot/)
- [LLM Compressor: W8A8 SmoothQuant example](https://github.com/vllm-project/llm-compressor/tree/main/examples/quantization_w8a8_int8)
- [SmoothQuant open-source implementation](https://github.com/mit-han-lab/smoothquant)
- [40. GPTQ and AWQ Weight Quantization](./40_GPTQ_and_AWQ_Weight_Quantization.md)
