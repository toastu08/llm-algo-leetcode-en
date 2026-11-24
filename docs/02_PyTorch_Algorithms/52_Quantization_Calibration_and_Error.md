# 52. Quantization Calibration and Error | 量化校准范围与裁剪

**Difficulty:** Medium | **Environment:** CPU | **Tags:** `quantization`, `calibration range`, `clipping`, `error` | **Audience:** learners who want to understand how the quantization range is selected from data

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/52_Quantization_Calibration_and_Error.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

When the quantization range is too large, a few outliers force ordinary values to use only sparse integer codes; when the range is too small, clipping raises the saturation rate. The core of calibration is not to apply a formula but to make a verifiable choice between rounding error and clipping error.

This section generates candidate ranges from calibration data, then compares the recovery error and saturation rate on independent validation data, and selects from them a low-error range that satisfies the saturation-rate constraint.

**Keywords:** `calibration set`, `validation set`, `clipping quantile`, `rounding error`, `saturation rate`

## Prerequisite Reading

**Introduction:** First master integer codes, scale factors, and granularity, then learn how to generate range candidates from calibration data and select a clipping quantile on independent validation data.

- [Part 01 · 21 Quantization Theory](../01_Hardware_Math_and_Systems/21_Quantization_Theory_and_INT4_INT8.md)
- [Part 02 · 25 W8A16 Quantization](./25_Quantization_W8A16.md)

### Step 1: Why the calibration range changes the quantization grid

First fix symmetric INT8 and per-tensor granularity, and change only the calibration data. If the calibration values mainly fall in `[-2, 2]`, the quantization step is about `2 / 127`; if one outlier of `100` is added, the step expands to about `100 / 127`. The representation format does not change, but the effective code points available to ordinary values drop sharply.

| Calibration condition | Estimated range | Approximate scale factor | Impact on ordinary values |
|:---|:---|:---|:---|
| Regular samples `[-2, 2]` | 2 | 0.0157 | Finer grid, so ordinary values are reconstructed more accurately |
| Adding an outlier `100` | 100 | 0.7874 | Coarser grid, so the rounding error of ordinary values increases |
| Clipping the outlier | Less than 100 | Varies with the candidate quantile | Rounding error drops, but saturation may occur |

![Quantization calibration range and clipping search](../public/02_PyTorch_Algorithms/52_quantization_protocol.svg)

### Step 2: How outliers, rounding, and clipping form the error

Symmetric quantization uses the calibration range to determine the scale factor. If the absolute maximum is used directly, a few outliers widen the integer grid spacing, so most ordinary values can use only a few effective code points; active clipping can shrink the step, but values beyond the range incur clipping error. Therefore each candidate must record both the recovery error and the saturation ratio.

Symmetric quantization satisfies `scale = range / qmax`, `q = clamp(round(x / scale))`, and `x_hat = q × scale`. Here `range` can come from the absolute maximum or from a clipped statistical range.

| Error source | Cause | Observation metric | Common adjustment |
|:---|:---|:---|:---|
| Rounding error | A floating-point value cannot land on the integer grid | MSE, cosine similarity | Increase the bit width or refine granularity |
| Clipping error | A value exceeds the candidate range | Maximum error, saturation ratio | Adjust clipping or keep the outlier |
| Statistical shift | The calibration distribution does not match the target workload | Bucketed error, task quality | Replace or expand the calibration samples |

![Trade-off between the clipping range and the two kinds of quantization error](../public/02_PyTorch_Algorithms/52_clipping_error_tradeoff.svg)

### Step 3: How to select a clipping quantile on independent validation data

This section keeps the bit width and granularity fixed and searches only the clipping quantile. Each candidate's scale factor may be computed only from calibration values, and then the validation values that did not participate in range estimation are used to measure MSE and saturation rate. What you obtain this way is range-selection evidence, not memorization of the calibration samples.

The selection order is fixed: first eliminate candidates whose saturation rate exceeds the constraint, then choose the one with the lowest validation error from the feasible set.

| Search stage | Data used | Output |
|:---|:---|:---|
| Generate candidates | Calibration values | Quantile, range, scale factor |
| Validate candidates | Validation values | MSE, maximum error, saturation rate |
| Apply constraints | Validation metrics | Feasible set that satisfies the maximum saturation rate |
| Select the range | Feasible set | Clipping candidate with the lowest validation MSE |

### Step 4: Implement clipping-candidate evaluation and range search

The problem area fixes symmetric INT8 and per-tensor granularity. The skeleton handles input checks, error aggregation, and result fields; you need to estimate the scale factor from calibration values, quantize independent validation values with that scale factor, and complete the quantile search with a saturation-rate constraint.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Estimate the symmetric scale factor<br>`calibrate_symmetric_scale` | Estimate the symmetric scale factor from the absolute-value quantile of the calibration values | The quantile is valid, and the scale factor is finite and positive | Maximum range, 80% quantile, and an all-zero tensor |
| TODO 2: Evaluate a clipping candidate<br>`evaluate_clipping_candidate` | Quantize with the calibration range and evaluate on independent validation values | The scale factor must not be re-estimated from validation values; error and saturation rate are computed only on the validation side | Calibration/validation isolation, error, and saturation rate |
| TODO 3: Select a clipping candidate<br>`select_clipping_candidate` | Select the quantile with the lowest error under the saturation-rate constraint | Eliminate over-limit candidates first; on an MSE tie, prefer the higher quantile | No feasible candidate, candidate tie, and the best range |


```python
import torch

```


```python
def calibrate_symmetric_scale(
    values: torch.Tensor, qmax: int = 127, clipping_quantile: float = 1.0
) -> torch.Tensor:
    """Estimate the symmetric quantization range from the absolute-value quantile, and return a positive scale factor."""
    if values.numel() == 0 or qmax <= 0:
        raise ValueError("values must be non-empty and qmax must be positive")
    if not 0.0 < clipping_quantile <= 1.0:
        raise ValueError("clipping_quantile must be in (0, 1]")
    # TODO 1 (range estimation mechanism): estimate the quantile range on the flattened absolute values, then map it to qmax.
    # Note: an all-zero input must still return a positive scale factor; do not modify the original Tensor or keep the computation graph.
    # abs_values = ???        # the flattened absolute values that do not keep the computation graph.
    # calibrated_range = ???  # the range corresponding to clipping_quantile.
    # scale = ???             # a finite and positive symmetric scale factor.
    raise NotImplementedError("TODO 1: derive a positive symmetric scale")


def quantize_dequantize_symmetric(
    values: torch.Tensor, scale: torch.Tensor, qmax: int = 127
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Run the symmetric quantization loop, and return the integer codes, reconstructed values, and saturation ratio."""
    if qmax <= 0 or scale.numel() != 1 or scale.item() <= 0:
        raise ValueError("scale must be a positive scalar and qmax must be positive")
    raw_codes = torch.round(values / scale)
    saturation_rate = float((raw_codes.abs() > qmax).float().mean())
    codes = torch.clamp(raw_codes, -qmax, qmax).to(torch.int8)
    reconstructed = codes.to(values.dtype) * scale
    return codes, reconstructed, saturation_rate


def evaluate_clipping_candidate(
    calibration_values: torch.Tensor, validation_values: torch.Tensor, clipping_quantile: float
) -> dict[str, float]:
    """Estimate the scale factor from calibration only, and measure the error on validation."""
    if calibration_values.numel() == 0 or validation_values.numel() == 0:
        raise ValueError("calibration and validation values must be non-empty")
    # TODO 2 (data isolation mechanism): quantize the independent validation values with the calibration range.
    # Note: the two variables to fill in state "where the range comes from" and "where the error is measured", respectively.
    # scale = ???                              # estimated only from calibration_values.
    # _, reconstructed, saturation_rate = ???  # quantize only validation_values, and reuse the fixed scale.
    raise NotImplementedError("TODO 2: evaluate one clipping candidate")
    delta = validation_values.float() - reconstructed.float()
    return {
        "quantile": float(clipping_quantile), "scale": float(scale.item()),
        "mse": float(delta.square().mean()),
        "max_abs_error": float(delta.abs().max()),
        "saturation_rate": saturation_rate,
    }


def select_clipping_candidate(
    calibration_values: torch.Tensor, validation_values: torch.Tensor,
    quantile_candidates: list[float], max_saturation_rate: float,
) -> dict[str, float]:
    """Select the candidate with the lowest validation MSE from the candidates that satisfy the saturation-rate constraint."""
    if not quantile_candidates or not 0.0 <= max_saturation_rate <= 1.0:
        raise ValueError("quantiles must be non-empty and saturation limit must be in [0, 1]")
    candidates = [evaluate_clipping_candidate(
        calibration_values, validation_values, quantile
    ) for quantile in quantile_candidates]
    # TODO 3 (range selection mechanism): apply the saturation-rate constraint first, then sort stably by MSE and quantile.
    # Note: when there is no feasible candidate, fail explicitly; do not fall back to an arbitrary quantile.
    # feasible = ???  # the candidates that satisfy max_saturation_rate.
    # selected = ???  # the best candidate after stable sorting by MSE and quantile.
    raise NotImplementedError("TODO 3: select the best feasible clipping candidate")

```

### Test

The tests separately verify scale-factor estimation, the calibration/validation split, candidate metrics, the saturation-rate constraint, and quantile selection; each of the three mechanism TODOs has its own test entry point.


```python
def test_clipping_scale_contract() -> None:
    """TODO 1: A lower quantile narrows the range dominated by outliers, and an all-zero input still keeps a positive scale factor."""
    values = torch.tensor([-100.0, -1.0, 0.0, 1.0, 2.0])
    full_scale = calibrate_symmetric_scale(values, clipping_quantile=1.0)
    clipped_scale = calibrate_symmetric_scale(values, clipping_quantile=0.8)
    assert clipped_scale < full_scale
    assert calibrate_symmetric_scale(torch.zeros(4)).item() > 0


def test_candidate_uses_calibration_scale_on_validation() -> None:
    """TODO 2: The candidate scale factor comes from calibration, and the metrics are computed only on validation."""
    calibration = torch.tensor([-2.0, -1.0, 0.0, 1.0, 100.0])
    validation = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    candidate = evaluate_clipping_candidate(calibration, validation, 0.8)
    expected_scale = calibrate_symmetric_scale(calibration, clipping_quantile=0.8)
    assert candidate["scale"] == float(expected_scale)
    assert candidate["quantile"] == 0.8
    assert {"mse", "max_abs_error", "saturation_rate"} <= set(candidate)
    assert 0.0 <= candidate["saturation_rate"] <= 1.0


def test_clipping_search_selects_lowest_feasible_mse() -> None:
    """TODO 3: Satisfy the saturation-rate constraint first, then select the candidate with the lowest validation MSE."""
    calibration = torch.tensor([-8.0, -2.0, -1.0, 0.0, 1.0, 2.0, 8.0])
    validation = torch.tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])
    quantiles = [1.0, 0.9, 0.7]
    candidates = [evaluate_clipping_candidate(calibration, validation, q) for q in quantiles]
    feasible = [item for item in candidates if item["saturation_rate"] <= 0.30]
    selected = select_clipping_candidate(calibration, validation, quantiles, 0.30)
    assert selected == min(feasible, key=lambda item: (item["mse"], -item["quantile"]))


def test_no_feasible_clipping_candidate() -> None:
    """When every candidate exceeds the saturation-rate limit, it must fail explicitly."""
    try:
        select_clipping_candidate(
            torch.tensor([0.0, 1.0, 100.0]), torch.tensor([-100.0, 100.0]),
            [0.5], max_saturation_rate=0.0,
        )
    except RuntimeError as exc:
        assert "clipping candidate" in str(exc)
    else:
        raise AssertionError("no feasible clipping candidate must fail")


for test in (
    test_clipping_scale_contract,
    test_candidate_uses_calibration_scale_on_validation,
    test_clipping_search_selects_lowest_feasible_mse,
    test_no_feasible_clipping_candidate,
):
    test()
print("✅ clipping scale、validation 指标与 quantile 搜索测试通过。")

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please try to complete the code and pass the tests on your own first.<br>
> If you run into difficulties, look down at the reference code and the analysis.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis


```python
def calibrate_symmetric_scale(
    values: torch.Tensor, qmax: int = 127, clipping_quantile: float = 1.0
) -> torch.Tensor:
    """Estimate the symmetric quantization range from the absolute-value quantile, and return a positive scale factor."""
    if values.numel() == 0 or qmax <= 0:
        raise ValueError("values must be non-empty and qmax must be positive")
    if not 0.0 < clipping_quantile <= 1.0:
        raise ValueError("clipping_quantile must be in (0, 1]")
    # TODO 1 (range estimation mechanism): estimate the quantile range on the flattened absolute values, then map it to qmax.
    # Note: an all-zero input must still return a positive scale factor; do not modify the original Tensor or keep the computation graph.
    # abs_values = ???        # the flattened absolute values that do not keep the computation graph.
    # calibrated_range = ???  # the range corresponding to clipping_quantile.
    # scale = ???             # a finite and positive symmetric scale factor.
    abs_values = values.detach().float().abs().flatten()
    calibrated_range = torch.quantile(abs_values, clipping_quantile)
    scale = calibrated_range.clamp_min(torch.finfo(torch.float32).eps) / qmax
    return scale


def quantize_dequantize_symmetric(
    values: torch.Tensor, scale: torch.Tensor, qmax: int = 127
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Run the symmetric quantization loop, and return the integer codes, reconstructed values, and saturation ratio."""
    if qmax <= 0 or scale.numel() != 1 or scale.item() <= 0:
        raise ValueError("scale must be a positive scalar and qmax must be positive")
    raw_codes = torch.round(values / scale)
    saturation_rate = float((raw_codes.abs() > qmax).float().mean())
    codes = torch.clamp(raw_codes, -qmax, qmax).to(torch.int8)
    reconstructed = codes.to(values.dtype) * scale
    return codes, reconstructed, saturation_rate


def evaluate_clipping_candidate(
    calibration_values: torch.Tensor, validation_values: torch.Tensor, clipping_quantile: float
) -> dict[str, float]:
    """Estimate the scale factor from calibration only, and measure the error on validation."""
    if calibration_values.numel() == 0 or validation_values.numel() == 0:
        raise ValueError("calibration and validation values must be non-empty")
    # TODO 2 (data isolation mechanism): quantize the independent validation values with the calibration range.
    # Note: the scale factor is estimated only from calibration_values; validation_values is used only for error evaluation.
    scale = calibrate_symmetric_scale(calibration_values, clipping_quantile=clipping_quantile)
    _, reconstructed, saturation_rate = quantize_dequantize_symmetric(validation_values, scale)
    delta = validation_values.float() - reconstructed.float()
    metrics = {
        "quantile": float(clipping_quantile), "scale": float(scale.item()),
        "mse": float(delta.square().mean()),
        "max_abs_error": float(delta.abs().max()),
        "saturation_rate": saturation_rate,
    }
    return metrics


def select_clipping_candidate(
    calibration_values: torch.Tensor, validation_values: torch.Tensor,
    quantile_candidates: list[float], max_saturation_rate: float,
) -> dict[str, float]:
    """Select the candidate with the lowest validation MSE from the candidates that satisfy the saturation-rate constraint."""
    if not quantile_candidates or not 0.0 <= max_saturation_rate <= 1.0:
        raise ValueError("quantiles must be non-empty and saturation limit must be in [0, 1]")
    candidates = [evaluate_clipping_candidate(
        calibration_values, validation_values, quantile
    ) for quantile in quantile_candidates]
    # TODO 3 (range selection mechanism): apply the saturation-rate constraint first, then sort stably by MSE and quantile.
    # Note: when there is no feasible candidate, fail explicitly; do not fall back to an arbitrary quantile.
    # feasible = ???  # the candidates that satisfy max_saturation_rate.
    # selected = ???  # the best candidate after stable sorting by MSE and quantile.
    feasible = [candidate for candidate in candidates
                if candidate["saturation_rate"] <= max_saturation_rate]
    if not feasible:
        raise RuntimeError("no feasible clipping candidate")
    selected = min(feasible, key=lambda item: (item["mse"], -item["quantile"]))
    return selected

```

### Analysis

#### TODO 1: Estimate the symmetric scale factor

- A quantile smaller than 1 allows clipping a small number of outliers in exchange for a finer integer grid; all-zero calibration must still yield a valid scale factor.
- The answer computes the range with the absolute-value quantile and protects a zero range with the smallest positive number; the maximum-range, 80% quantile, and all-zero tests prove that the boundary holds.

#### TODO 2: Evaluate a clipping candidate

- The scale factor may come only from calibration values, and the error and saturation rate may be computed only on independent validation values.
- The answer reuses the calibration scale factor to quantize the validation values; the isolation, error, and saturation-rate tests prove that the validation data does not participate in calibration in reverse.

#### TODO 3: Select a clipping candidate

- Candidates must first pass the saturation-rate gate and then be selected by validation mean squared error; when the errors are equal, the higher quantile is preferred.
- The answer filters first and then sorts; the no-feasible-candidate, tie, and best-range tests prove that the constraint order and the selection rule hold.

## Related Reading

- [25. W8A16 Quantization](./25_Quantization_W8A16.md)
- [40. GPTQ and AWQ](./40_GPTQ_and_AWQ_Weight_Quantization.md)
- [53. Activation Quantization and SmoothQuant](./53_Activation_Quantization_and_SmoothQuant.md)
- [Hugging Face Transformers: Quantization](https://huggingface.co/docs/transformers/main/quantization/overview)
