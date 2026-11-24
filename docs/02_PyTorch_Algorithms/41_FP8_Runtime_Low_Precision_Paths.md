# 41. FP8 Runtime Low Precision Paths | FP8 运行时低精度路径
**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `quantization compression`, `FP8`, `runtime` | **Audience:** readers who understand quantization and matrix multiplication

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/41_FP8_Runtime_Low_Precision_Paths.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Weight quantization changes how parameters are stored and read; an FP8 runtime path further changes the data type combination among input activations, weights, accumulation, and output. Whether a low-precision format brings a benefit depends on whether the numerical range, scaling strategy, accumulation precision, and hardware execution path all hold at the same time.

This section analyzes in turn the objects that FP8 changes, the trade-offs among E4M3 / E5M2 and scaling strategies, and how to distinguish "the data type is available" from "native low-precision computation has occurred".

**Keywords:** `FP8`, `E4M3`, `E5M2`, `scaling strategy`, `runtime compute kernel`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) and runs [the Step 4 problems and tests](#mechanism-practice).
- **GPU measurement:** Uses `Q-CUDA-MECHANISM`; see [Step 5](#gpu-experiment) for the experiment environment, run configuration, and fixed workload.

---
## Prerequisite Reading

First establish the basics of quantized representation and dequantization, then compare how runtime FP8 and integer weight quantization differ in the objects they touch and where execution happens.

- [25. W8A16 Quantization](./25_Quantization_W8A16.md)
- [Optional: 52. Quantization Calibration and Error](./52_Quantization_Calibration_and_Error.md)

---
## Step 1: Which objects the FP8 runtime path changes

A single low-precision matrix multiplication involves at least four positions: input activations, weights, accumulation, and output. Merely storing weights as FP8 does not mean that activations also enter the computation as FP8, and it certainly does not mean the hardware executed a native FP8 compute kernel. When judging the runtime path, the representation format and the actual execution must be recorded separately.

| Object | Optional representation | Main risk | Evidence that must be recorded |
|---|---|---|---|
| Input activations | FP16 / BF16 / FP8 | Dynamic range changes with the workload | Input data type, source of the scaling factor |
| Weights | FP16 / BF16 / FP8 | Offline scaling factors affect model quality | Quantized artifact data type, scaling granularity |
| Accumulation | FP16 / BF16 / FP32 | Accumulated error or overflow | Accumulation data type |
| Output | FP16 / BF16 / FP8 | Downstream operator compatibility and re-quantization | Output data type, number of type conversions |
| Execution path | Native compute kernel / type conversion / floating-point fallback | Bit width changes without any performance gain | Compute kernel, execution backend, hardware capability |

![FP8 runtime objects and execution paths](../public/02_PyTorch_Algorithms/41_fp8_kv_quant_flow_cn.svg)
## Step 2: How the format and scaling jointly determine the representable range

E4M3 and E5M2 use 4/5 exponent bits and 3/2 mantissa bits respectively. The E4M3 here corresponds to E4M3FN, whose maximum finite value is 448; the maximum finite value of E5M2 is 57344. Different FP8 variants cannot be substituted for one another on the basis of their names alone. E4M3 trades more mantissa bits for local precision, while E5M2 uses more exponent bits to cover a larger dynamic range. The format defines the representable range, and the scaling factor determines how the current tensor is mapped into that range: static scaling reuses calibration statistics, dynamic scaling uses the current tensor range, and delayed scaling uses the historical absolute maximum to update the scaling factor for the next execution.

Let $f_{\max}$ be the maximum finite value of the selected FP8 format, and $a=\max_i|x_i|$ be the current or historical absolute maximum. Mapping the tensor into the format range can be written as

$$
s=\max\left(\frac{a}{f_{\max}},\varepsilon\right),\qquad
x_{\mathrm{fp8}}=\operatorname{cast}_{\mathrm{fp8}}(x/s),\qquad
\hat x=s\,\operatorname{cast}_{\mathrm{high}}(x_{\mathrm{fp8}}).
$$

$s$ is the restoration scale: divide by it before encoding, and multiply by it when restoring; some frameworks store its reciprocal, so the convention should be verified first when reading fields. $\varepsilon>0$ prevents an all-zero tensor from producing a zero scale. Values smaller than the smallest normal number enter the subnormal interval, where the step size no longer decreases with the exponent, and even smaller values are rounded to zero. The difference among static, dynamic, and delayed scaling lies in whether $a$ comes from a fixed calibration set, the current tensor, or a historical window.

| Dimension | Choice | Benefit | Risk and evidence |
|---|---|---|---|
| FP8 format | E4M3 / E5M2 | Trade-off between precision and dynamic range | Overflow rate, restoration error, accumulation data type |
| Static scaling | Fixed calibration statistics | Stable execution overhead | May saturate after workload drift |
| Dynamic scaling | Current tensor absolute maximum | Adapts to the current distribution | Statistics and fusion overhead |
| Delayed scaling | Historical absolute maximum window | Reduces synchronization and smooths fluctuations | Stale scale, window, and update frequency |
## Step 3: Which checks are needed from a data type declaration to a native compute kernel

That a framework can create an FP8 data type only proves that the representation and the interface are available. At runtime you should check in order the device capability, the execution backend and operator support, shape and layout constraints, compute kernel events, and paired performance metrics; if any condition is not met, the actual fallback path should be recorded.

| Actual path | What it already proves | What it does not yet prove | Follow-up action |
|---|---|---|---|
| CPU teaching simulation | Scaling and format error can be computed | GPU interface and compute kernel | Proceed to the environment preflight |
| Data type preflight | FP8 data types can be created and converted | Native low-precision matrix multiplication | Check the device and execution backend |
| Type conversion + high-precision computation | Inputs can be converted but the computation falls back | FP8 performance gain | Record the fallback, do not draw a speedup conclusion |
| Native FP8 compute kernel | The current operator and shape can execute | End-to-end model benefit | Compare quality, latency, and memory under a fixed workload |

![FP8 native execution and fallback decision](../public/02_PyTorch_Algorithms/41_fp8_execution_gate.svg)
<a id="mechanism-practice"></a>

## Step 4: Implement and verify the FP8 scaling and runtime path decision

The problem area uses a teaching-oriented FP8 grid to verify three mechanisms: generate a dynamic scaling factor from the tensor range, approximate rounding according to the format mantissa bits, and then decide the evidence path from device and execution backend conditions. The tests do not require a local FP8 GPU; the point is to verify the numerical mapping and the runtime admission logic.

| TODO / function | Mechanism to implement | Constraint that must hold | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Compute the dynamic scaling factor<br>`FP8RuntimeSim.compute_dynamic_scale` | Map the current tensor range to the finite range of the selected FP8 format | Use the restoration scale s; an all-zero input still yields a finite positive value | All-zero input and dynamic range |
| TODO 2: Perform the FP8 grid roundtrip<br>`FP8RuntimeSim.simulate_roundtrip` | Build a local quantization step from the mantissa bits and restore the floating-point approximation | Preserve the input shape and finite values; format differences are observable | Shape, finite values, and E4M3/E5M2 error |
| TODO 3: Decide the runtime evidence path<br>`FP8RuntimeSim.select_runtime_path` | Decide the evidence path from the device, data type, and kernel conditions | Only CUDA hitting a native kernel may claim the FP8 compute path | Native kernel, data type preflight, and CPU simulation combinations |

```python
from math import isfinite
import torch
import torch.nn as nn

```


```python
# The problem area blanks out only three mechanisms: FP8 scaling, format rounding, and runtime path selection.

class FP8RuntimeSim(nn.Module):
    """Simulate FP8 scaling in a teaching-oriented way, and distinguish whether the representation is available from whether a native compute kernel is available.

    `format_name` supports `e4m3` and `e5m2`. Simulates saturating rounding of finite numbers and the restoration scale; the matrix computation path is provided by external observation.
    """

    FORMAT_SPECS = {
        "e4m3": {"max_value": 448.0, "mantissa_bits": 3, "min_normal_exponent": -6},
        "e5m2": {"max_value": 57344.0, "mantissa_bits": 2, "min_normal_exponent": -14},
    }

    def __init__(self, format_name: str = "e4m3", eps: float = 1e-8):
        super().__init__()
        if format_name not in self.FORMAT_SPECS:
            raise ValueError(f"unsupported FP8 format: {format_name}")
        if not isfinite(eps) or eps <= 0:
            raise ValueError('eps must be finite and positive.')
        self.format_name = format_name
        self.eps = eps

    def compute_dynamic_scale(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the restoration scale s=max(absmax/fp8_max, eps); encoding divides by s and restoration multiplies by s."""
        if x.numel() == 0 or not x.is_floating_point() or not bool(torch.isfinite(x.float()).all()):
            raise ValueError('input must be nonempty floating point and finite in FP32.')
        fp8_max = self.FORMAT_SPECS[self.format_name]["max_value"]
        # TODO 1 (dynamic scaling): compute a safe absmax and obtain a finite positive scaling factor.
        # absmax = ???  # Absolute maximum of the current tensor.
        # scale = ???   # Restoration scale, which must match the formula in the body text.
        raise NotImplementedError("请完成 TODO 1：absmax、scale")
        return scale

    def simulate_roundtrip(self, x: torch.Tensor):
        """Build a teaching-oriented FP8 rounding grid from the mantissa bits in the scaled space."""
        scale = self.compute_dynamic_scale(x)
        x = x.detach().float()
        spec = self.FORMAT_SPECS[self.format_name]
        scaled = torch.clamp(x / scale, -spec["max_value"], spec["max_value"])
        magnitude = scaled.abs().clamp_min(2.0 ** spec["min_normal_exponent"])
        exponent = torch.floor(torch.log2(magnitude))
        # TODO 2 (format rounding): floor the exponent at the smallest normal number, and let the mantissa bits determine the step size; after rounding, saturate and multiply by the restoration scale.
        # step = ???            # Local step size for normal numbers; the subnormal interval uses a fixed minimum step size.
        # rounded_scaled = ???  # Clip to the finite range after rounding.
        # restored = ???        # Multiply by the restoration scale.
        raise NotImplementedError("请完成 TODO 2：step、rounded_scaled、restored")
        return restored, scale

    @staticmethod
    def select_runtime_path(device_type: str, dtype_available: bool, native_kernel: bool) -> str:
        """Interpret externally supplied capability and execution observations; this function does not run or probe the compute kernel."""
        if type(dtype_available) is not bool or type(native_kernel) is not bool:
            raise ValueError('capability and observation flags must be boolean.')
        if native_kernel and (device_type != 'cuda' or not dtype_available):
            raise ValueError('native observation requires CUDA and the target dtype.')
        # TODO 3 (runtime admission check): only CUDA with the execution backend hitting a native compute kernel can form compute kernel evidence.
        # path = ???  # Select the state from the device, dtype availability, and actual kernel observations.
        raise NotImplementedError("请完成 TODO 3：path")
        return path

    def summarize(self, x: torch.Tensor, *, device_type: str = "cpu", dtype_available: bool = False,
                  native_kernel: bool = False):
        """Summarize the numerical error and the external path observations; the simulation result is not treated as GPU evidence."""
        restored, scale = self.simulate_roundtrip(x)
        return {
            "format": self.format_name,
            "scale": float(scale),
            "scale_convention": "divide_before_cast_multiply_after_cast",
            "mse": float(torch.mean((x.float() - restored) ** 2)),
            "runtime_path": self.select_runtime_path(device_type, dtype_available, native_kernel),
        }
```


```python
# Mechanism tests: check the scaling factor, format rounding, error, and runtime admission checks separately.
def test_dynamic_scale_contract():
    """The dynamic scaling factor stays finite and positive for both ordinary and all-zero inputs."""
    sim = FP8RuntimeSim("e4m3")
    assert float(sim.compute_dynamic_scale(torch.tensor([-2.0, 0.0, 1.0]))) > 0
    assert torch.isfinite(sim.compute_dynamic_scale(torch.zeros(4)))
    torch.testing.assert_close(sim.compute_dynamic_scale(torch.tensor([-2.0, 0.0, 1.0])), torch.tensor(2.0 / 448))


def test_roundtrip_contract():
    """Teaching-oriented rounding preserves the shape, and the restored values are finite."""
    x = torch.tensor([[-2.0, -0.25, 0.0, 0.75, 3.0]])
    restored, scale = FP8RuntimeSim("e4m3").simulate_roundtrip(x)
    assert restored.shape == x.shape
    assert torch.isfinite(restored).all() and torch.isfinite(scale)


def test_format_precision_tradeoff():
    """Under the same input, the two formats produce comparable but not necessarily identical errors."""
    x = torch.linspace(-3.0, 3.0, 33)
    e4m3 = FP8RuntimeSim("e4m3").summarize(x)
    e5m2 = FP8RuntimeSim("e5m2").summarize(x)
    assert e4m3["mse"] >= 0 and e5m2["mse"] >= 0
    assert e4m3["format"] != e5m2["format"]


def test_runtime_path_contract():
    """Representation availability, a native compute kernel, and CPU simulation correspond to different evidence levels."""
    select = FP8RuntimeSim.select_runtime_path
    assert select("cuda", True, True) == "native_fp8_kernel"
    assert select("cuda", True, False) == "dtype_preflight"
    assert select("cpu", False, False) == "cpu_simulation"


def test_subnormal_grid_and_format_limits():
    """Subnormal numbers use a fixed minimum step size, and rounding does not exceed the maximum finite value."""
    for name, maximum, min_exponent, bits in [('e4m3', 448., -6, 3), ('e5m2', 57344., -14, 2)]:
        smallest = 2.0 ** (min_exponent - bits)
        x = torch.tensor([maximum, -maximum, 0., smallest / 4, smallest, 1.5 * smallest])
        restored, scale = FP8RuntimeSim(name).simulate_roundtrip(x)
        assert float(scale) == 1.0 and restored[3] == 0
        assert restored[4] == smallest and restored[5] == 2 * smallest
        assert float(restored.abs().max()) <= maximum


def test_invalid_values_and_inconsistent_observations():
    """Invalid values and mutually contradictory observations must not produce a passing state."""
    sim = FP8RuntimeSim()
    calls = [lambda: FP8RuntimeSim(eps=0), lambda: FP8RuntimeSim(eps=float('nan')),
             lambda: sim.simulate_roundtrip(torch.tensor([])),
             lambda: sim.simulate_roundtrip(torch.tensor([float('inf')])),
             lambda: sim.simulate_roundtrip(torch.tensor([1], dtype=torch.int64)),
             lambda: sim.select_runtime_path('cuda', False, True),
             lambda: sim.select_runtime_path('cpu', True, True)]
    for call in calls:
        try:
            call()
        except ValueError:
            pass
        else:
            raise AssertionError('invalid input or inconsistent observation should fail')


def run_fp8_runtime_tests():
    """Summarize the six groups of FP8 runtime mechanism tests."""
    for test in (test_dynamic_scale_contract, test_roundtrip_contract,
                 test_format_precision_tradeoff, test_runtime_path_contract,
                 test_subnormal_grid_and_format_limits, test_invalid_values_and_inconsistent_observations):
        test()
    print("✅ FP8 运行时机制测试通过：scale、格式舍入、误差和路径 gate 均已验证。")


run_fp8_runtime_tests()
```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Please try to complete the problem area and run the tests first; scroll down to the reference answer only when you need a hint.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code

```python
# The problem area blanks out only three mechanisms: FP8 scaling, format rounding, and runtime path selection.

class FP8RuntimeSim(nn.Module):
    """Simulate FP8 scaling in a teaching-oriented way, and distinguish whether the representation is available from whether a native compute kernel is available.

    `format_name` supports `e4m3` and `e5m2`. Simulates saturating rounding of finite numbers and the restoration scale; the matrix computation path is provided by external observation.
    """

    FORMAT_SPECS = {
        "e4m3": {"max_value": 448.0, "mantissa_bits": 3, "min_normal_exponent": -6},
        "e5m2": {"max_value": 57344.0, "mantissa_bits": 2, "min_normal_exponent": -14},
    }

    def __init__(self, format_name: str = "e4m3", eps: float = 1e-8):
        super().__init__()
        if format_name not in self.FORMAT_SPECS:
            raise ValueError(f"unsupported FP8 format: {format_name}")
        if not isfinite(eps) or eps <= 0:
            raise ValueError('eps must be finite and positive.')
        self.format_name = format_name
        self.eps = eps

    def compute_dynamic_scale(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the restoration scale s=max(absmax/fp8_max, eps); encoding divides by s and restoration multiplies by s."""
        if x.numel() == 0 or not x.is_floating_point() or not bool(torch.isfinite(x.float()).all()):
            raise ValueError('input must be nonempty floating point and finite in FP32.')
        fp8_max = self.FORMAT_SPECS[self.format_name]["max_value"]
        # TODO 1 (dynamic scaling): compute a safe absmax and obtain a finite positive scaling factor.
        absmax = x.detach().float().abs().max()
        scale = (absmax / fp8_max).clamp_min(self.eps)
        return scale

    def simulate_roundtrip(self, x: torch.Tensor):
        """Build a teaching-oriented FP8 rounding grid from the mantissa bits in the scaled space."""
        scale = self.compute_dynamic_scale(x)
        x = x.detach().float()
        spec = self.FORMAT_SPECS[self.format_name]
        scaled = torch.clamp(x / scale, -spec["max_value"], spec["max_value"])
        magnitude = scaled.abs().clamp_min(2.0 ** spec["min_normal_exponent"])
        exponent = torch.floor(torch.log2(magnitude))
        # TODO 2 (format rounding): floor the exponent at the smallest normal number, and let the mantissa bits determine the step size; after rounding, saturate and multiply by the restoration scale.
        step = torch.pow(2.0, exponent - spec["mantissa_bits"])
        rounded_scaled = (torch.round(scaled / step) * step).clamp(-spec["max_value"], spec["max_value"])
        restored = rounded_scaled * scale
        return restored, scale

    @staticmethod
    def select_runtime_path(device_type: str, dtype_available: bool, native_kernel: bool) -> str:
        """Interpret externally supplied capability and execution observations; this function does not run or probe the compute kernel."""
        if type(dtype_available) is not bool or type(native_kernel) is not bool:
            raise ValueError('capability and observation flags must be boolean.')
        if native_kernel and (device_type != 'cuda' or not dtype_available):
            raise ValueError('native observation requires CUDA and the target dtype.')
        # TODO 3 (runtime admission check): only CUDA with the execution backend hitting a native compute kernel can form compute kernel evidence.
        if device_type == "cuda" and dtype_available and native_kernel:
            path = "native_fp8_kernel"
        elif dtype_available:
            path = "dtype_preflight"
        else:
            path = "cpu_simulation"
        return path

    def summarize(self, x: torch.Tensor, *, device_type: str = "cpu", dtype_available: bool = False,
                  native_kernel: bool = False):
        """Summarize the numerical error and the external path observations; the simulation result is not treated as GPU evidence."""
        restored, scale = self.simulate_roundtrip(x)
        return {
            "format": self.format_name,
            "scale": float(scale),
            "scale_convention": "divide_before_cast_multiply_after_cast",
            "mse": float(torch.mean((x.float() - restored) ** 2)),
            "runtime_path": self.select_runtime_path(device_type, dtype_available, native_kernel),
        }
```

### Analysis

#### TODO 1: Compute the dynamic scaling factor

- The absolute maximum of the current tensor determines the scaling factor; an all-zero input must still yield a finite positive value.
- The restoration scale is absmax/fp8_max with a positive lower bound; encoding divides by it and restoration multiplies by it. The dynamic-range test checks the formula directly, avoiding confusion with the encoding multiple.

#### TODO 2: Perform the FP8 grid roundtrip

- The exponent bits determine the numerical interval, and the mantissa bits determine the local rounding step size within that interval.
- The subnormal interval uses a fixed minimum step size, and the result is clipped to the finite range after rounding; the tests for small values rounding to zero, boundaries, and formats constrain the grid.

#### TODO 3: Decide the runtime evidence path

- Only when a CUDA device, the target data type, and a native FP8 kernel are all satisfied can the FP8 compute path be claimed.
- The three conditions come from external capability checks and actual execution observations; contradictory inputs such as claiming native execution when the dtype is unavailable are rejected. The CPU branch decision itself does not produce GPU evidence.
<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment—verify FP8 storage and the compute path with torchao

The CPU problems confirm the relationships among the FP8 format, dynamic scaling, and external observations; the GPU experiment converts the same BF16 model into three torchao FP8 candidates and records physical storage, interface events, local numerical consistency, and execution time under Token workloads separately. Interface events are used to locate computation calls; confirming native FP8 further requires associating CUDA sub-kernels and actual types, and the performance gain is judged by paired timing.

| Learning question | Already confirmed on CPU | To confirm on GPU |
|---|---|---|
| Whether the FP8 data type, compute path, and performance gain are consistent | Range trade-offs of E4M3/E5M2, scaling error, and runtime admission conditions | Whether FP8 weights really shrink, whether dynamic candidates hit FP8 compute events, whether local values are stable, and which Token workloads gain execution benefit |

### 5.1 Environment, model, and fixed workload

This experiment uses `Q-CUDA-MECHANISM`. On the first run, first complete the [quantization mechanism GPU environment Quickstart](../topic_discussion/quantization_compression/quickstart.md#q-cuda-mechanism-quickstart); with an existing environment, just activate it, run the Profile preflight, and start JupyterLab from the same interpreter. If the preflight finds a proxy dependency or environment pollution, fix it through the troubleshooting entry in the Quickstart.

| Configuration layer | Fixed convention in this section | Modification rule |
|---|---|---|
| Runtime environment | `Q-CUDA-MECHANISM`; a single NVIDIA GPU that supports FP8 | Do not install alongside vLLM/SGLang environments; if the hardware or dependency preflight fails, do not proceed to timing |
| Model source | `Qwen/Qwen2.5-0.5B-Instruct`; the runtime automatically resolves an immutable commit | After changing the model, use a new run label, and the results must not be merged with the old model |
| Input matrix | 2 fixed prompts × Token counts 1, 32, 256 | After changing the prompts, the Token matrix, or the candidate set, increment the workload version |
| Paired variables | BF16 → FP8 weight-only / dynamic per-tensor / dynamic per-row | The four paths share the model commit, tokenization results, warmup, and repeat count |
| Measurement method | Tensor subclass physical storage, profiler events, logits cosine similarity, CUDA Event median/P95 | Judge storage, path, numbers, and performance separately; do not use a single metric in place of the other evidence |
| Result asset | `benchmarks/results/41_torchao_fp8_runtime_<run_label>.json` | Formal re-measurements use a unique run label; compare only results with the same workload version and measurement method |

This experiment does not download a separate dataset; it only downloads the fixed model and constructs exact Token-length inputs from two text passages. `dry_run` is used to check the configuration, and `real_gpu` executes the real candidate matrix; the run switch does not install dependencies or modify the environment automatically.

```python
# This cell sets the run mode, result label, model, and fixed workload; the Q-CUDA-MECHANISM preflight must pass before running.
# Learner entry point: an ordinary re-measurement usually modifies only these two items.
RUN_MODE = "dry_run"  # Default dry_run: only registers the plan; change to real_gpu to execute the real FP8 candidate matrix.
RUN_LABEL = "default"  # The default is default; use a unique label for a formal re-measurement to avoid overwriting old results.

# Model source: main is resolved automatically in 5.2 and recorded as the commit actually used by this run.
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # Single-GPU mechanism baseline; results must not be merged directly after changing the model.
MODEL_REVISION = "main"  # Requested Hub revision; a branch, tag, or commit hash may be given.

# Fixed experiment identity: increment the version when the protocol changes; do not encode the version into the stable ID.
ENVIRONMENT_PROFILE = "Q-CUDA-MECHANISM"  # The same-named Profile preflight must pass before running.
WORKLOAD_ID = "quant-fp8-runtime"  # Paired matrix of BF16 and the three torchao FP8 paths.
WORKLOAD_VERSION = "v3"  # v3 expands the physical storage of tensor subclasses and distinguishes numerical consistency from task quality.

# Input matrix: the same set of inputs is reused by the baseline and all candidates; no additional dataset is needed.
EVAL_PROMPTS = (
    "Explain why FP8 scaling affects numerical range.",
    "Compare weight-only and dynamic activation quantization.",
)
TOKEN_COUNTS = (1, 32, 256)  # Covers Decode-type, short Prefill-type, and longer Prefill-type workloads.
FP8_CANDIDATES = ("weight_only", "dynamic_per_tensor", "dynamic_per_row")
WARMUP_STEPS = 5  # Number of warmup iterations before timing each matrix point.
REPEAT_STEPS = 20  # Number of independent timing iterations per matrix point, used to compute the median and P95.
MIN_LOGIT_COSINE = 0.99  # Minimum local numerical consistency threshold between fixed-input logits and the BF16 baseline.
MEANINGFUL_MEDIAN_RATIO = 0.95  # A candidate median latency at most 95% of the baseline is recorded as a clear speedup.
STABLE_P95_RATIO = 1.00  # The candidate P95 is not higher than the baseline, avoiding an improvement in the median only.
SEED = 42  # Random state for fixed input expansion and candidate execution.

# Result asset: 5.1 only declares the repository-relative path; 5.2 locates the repository and creates directories.
OUTPUT_RELATIVE_PATH = f"benchmarks/results/41_torchao_fp8_runtime_{RUN_LABEL}.json"  # JSON for this round's FP8 paired matrix.
```

### 5.2 Environment preflight and paired FP8 execution

The execution cell first resolves the model commit, then checks dependencies, proxy transport, CUDA, and compute capability. Each candidate is constructed independently from the same BF16 snapshot; a failure is recorded only for the corresponding candidate and does not erase the valid results of other candidates. The profiler collects representative inputs to distinguish "FP8 weights have been stored" from "the FP8 compute kernel has executed".

```python
# 5.2 Read the unique configuration from 5.1, run the BF16/FP8 paired matrix, and save JSON.
from tools.notebook_runtime import package_version, proxy_transport_status, resolve_model_commit
from tools.project_runtime import resolve_project_root
from tools.quantization_runtime import model_storage_manifest

import gc
import importlib.metadata
import importlib.util
import json
import os
import platform
import statistics
from pathlib import Path

import torch


REPO_ROOT = resolve_project_root()
OUTPUT_PATH = REPO_ROOT / OUTPUT_RELATIVE_PATH


def percentile(values, q):
    """Compute a small-sample percentile with linear interpolation."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def benchmark_forward(model, inputs):
    """Measure the median, P95, and peak memory of a synchronized forward pass with CUDA Events."""
    with torch.inference_mode():
        for _ in range(WARMUP_STEPS):
            model(**inputs, use_cache=False, return_dict=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    latencies_ms = []
    logits = None
    with torch.inference_mode():
        for _ in range(REPEAT_STEPS):
            started = torch.cuda.Event(enable_timing=True)
            ended = torch.cuda.Event(enable_timing=True)
            started.record()
            logits = model(**inputs, use_cache=False, return_dict=True).logits
            ended.record()
            torch.cuda.synchronize()
            latencies_ms.append(float(started.elapsed_time(ended)))
    return {
        "latency_median_ms": statistics.median(latencies_ms),
        "latency_p95_ms": percentile(latencies_ms, 0.95),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }, logits.detach().float().cpu()


def profile_fp8_events(model, inputs):
    """Collect events whose names match; an interface event alone does not prove the CUDA sub-kernel and actual type."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        with torch.inference_mode():
            model(**inputs, use_cache=False, return_dict=True)
        torch.cuda.synchronize()
    names = sorted({event.key for event in prof.key_averages()})
    markers = ("scaled_mm", "float8", "fp8", "f8f8")
    return [name for name in names if any(marker in name.lower() for marker in markers)]


model_cache_env = os.getenv("HF_HUB_CACHE")
model_cache_dir = Path(model_cache_env) if model_cache_env else None
local_files_only = os.getenv("HF_HUB_OFFLINE", "0") == "1"
network = proxy_transport_status()
result = {
    "schema_version": "quantization-mechanism-gpu/v5",
    "chapter": "41",
    "run_mode": RUN_MODE,
    "run_label": RUN_LABEL,
    "environment_profile": ENVIRONMENT_PROFILE,
    "framework": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": package_version("transformers"),
        "torchao": package_version("torchao"),
    },
    "network": network,
    "hardware": {
        "cuda_available": torch.cuda.is_available(),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "total_memory_bytes": (
            int(torch.cuda.get_device_properties(0).total_memory)
            if torch.cuda.is_available() else None
        ),
        "compute_capability": (
            list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None
        ),
        "bf16_supported": (
            bool(torch.cuda.is_bf16_supported()) if torch.cuda.is_available() else False
        ),
    },
    "workload": {
        "id": WORKLOAD_ID,
        "version": WORKLOAD_VERSION,
        "model_id": MODEL_ID,
        "requested_model_revision": MODEL_REVISION,
        "resolved_model_commit": None,
        "revision_resolution_source": None,
        "prompts": list(EVAL_PROMPTS),
        "token_counts": list(TOKEN_COUNTS),
        "fp8_candidates": list(FP8_CANDIDATES),
        "warmup_steps": WARMUP_STEPS,
        "repeat_steps": REPEAT_STEPS,
        "seed": SEED,
        "run_label": RUN_LABEL,
    },
    "baseline": {"name": "bf16"},
    "candidates": {},
    "measurement_matrix": [],
    "mechanism_metrics": None,
    "failure": None,
    "evidence_level": "environment_preflight",
    "decision": "ready_to_measure",
}

if RUN_MODE == "real_gpu":
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("unsupported_hardware: CUDA 不可用")
        compute_capability = torch.cuda.get_device_capability(0)
        if compute_capability < (8, 9):
            raise RuntimeError(
                f"unsupported_hardware: 原生 FP8 需要 compute capability >= 8.9，当前为 {compute_capability}"
            )
        if result["framework"]["transformers"] is None or result["framework"]["torchao"] is None:
            raise RuntimeError("missing_dependency: real_gpu 需要 transformers 与 torchao")
        if network["proxy_scheme"] in {"socks", "socks5", "socks5h"} and not network["socks_support_available"]:
            raise RuntimeError("proxy_dependency: SOCKS 代理已启用，但缺少 socksio")

        from transformers import AutoModelForCausalLM, AutoTokenizer
        from torchao import quantize_
        from torchao.quantization import (
            Float8DynamicActivationFloat8WeightConfig,
            Float8WeightOnlyConfig,
            PerRow,
            PerTensor,
        )

        resolved_commit, resolution_source = resolve_model_commit(
            MODEL_ID, MODEL_REVISION, model_cache_dir, local_files_only
        )
        result["workload"]["resolved_model_commit"] = resolved_commit
        result["workload"]["revision_resolution_source"] = resolution_source
        torch.manual_seed(SEED)
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            revision=resolved_commit,
            cache_dir=model_cache_dir,
            local_files_only=local_files_only,
            use_fast=True,
        )

        def build_inputs(prompt, token_count):
            """Construct exact Token-length inputs from real text for reuse by all candidates."""
            token_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            if not token_ids:
                token_ids = [tokenizer.eos_token_id]
            repeated = (token_ids * ((token_count + len(token_ids) - 1) // len(token_ids)))[:token_count]
            input_ids = torch.tensor([repeated], device="cuda", dtype=torch.long)
            return {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}

        workloads = [
            {
                "prompt_index": prompt_index,
                "token_count": token_count,
                "inputs": build_inputs(prompt, token_count),
            }
            for prompt_index, prompt in enumerate(EVAL_PROMPTS)
            for token_count in TOKEN_COUNTS
        ]

        def load_model():
            """Construct an independent baseline or candidate from the same immutable BF16 snapshot."""
            return AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                revision=resolved_commit,
                cache_dir=model_cache_dir,
                local_files_only=local_files_only,
                dtype=torch.bfloat16,
            ).to("cuda").eval()

        baseline_model = load_model()
        baseline_rows = {}
        for workload in workloads:
            key = (workload["prompt_index"], workload["token_count"])
            metrics, logits = benchmark_forward(baseline_model, workload["inputs"])
            baseline_rows[key] = {"metrics": metrics, "logits": logits}
        result["baseline"] = {
            "name": "bf16",
            "storage_manifest": model_storage_manifest(baseline_model),
            "memory_scope": "same_process_peak_allocated",
        }
        del baseline_model
        gc.collect()
        torch.cuda.empty_cache()

        candidate_configs = {
            "weight_only": Float8WeightOnlyConfig(),
            "dynamic_per_tensor": Float8DynamicActivationFloat8WeightConfig(granularity=PerTensor()),
            "dynamic_per_row": Float8DynamicActivationFloat8WeightConfig(granularity=PerRow()),
        }
        rows = []
        summaries = {}
        for candidate_name in FP8_CANDIDATES:
            candidate = {
                "config_class": type(candidate_configs[candidate_name]).__name__,
                "status": "pending",
                "failure": None,
            }
            model = None
            try:
                model = load_model()
                quantize_(model, candidate_configs[candidate_name])
                probe_weight = model.model.layers[0].self_attn.q_proj.weight
                probe_type = type(probe_weight).__name__
                fp8_storage_observed = "float8" in probe_type.lower()
                kernel_events = profile_fp8_events(model, workloads[-1]["inputs"])
                native_kernel_observed = bool(kernel_events)
                requires_native_kernel = candidate_name.startswith("dynamic_")
                path_confirmed = native_kernel_observed if requires_native_kernel else fp8_storage_observed
                candidate.update({
                    "status": "completed",
                    "probe_weight_type": probe_type,
                    "storage_manifest": model_storage_manifest(model),
                    "fp8_storage_observed": fp8_storage_observed,
                    "native_fp8_kernel_observed": native_kernel_observed,
                    "kernel_events": kernel_events,
                    "requires_native_fp8_kernel": requires_native_kernel,
                    "path_confirmed": path_confirmed,
                })
                row_failures = []
                for workload in workloads:
                    key = (workload["prompt_index"], workload["token_count"])
                    try:
                        metrics, logits = benchmark_forward(model, workload["inputs"])
                        baseline_entry = baseline_rows[key]
                        raw_cosine = torch.nn.functional.cosine_similarity(
                            baseline_entry["logits"].flatten(), logits.flatten(), dim=0
                        ).item()
                        cosine = max(-1.0, min(1.0, raw_cosine))
                        median_ratio = metrics["latency_median_ms"] / max(
                            1e-9, baseline_entry["metrics"]["latency_median_ms"]
                        )
                        p95_ratio = metrics["latency_p95_ms"] / max(
                            1e-9, baseline_entry["metrics"]["latency_p95_ms"]
                        )
                        rows.append({
                            "candidate": candidate_name,
                            "prompt_index": workload["prompt_index"],
                            "token_count": workload["token_count"],
                            "status": "completed",
                            "logit_cosine": cosine,
                            "numerical_consistency_passed": cosine >= MIN_LOGIT_COSINE,
                            "baseline": baseline_entry["metrics"],
                            "candidate_metrics": metrics,
                            "latency_median_ratio": median_ratio,
                            "latency_p95_ratio": p95_ratio,
                            "meaningful_speedup": (
                                median_ratio <= MEANINGFUL_MEDIAN_RATIO
                                and p95_ratio <= STABLE_P95_RATIO
                            ),
                        })
                    except Exception as exc:
                        failure = {
                            "candidate": candidate_name,
                            "prompt_index": workload["prompt_index"],
                            "token_count": workload["token_count"],
                            "status": "failed",
                            "failure": {"type": type(exc).__name__, "message": str(exc)},
                        }
                        rows.append(failure)
                        row_failures.append(failure)
                candidate["row_failures"] = row_failures
                if row_failures:
                    candidate["status"] = "completed_with_row_failures"
            except Exception as exc:
                candidate.update({
                    "status": "failed",
                    "failure": {"type": type(exc).__name__, "message": str(exc)},
                    "path_confirmed": False,
                })
            finally:
                if model is not None:
                    del model
                gc.collect()
                torch.cuda.empty_cache()
            summaries[candidate_name] = candidate

        completed = [
            item for item in summaries.values()
            if item["status"] in {"completed", "completed_with_row_failures"}
        ]
        measured_rows = [row for row in rows if row.get("status") == "completed"]
        expected_cases = len(FP8_CANDIDATES) * len(workloads)
        matrix_complete = len(measured_rows) == expected_cases
        numerical_consistency_passed = bool(measured_rows) and all(
            row["numerical_consistency_passed"] for row in measured_rows
        )
        path_evidence_complete = len(completed) == len(FP8_CANDIDATES) and all(
            item.get("path_confirmed", False) for item in completed
        )
        faster_cases = sum(row["meaningful_speedup"] for row in measured_rows)
        result.update({
            "candidates": summaries,
            "measurement_matrix": rows,
            "mechanism_metrics": {
                "candidate_matrix_complete": matrix_complete,
                "numerical_consistency_passed": numerical_consistency_passed,
                "path_evidence_complete": path_evidence_complete,
                "meaningfully_faster_cases": faster_cases,
                "total_measured_cases": len(measured_rows),
                "expected_cases": expected_cases,
                "failed_cases": expected_cases - len(measured_rows),
                "memory_comparison_valid": False,
                "memory_note": "峰值来自同一进程的 allocated memory，只作局部诊断。",
            },
            "evidence_level": (
                "local_mechanism_benchmark_with_path_evidence"
                if path_evidence_complete else "local_mechanism_benchmark_partial_path_evidence"
            ),
            "decision": (
                "accept_mechanism_paths"
                if numerical_consistency_passed and path_evidence_complete and matrix_complete
                else "tune_or_fallback"
            ),
        })
    except Exception as exc:
        unsupported = str(exc).startswith("unsupported_hardware:")
        result.update({
            "failure": {"type": type(exc).__name__, "message": str(exc)},
            "evidence_level": "environment_preflight" if unsupported else "failed_real_gpu_attempt",
            "decision": "unsupported_hardware" if unsupported else "reject_until_environment_fixed",
        })

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
```

### 5.3 Read the paired experiment results

When reading, first check run failures and matrix completeness, then judge in the order of "physical storage → path evidence → local numerical consistency → median/P95 latency". `logit_cosine` only compares local values on fixed inputs and is not task quality; a latency ratio below 1 means the candidate is faster, and it is recorded as a speedup candidate only after both the median and P95 thresholds pass.

```python
# 5.3 Only reads the JSON saved by 5.2; does not re-run model loading or quantization.
import json

if OUTPUT_PATH.exists():
    saved_result = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    overview = {
        key: saved_result.get(key)
        for key in (
            "schema_version", "framework", "hardware", "workload",
            "mechanism_metrics", "failure", "evidence_level", "decision",
        )
    }
    print(json.dumps(overview, ensure_ascii=False, indent=2))

    baseline_manifest = saved_result.get("baseline", {}).get("storage_manifest") or {}
    baseline_bytes = baseline_manifest.get("physical_storage_bytes")
    print("\nFP8 候选路径摘要")
    for name, candidate in (saved_result.get("candidates") or {}).items():
        manifest = candidate.get("storage_manifest") or {}
        candidate_bytes = manifest.get("physical_storage_bytes")
        storage_reduction = (
            1.0 - candidate_bytes / baseline_bytes
            if baseline_bytes and candidate_bytes is not None else None
        )
        print({
            "candidate": name,
            "status": candidate.get("status"),
            "storage_reduction": (
                round(storage_reduction, 4) if storage_reduction is not None else None
            ),
            "bytes_by_dtype": manifest.get("bytes_by_dtype"),
            "fp8_storage_observed": candidate.get("fp8_storage_observed"),
            "native_fp8_kernel_observed": candidate.get("native_fp8_kernel_observed"),
            "path_confirmed": candidate.get("path_confirmed"),
            "failure": candidate.get("failure"),
        })

    print("\nFP8 候选 × Token 负载摘要")
    for row in saved_result.get("measurement_matrix") or []:
        print({key: row.get(key) for key in (
            "candidate", "prompt_index", "token_count", "status", "logit_cosine",
            "numerical_consistency_passed", "latency_median_ratio",
            "latency_p95_ratio", "meaningful_speedup", "failure",
        )})
else:
    print(f"等待 torchao FP8 配对结果：{OUTPUT_PATH}")
```

### 5.4 Interpret storage, path, numbers, and execution cost

First check `failure`, matrix completeness, and path evidence, then interpret physical storage, local numerical consistency, and execution time. An FP8 weight-only candidate only requires real FP8 storage to be formed; a dynamic candidate must additionally observe FP8 compute events. Even if the path holds, only when the median and P95 both pass the thresholds can it be recorded as a speedup candidate for the current workload.

In the local RTX 5070 Ti `default13` re-measurement of Qwen2.5-0.5B, all three candidates completed 18 matrix points; both the dynamic per-tensor and dynamic per-row paths observed `aten::_scaled_mm` operator events. This event supports that the scaled matrix multiplication interface was called; the current report does not associate its CUDA sub-kernels and actual input/accumulation types, so the event name alone cannot confirm that all layers use native FP8. The BF16 model's physical storage is about 942.29 MiB, and the three FP8 candidates are about 730.87–732.61 MiB, a reduction of about 22%. The model does not halve overall because some parameters still remain BF16 and the FP8 representation also requires scaling factors; the FP32 metadata for per-row scaling is about 1.74 MiB, while per-tensor scaling is less than 0.001 MiB.

Currently none of the three candidates forms a speedup on any Token workload; the median latency is about 2.32–5.33 times that of BF16. With a small model, batch=1, and Eager execution, the cost of dynamic scaling, tensor wrapping, type conversion, and operator dispatch exceeds the benefit of the FP8 matrix multiplication. At Token=256, all three candidates pass the local numerical consistency threshold, and short inputs are more sensitive; this phenomenon can only locate numerical differences and cannot replace task quality on an independent evaluation set.

Therefore, `tune_or_fallback` should be interpreted as: accept the evidence of FP8 storage and scaled matrix multiplication interface calls, the local numerical thresholds are not all passed, and it is not accepted as a performance candidate for the current small-model, single-request workload. To verify a speedup later, expand the matrix or batch size, enable compilation and fusion paths, or re-measure in a deployment backend that explicitly supports FP8.

| Observation item | Fields to read | Judgment in this section | What it cannot be extrapolated to |
|---|---|---|---|
| Physical representation | `storage_manifest`, `bytes_by_dtype` | Whether FP8 weights and scaling metadata are really formed and total storage decreases | Full quantized artifact size |
| Execution path | `kernel_events`, `path_confirmed` | Whether the current candidate observes the expected interface events; a native kernel requires associating CUDA sub-events and types | Other shapes, compilers, and deployment backends |
| Numerical consistency | `logit_cosine`, `numerical_consistency_passed` | Local output deviation on fixed inputs | Task quality on an independent dataset |
| Execution performance | median/P95 latency ratio, `meaningful_speedup` | Whether the current Token matrix forms a stable speedup candidate | Serving throughput, TTFT, TPOT, and P99 |
| Run peak | `peak_allocated_bytes`, `memory_comparison_valid` | Same-process local diagnosis | Independent-process capacity and maximum concurrency |
| Evidence and decision | `mechanism_metrics`, `evidence_level`, `decision` | Accept the paths, keep tuning, or fall back | Production deployment admission |
## Related Reading

- [FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433)
- [torchao Quantized Inference](https://docs.pytorch.org/ao/stable/workflows/inference.html)
- [Transformers torchao integration](https://huggingface.co/docs/transformers/main/quantization/torchao)
- [NVIDIA Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine/index.html)
- [54. KV Cache Quantization Strategies](./54_KV_Cache_Quantization_Strategies.md)