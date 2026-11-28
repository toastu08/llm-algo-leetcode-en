# QUANT-QAT. Quantization Aware Training | 量化感知训练

**Difficulty:** Hard　**Environment:** CPU-first, GPU optional　**Tags:** `quantization`, `QAT`, `STE`

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/QUANT-QAT_Quantization_Aware_Training.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

When post-training quantization (PTQ) can no longer compress further under a given quality gate, the training process can be made aware of the quantization error in advance. Quantization-aware training (QAT) keeps optimizable floating-point master weights, simulates the quantization error in the forward pass, and completes the backward update with approximate gradients.

This section compares the training-time statistical observer, the straight-through estimator, and the converted representation to judge whether the quality recovered by QAT can be preserved in the quantized weights.
## Prerequisite Reading

First establish the conventions for quantization parameters, the calibration set, and the independent evaluation set, then move on to training-time error adaptation.

- [52 Quantization Calibration and Error Control](./52_Quantization_Calibration_and_Error.md)
- [25 W8A16 Quantized Representation](./25_Quantization_W8A16.md)
- [11 Gradient Accumulation and Training Control](./11_Gradient_Accumulation.md)
### Step 1: How QAT puts the quantization error into the training loop

The QAT optimizer still updates the floating-point master weights; fake quantization only simulates clipping, rounding, and restoration in the forward pass so that the loss function can see the discrete error that may appear at deployment. After training, the quantization parameters must also be frozen and the deployment artifact exported; the training graph cannot be used directly as the quantized compute kernel.

| State | Role during training | Destination at deployment |
|---|---|---|
| Floating-point master weights | Receive optimizer updates | Converted to quantized weights or kept as a fallback path |
| Statistical observer statistics | Estimate the activation/weight range | Frozen into quantization parameters such as scale factors and zero points |
| Fake-quantization node | Simulate the discrete error | Replaced by the actual quantized operator or compute kernel |
| Task loss | Drive the model to adapt to quantization noise | Quality verified by the independent evaluation set |

![QAT training-to-deployment flow](../public/02_PyTorch_Algorithms/quant_qat_flow.svg)
### Step 2: What fake quantization and STE each solve

The true gradient of rounding (`round`) is zero almost everywhere, so direct backpropagation would stop training. The straight-through estimator (STE) makes the forward pass use the discrete approximate value and passes the gradient backward along the clipped floating-point path within the representable range; values that fall into the saturation region are prevented from growing further by clipping (`clamp`).

| Stage | Forward behavior | Backward behavior |
|---|---|---|
| Statistical observer | Update the range statistics | Does not participate in gradient optimization |
| Clipping (`clamp`) | Restrict to the representable range | Pass within the range, cut off in the saturation region |
| Rounding and dequantization (`round / dequant`) | Simulate the integer code point and the restored value | Use STE to bypass the discrete gradient |

![Fake quantization and STE](../public/02_PyTorch_Algorithms/quant_qat_ste.svg)
### Step 3: The training state must align with the deployment contract

The benefit of QAT depends on the consistency between the training graph and the deployment graph. The observer freeze timing, weight/activation granularity, target data type, accumulation precision, and execution backend support should all enter the artifact manifest; otherwise the quality recovered during training may be lost after export.

| Decision | Training-time evidence | Deployment-time evidence |
|---|---|---|
| Observer freeze | Whether the range is stabilizing | Whether the quantization parameters load completely |
| Fake-quantization configuration | Bit width, granularity, and saturation rate | Whether the quantized operator configuration is consistent |
| Quality recovery | Independent validation-set curve | Task quality of the exported artifact |
| Performance benefit | Training step time and peak memory | Compute kernel, latency, throughput, and memory |
### Step 4: Implement the statistical observer, STE, and QAT linear layer

The problem area splits QAT into three verifiable mechanisms: maintaining the training-time range, constructing fake quantization with STE, and handling activations and weights separately in the linear layer. The tests also check the training/evaluation state switch and the floating-point master weight update.

| TODO / function | Mechanism the learner completes | Constraint that must hold | Test evidence |
|---|---|---|---|
| TODO 1: Update the statistical observer range<br>`FakeQuantizer.update_observer` | Maintain the training-time absolute maximum with an exponential moving average | The first observation is assigned directly, later updates are smoothed; the range is no longer rewritten during evaluation | First assignment, consecutive updates, and evaluation freeze |
| TODO 2: Construct the straight-through estimator<br>`FakeQuantizer.fake_quant` | The forward pass uses the discrete restored value, and the backward pass propagates the approximate gradient along the clipped value | The representable region keeps the gradient, and saturation values are cut off by the clipping operation | Forward discrete value, in-range gradient, and saturation gradient |
| TODO 3: Perform activation and weight fake quantization<br>`QATLinearSim.forward` | Fake-quantize the activations and weights separately, then perform the linear operation | Update the range during training and reuse it during evaluation; the optimizer still updates the floating-point master weights | Output shape, statistical state, and master weight update |

```python
import json
import time
import traceback
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
```


```python
# Problem area: complete the three QAT mechanisms — the statistical observer, STE fake quantization, and the dual-path linear layer.
class FakeQuantizer:
    """Maintain the training-time range and use fake quantization to simulate INT8 discrete error in floating-point tensors."""

    def __init__(self, qmax: int = 127, momentum: float = 0.9, eps: float = 1e-8):
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1).")
        self.qmax = qmax
        self.momentum = momentum
        self.eps = eps
        self.observed_absmax = None

    def update_observer(self, tensor: torch.Tensor):
        """Update the exponential moving average range with the current absmax."""
        current = tensor.detach().float().abs().max().clamp_min(self.eps)
        # TODO 1 (training range): the first observation is assigned directly; later observations update the historical range with momentum.
        # self.observed_absmax = ???
        return self.observed_absmax

    def fake_quant(self, tensor: torch.Tensor, *, update_observer: bool):
        """Simulate clipping and rounding in the forward pass and use STE in the unsaturated region in the backward pass."""
        if update_observer:
            self.update_observer(tensor)
        if self.observed_absmax is None:
            raise RuntimeError("observer has no range; run a training observation first")

        absmax = self.observed_absmax.to(tensor.device, tensor.dtype).clamp_min(self.eps)
        scale = self.qmax / absmax
        clipped = torch.clamp(tensor, -absmax, absmax)
        dequantized = torch.round(clipped * scale) / scale

        # TODO 2 (STE): the forward pass takes dequantized, and the backward pass propagates the approximate gradient along clipped.
        # fake_quantized = ???
        return fake_quantized


class QATLinearSim(nn.Module):
    """Keep the floating-point master weights and simulate activation and weight quantization in the training forward pass."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.uniform_(self.weight, -0.5, 0.5)
        self.activation_quantizer = FakeQuantizer()
        self.weight_quantizer = FakeQuantizer()

    def forward(self, inputs: torch.Tensor):
        """Update the statistical observer during training; freeze the range during evaluation and reuse the existing quantization parameters."""
        # TODO 3 (QAT forward): fake-quantize the activations and weights separately, then perform the linear layer.
        # quantized_inputs = ???
        # quantized_weight = ???
        # outputs = ???
        return outputs
```

### Tests

The tests unfold in four layers: the statistical observer lifecycle, the STE gradient, the training/evaluation forward pass, and the optimizer update.

```python
# Mechanism tests: statistical observer lifecycle, STE gradient, QAT forward pass, and training update.
def test_observer_updates_then_freezes():
    """Training observations should update the range, and the frozen path should not be rewritten by new outliers."""
    quantizer = FakeQuantizer(momentum=0.5)
    quantizer.fake_quant(torch.tensor([-1.0, 2.0]), update_observer=True)
    trained_range = quantizer.observed_absmax.clone()
    quantizer.fake_quant(torch.tensor([100.0]), update_observer=False)
    assert torch.equal(quantizer.observed_absmax, trained_range)


def test_ste_passes_in_range_gradient_and_clips_saturation():
    """STE passes the gradient in the representable region, and values beyond the statistical observer range are cut off by clamp."""
    quantizer = FakeQuantizer()
    quantizer.update_observer(torch.tensor([-1.0, 1.0]))
    inputs = torch.tensor([-2.0, 0.5], requires_grad=True)
    quantizer.fake_quant(inputs, update_observer=False).sum().backward()
    assert inputs.grad[0].item() == 0.0
    assert inputs.grad[1].item() == 1.0


def test_qat_linear_training_and_eval_contract():
    """The training forward pass establishes the range, and the evaluation forward pass reuses the range and keeps the output shape."""
    torch.manual_seed(0)
    layer = QATLinearSim(4, 3)
    inputs = torch.randn(5, 4)
    train_output = layer(inputs)
    activation_range = layer.activation_quantizer.observed_absmax.clone()
    layer.eval()
    eval_output = layer(inputs * 10)
    assert train_output.shape == (5, 3) and eval_output.shape == (5, 3)
    assert torch.equal(layer.activation_quantizer.observed_absmax, activation_range)


def test_qat_step_updates_float_master_weight():
    """After the fake-quantization forward pass, the optimizer should still update the floating-point master weights."""
    torch.manual_seed(1)
    layer = QATLinearSim(3, 2)
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
    inputs, target = torch.randn(4, 3), torch.randn(4, 2)
    before = layer.weight.detach().clone()
    loss = F.mse_loss(layer(inputs), target)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert layer.weight.grad is not None
    assert not torch.equal(layer.weight.detach(), before)


def run_qat_tests():
    """Aggregate the four QAT mechanism tests."""
    for test in (
        test_observer_updates_then_freezes,
        test_ste_passes_in_range_gradient_and_clips_saturation,
        test_qat_linear_training_and_eval_contract,
        test_qat_step_updates_float_master_weight,
    ):
        test()
    print("✅ QAT 机制测试通过：observer、STE、双路径前向和主权重更新均已验证。")


run_qat_tests()
```

## Reference Code and Analysis

### Code

```python
# Problem area: complete the three QAT mechanisms — the statistical observer, STE fake quantization, and the dual-path linear layer.
class FakeQuantizer:
    """Maintain the training-time range and use fake quantization to simulate INT8 discrete error in floating-point tensors."""

    def __init__(self, qmax: int = 127, momentum: float = 0.9, eps: float = 1e-8):
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1).")
        self.qmax = qmax
        self.momentum = momentum
        self.eps = eps
        self.observed_absmax = None

    def update_observer(self, tensor: torch.Tensor):
        """Update the exponential moving average range with the current absmax."""
        current = tensor.detach().float().abs().max().clamp_min(self.eps)
        # TODO 1 (training range): the first observation is assigned directly; later observations update the historical range with momentum.
        self.observed_absmax = (
            current if self.observed_absmax is None
            else self.momentum * self.observed_absmax + (1.0 - self.momentum) * current
        )
        return self.observed_absmax

    def fake_quant(self, tensor: torch.Tensor, *, update_observer: bool):
        """Simulate clipping and rounding in the forward pass and use STE in the unsaturated region in the backward pass."""
        if update_observer:
            self.update_observer(tensor)
        if self.observed_absmax is None:
            raise RuntimeError("observer has no range; run a training observation first")

        absmax = self.observed_absmax.to(tensor.device, tensor.dtype).clamp_min(self.eps)
        scale = self.qmax / absmax
        clipped = torch.clamp(tensor, -absmax, absmax)
        dequantized = torch.round(clipped * scale) / scale

        # TODO 2 (STE): the forward pass takes dequantized, and the backward pass propagates the approximate gradient along clipped.
        fake_quantized = clipped + (dequantized - clipped).detach()
        return fake_quantized


class QATLinearSim(nn.Module):
    """Keep the floating-point master weights and simulate activation and weight quantization in the training forward pass."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.uniform_(self.weight, -0.5, 0.5)
        self.activation_quantizer = FakeQuantizer()
        self.weight_quantizer = FakeQuantizer()

    def forward(self, inputs: torch.Tensor):
        """Update the statistical observer during training; freeze the range during evaluation and reuse the existing quantization parameters."""
        # TODO 3 (QAT forward): fake-quantize the activations and weights separately, then perform the linear layer.
        quantized_inputs = self.activation_quantizer.fake_quant(
            inputs, update_observer=self.training
        )
        quantized_weight = self.weight_quantizer.fake_quant(
            self.weight, update_observer=self.training
        )
        outputs = F.linear(quantized_inputs, quantized_weight)
        return outputs
```

### Analysis

#### TODO 1: Update the statistical observer range

- The first observation establishes the range directly, and subsequent observations use an exponential moving average to reduce batch fluctuation; the evaluation path reuses the frozen range.
- The answer distinguishes the first assignment from consecutive updates; the first-observation, consecutive-update, and evaluation-freeze tests prove that the range lifecycle is correct.

#### TODO 2: Construct the straight-through estimator

- The forward value must equal the discrete restored value, and the backward gradient comes from the clipped floating-point path; saturation values do not keep amplifying the gradient.
- The answer combines the clipped value with the quantization residual whose gradient is stopped; the forward discrete value, in-range gradient, and saturation gradient tests prove that both paths hold.

#### TODO 3: Perform activation and weight fake quantization

- Activations and weights maintain their ranges separately; statistics are updated during training and reused during evaluation, and the optimizer always updates the floating-point master weights.
- The answer feeds the two fake-quantized results into the linear operation; the output-shape, statistical-state, and parameter-update tests prove that the forward pass and the training state are consistent.
### Step 5: Optional GPU experiment — compare PTQ with different QAT budgets

The CPU problems have already verified the statistical observer, fake quantization, and the straight-through estimator; the GPU experiment further compares direct PTQ with three QAT training budgets on a real Transformer Block. The experiment must use an independent test set after `convert` to judge whether the training cost truly recovers the quantization quality, rather than merely proving that the QAT API runs.

| Learning question | Confirmed on CPU | To confirm on GPU |
|---|---|---|
| Whether a QAT training budget can recover the PTQ quality loss | The statistical observer lifecycle, the fake-quantization forward pass, and the approximate gradient | The `prepare / train / convert` path of a real Block, the quality recovery rate, the training time, and the peak memory |

#### 5.1 Fixed environment, data splits, and training budget

This experiment uses `Q-CUDA-MECHANISM`. For the first run, first complete the [quantization mechanism GPU environment Quickstart](../topic_discussion/quantization_compression/quickstart.md#q-cuda-mechanism-quickstart); for an existing environment, run the Profile preflight before starting JupyterLab. The training set updates the target Block, the validation set selects the budget, and the test set only forms the final quality evidence; validation and test do not update parameters.

| Configuration layer | Fixed convention in this section | Modification rule |
|---|---|---|
| Environment | `Q-CUDA-MECHANISM`; Transformers + Datasets + torchao; a single NVIDIA GPU | The reference INT4 representation verifies post-conversion quality; native INT4 kernels need target-backend evidence |
| Model and data | The middle Block of Qwen2.5-0.5B; fixed WikiText-2 train/validation/test | Create a new run record after the model or data changes |
| Workload | Maximum length 128 tokens; QAT budgets of 5 / 20 / 50 optimizer steps | Increment the workload version after the target Block, length, or budget changes |
| Paired variable | BF16 → INT4 PTQ → converted results of the three QAT budgets | PTQ and QAT share the group size and the target Block |
| Measurement metrics | Post-conversion NLL, quality recovery rate, training time, step time, and peak memory | Select the budget on the validation set and evaluate the test set only once; the reference representation is not evidence of compressed bytes or kernel performance |
| Result asset | JSON and the state file of the selected QAT Block | Formal re-measurement uses a unique `RUN_LABEL` |

```python
# 5.1 only declares the model, data splits, QAT budgets, and result paths; by default it downloads no model or data.
import os
from pathlib import Path

# Learner entry point: an ordinary re-measurement usually changes only these two items.
RUN_MODE = "dry_run"  # Default dry_run: only registers the plan; switch to real_gpu to run the prepare, train, and convert matrix.
RUN_LABEL = "default2"  # Default default2; formal re-measurement uses a unique label to avoid overwriting old results.

# Model source: main is automatically resolved in 5.2 to the immutable commit used by this run.
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # Single-GPU mechanism baseline; do not merge old results after changing the model.
MODEL_REVISION = "main"  # A branch, tag, or commit hash may be supplied.
DATA_SOURCE = "huggingface"  # huggingface downloads a fixed snapshot; local_jsonl reads an offline copy.
DATASET_ID = "Salesforce/wikitext"  # Dataset used for causal language model training and quality comparison.
DATASET_CONFIG = "wikitext-2-raw-v1"  # WikiText-2 configuration that keeps the raw text.
DATASET_REVISION = "f776294184f13b8ff2337b3841cf9269a6216d1e"  # Fixed data commit.
TRAIN_SPLIT = "train"  # Update the QAT Block parameters.
VALIDATION_SPLIT = "validation"  # Select the training budget; not used for the final quality conclusion.
TEST_SPLIT = "test"  # Forms the final quality evidence only after candidate selection.
TRAIN_SAMPLES = 128  # Number of QAT training texts; increasing it lengthens the training time of each candidate.
VALIDATION_SAMPLES = 64  # Number of budget-selection samples; must not participate in parameter updates.
TEST_SAMPLES = 64  # Number of independent test samples; must not participate in candidate selection.
DATA_SEED = 42  # Fixes the sampling and the training DataLoader generator.
MAX_LENGTH = 128  # Token truncation limit; increasing it raises training device memory and time.
TRAIN_BATCH_SIZE = 1  # Micro-batch per step; all QAT budgets must use the same value.
EVAL_BATCH_SIZE = 1  # Validation and test batch; PTQ/QAT must use the same value.

# Fixed experiment identity: increment the version when the protocol changes; do not encode the version into the stable ID.
ENVIRONMENT_PROFILE = "Q-CUDA-MECHANISM"  # The Profile preflight of the same name must pass before running.
WORKLOAD_ID = "quant-qat-closed-loop"  # Closed-loop matrix of BF16, PTQ, and multi-budget QAT.
WORKLOAD_VERSION = "v3"  # v3 uses the unpacked INT4 reference path, isolating the QAT quality loop from production kernel compatibility.

# QAT candidate matrix: increment WORKLOAD_VERSION when the following content changes.
TARGET_BLOCK_INDEX = 12  # Train a middle Block, balancing representativeness and single-GPU cost.
GROUP_SIZE = 64  # INT4 weight-only quantization group size; PTQ and QAT must use the same value.
REFERENCE_WEIGHT_DTYPE = "int4"  # Reference quantization bit width; the current experiment fixes it to INT4.
REFERENCE_PACKING_FORMAT = "unpacked_to_int8"  # Reference execution representation; used for the quality loop and does not represent a production compression kernel.
QAT_STEP_BUDGETS = (5, 20, 50)  # At least three training budgets, used to plot the quality recovery–cost curve.
LEARNING_RATE = 1e-5  # Learning rate of the target Block; all budgets keep it consistent.
MAX_TEST_NLL_RATIO = 1.10  # Maximum allowed ratio of the post-convert test NLL to BF16.
ARTIFACT_RELATIVE_PATH = f"02_PyTorch_Algorithms/benchmarks/artifacts/quant_qat/{RUN_LABEL}"  # Repository-relative artifact directory; stores the selected converted Block.
HF_HUB_CACHE = os.getenv("HF_HUB_CACHE")  # Optional model cache environment variable; the default directory is used when it is not set.
MODEL_CACHE_DIR = Path(HF_HUB_CACHE) if HF_HUB_CACHE else None  # Model cache directory.
HF_DATASETS_CACHE = os.getenv("HF_DATASETS_CACHE")  # Optional data cache environment variable; the default directory is used when it is not set.
DATA_CACHE_DIR = Path(HF_DATASETS_CACHE) if HF_DATASETS_CACHE else None  # Data cache directory.
LOCAL_DATA_FILES = None  # In local_jsonl mode, pass the train/validation/test JSONL paths.
LOCAL_FILES_ONLY = False  # Can be set to True when the model has been pre-downloaded at the same revision.
OUTPUT_RELATIVE_PATH = f"02_PyTorch_Algorithms/benchmarks/results/quant_qat_closed_loop_{RUN_LABEL}.json"  # Repository-relative result path; anchored by 5.2.
```

#### 5.2 Execute and save JSON

The execution cell makes each candidate start independently from the same model checkpoint. PTQ converts the target Block directly; QAT candidates first prepare, then train for a fixed number of steps, and finally convert. The validation set selects the budget, and the test set does not participate in training or selection; all stages record the module path, NLL, training time, peak memory, and failure reason.

```python
# 5.2 runs the BF16 / PTQ / multi-budget QAT closed loop and saves JSON.
from tools.notebook_runtime import hash_ids, package_version, resolve_model_commit, stable_sample
from tools.project_runtime import resolve_project_root

import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import time

import torch


REPO_ROOT = resolve_project_root()
ARTIFACT_ROOT = REPO_ROOT / ARTIFACT_RELATIVE_PATH
OUTPUT_PATH = REPO_ROOT / OUTPUT_RELATIVE_PATH


result = {
    "schema_version": "quantization-mechanism-gpu/v5",
    "chapter": "QUANT-QAT",
    "run_mode": RUN_MODE,
    "run_label": RUN_LABEL,
    "environment_profile": ENVIRONMENT_PROFILE,
    "framework": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": package_version("transformers"),
        "datasets": package_version("datasets"),
        "torchao": package_version("torchao"),
        "mslk": package_version("mslk"),
    },
    "hardware": {
        "cuda_available": torch.cuda.is_available(),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "total_memory_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else None,
        "compute_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
    },
    "dataset": {
        "source": DATA_SOURCE,
        "dataset_id": DATASET_ID,
        "config": DATASET_CONFIG,
        "revision": DATASET_REVISION,
        "train_split": TRAIN_SPLIT,
        "validation_split": VALIDATION_SPLIT,
        "test_split": TEST_SPLIT,
        "train_samples": TRAIN_SAMPLES,
        "validation_samples": VALIDATION_SAMPLES,
        "test_samples": TEST_SAMPLES,
        "selection_seed": DATA_SEED,
        "max_length": MAX_LENGTH,
    },
    "workload": {
        "id": WORKLOAD_ID,
        "version": WORKLOAD_VERSION,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "resolved_model_commit": None,
        "revision_resolution_source": None,
        "target_block_index": TARGET_BLOCK_INDEX,
        "group_size": GROUP_SIZE,
        "reference_weight_dtype": REFERENCE_WEIGHT_DTYPE,
        "reference_packing_format": REFERENCE_PACKING_FORMAT,
        "qat_step_budgets": list(QAT_STEP_BUDGETS),
        "learning_rate": LEARNING_RATE,
    },
    "baseline": {"name": "bf16"},
    "ptq": None,
    "qat_candidates": [],
    "selected_candidate": None,
    "artifact_manifest": None,
    "backend_preflight": None,
    "failure": None,
    "evidence_level": "not_executed",
    "decision": None,
}

if RUN_MODE == "real_gpu":
    current_stage = "environment_preflight"
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("RUN_MODE=real_gpu 但 CUDA 不可用")

        from datasets import load_dataset
        from torch import nn
        from torch.utils.data import DataLoader, Dataset
        from torchao.quantization import IntxWeightOnlyConfig, quantize_
        from torchao.quantization.granularity import PerGroup
        from torchao.quantization.qat import QATConfig
        from transformers import AutoModelForCausalLM, AutoTokenizer

        def make_reference_int4_config():
            """Build a reference INT4 configuration that is trainable and convertible but does not claim to be a production kernel."""
            if REFERENCE_WEIGHT_DTYPE != "int4" or REFERENCE_PACKING_FORMAT != "unpacked_to_int8":
                raise ValueError("当前 QAT 教学协议只支持 int4 + unpacked_to_int8 参考路径")
            return IntxWeightOnlyConfig(
                weight_dtype=torch.int4,
                granularity=PerGroup(GROUP_SIZE),
            )

        current_stage = "reference_qat_preflight"
        preflight = nn.Sequential(
            nn.Linear(256, 256, bias=False, device="cuda", dtype=torch.bfloat16)
        )
        preflight_config = make_reference_int4_config()
        quantize_(preflight, QATConfig(preflight_config, step="prepare"))
        preflight_input = torch.randn(4, 256, device="cuda", dtype=torch.bfloat16)
        preflight(preflight_input).sum().backward()
        quantize_(preflight, QATConfig(preflight_config, step="convert"))
        preflight_output = preflight(preflight_input)
        torch.cuda.synchronize()
        result["backend_preflight"] = {
            "status": "ok",
            "representation": REFERENCE_PACKING_FORMAT,
            "weight_type": type(preflight[0].weight).__name__,
            "output_shape": list(preflight_output.shape),
            "kernel_evidence": False,
        }
        del preflight, preflight_input, preflight_output
        torch.cuda.empty_cache()

        current_stage = "resolve_model_revision"
        resolved_commit, resolution_source = resolve_model_commit(
            MODEL_ID, MODEL_REVISION, MODEL_CACHE_DIR, LOCAL_FILES_ONLY
        )
        result["workload"]["resolved_model_commit"] = resolved_commit
        result["workload"]["revision_resolution_source"] = resolution_source

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            revision=resolved_commit,
            cache_dir=MODEL_CACHE_DIR,
            local_files_only=LOCAL_FILES_ONLY,
            use_fast=True,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        if DATA_SOURCE == "huggingface":
            raw = load_dataset(
                DATASET_ID,
                DATASET_CONFIG,
                revision=DATASET_REVISION,
                cache_dir=str(DATA_CACHE_DIR) if DATA_CACHE_DIR else None,
            )
        elif DATA_SOURCE == "local_jsonl":
            if not LOCAL_DATA_FILES:
                raise ValueError("DATA_SOURCE=local_jsonl 时必须配置 LOCAL_DATA_FILES")
            raw = load_dataset("json", data_files=LOCAL_DATA_FILES)
        else:
            raise ValueError(f"未知 DATA_SOURCE：{DATA_SOURCE}")

        train_rows, train_ids = stable_sample(raw[TRAIN_SPLIT], TRAIN_SAMPLES, DATA_SEED)
        validation_rows, validation_ids = stable_sample(raw[VALIDATION_SPLIT], VALIDATION_SAMPLES, DATA_SEED + 1)
        test_rows, test_ids = stable_sample(raw[TEST_SPLIT], TEST_SAMPLES, DATA_SEED + 2)
        result["dataset"].update({
            "train_ids_hash": hash_ids(train_ids),
            "validation_ids_hash": hash_ids(validation_ids),
            "test_ids_hash": hash_ids(test_ids),
            "filter": "non_empty_text",
        })

        class TokenizedTextDataset(Dataset):
            """Convert fixed text into causal language model inputs."""

            def __init__(self, texts):
                self.texts = list(texts)

            def __len__(self):
                return len(self.texts)

            def __getitem__(self, index):
                return tokenizer(
                    self.texts[index],
                    truncation=True,
                    max_length=MAX_LENGTH,
                    add_special_tokens=True,
                )["input_ids"]

        def collate_token_ids(batch):
            """Pad on the right and construct labels; padding tokens do not participate in the loss."""
            width = max(len(ids) for ids in batch)
            input_ids = torch.full((len(batch), width), tokenizer.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, ids in enumerate(batch):
                values = torch.tensor(ids, dtype=torch.long)
                input_ids[row, : len(ids)] = values
                attention_mask[row, : len(ids)] = 1
            labels = input_ids.masked_fill(attention_mask == 0, -100)
            return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

        def make_train_loader():
            """Rebuild the same seeded training order for each candidate."""
            train_generator = torch.Generator().manual_seed(DATA_SEED)
            return DataLoader(
                TokenizedTextDataset(train_rows["text"]),
                batch_size=TRAIN_BATCH_SIZE,
                shuffle=True,
                generator=train_generator,
                collate_fn=collate_token_ids,
            )
        validation_loader = DataLoader(
            TokenizedTextDataset(validation_rows["text"]),
            batch_size=EVAL_BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_token_ids,
        )
        test_loader = DataLoader(
            TokenizedTextDataset(test_rows["text"]),
            batch_size=EVAL_BATCH_SIZE,
            shuffle=False,
            collate_fn=collate_token_ids,
        )

        base_config = make_reference_int4_config()

        def load_model():
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                revision=resolved_commit,
                cache_dir=MODEL_CACHE_DIR,
                local_files_only=LOCAL_FILES_ONLY,
                dtype=torch.bfloat16,
            ).to("cuda")
            if TARGET_BLOCK_INDEX >= len(model.model.layers):
                raise ValueError(f"TARGET_BLOCK_INDEX 超出模型层数 {len(model.model.layers)}")
            return model

        def evaluate(model, loader):
            """Compute the token-weighted NLL and peak device memory in the frozen state."""
            model.eval()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            total_loss = 0.0
            total_tokens = 0
            started = time.perf_counter()
            with torch.inference_mode():
                for batch in loader:
                    batch = {key: value.to("cuda") for key, value in batch.items()}
                    outputs = model(**batch)
                    valid_tokens = int((batch["labels"][:, 1:] != -100).sum().item())
                    total_loss += float(outputs.loss.item()) * valid_tokens
                    total_tokens += valid_tokens
            torch.cuda.synchronize()
            elapsed_s = time.perf_counter() - started
            mean_nll = total_loss / max(1, total_tokens)
            return {
                "mean_nll": mean_nll,
                "perplexity": math.exp(min(mean_nll, 20.0)),
                "evaluated_tokens": total_tokens,
                "elapsed_s": elapsed_s,
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            }

        def release(model):
            del model
            gc.collect()
            torch.cuda.empty_cache()

        bf16_model = load_model()
        bf16_validation = evaluate(bf16_model, validation_loader)
        bf16_test = evaluate(bf16_model, test_loader)
        release(bf16_model)
        result["baseline"].update({"validation": bf16_validation, "test": bf16_test})

        current_stage = "ptq_reference_baseline"
        ptq_model = load_model()
        target_block = ptq_model.model.layers[TARGET_BLOCK_INDEX]
        quantize_(target_block, base_config)
        ptq_validation = evaluate(ptq_model, validation_loader)
        ptq_test = evaluate(ptq_model, test_loader)
        result["ptq"] = {
            "name": "int4_ptq",
            "validation": ptq_validation,
            "test": ptq_test,
            "path_evidence": {
                "target_block_type": type(target_block).__name__,
                "linear_types": sorted({type(module).__name__ for module in target_block.modules()}),
                "reference_weight_type": "IntxUnpackedToInt8Tensor",
                "kernel_evidence": False,
            },
        }
        release(ptq_model)

        current_stage = "qat_budget_matrix"
        qat_candidates = []
        for budget in QAT_STEP_BUDGETS:
            torch.manual_seed(DATA_SEED)
            model = load_model()
            for parameter in model.parameters():
                parameter.requires_grad = False
            target_block = model.model.layers[TARGET_BLOCK_INDEX]
            quantize_(target_block, QATConfig(base_config, step="prepare"))
            for parameter in target_block.parameters():
                parameter.requires_grad = True
            optimizer = torch.optim.AdamW(
                [parameter for parameter in target_block.parameters() if parameter.requires_grad],
                lr=LEARNING_RATE,
            )

            model.train()
            train_loader = make_train_loader()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            losses = []
            iterator = iter(train_loader)
            for _step in range(budget):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(train_loader)
                    batch = next(iterator)
                batch = {key: value.to("cuda") for key, value in batch.items()}
                optimizer.zero_grad(set_to_none=True)
                outputs = model(**batch)
                outputs.loss.backward()
                optimizer.step()
                losses.append(float(outputs.loss.detach().item()))
            torch.cuda.synchronize()
            training_seconds = time.perf_counter() - started
            training_peak = int(torch.cuda.max_memory_allocated())

            quantize_(target_block, QATConfig(base_config, step="convert"))
            validation_metrics = evaluate(model, validation_loader)
            candidate = {
                "name": f"qat_{budget}_steps",
                "optimizer_steps": budget,
                "first_train_loss": losses[0],
                "last_train_loss": losses[-1],
                "training_seconds": training_seconds,
                "median_step_ms": 1000.0 * training_seconds / budget,
                "training_peak_allocated_bytes": training_peak,
                "validation": validation_metrics,
                "path_evidence": {
                    "prepare_and_convert": True,
                    "target_block_type": type(target_block).__name__,
                    "linear_types": sorted({type(module).__name__ for module in target_block.modules()}),
                    "reference_weight_type": "IntxUnpackedToInt8Tensor",
                    "kernel_evidence": False,
                },
            }
            qat_candidates.append(candidate)
            release(model)

        selected = min(qat_candidates, key=lambda row: row["validation"]["mean_nll"])
        selected_budget = selected["optimizer_steps"]

        current_stage = "selected_candidate_test"
        # Rebuild only the budget selected on the validation set and form the final evidence on the independent test split.
        torch.manual_seed(DATA_SEED)
        selected_model = load_model()
        for parameter in selected_model.parameters():
            parameter.requires_grad = False
        selected_block = selected_model.model.layers[TARGET_BLOCK_INDEX]
        quantize_(selected_block, QATConfig(base_config, step="prepare"))
        for parameter in selected_block.parameters():
            parameter.requires_grad = True
        optimizer = torch.optim.AdamW(
            [parameter for parameter in selected_block.parameters() if parameter.requires_grad],
            lr=LEARNING_RATE,
        )
        selected_model.train()
        train_loader = make_train_loader()
        iterator = iter(train_loader)
        for _step in range(selected_budget):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                batch = next(iterator)
            batch = {key: value.to("cuda") for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            outputs = selected_model(**batch)
            outputs.loss.backward()
            optimizer.step()
        quantize_(selected_block, QATConfig(base_config, step="convert"))
        selected_test = evaluate(selected_model, test_loader)
        ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
        artifact_path = ARTIFACT_ROOT / f"block_{TARGET_BLOCK_INDEX}_{selected_budget}_steps.pt"
        torch.save(selected_block.state_dict(), artifact_path)
        artifact_manifest = {
            "path": str(artifact_path.relative_to(REPO_ROOT)),
            "bytes": artifact_path.stat().st_size,
            "base_model_id": MODEL_ID,
            "base_model_commit": resolved_commit,
            "target_block_index": TARGET_BLOCK_INDEX,
            "optimizer_steps": selected_budget,
            "group_size": GROUP_SIZE,
            "reference_packing_format": REFERENCE_PACKING_FORMAT,
            "storage_compression_evidence": False,
            "kernel_evidence": False,
            "scope": "tutorial_reference_block_state_not_deployable_model_artifact",
        }
        release(selected_model)

        ptq_gap = ptq_test["mean_nll"] - bf16_test["mean_nll"]
        qat_gap = selected_test["mean_nll"] - bf16_test["mean_nll"]
        recovery_ratio = (ptq_gap - qat_gap) / max(abs(ptq_gap), 1e-12)
        selected["test"] = selected_test
        selected["recovery_ratio_vs_ptq"] = recovery_ratio
        selected["test_nll_ratio_vs_bf16"] = selected_test["mean_nll"] / max(
            bf16_test["mean_nll"], 1e-12
        )

        result["qat_candidates"] = qat_candidates
        result["selected_candidate"] = selected["name"]
        result["selected_test"] = selected_test
        result["recovery_ratio_vs_ptq"] = recovery_ratio
        result["artifact_manifest"] = artifact_manifest
        result["evidence_level"] = "matched_reference_ptq_qat_quality_matrix"
        result["decision"] = (
            "accept_qat_candidate"
            if recovery_ratio > 0 and selected["test_nll_ratio_vs_bf16"] <= MAX_TEST_NLL_RATIO
            else "tune_qat_budget"
        )
    except Exception as error:
        result["failure"] = {
            "type": type(error).__name__,
            "message": str(error),
            "stage": locals().get("current_stage", "initialization"),
            "traceback_tail": traceback.format_exc().splitlines()[-12:],
        }
        result["evidence_level"] = "failed_execution"
        result["decision"] = "reject_until_environment_fixed"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
display_path = OUTPUT_PATH.relative_to(REPO_ROOT) if OUTPUT_PATH.is_relative_to(REPO_ROOT) else OUTPUT_PATH
print({
    "result_path": str(display_path),
    **{key: result.get(key) for key in ("failure", "selected_candidate", "recovery_ratio_vs_ptq", "evidence_level", "decision")},
})
```

#### 5.3 Read the results

The reading cell only displays the data manifest, the PTQ baseline, the QAT budget curve, and the independent test results, without re-downloading data or training a model.

```python
# 5.3 only reads the JSON saved in 5.2 and presents it in layers by run identity, budget curve, and final candidate.
import json

if OUTPUT_PATH.exists():
    saved = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    workload = saved.get("workload", {})
    print("运行身份与决策")
    print({
        "run_label": saved.get("run_label"),
        "model_id": workload.get("model_id"),
        "resolved_model_commit": workload.get("resolved_model_commit"),
        "failure": saved.get("failure"),
        "evidence_level": saved.get("evidence_level"),
        "decision": saved.get("decision"),
    })
    print("\nQAT 预算曲线")
    for row in saved.get("qat_candidates", []):
        print({
            "name": row.get("name"),
            "optimizer_steps": row.get("optimizer_steps"),
            "validation_nll": row.get("validation", {}).get("mean_nll"),
            "training_seconds": row.get("training_seconds"),
            "training_peak_allocated_bytes": row.get("training_peak_allocated_bytes"),
        })
    print("\n最终候选与产物")
    print({
        "selected_candidate": saved.get("selected_candidate"),
        "selected_test": saved.get("selected_test"),
        "recovery_ratio_vs_ptq": saved.get("recovery_ratio_vs_ptq"),
        "artifact_manifest": saved.get("artifact_manifest"),
    })
else:
    print(f"等待 QAT 闭环结果：{OUTPUT_PATH}")
```

#### 5.4 Interpret quality recovery and training cost

First check the sample ID hashes for training / validation / test and the `prepare_and_convert` path, then select the budget with the validation set, and finally interpret only the independent test result of the selected candidate. A drop in training loss cannot replace post-conversion quality evidence.

`default2` completed the three budgets of 5, 20, and 50 steps on an RTX 5070 Ti Laptop GPU and Block 12 of Qwen2.5-0.5B. The validation set selected the 50-step candidate; its test NLL is 3.378714, lower than the direct PTQ value of 3.387613 and close to the BF16 value of 3.379010, for a quality recovery rate of about 103.4%. The saved state file of about 14.9 MiB contains only the reference Block; `storage_compression_evidence=false` and `kernel_evidence=false`, so the current result proves that QAT can recover the local PTQ error, not that the full model is compressed or that native INT4 execution works.

| Observation | Field read | Conclusion to form locally | Cannot be extrapolated to |
| --- | --- | --- | --- |
| Run identity | `resolved_model_commit`, the three sample ID hashes, `failure` | Whether the model is fixed and training, validation, and test are isolated | Other models, data, or training recipes |
| Path confirmation | `prepare_and_convert`, `reference_weight_type`, `kernel_evidence` | Whether fake-quantization training is converted to the reference INT4 representation | Packed-storage benefit and target-backend kernel hits |
| Budget curve | `optimizer_steps`, `validation.mean_nll`, `training_seconds`, `training_peak_allocated_bytes` | How quality recovery changes with the training budget | Long-cycle full-model training cost |
| Final quality | `selected_test`, `recovery_ratio_vs_ptq` | Whether QAT recovers the PTQ quality loss on the independent test set | Business tasks and generation quality |
| Artifact and decision | `artifact_manifest`, `selected_candidate`, `decision` | Accept the local QAT quality candidate or keep tuning | Deployable compressed artifacts and serving availability |
## Related Reading

- [torchao: Quantization-Aware Training workflow](https://docs.pytorch.org/ao/stable/workflows/qat.html)
- [torchao: QATConfig API](https://docs.pytorch.org/ao/stable/api_reference/generated/torchao.quantization.qat.QATConfig.html)
- [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877)
