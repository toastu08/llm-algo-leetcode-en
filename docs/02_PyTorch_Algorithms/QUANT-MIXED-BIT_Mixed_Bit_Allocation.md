# QUANT-MIXED-BIT. Mixed Bit Allocation | 混合位宽分配

**Difficulty:** Hard　**Environment:** CPU-first, GPU optional　**Tags:** `quantization`, `mixed-bit`, `budget`

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/QUANT-MIXED-BIT_Mixed_Bit_Allocation.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

A uniform bit width treats every layer as equally sensitive, but in an actual model different layers do not tolerate quantization error equally well. Mixed-bit allocation first measures per-layer candidates under a uniform evaluation protocol, then allocates bit widths in combination with a capacity budget and protected-layer rules.

This section allocates bit widths based on per-layer error, the capacity budget, and backend support, and uses the error reduction brought by each unit of added capacity to decide which layers keep higher precision.
## Prerequisite Reading

First master the uniform error protocol and the weight-quantization artifact, then move on to cross-layer budget allocation.

- [52 Quantization Calibration and Error Control](./52_Quantization_Calibration_and_Error.md)
- [40 GPTQ / AWQ Weight Quantization](./40_GPTQ_and_AWQ_Weight_Quantization.md)
- [53 Activation Quantization and SmoothQuant](./53_Activation_Quantization_and_SmoothQuant.md)
### Step 1: What common inputs does mixed-bit allocation need

Mixed-bit allocation does not guess precision from layer names; it prepares comparable candidates for each layer. Each candidate contains at least the bit width, the measured error, the weight bytes, and the execution-backend support status; protected-layer rules express the minimum precision for embedding layers, output heads, or other highly sensitive layers.

| Input | Role | Typical failure |
|---|---|---|
| Per-layer candidate error | Measures the quality cost of lowering the bit width | Using different calibration samples makes the candidates incomparable |
| Parameter count and metadata | Computes the real capacity | Counting only packed weights (`weight`) and missing the scale factors |
| Execution-backend supported bit widths | Filters candidates that cannot execute | The policy exists but the loader/compute kernel does not support it |
| Protected-layer rules | Preserves the minimum allowed precision | A global budget squeezes key layers too low |

![Mixed-bit allocation flow](../public/02_PyTorch_Algorithms/quant_mixed_bit_flow.svg)
### Step 2: Sensitivity must come from a uniform protocol

Per-layer sensitivity can be obtained from output reconstruction error, task-quality degradation, or a combination of the two. Whichever metric is chosen, the calibration data, the state of the other layers, and the evaluation method must all be fixed; otherwise "this layer is more sensitive" may only reflect different experimental conditions.

| Measurement method | Advantage | Limitation | Applicable stage |
|---|---|---|---|
| Layer-output MSE | Fast and scannable layer by layer | Not equivalent to task quality | Initial candidate screening |
| Hessian/activation-weighted error | Closer to the input distribution | Still a proxy metric | Weight-quantization ranking |
| Task-quality ablation | Strong decision relevance | Expensive and noisy | Final protected-layer confirmation |
### Step 3: Upgrade sensitive layers within the budget and keep a fallback path

One explainable heuristic is: first choose the lowest feasible bit width for all layers, then spend the remaining budget upgrading the layers that "reduce the most error per extra byte". This strategy does not guarantee a global optimum, but every upgrade has a traceable reason, and it can also explicitly handle protected layers and execution-backend fallback paths.

| Stage | Decision | Output |
|---|---|---|
| Minimum feasible policy | Apply the execution-backend and protected-layer constraints | Capacity lower bound |
| Candidate upgrade | Compare error reduction / extra bytes | Upgrade priority |
| Independent re-verification | Fixed quality set and real execution backend | accept / tune / reject |

![Quality–capacity frontier of mixed-bit candidates](../public/02_PyTorch_Algorithms/quant_mixed_bit_budget.svg)
### Step 4: Implement mixed-bit allocation under a budget constraint

The problem area receives the per-layer errors obtained under a uniform protocol and the backend-support records, and implements candidate filtering, the protected-layer baseline, and greedy within-budget upgrades.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Build executable bit-width candidates<br>`MixedBitAllocator.build_options` | Filter bit widths that cannot execute and compute the weight bytes of each candidate | A candidate must have both a measured error and backend support | Support set, capacity computation, and failure when there is no candidate |
| TODO 2: Select the minimum-capacity protected baseline<br>`MixedBitAllocator.select_initial_option` | Choose the minimum-capacity candidate that satisfies the protection rule for each layer | The bit width is not below the protection floor, and it fails directly when there is no legal candidate | Minimum bit width, capacity ordering, and the no-candidate error |
| TODO 3: Choose bit-width upgrades within the budget<br>`MixedBitAllocator.allocate` | Choose upgrades by the error reduction per extra byte | Total bytes do not exceed the budget, and only positive error gains are accepted | Budget ceiling, sensitive-layer priority, and an infeasible baseline |

```python
import math

import torch
```


```python
# Problem area: complete the three mixed-bit allocation mechanisms — candidate construction, the protected-layer baseline, and within-budget upgrades.
class MixedBitAllocator:
    """Generate a mixed-bit policy from per-layer measured errors, the capacity budget, and execution-backend support."""

    def __init__(self, supported_bits=(4, 8, 16)):
        self.supported_bits = tuple(sorted(set(int(bits) for bits in supported_bits)))

    def build_options(self, layer_name: str, layer_spec: dict):
        """Convert one layer's measured-error table into comparable candidates."""
        numel = int(layer_spec["numel"])
        error_by_bits = {int(bits): float(error) for bits, error in layer_spec["error_by_bits"].items()}

        # TODO 1 (candidate contract): keep only bit widths supported by the execution backend that carry a measured error, and compute the weight bytes.
        # options = ???
        if not options:
            raise ValueError(f"{layer_name} has no supported bit-width candidate")
        return sorted(options, key=lambda option: option["bytes"])

    @staticmethod
    def select_initial_option(options, minimum_bits: int):
        """Select the minimum-capacity candidate that satisfies the protection rule."""
        # TODO 2 (protection rule): filter candidates with bits >= minimum_bits, then choose the one with the fewest bytes.
        # eligible = ???
        # initial = ???
        return initial

    def allocate(self, layer_specs: dict, budget_bytes: int, protected_min_bits=None):
        """Start from the minimum feasible policy and upgrade step by step by the error-reduction / extra-byte ratio."""
        protected_min_bits = protected_min_bits or {}
        options_by_layer = {
            name: self.build_options(name, spec) for name, spec in layer_specs.items()
        }
        policy = {
            name: self.select_initial_option(options, protected_min_bits.get(name, 0))
            for name, options in options_by_layer.items()
        }
        total_bytes = sum(option["bytes"] for option in policy.values())
        if total_bytes > budget_bytes:
            raise ValueError("budget cannot satisfy the minimum feasible policy")

        while True:
            upgrades = []
            for name, options in options_by_layer.items():
                current = policy[name]
                for candidate in options:
                    extra_bytes = candidate["bytes"] - current["bytes"]
                    error_reduction = current["error"] - candidate["error"]
                    if extra_bytes > 0 and error_reduction > 0 and total_bytes + extra_bytes <= budget_bytes:
                        upgrades.append({
                            "layer": name,
                            "candidate": candidate,
                            "extra_bytes": extra_bytes,
                            "error_reduction": error_reduction,
                        })
            if not upgrades:
                break

            # TODO 3 (budget allocation): choose the upgrade that yields the largest error reduction per extra byte.
            # best_upgrade = ???
            policy[best_upgrade["layer"]] = best_upgrade["candidate"]
            total_bytes += best_upgrade["extra_bytes"]

        return {
            "policy": {name: option["bits"] for name, option in policy.items()},
            "total_bytes": total_bytes,
            "total_error": sum(option["error"] for option in policy.values()),
            "details": policy,
        }
```

### Tests

The tests cover candidate filtering, protected layers, budget conservation, upgrade priority, and an infeasible budget.

```python
# Mechanism tests: execution-backend candidates, protected layers, the capacity budget, and sensitive-layer upgrades.
def make_mixed_bit_specs():
    """Build fixed sensitivity records for two layers."""
    return {
        "attention": {"numel": 1000, "error_by_bits": {4: 0.40, 8: 0.03, 16: 0.0}},
        "mlp": {"numel": 2000, "error_by_bits": {4: 0.18, 8: 0.08, 16: 0.0}},
    }


def test_options_respect_backend_support():
    """Bit widths unsupported by the execution backend must not enter the candidate set."""
    allocator = MixedBitAllocator(supported_bits=(4, 8))
    options = allocator.build_options("attention", make_mixed_bit_specs()["attention"])
    assert [option["bits"] for option in options] == [4, 8]


def test_protected_layer_uses_minimum_bits():
    """A protected layer must not fall below the specified minimum bit width."""
    allocator = MixedBitAllocator()
    result = allocator.allocate(make_mixed_bit_specs(), budget_bytes=3000, protected_min_bits={"attention": 8})
    assert result["policy"]["attention"] >= 8


def test_budget_is_never_exceeded():
    """The weight bytes of the final policy must stay within the budget."""
    allocator = MixedBitAllocator()
    result = allocator.allocate(make_mixed_bit_specs(), budget_bytes=2000)
    assert result["total_bytes"] <= 2000


def test_upgrade_prefers_higher_error_reduction_density():
    """When the budget allows only one upgrade, the layer with the higher benefit per byte should be upgraded first."""
    allocator = MixedBitAllocator(supported_bits=(4, 8))
    # The 4-bit baseline is 1500 bytes; the extra 500 bytes are only enough to upgrade attention to 8 bit.
    result = allocator.allocate(make_mixed_bit_specs(), budget_bytes=2000)
    assert result["policy"] == {"attention": 8, "mlp": 4}


def test_impossible_budget_is_rejected():
    """A budget below the minimum feasible policy must fail explicitly."""
    try:
        MixedBitAllocator().allocate(make_mixed_bit_specs(), budget_bytes=100)
        raise AssertionError("impossible budget should fail")
    except ValueError:
        pass


def run_mixed_bit_tests():
    """Run the five mechanism tests for mixed-bit allocation."""
    for test in (
        test_options_respect_backend_support,
        test_protected_layer_uses_minimum_bits,
        test_budget_is_never_exceeded,
        test_upgrade_prefers_higher_error_reduction_density,
        test_impossible_budget_is_rejected,
    ):
        test()
    print("✅ 混合位宽机制测试通过：候选、保护规则、预算和敏感层升级均已验证。")


run_mixed_bit_tests()
```

## Reference Code and Analysis

### Code

```python
# Problem area: complete the three mixed-bit allocation mechanisms — candidate construction, the protected-layer baseline, and within-budget upgrades.
class MixedBitAllocator:
    """Generate a mixed-bit policy from per-layer measured errors, the capacity budget, and execution-backend support."""

    def __init__(self, supported_bits=(4, 8, 16)):
        self.supported_bits = tuple(sorted(set(int(bits) for bits in supported_bits)))

    def build_options(self, layer_name: str, layer_spec: dict):
        """Convert one layer's measured-error table into comparable candidates."""
        numel = int(layer_spec["numel"])
        error_by_bits = {int(bits): float(error) for bits, error in layer_spec["error_by_bits"].items()}

        # TODO 1 (candidate contract): keep only bit widths supported by the execution backend that carry a measured error, and compute the weight bytes.
        options = [
            {"layer": layer_name, "bits": bits, "bytes": (numel * bits + 7) // 8, "error": error}
            for bits, error in error_by_bits.items()
            if bits in self.supported_bits
        ]
        if not options:
            raise ValueError(f"{layer_name} has no supported bit-width candidate")
        return sorted(options, key=lambda option: option["bytes"])

    @staticmethod
    def select_initial_option(options, minimum_bits: int):
        """Select the minimum-capacity candidate that satisfies the protection rule."""
        # TODO 2 (protection rule): filter candidates with bits >= minimum_bits, then choose the one with the fewest bytes.
        eligible = [option for option in options if option["bits"] >= minimum_bits]
        if not eligible:
            raise ValueError(f"no candidate satisfies minimum_bits={minimum_bits}")
        initial = min(eligible, key=lambda option: option["bytes"])
        return initial

    def allocate(self, layer_specs: dict, budget_bytes: int, protected_min_bits=None):
        """Start from the minimum feasible policy and upgrade step by step by the error-reduction / extra-byte ratio."""
        protected_min_bits = protected_min_bits or {}
        options_by_layer = {
            name: self.build_options(name, spec) for name, spec in layer_specs.items()
        }
        policy = {
            name: self.select_initial_option(options, protected_min_bits.get(name, 0))
            for name, options in options_by_layer.items()
        }
        total_bytes = sum(option["bytes"] for option in policy.values())
        if total_bytes > budget_bytes:
            raise ValueError("budget cannot satisfy the minimum feasible policy")

        while True:
            upgrades = []
            for name, options in options_by_layer.items():
                current = policy[name]
                for candidate in options:
                    extra_bytes = candidate["bytes"] - current["bytes"]
                    error_reduction = current["error"] - candidate["error"]
                    if extra_bytes > 0 and error_reduction > 0 and total_bytes + extra_bytes <= budget_bytes:
                        upgrades.append({
                            "layer": name,
                            "candidate": candidate,
                            "extra_bytes": extra_bytes,
                            "error_reduction": error_reduction,
                        })
            if not upgrades:
                break

            # TODO 3 (budget allocation): choose the upgrade that yields the largest error reduction per extra byte.
            best_upgrade = max(
                upgrades,
                key=lambda upgrade: (
                    upgrade["error_reduction"] / upgrade["extra_bytes"],
                    upgrade["error_reduction"],
                ),
            )
            policy[best_upgrade["layer"]] = best_upgrade["candidate"]
            total_bytes += best_upgrade["extra_bytes"]

        return {
            "policy": {name: option["bits"] for name, option in policy.items()},
            "total_bytes": total_bytes,
            "total_error": sum(option["error"] for option in policy.values()),
            "details": policy,
        }
```

### Analysis

#### TODO 1: Build executable bit-width candidates

- A candidate must have both a measured error and backend support, and its capacity is computed from the parameter count and the bit width.
- The answer filters out incomplete candidates and computes the byte counts; the support-set, capacity, and no-candidate tests prove that the admission conditions hold.

#### TODO 2: Select the minimum-capacity protected baseline

- The candidates of each layer must first satisfy the protection bit-width floor, and then the one with the smallest capacity is chosen from the legal set.
- The answer filters by the protection constraint first and then compares capacity; the minimum-bit-width, capacity-ordering, and no-legal-candidate tests prove that the constraint is not broken silently.

#### TODO 3: Choose bit-width upgrades within the budget

- Each upgrade accepts only a positive error gain and is ordered by the error reduction per extra byte; total capacity must not exceed the budget.
- The answer iteratively chooses the currently best upgrade; the budget-ceiling, sensitive-layer-priority, and infeasible-baseline tests prove that the allocation result satisfies the hard constraints.
### Step 5: Optional GPU experiment — generate a mixed-bit policy from layer sensitivity

The CPU problem has already verified candidate filtering, protection rules, and within-budget upgrades; the GPU experiment further uses a real model and a mutually exclusive data split to measure Block sensitivity, then compares uniform INT4, uniform INT8, and several protection budgets. The experiment must answer not "whether a certain layer can be quantized" but "how much INT8 capacity buys back how much independent evaluation quality".

| Learning question | Already confirmed on CPU | To be confirmed on GPU |
|---|---|---|
| Whether Block sensitivity can be turned into a better quality–capacity trade-off | Candidate bytes, protected objects, and the budget-upgrade logic | Full-layer Block sensitivity, actual bit-width hits, independent evaluation NLL, effective average bit width, and Pareto candidates |

#### 5.1 Fixed environment, data split, and protection budget

This experiment uses `Q-CUDA-MECHANISM`. On the first run, first complete the [quantization mechanism GPU environment Quickstart](../topic_discussion/quantization_compression/quickstart.md#q-cuda-mechanism-quickstart); with an existing environment, run the Profile preflight before starting JupyterLab. The calibration set only produces the Block sensitivity ranking, and the independent evaluation set only compares the final candidates.

| Configuration layer | Fixed convention in this section | Modification rule |
|---|---|---|
| Environment | `Q-CUDA-MECHANISM`; Transformers + Datasets + torchao; a single NVIDIA GPU | INT4 always uses `TILE_PACKED_TO_4D`; stop the experiment when the preflight fails |
| Model and data | Qwen2.5-0.5B; fixed WikiText-2 calibration/evaluation split | Create a new run record after the model or data changes |
| Sensitivity unit | All Attention/MLP linear layers within one Decoder Block | Start from uniform INT8 and lower only one Block to INT4 at a time |
| Protection budget | Protect 12.5% / 25% / 50% of the highly sensitive Blocks as INT8 | The fraction is converted by the actual Block count, protecting at least one Block |
| Candidate matrix | BF16, uniform INT8, uniform INT4, and three mixed-bit tiers | All final candidates use the same checkpoint and independent evaluation samples |
| Decision metrics | NLL, state bytes, effective average bit width, quality recovery/extra MiB, and Pareto status | Calibration NLL does not enter the final quality conclusion |
| Result asset | `quant_mixed_bit_mechanism_<run_label>.json` | Formal re-measurement uses a unique `RUN_LABEL` |


```python
# 5.1 Declare only the model, data split, bit-width candidates, and result path; neither the model nor the data is downloaded by default.
import os
from pathlib import Path

# Learner entry point: an ordinary re-measurement usually changes only these two items.
RUN_MODE = "dry_run"  # Default dry_run: turns off the GPU experiment; switch to real_gpu to download the fixed snapshot and run the real matrix.
RUN_LABEL = "default3"  # Default default3; a formal re-measurement switches to a unique label and keeps the v3 historical results of default2.

# Model source: main is automatically resolved in 5.2 to the immutable commit used by this run.
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"  # Mechanism baseline model; do not merge with old results after changing the model.
MODEL_REVISION = "main"  # May be a branch, tag, or commit hash.
DATA_SOURCE = "huggingface"  # huggingface downloads the fixed snapshot; local_jsonl is used for a registered offline copy.
DATASET_ID = "Salesforce/wikitext"  # Dataset identity for language-model calibration and quality evaluation.
DATASET_CONFIG = "wikitext-2-raw-v1"  # Use the configuration that preserves the original spaces and paragraphs.
DATASET_REVISION = "f776294184f13b8ff2337b3841cf9269a6216d1e"  # Fixed Hub commit that prevents sample drift.
CALIBRATION_SPLIT = "train"  # Only generates layer sensitivity and does not enter the final quality conclusion.
EVALUATION_SPLIT = "validation"  # Independently evaluates the final candidates and does not participate in policy generation.
CALIBRATION_SAMPLES = 16  # Number of calibration texts for the full-layer Block ranking; a larger value improves stability and significantly increases the sweep time.
EVALUATION_SAMPLES = 64  # Number of independent evaluation texts; a larger value improves NLL stability and increases execution time.
DATA_SEED = 42  # Fixes sample selection and the DataLoader order.
MAX_LENGTH = 256  # token limit per text; a larger value increases memory use and execution time.
BATCH_SIZE = 1  # Single-GPU evaluation batch; all candidates must keep it consistent.

# Fixed experiment identity: increment the version when the protocol changes, without encoding the version into the stable ID.
ENVIRONMENT_PROFILE = "Q-CUDA-MECHANISM"  # The same-named Profile preflight must pass before running.
WORKLOAD_ID = "quant-mixed-bit-allocation"  # Layer sensitivity and the mixed-bit candidate matrix.
WORKLOAD_VERSION = "v4"  # v4 uses full-layer Block sensitivity, the protection-fraction matrix, and the Pareto decision.

# Bit-width candidate matrix: increment WORKLOAD_VERSION when the following content changes.
GROUP_SIZE = 64  # INT4 weight group size; a smaller value usually gives lower error but more scale metadata.
INT4_PACKING_FORMAT = "tile_packed_to_4d"  # Path already verified on the current GPU; do not change back to plain, which triggers MSLK CUTLASS.
PROTECTED_FRACTIONS = (0.125, 0.25, 0.50)  # Candidate fractions of Blocks protected as INT8 by sensitivity.
MAX_NLL_RATIO = 1.05  # Upper limit of the independent-evaluation NLL relative to BF16; exceeding it is unacceptable.
HF_HUB_CACHE = os.getenv("HF_HUB_CACHE")  # Optional model-cache environment variable; the default directory is used when it is unset.
MODEL_CACHE_DIR = Path(HF_HUB_CACHE) if HF_HUB_CACHE else None  # Model cache; None uses the Hugging Face default directory.
HF_DATASETS_CACHE = os.getenv("HF_DATASETS_CACHE")  # Optional data-cache environment variable; the default directory is used when it is unset.
DATA_CACHE_DIR = Path(HF_DATASETS_CACHE) if HF_DATASETS_CACHE else None  # Data cache; None uses the Datasets default directory.
LOCAL_DATA_FILES = None  # In local_jsonl mode, pass the calibration/evaluation JSONL path mapping.
LOCAL_FILES_ONLY = False  # May be set to True when the model has been pre-downloaded at the same revision.
OUTPUT_RELATIVE_PATH = f"02_PyTorch_Algorithms/benchmarks/results/quant_mixed_bit_mechanism_{RUN_LABEL}.json"  # Repository-relative result path; anchored by 5.2.
```

#### 5.2 Execute and save JSON

The execution cell first takes a fixed sample from the calibration split, computes the NLL increase of "lowering a single Block from uniform INT8 to INT4" with the Decoder Block as the unit, and then generates the three protection-budget tiers by ranking. All final candidates are loaded independently from the same model checkpoint, and quality, capacity, effective average bit width, quality-recovery efficiency, failure reasons, and actual module paths are recorded on the same evaluation batch.


```python
# 5.2 Run the real layer-sensitivity sweep and the mixed-bit candidate matrix, and save the JSON.
from tools.notebook_runtime import hash_ids, package_version, resolve_model_commit, stable_sample
from tools.project_runtime import resolve_project_root
from tools.quantization_runtime import state_bytes

import gc
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import time
import traceback

import torch
import torch.nn.functional as F


REPO_ROOT = resolve_project_root()
OUTPUT_PATH = REPO_ROOT / OUTPUT_RELATIVE_PATH


result = {
    "schema_version": "quantization-mechanism-gpu/v5",
    "chapter": "QUANT-MIXED-BIT",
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
        "calibration_split": CALIBRATION_SPLIT,
        "evaluation_split": EVALUATION_SPLIT,
        "calibration_samples": CALIBRATION_SAMPLES,
        "evaluation_samples": EVALUATION_SAMPLES,
        "selection_seed": DATA_SEED,
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
    },
    "workload": {
        "id": WORKLOAD_ID,
        "version": WORKLOAD_VERSION,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "resolved_model_commit": None,
        "revision_resolution_source": None,
        "sensitivity_unit": "decoder_block",
        "group_size": GROUP_SIZE,
        "int4_packing_format": INT4_PACKING_FORMAT,
        "protected_fractions": list(PROTECTED_FRACTIONS),
        "max_nll_ratio_vs_bf16": MAX_NLL_RATIO,
    },
    "baseline": {"name": "bf16"},
    "sensitivity": [],
    "candidates": [],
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
        from torchao.quantization import FqnToConfig, Int4WeightOnlyConfig, Int8WeightOnlyConfig, quantize_
        from torchao.quantization.quantize_.workflows import Int4PackingFormat
        from transformers import AutoModelForCausalLM, AutoTokenizer

        def make_int4_config():
            """Build the tile-packed INT4 configuration shared by this run."""
            return Int4WeightOnlyConfig(
                group_size=GROUP_SIZE,
                int4_packing_format=Int4PackingFormat(INT4_PACKING_FORMAT),
            )

        current_stage = "int4_backend_preflight"
        preflight = nn.Sequential(
            nn.Linear(256, 256, bias=False, device="cuda", dtype=torch.bfloat16)
        )
        quantize_(preflight, make_int4_config())
        preflight_output = preflight(torch.randn(4, 256, device="cuda", dtype=torch.bfloat16))
        torch.cuda.synchronize()
        result["backend_preflight"] = {
            "status": "ok",
            "packing_format": INT4_PACKING_FORMAT,
            "weight_type": type(preflight[0].weight).__name__,
            "output_shape": list(preflight_output.shape),
        }
        del preflight, preflight_output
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

        calibration_rows, calibration_ids = stable_sample(raw[CALIBRATION_SPLIT], CALIBRATION_SAMPLES, DATA_SEED)
        evaluation_rows, evaluation_ids = stable_sample(raw[EVALUATION_SPLIT], EVALUATION_SAMPLES, DATA_SEED + 1)
        result["dataset"]["calibration_ids_hash"] = hash_ids(calibration_ids)
        result["dataset"]["evaluation_ids_hash"] = hash_ids(evaluation_ids)
        result["dataset"]["filter"] = "non_empty_text"
        result["dataset"]["shuffle"] = False

        class TokenizedTextDataset(Dataset):
            """Convert fixed text rows into causal language model inputs."""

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
            """Pad on the right and build the attention mask; the evaluation order stays unchanged."""
            width = max(len(ids) for ids in batch)
            input_ids = torch.full((len(batch), width), tokenizer.pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, ids in enumerate(batch):
                values = torch.tensor(ids, dtype=torch.long)
                input_ids[row, : len(ids)] = values
                attention_mask[row, : len(ids)] = 1
            return {"input_ids": input_ids, "attention_mask": attention_mask}

        def make_loader(rows):
            return DataLoader(
                TokenizedTextDataset(rows["text"]),
                batch_size=BATCH_SIZE,
                shuffle=False,
                collate_fn=collate_token_ids,
            )

        calibration_loader = make_loader(calibration_rows)
        evaluation_loader = make_loader(evaluation_rows)

        def load_model():
            model = AutoModelForCausalLM.from_pretrained(
                MODEL_ID,
                revision=resolved_commit,
                cache_dir=MODEL_CACHE_DIR,
                local_files_only=LOCAL_FILES_ONLY,
                dtype=torch.bfloat16,
            ).to("cuda").eval()
            return model

        def apply_policy(model, default_bits=None, overrides=None):
            """Build an exact FQN configuration for each Linear, avoiding the conflict between `_default` and filter_fn."""
            overrides = overrides or {}
            mapping = {}
            for fqn, module in model.named_modules():
                if not isinstance(module, nn.Linear):
                    continue
                bits = overrides.get(fqn, default_bits)
                if bits is None:
                    continue
                mapping[fqn] = (
                    Int8WeightOnlyConfig()
                    if bits == 8
                    else make_int4_config()
                )
            quantize_(model, FqnToConfig(mapping), filter_fn=None)

        def evaluate(model, loader):
            """Compute the token-weighted NLL, throughput, and peak memory of the fixed DataLoader."""
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            total_loss = 0.0
            total_tokens = 0
            started = time.perf_counter()
            with torch.inference_mode():
                for batch in loader:
                    input_ids = batch["input_ids"].to("cuda")
                    attention_mask = batch["attention_mask"].to("cuda")
                    labels = input_ids.masked_fill(attention_mask == 0, -100)
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                    valid_tokens = int((labels[:, 1:] != -100).sum().item())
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
                "tokens_per_second": total_tokens / max(elapsed_s, 1e-9),
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            }

        def release(model):
            del model
            gc.collect()
            torch.cuda.empty_cache()

        def run_candidate(name, default_bits=None, overrides=None, loader=evaluation_loader):
            """Apply the candidate on an independent model copy, recording the planned bit widths and the actual module paths."""
            model = load_model()
            overrides = overrides or {}
            linear_numel = {
                fqn: module.weight.numel()
                for fqn, module in model.named_modules()
                if isinstance(module, nn.Linear)
            }
            planned_bits = {
                fqn: overrides.get(fqn, default_bits if default_bits is not None else 16)
                for fqn in linear_numel
            }
            if default_bits is not None:
                apply_policy(model, default_bits=default_bits, overrides=overrides)
            metrics = evaluate(model, loader)
            modules = dict(model.named_modules())
            path_evidence = {
                fqn: {
                    "module_type": type(modules[fqn]).__name__,
                    "weight_type": type(getattr(modules[fqn], "weight", None)).__name__,
                    "planned_bits": planned_bits[fqn],
                }
                for fqn in linear_numel
            }
            total_weight_numel = sum(linear_numel.values())
            weighted_bits = sum(linear_numel[fqn] * planned_bits[fqn] for fqn in linear_numel)
            bit_histogram = {
                str(bits): sum(numel for fqn, numel in linear_numel.items() if planned_bits[fqn] == bits)
                for bits in sorted(set(planned_bits.values()))
            }
            record = {
                "name": name,
                "default_bits": default_bits,
                "overrides": overrides,
                "state_bytes": state_bytes(model),
                "effective_average_bits": weighted_bits / max(total_weight_numel, 1),
                "planned_weight_numel_by_bits": bit_histogram,
                "metrics": metrics,
                "path_evidence": path_evidence,
            }
            release(model)
            return record

        current_stage = "sensitivity_matrix"
        bf16 = run_candidate("bf16", loader=evaluation_loader)
        uniform_int8_calibration = run_candidate("uniform_int8_calibration", default_bits=8, loader=calibration_loader)

        reference_model = load_model()
        block_fqns = {
            block_index: [
                fqn
                for fqn, module in reference_model.named_modules()
                if isinstance(module, nn.Linear) and fqn.startswith(f"model.layers.{block_index}.")
            ]
            for block_index in range(len(reference_model.model.layers))
        }
        release(reference_model)
        if any(not fqns for fqns in block_fqns.values()):
            raise RuntimeError("至少一个 Decoder Block 未发现可量化 Linear 模块")

        sensitivity = []
        for block_index, fqns in block_fqns.items():
            candidate = run_candidate(
                f"sensitivity::block_{block_index}",
                default_bits=8,
                overrides={fqn: 4 for fqn in fqns},
                loader=calibration_loader,
            )
            sensitivity.append({
                "block_index": block_index,
                "module_count": len(fqns),
                "module_fqns": fqns,
                "calibration_nll": candidate["metrics"]["mean_nll"],
                "nll_increase_vs_uniform_int8": (
                    candidate["metrics"]["mean_nll"]
                    - uniform_int8_calibration["metrics"]["mean_nll"]
                ),
                "path_evidence": {fqn: candidate["path_evidence"][fqn] for fqn in fqns},
            })
        sensitivity.sort(key=lambda row: row["nll_increase_vs_uniform_int8"], reverse=True)
        result["sensitivity"] = sensitivity

        current_stage = "final_candidate_matrix"
        uniform_int8 = run_candidate("uniform_int8", default_bits=8)
        uniform_int4 = run_candidate("uniform_int4", default_bits=4)
        candidates = [uniform_int8, uniform_int4]
        block_count = len(block_fqns)
        protected_counts = sorted({
            max(1, min(block_count, math.ceil(block_count * fraction)))
            for fraction in PROTECTED_FRACTIONS
        })
        result["workload"]["resolved_protected_counts"] = protected_counts
        for protected_count in protected_counts:
            protected_rows = sensitivity[:protected_count]
            protected_blocks = [row["block_index"] for row in protected_rows]
            protected_fqns = [fqn for row in protected_rows for fqn in row["module_fqns"]]
            candidate = run_candidate(
                f"mixed_int4_protect_{protected_count}_of_{block_count}_blocks",
                default_bits=4,
                overrides={fqn: 8 for fqn in protected_fqns},
            )
            candidate["protected_blocks"] = protected_blocks
            candidate["protected_block_fraction"] = protected_count / block_count
            candidates.append(candidate)

        bf16_nll = bf16["metrics"]["mean_nll"]
        int4_nll = uniform_int4["metrics"]["mean_nll"]
        int8_nll = uniform_int8["metrics"]["mean_nll"]
        quality_gap = max(int4_nll - int8_nll, 1e-12)
        int4_bytes = uniform_int4["state_bytes"]
        for candidate in [bf16, *candidates]:
            candidate_nll = candidate["metrics"]["mean_nll"]
            candidate["nll_ratio_vs_bf16"] = candidate_nll / max(bf16_nll, 1e-12)
            candidate["capacity_reduction_vs_bf16"] = 1.0 - candidate["state_bytes"] / bf16["state_bytes"]
            candidate["quality_gate_passed"] = candidate["nll_ratio_vs_bf16"] <= MAX_NLL_RATIO
            if candidate["name"].startswith("mixed_"):
                extra_mib = (candidate["state_bytes"] - int4_bytes) / (1024 ** 2)
                recovered_nll = int4_nll - candidate_nll
                candidate["extra_mib_vs_uniform_int4"] = extra_mib
                candidate["quality_recovery_fraction"] = recovered_nll / quality_gap
                candidate["nll_recovery_per_extra_mib"] = recovered_nll / max(extra_mib, 1e-12)

        for candidate in candidates:
            candidate["pareto_optimal"] = not any(
                other is not candidate
                and other["state_bytes"] <= candidate["state_bytes"]
                and other["metrics"]["mean_nll"] <= candidate["metrics"]["mean_nll"]
                and (
                    other["state_bytes"] < candidate["state_bytes"]
                    or other["metrics"]["mean_nll"] < candidate["metrics"]["mean_nll"]
                )
                for other in candidates
            )
        result["candidates"] = [bf16, *candidates]

        acceptable = [
            row for row in candidates
            if row["quality_gate_passed"] and row["pareto_optimal"]
        ]
        selected = min(acceptable, key=lambda row: row["state_bytes"]) if acceptable else None
        result["selected_candidate"] = selected["name"] if selected else None
        result["evidence_level"] = "matched_mixed_bit_quality_capacity_pareto_matrix"
        if selected is None:
            result["decision"] = "tune_bit_allocation"
        elif selected["name"].startswith("mixed_"):
            result["decision"] = "accept_mixed_bit_candidate"
        elif selected["name"] == "uniform_int4":
            result["decision"] = "accept_uniform_int4"
        else:
            result["decision"] = "accept_uniform_int8"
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
    **{key: result.get(key) for key in ("failure", "evidence_level", "decision", "selected_candidate")},
})
```

#### 5.3 Read the results

The reading cell only displays the data manifest, the sensitivity ranking, the candidate matrix, and the decision; it does not re-download the model or data or execute quantization.

```python
# 5.3 Only read the JSON saved by 5.2, and display the run identity, sensitivity, and candidate matrix in tiers.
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
        "selected_candidate": saved.get("selected_candidate"),
    })
    print("\n层敏感度排序")
    for row in saved.get("sensitivity", []):
        print({"block_index": row.get("block_index"), "module_count": row.get("module_count"), "nll_increase": row.get("nll_increase_vs_uniform_int8")})
    print("\n最终候选矩阵")
    for row in saved.get("candidates", []):
        print({
            "name": row.get("name"),
            "nll_ratio_vs_bf16": row.get("nll_ratio_vs_bf16"),
            "state_bytes": row.get("state_bytes"),
            "effective_average_bits": row.get("effective_average_bits"),
            "quality_gate_passed": row.get("quality_gate_passed"),
            "pareto_optimal": row.get("pareto_optimal"),
            "quality_recovery_fraction": row.get("quality_recovery_fraction"),
            "nll_recovery_per_extra_mib": row.get("nll_recovery_per_extra_mib"),
            "tokens_per_second": row.get("metrics", {}).get("tokens_per_second"),
        })
else:
    print(f"等待 Mixed-bit 机制矩阵：{OUTPUT_PATH}")
```

#### 5.4 Interpret the protection budget, capacity, and quality results

First confirm that the calibration and evaluation sample ID hashes differ, then check whether the highly sensitive Blocks are really kept as INT8. `effective_average_bits` denotes the planned bit width weighted by the number of linear-layer weight elements; `quality_recovery_fraction` denotes how much of the INT8–INT4 quality gap the candidate recovers relative to uniform INT4; `nll_recovery_per_extra_mib` compares the NLL recovered per additional 1 MiB of state. The final choice must simultaneously pass the independent quality threshold and lie on the Pareto frontier of the current candidates.

`default3` has completed the v4 full-layer Block sweep. Protecting 3/24 highly sensitive Blocks reduces the state capacity by about 39.1% relative to BF16 at an effective average bit width of 4.36, with an NLL ratio of 1.0494, which just passes the 1.05 threshold, and recovers about 31.3% of the INT8–INT4 quality gap relative to uniform INT4. It is the most capacity-frugal boundary candidate; protecting 6/24 Blocks lowers the NLL ratio to 1.0352 and recovers about 49.4% of the quality, making it more suitable as a robust re-measurement candidate. The throughput of all three mixed-bit tiers does not exceed BF16, and peak memory is also higher, so this section only accepts the bit-allocation mechanism and does not form conclusions about kernels, deployment memory, or serving acceleration.

| Observation item | Field to read | Conclusion that should be formed locally | Cannot be extrapolated to |
|---|---|---|---|
| Run identity | `resolved_model_commit`, the two sample ID hashes, `failure` | Whether the model is fixed and calibration is isolated from evaluation | Other models or data distributions |
| Sensitivity | `sensitivity[].block_index`, `nll_increase_vs_uniform_int8` | Which Decoder Blocks need higher-precision protection more | Sensitive-layer positions in unmeasured models |
| Bit-width budget | `protected_block_fraction`, `effective_average_bits` | The actual protection fraction and the weight-weighted bit width | The encoding efficiency of the artifact file |
| Quality recovery | `quality_recovery_fraction`, `nll_recovery_per_extra_mib` | Whether added capacity effectively repairs the uniform INT4 error | All changes in downstream task quality |
| Pareto decision | `quality_gate_passed`, `pareto_optimal`, `selected_candidate` | Accept the smallest qualifying candidate or continue tuning | Backend compatibility, throughput, and latency gains |
## Related Reading

- [torchao: FqnToConfig API](https://docs.pytorch.org/ao/stable/api_reference/generated/torchao.quantization.FqnToConfig.html)
- [FQN configuration example for torchao and vLLM](https://docs.pytorch.org/ao/stable/eager_tutorials/torchao_vllm_integration.html)
- [HAWQ](https://arxiv.org/abs/1905.03696)
- [HAWQ-V2](https://arxiv.org/abs/1911.03852)
- [82. Quantization Artifact Evaluation Project](./82_Quantization_Artifact_Evaluation_Project.md)
