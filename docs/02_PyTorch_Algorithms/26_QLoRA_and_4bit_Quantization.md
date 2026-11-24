# 26. QLoRA and 4bit Quantization | QLoRA 与 4-bit 量化

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `quantization compression`, `QLoRA`, `4-bit` | **Audience:** quantization compression learners

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/26_QLoRA_and_4bit_Quantization.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Full-parameter fine-tuning needs to save weights, gradients, and optimizer state for the base parameters; after LoRA freezes the base, the residency cost of the base weights, that is, the footprint of keeping the weights loaded in device memory, must still be paid. QLoRA compresses the base to 4-bit and freezes it, then uses a small number of LoRA parameters to learn task changes, thereby handling “base size” and “the number of parameters that need updating” separately.

This section observes three objects along one training forward pass: how the 4-bit base is stored, how the LoRA bypass produces an increment, and how the two paths are merged. When studying, focus on comparing the relationship among base compression, bypass updates, and output error.

**Keywords:** `QLoRA`, `NF4`, `LoRA`

---

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Use [`BASE-CPU`](../guide.md#base-cpu), and run [the problems and tests in Step 4](#mechanism-practice).
- **Real GPU measurement:** Use [`Q-QLORA`](../topic_discussion/quantization_compression/quickstart.md#q-qlora-quickstart); for the experiment environment, run configuration, and fixed workload, see [Step 5](#gpu-experiment).

---
## Prerequisite Reading

**Overview:** Before entering this section, first understand how weight compression reduces the base cost, and then understand how the LoRA bypass carries the trainable parameters.
- [14. LoRA Tutorial](./14_LoRA_Tutorial.md)
- [25. W8A16 Quantization](./25_Quantization_W8A16.md)

---

## Step 1: How QLoRA organizes the base and the training branch

QLoRA compresses the base weights to 4-bit and freezes them, training only the floating-point parameters in the LoRA bypass. The input activation is the intermediate tensor output by the previous layer and serves as the input to the current layer. The same activation passes through the base transformation and the low-rank bypass, and the two results are added and used to compute the loss. Frozen means no gradient is computed for the base weights, but the upstream activation may still need to backpropagate through this transformation.

NF4 uses a four-bit index to select a weight approximation from a set of non-uniform representative values; the process of restoring the compressed representation to the floating-point approximation used for computation is called dequantization. Storage precision describes how the weights are encoded, and compute precision describes the numerical format used by the operations; 4-bit describes weight storage and does not mean that the matrix multiply, activations, adapter gradients, or optimizer state all use 4-bit. When observing training memory, these objects must be counted separately rather than directly multiplying the parameter count by half a byte. Resident memory describes the footprint of state that stays loaded, whereas peak memory is the maximum simultaneously occupied during execution and may also include activations and temporary workspace.

| Object involved | Storage or compute mode | Updated? | Role in the training flow |
|---|---|---|---|
| Base weights | NF4 indices and scale metadata; restored to a floating-point approximation at compute time | Frozen | Provide the compressed base transformation |
| Code points and scale factors | Lookup and range-restoration information | Not updated as adapter parameters | Restore indices to compute weights |
| LoRA bypass | Floating-point low-rank matrices | Updated | Learn task-related increments |
| Adapter optimizer state | Saved with the optimizer and precision policy | Updated with the adapter | Accounted separately from the storage cost of the frozen base |
| Input activation | Participates in computation of both branches | Receives gradients when needed | Pass gradients to earlier trainable layers |

![QLoRA flow diagram](../public/02_PyTorch_Algorithms/26_qlora_flow.svg)
## Step 2: How NF4 uses 4-bit code points to represent weights

The 4-bit NormalFloat representation (NF4) uses a 4-bit index to select one of 16 representative values; these representative values are called code points and together form a lookup table. It is constructed from the cumulative distribution function (CDF) and quantile function of the standard normal distribution, making the code points denser near 0 and sparser in the tails, so as to approximate a roughly normal weight distribution; the error of a specific layer still depends on grouping and outliers. Grouping divides several weights into one group that shares a scale factor; the factor is used to restore the numerical range of this group, and a particularly large weight may make the representation of other values coarser.

Intuitively, INT4 “spreads points uniformly”, whereas NF4 “places points gathered by probability density”: regions where weights occur with high probability (near 0) have denser code points, and tail regions have sparser code points.

To explain “code points are denser in high-probability regions”, a teaching approximation can be written using standard normal quantiles:

$$
q_i = \Phi^{-1}(p_i), \quad p_i = \frac{i - 0.5}{16}, \quad i = 1,2,\dots,16
$$

Here $i$ is the code point number, $p_i$ is the $i$-th representative probability, $\Phi$ is the cumulative distribution function of the standard normal distribution, and $\Phi^{-1}$ is its inverse function. This formula explains the design intuition; the real bitsandbytes NF4 codebook also includes endpoints, normalization, and zero handling, and cannot be replaced term by term by this approximation.

For example, a weight value is first normalized to `0.20`, then mapped to the nearest NF4 code point `0.161`, and finally multiplied by the scale factor of the group to restore the approximate weight. This example shows that NF4 stores indices, and the actual floating-point value comes from “code point × scale factor”. Double Quantization can further compress quantization metadata such as scale factors; it is an extension of the NF4 storage path and does not change the training division of “frozen base, updated LoRA”. It reduces the residency cost of scale factors and does not automatically reduce the peak of activations, LoRA gradients, or optimizer state.

| Representation | Source of code points | Code point distribution | Meaning for fine-tuning |
|---|---|---|---|
| INT4 | Equally spaced integer code points | Uniform point placement | Simple to implement, but does not necessarily fit the weight distribution |
| NF4 | Quantiles of the standard normal distribution | Denser near 0, sparser in the tails | Closer to common weight distributions under the same 4-bit index |
| NF4 + Double Quantization | NF4 code points and re-quantized scale factors | Both weights and metadata are compressed | Further reduces base storage overhead |
## Step 3: Why frozen weights still need to pass input gradients

After the code points are obtained by index lookup, multiplying by the scale factor restores the approximate base weights. Let the input be $x\in\mathbb R^{b\times d_{\mathrm{in}}}$, the base approximation be $\hat W\in\mathbb R^{d_{\mathrm{out}}\times d_{\mathrm{in}}}$, and the low-rank matrices be $A\in\mathbb R^{r\times d_{\mathrm{in}}}$, $B\in\mathbb R^{d_{\mathrm{out}}\times r}$. The output is

$$
y=x\hat W^{\top}+(xA^{\top})B^{\top}\frac{\alpha}{r}.
$$

Here $b$ is the batch size, $d_{\mathrm{in}}$ and $d_{\mathrm{out}}$ are the input and output dimensions, $r$ is the rank, and $\alpha$ is the scaling hyperparameter. Freezing $\hat W$ saves the gradient and optimizer state of this weight; the derivative with respect to the input $x$ still contains the base transformation. If the entire base branch is placed in no-gradient computation, the upstream adapter loses this part of the gradient.

| Stage | Forward role | Backward responsibility |
| --- | --- | --- |
| Lookup and scaling | Restore the floating-point approximate weights | Indices, code points, and scales stay frozen |
| Base transformation | Multiply the input by the restored weights | Retain the gradient with respect to the input; do not update the base |
| LoRA bypass | Input passes through the low-rank matrices and scaling in order | Update the adapter and contribute the input gradient |
| Output addition | Merge the two results | Add the input gradients of the two paths |

![NF4 dequantization and LoRA forward merge](../public/02_PyTorch_Algorithms/26_qlora_mechanism.svg)
<a id="mechanism-practice"></a>

## Step 4: Implement and verify the QLoRA forward path

The problem area simulates one QLoRA forward pass: NF4 indices first go through lookup and scaling to restore approximate base weights, and are then merged with the low-rank increment of LoRA; it also counts the number of trainable adapter parameters and the optimizer state bytes. Three TODOs respectively complete dequantization, the addition of the outputs of the two branches, and the parameter accounting; the tests check the restored values, the output, the input gradients, and which parameters are counted.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Restore NF4 base weights<br>`QLoRALinearSim.forward` | Map indices 0–15 to NF4 code points and apply the scale factor | Convert indices to the long integer type, and restore a weight shape consistent with the base while staying frozen | Index data type, restored shape, and finite values |
| TODO 2: Merge the LoRA bypass<br>`QLoRALinearSim.forward` | Compute the base output and the low-rank increment separately, then merge them with LoRA scaling | The output shape is unchanged, only LoRA parameters can be updated, and the input retains the gradients of both branches | Explicit reference formula, bypass contribution, and input gradient reference values |
| TODO 3: Count trainable state<br>`qlora_trainable_state_ledger` | Count trainable adapter parameters and their optimizer state bytes | Accumulate only parameters with `requires_grad=True`, and do not count NF4 buffers as training state | Parameter ownership, optimizer state, and the two base byte conventions |


```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

```


```python
# The problem area practices NF4 lookup, the LoRA bypass, and trainable parameter filtering separately.
# The skeleton provides the code points, frozen buffers, adapter initialization, and the state byte formulas.

def create_nf4_lookup_table() -> torch.Tensor:
    """Return the 16 approximate NF4 code points used for teaching."""
    nf4_values = [
        -1.0, -0.696, -0.525, -0.395, -0.284, -0.185, -0.091, 0.0,
        0.080, 0.161, 0.246, 0.338, 0.441, 0.563, 0.723, 1.0,
    ]
    return torch.tensor(nf4_values)


class QLoRALinearSim(nn.Module):
    """Simulate the NF4 base with INT8 indices and learn the increment with LoRA parameters."""

    def __init__(self, in_features: int, out_features: int, r: int = 8, alpha: float = 16.0):
        """Create frozen index buffers and trainable low-rank parameters."""
        super().__init__()
        if any(type(value) is not int or value <= 0 for value in (in_features, out_features, r)):
            raise ValueError("输入维度、输出维度与秩必须为正整数")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha 必须为正有限数")
        self.register_buffer('weight_nf4_indices', torch.randint(0, 16, (out_features, in_features), dtype=torch.int8))
        self.register_buffer('weight_scale', torch.tensor(1.0))
        self.register_buffer('nf4_table', create_nf4_lookup_table())
        self.lora_A = nn.Parameter(torch.randn(r, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.register_buffer('scaling', torch.tensor(alpha / r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the sum of the frozen NF4 base output and the trainable LoRA increment."""
        # ==========================================
        # TODO 1: Restore the NF4 base weights
        # ==========================================
        # indices = ???                  # Data type is torch.long; shape is the same as weight_nf4_indices.
        # dequantized_base_weight = ???  # Shape is [out_features, in_features].
        raise NotImplementedError('TODO 1：恢复 NF4 底座权重')

        # ==========================================
        # TODO 2: Merge the LoRA bypass
        # ==========================================
        # base_out = ???  # [..., out_features]; output of the base transformation, retaining the input gradient.
        # lora_out = ???  # Same shape as the base output; contains the scaled low-rank bypass contribution.
        raise NotImplementedError('TODO 2：合并 LoRA 旁路')
        return base_out + lora_out


def qlora_trainable_state_ledger(
    layer: QLoRALinearSim, *, optimizer_bytes_per_parameter: int = 8
) -> dict[str, int]:
    """Count index and scale storage and the adapter state budget.

    Indices use an INT8 container; packed_nf4_bytes estimates the cost of sharing one byte between two indices.
    Neither base convention counts the shared codebook, and optimizer bytes are the budget at the specified precision.
    """
    if type(optimizer_bytes_per_parameter) is not int or optimizer_bytes_per_parameter <= 0:
        raise ValueError('optimizer_bytes_per_parameter must be positive')
    # ==========================================
    # TODO 3: Count trainable state
    # ==========================================
    # trainable_parameters = ???  # Accumulate only the element counts of parameters with requires_grad=True.
    raise NotImplementedError('TODO 3：统计可训练状态')
    index_container_bytes = layer.weight_nf4_indices.numel() * layer.weight_nf4_indices.element_size()
    scale_metadata_bytes = layer.weight_scale.numel() * layer.weight_scale.element_size()
    packed_nf4_bytes = (layer.weight_nf4_indices.numel() + 1) // 2 + scale_metadata_bytes
    base_storage_bytes = (
        layer.weight_nf4_indices.numel() * layer.weight_nf4_indices.element_size()
        + layer.weight_scale.numel() * layer.weight_scale.element_size()
    )
    optimizer_state_bytes = trainable_parameters * optimizer_bytes_per_parameter
    return {
        'trainable_parameters': trainable_parameters,
        'base_storage_bytes': base_storage_bytes,
        'index_container_bytes': index_container_bytes,
        'packed_nf4_bytes': packed_nf4_bytes,
        'optimizer_state_bytes': optimizer_state_bytes,
    }

```

## Test

The tests verify NF4 lookup, the LoRA bypass, trainable-state ownership, and gradient flow separately; each mechanism TODO has an independent test entry.

```python
def _build_qlora_fixture():
    """Construct a fixed NF4 index, scale factor, and LoRA parameters for reuse by the mechanism tests."""
    layer = QLoRALinearSim(in_features=4, out_features=3, r=2, alpha=8.0)
    with torch.no_grad():
        layer.weight_nf4_indices.copy_(torch.tensor([
            [0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11],
        ], dtype=torch.int8))
        layer.weight_scale.copy_(torch.tensor(0.5))
        layer.lora_A.copy_(torch.tensor([
            [0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8],
        ], dtype=layer.lora_A.dtype))
        layer.lora_B.copy_(torch.tensor([
            [0.9, -0.1], [0.2, 0.3], [-0.4, 0.7],
        ], dtype=layer.lora_B.dtype))
    return layer


# Mechanism tests: check the code point representation, bypass contribution, freezing constraints, and forward equivalence separately.
def test_nf4_lookup_and_dequantization():
    """Verify that the NF4 table contains 16 finite code points and can restore the corresponding weight shape."""
    table = create_nf4_lookup_table()
    assert table.shape == (16,)
    assert table[0] < 0 < table[-1]
    layer = _build_qlora_fixture()
    restored = layer.nf4_table[layer.weight_nf4_indices.long()] * layer.weight_scale
    assert restored.shape == layer.weight_nf4_indices.shape
    assert torch.isfinite(restored).all()


def test_lora_branch_contract():
    """Verify that the LoRA bypass actually changes the base output while preserving the output shape."""
    layer = _build_qlora_fixture()
    x = torch.tensor([[[0.1, -0.2, 0.3, -0.4], [0.5, 0.6, -0.7, 0.8]]])
    base_weight = layer.nf4_table[layer.weight_nf4_indices.long()] * layer.weight_scale
    base_out = F.linear(x, base_weight)
    out = layer(x)
    assert out.shape == (1, 2, 3)
    assert not torch.allclose(out, base_out, atol=1e-6)


def test_qlora_trainable_state_ledger_contract():
    """Verify that base residency and LoRA training state cannot be mixed into the same ledger."""
    layer = _build_qlora_fixture()
    ledger = qlora_trainable_state_ledger(layer, optimizer_bytes_per_parameter=8)
    expected_trainable = layer.lora_A.numel() + layer.lora_B.numel()
    assert ledger['trainable_parameters'] == expected_trainable
    assert ledger['optimizer_state_bytes'] == expected_trainable * 8
    assert ledger['base_storage_bytes'] > 0
    assert ledger['base_storage_bytes'] == ledger['index_container_bytes'] + layer.weight_scale.element_size()
    assert ledger['packed_nf4_bytes'] < ledger['base_storage_bytes']


def test_frozen_base_gradient_contract():
    """Verify that gradients flow to the LoRA parameters rather than the NF4 base state."""
    layer = _build_qlora_fixture()
    x = torch.randn(1, 2, 4, requires_grad=True)
    layer(x).sum().backward()
    restored = layer.nf4_table[layer.weight_nf4_indices.long()] * layer.weight_scale
    effective = restored + (layer.lora_B @ layer.lora_A) * layer.scaling
    expected = effective.detach().sum(dim=0).expand_as(x)
    torch.testing.assert_close(x.grad, expected)
    assert layer.lora_A.grad is not None
    assert layer.lora_B.grad is not None
    assert not layer.weight_nf4_indices.requires_grad
    assert layer.weight_nf4_indices.grad is None
    assert layer.weight_scale.grad is None


def test_qlora_output_contract():
    """Verify that the implementation output matches the explicit base-plus-LoRA reference formula."""
    layer = _build_qlora_fixture()
    x = torch.randn(1, 2, 4)
    out = layer(x)
    reference_weight = layer.nf4_table[layer.weight_nf4_indices.long()] * layer.weight_scale
    reference = F.linear(x, reference_weight) + (x @ layer.lora_A.T) @ layer.lora_B.T * layer.scaling
    assert torch.allclose(out, reference, atol=1e-5)



def test_partial_freeze_and_odd_storage():
    """Partial freezing changes only the training state; odd index counts round up to whole bytes."""
    layer = QLoRALinearSim(3, 3, r=2)
    layer.lora_A.requires_grad_(False)
    ledger = qlora_trainable_state_ledger(layer)
    assert ledger["trainable_parameters"] == layer.lora_B.numel()
    assert ledger["packed_nf4_bytes"] == 5 + layer.weight_scale.element_size()
    assert ledger["optimizer_state_bytes"] == layer.lora_B.numel() * 8


def test_invalid_qlora_configuration():
    """Invalid dimensions, rank, scaling, and byte budgets fail before computation."""
    for kwargs in ({"r": 0}, {"r": 1.5}, {"alpha": float("nan")}, {"alpha": float("inf")}):
        try:
            QLoRALinearSim(4, 3, **kwargs)
        except ValueError:
            continue
        raise AssertionError("非法QLoRA配置未被拒绝")
    layer = _build_qlora_fixture()
    for size in (0, True, 2.5):
        try:
            qlora_trainable_state_ledger(layer, optimizer_bytes_per_parameter=size)
        except ValueError:
            continue
        raise AssertionError("非法优化器字节预算未被拒绝")


def run_qlora_tests():
    """Run the NF4, LoRA bypass, gradient, and output contract tests in order."""
    for test in (
        test_nf4_lookup_and_dequantization,
        test_lora_branch_contract,
        test_qlora_trainable_state_ledger_contract,
        test_frozen_base_gradient_contract,
        test_qlora_output_contract,
        test_partial_freeze_and_odd_storage,
        test_invalid_qlora_configuration,
    ):
        test()
    print('✅ QLoRA 机制测试通过：NF4、LoRA 旁路、冻结基座与梯度流向均已验证。')


run_qlora_tests()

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
# The problem area practices NF4 lookup, the LoRA bypass, and trainable parameter filtering separately.
# The skeleton provides the code points, frozen buffers, adapter initialization, and the state byte formulas.

def create_nf4_lookup_table() -> torch.Tensor:
    """Return the 16 approximate NF4 code points used for teaching."""
    nf4_values = [
        -1.0, -0.696, -0.525, -0.395, -0.284, -0.185, -0.091, 0.0,
        0.080, 0.161, 0.246, 0.338, 0.441, 0.563, 0.723, 1.0,
    ]
    return torch.tensor(nf4_values)


class QLoRALinearSim(nn.Module):
    """Simulate the NF4 base with INT8 indices and learn the increment with LoRA parameters."""

    def __init__(self, in_features: int, out_features: int, r: int = 8, alpha: float = 16.0):
        """Create frozen index buffers and trainable low-rank parameters."""
        super().__init__()
        if any(type(value) is not int or value <= 0 for value in (in_features, out_features, r)):
            raise ValueError("输入维度、输出维度与秩必须为正整数")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha 必须为正有限数")
        self.register_buffer('weight_nf4_indices', torch.randint(0, 16, (out_features, in_features), dtype=torch.int8))
        self.register_buffer('weight_scale', torch.tensor(1.0))
        self.register_buffer('nf4_table', create_nf4_lookup_table())
        self.lora_A = nn.Parameter(torch.randn(r, in_features) * 0.01)
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        self.register_buffer('scaling', torch.tensor(alpha / r))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the sum of the frozen NF4 base output and the trainable LoRA increment."""
        # TODO 1: Restore the NF4 base weights
        indices = self.weight_nf4_indices.long()
        dequantized_base_weight = self.nf4_table[indices] * self.weight_scale

        # TODO 2: Merge the LoRA bypass
        base_out = F.linear(x, dequantized_base_weight)
        lora_out = (x @ self.lora_A.T) @ self.lora_B.T * self.scaling
        return base_out + lora_out


def qlora_trainable_state_ledger(
    layer: QLoRALinearSim, *, optimizer_bytes_per_parameter: int = 8
) -> dict[str, int]:
    """Count index and scale storage and the adapter state budget.

    Indices use an INT8 container; packed_nf4_bytes estimates the cost of sharing one byte between two indices.
    Neither base convention counts the shared codebook, and optimizer bytes are the budget at the specified precision.
    """
    if type(optimizer_bytes_per_parameter) is not int or optimizer_bytes_per_parameter <= 0:
        raise ValueError('optimizer_bytes_per_parameter must be positive')
    # TODO 3: Count trainable state
    trainable_parameters = sum(parameter.numel() for parameter in layer.parameters() if parameter.requires_grad)
    index_container_bytes = layer.weight_nf4_indices.numel() * layer.weight_nf4_indices.element_size()
    scale_metadata_bytes = layer.weight_scale.numel() * layer.weight_scale.element_size()
    packed_nf4_bytes = (layer.weight_nf4_indices.numel() + 1) // 2 + scale_metadata_bytes
    base_storage_bytes = (
        layer.weight_nf4_indices.numel() * layer.weight_nf4_indices.element_size()
        + layer.weight_scale.numel() * layer.weight_scale.element_size()
    )
    optimizer_state_bytes = trainable_parameters * optimizer_bytes_per_parameter
    return {
        'trainable_parameters': trainable_parameters,
        'base_storage_bytes': base_storage_bytes,
        'index_container_bytes': index_container_bytes,
        'packed_nf4_bytes': packed_nf4_bytes,
        'optimizer_state_bytes': optimizer_state_bytes,
    }

```

### Analysis

#### TODO 1: Restore the NF4 base weights

- The NF4 state stores the 0–15 code point indices and the scale factor, and before the matrix multiply it must be restored to a floating-point approximate weight with the same shape as the base.
- The answer converts the indices to the long integer type, then performs a lookup and applies the scaling; the index type, restored shape, and finite-value tests prove that the representation relation holds.

#### TODO 2: Merge the LoRA bypass

- The base output and the low-rank increment are computed separately, and the increment must be multiplied by `alpha / r` before it can be added to the base output.
- The answer completes and merges the two paths; the explicit reference formula checks the output, and the gradient test compares the input gradient with the reference value from the complete effective weight, preventing freezing from being mistakenly written as cutting off the base branch.

#### TODO 3: Count trainable state

- The training state contains only the LoRA parameters with gradients enabled; the NF4 indices, scale factor, and code point table are frozen buffers.
- The answer counts parameters by `requires_grad` and then computes the specified optimizer byte budget; the partial-freeze test confirms that the filtering actually takes effect, and the odd-index test checks the upward rounding of the packing estimate. The index and scale convention does not include a shared codebook, and the INT8 container is also not equal to the 4-bit residency of a real backend.

<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment — BF16 LoRA and NF4 QLoRA paired matrix

The CPU problems have already confirmed the relationship among the frozen base, the low-rank bypass, and the trainable state; the GPU experiment further compares memory, training time, and evaluation loss of the same LoRA update on a BF16 base and an NF4 base. Only when the real 4-bit parameter state and the paired results both hold can you judge whether the quantized base reduces training resources.

| Learning question | Confirmed on CPU | To be confirmed on GPU |
|---|---|---|
| Whether an NF4 base can reduce LoRA training resources at an acceptable quality cost | NF4 lookup, LoRA increment, frozen base, and training-state ownership | The real 4-bit parameter path; peak memory, per-step time, and independent evaluation loss at different sequence lengths |

### 5.1 Environment and fixed workload

This experiment uses the dedicated `Q-QLORA` environment. On the first run, first complete the [QLoRA GPU environment Quickstart](../topic_discussion/quantization_compression/quickstart.md#q-qlora-quickstart); if the environment already exists, run the Profile preflight and then start JupyterLab. The two paths use the same model commit, mutually exclusive training / validation / test data splits, LoRA rank, target modules, optimizer steps, and random seed, changing only the base representation; the test set only forms the final quality evidence.

| Configuration layer | Fixed convention in this section | Modification rule |
|---|---|---|
| Environment | `Q-QLORA`; Transformers + bitsandbytes + PEFT; a single NVIDIA GPU | Do not install together with quantized artifacts or Serving environments |
| Model and data | `Qwen/Qwen2.5-1.5B-Instruct`; fixed WikiText-2 train/validation/test | `default1` keeps the 0.5B baseline; a scale change must create a new run record |
| Workload | Sequence lengths 64 / 128 / 256 Token; 20 optimizer steps per path | Increment the workload version after the step count or length matrix changes |
| Paired variable | BF16 LoRA → NF4 + double quant QLoRA; unified rank, target modules, and random seed | Change only the base representation at a time |
| Training control | micro-batch 1; gradient accumulation 1; activation recomputation off by default; unified BF16 compute | If activation recomputation is enabled, both paths must enable it together |
| Measurement metrics | Real 4-bit path, peak memory, per-step time, independent test loss | Quality and resources must be judged together |
| Result assets | JSON and the adapter directory for each matrix point | A formal re-measurement uses a unique `RUN_LABEL` |


```python
# 5.1 Only defines the paired training matrix; by default it does not download the model or occupy a GPU.
import os
from pathlib import Path

# Learner entry point: an ordinary re-measurement usually changes only these two items.
RUN_MODE = "dry_run"  # Default dry_run: only register the plan; change to real_gpu after confirming the environment.
RUN_LABEL = "default2"  # Default default2; corresponds to the 1.5B re-measurement and keeps the 0.5B negative result of default1.

# Model source: main is automatically resolved in 5.2 to the immutable commit used for this run.
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"  # Check whether the NF4 base saving can amortize training overhead after the model is scaled up.
MODEL_REVISION = "main"  # Can be a branch, tag, or commit hash.
DATA_SOURCE = "huggingface"  # huggingface downloads a fixed snapshot; local_jsonl reads a registered offline copy.
DATASET_ID = "Salesforce/wikitext"  # Language-model dataset used for LoRA / QLoRA paired training.
DATASET_CONFIG = "wikitext-2-raw-v1"  # Uses the configuration that preserves the original text.
DATASET_REVISION = "f776294184f13b8ff2337b3841cf9269a6216d1e"  # Fixed Hub commit.
TRAIN_SPLIT = "train"  # Updates the adapter parameters.
VALIDATION_SPLIT = "validation"  # Observes the training process and does not participate in the final quality conclusion.
TEST_SPLIT = "test"  # Independently compares BF16 LoRA with NF4 QLoRA.
TRAIN_SAMPLES = 128  # Number of training samples; increasing it lengthens the execution time of each matrix point.
VALIDATION_SAMPLES = 64  # Number of validation samples; must not participate in parameter updates.
TEST_SAMPLES = 64  # Number of independent test samples; must not participate in training or threshold adjustment.
DATA_SEED = 42  # Fixes sample selection and Trainer DataLoader order.
HF_HUB_CACHE = os.getenv("HF_HUB_CACHE")  # Optional model cache environment variable; uses the default directory when unset.
MODEL_CACHE_DIR = Path(HF_HUB_CACHE) if HF_HUB_CACHE else None  # Model cache directory.
HF_DATASETS_CACHE = os.getenv("HF_DATASETS_CACHE")  # Optional data cache environment variable; uses the default directory when unset.
DATA_CACHE_DIR = Path(HF_DATASETS_CACHE) if HF_DATASETS_CACHE else None  # Data cache directory.
LOCAL_DATA_FILES = None  # In local_jsonl mode, pass the train/validation/test JSONL paths.
LOCAL_FILES_ONLY = False  # True: use only cached models; False: allow online revision resolution and download of missing files.

# Fixed experiment identity: increment the version when the protocol changes, and do not encode the version into the stable ID.
ENVIRONMENT_PROFILE = "Q-QLORA"  # Must pass the preflight of the Profile with the same name before running.
WORKLOAD_ID = "quant-qlora-mechanism"  # BF16 LoRA and NF4 QLoRA paired training matrix.
WORKLOAD_VERSION = "v4"  # v4 keeps the pairing protocol unchanged and only raises the model scale from 0.5B to 1.5B.

# Training matrix: increment WORKLOAD_VERSION when the following content changes.
SEQUENCE_LENGTHS = (64, 128, 256)  # Observe activation growth and base compression gains at the same time.
TRAIN_BATCH_SIZE = 1  # Per-device micro-batch; both paths must match.
GRADIENT_ACCUMULATION_STEPS = 1  # Number of micro-batches accumulated per optimizer update; both paths must match.
MAX_STEPS = 20  # Optimizer steps per matrix point; avoid treating single-step runnability as training evidence.
COMPUTE_DTYPE = "bfloat16"  # Forward and LoRA compute type shared by both paths.
LEARNING_RATE = 2e-4  # Learning rate of the LoRA parameters; both paths must match.
TARGET_MODULES = ("q_proj", "v_proj")  # Both paths inject the same Attention projection layers.
LORA_RANK = 8  # Low-rank dimension; increasing it increases trainable parameters and memory.
LORA_ALPHA = 16  # LoRA scaling numerator; together with rank it determines the bypass strength.
LORA_DROPOUT = 0.05  # Dropout probability of the LoRA bypass.
USE_GRADIENT_CHECKPOINTING = False  # False isolates the base quantization gain; if enabled, both paths must enable it together.
BNB_QUANT_TYPE = "nf4"  # bitsandbytes 4-bit quantization type.
USE_DOUBLE_QUANT = True  # Whether to further compress quantization constants; applies only to the QLoRA base.
MAX_TEST_LOSS_RATIO = 1.10  # Upper limit of QLoRA final test loss relative to BF16 LoRA.
SEED = 42  # Fixes initialization and training randomness.

ADAPTER_RELATIVE_PATH = f"benchmarks/artifacts/26_qlora/{RUN_LABEL}"  # Repository-relative adapter directory; anchored uniformly by 5.2.
OUTPUT_RELATIVE_PATH = f"benchmarks/results/26_lora_qlora_mechanism_matrix_{RUN_LABEL}.json"  # Repository-relative result path; anchored uniformly by 5.2.

```

### 5.2 Execute and save JSON

The execution cell loads the BF16 and NF4 bases separately for each sequence length, injects the same LoRA configuration, and completes the same number of steps. Each record saves the base path confirmation, trainable parameters, initial/final evaluation loss, training time, and peak memory at the same time; if either path fails, structured failure information is retained.


```python
# 5.2 Execute the BF16 LoRA / NF4 QLoRA paired matrix and save JSON.
import gc
import hashlib
import importlib.metadata
import json
import platform
import random
import time

import torch


def locate_repo_root(start=None):
    """Locate the repository root upward from the current directory so the result location is not affected by the Jupyter launch directory."""
    current = Path.cwd().resolve() if start is None else Path(start).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "02_PyTorch_Algorithms").is_dir() and (candidate / "requirements").is_dir():
            return candidate
    raise RuntimeError("无法定位仓库根目录；请从本仓库内启动 JupyterLab")


REPO_ROOT = locate_repo_root()
ADAPTER_ROOT = REPO_ROOT / ADAPTER_RELATIVE_PATH
OUTPUT_JSON = REPO_ROOT / OUTPUT_RELATIVE_PATH


def package_version(name):
    """Read the dependency version; return None when it is missing."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def resolve_model_commit(model_id, requested_revision, cache_dir, local_files_only):
    """Resolve a branch, tag, or commit request into the immutable commit used only for this run."""
    if local_files_only:
        from huggingface_hub.constants import HF_HUB_CACHE as DEFAULT_HUB_CACHE

        hub_cache = Path(cache_dir) if cache_dir else Path(DEFAULT_HUB_CACHE)
        repo_cache = hub_cache / f"models--{model_id.replace('/', '--')}"
        ref_path = repo_cache / "refs" / requested_revision
        resolved = ref_path.read_text(encoding="utf-8").strip() if ref_path.is_file() else requested_revision
        if not (repo_cache / "snapshots" / resolved).is_dir():
            raise FileNotFoundError(f"本地缓存无法解析 {model_id}@{requested_revision}")
        source = "local_cache_ref"
    else:
        from huggingface_hub import HfApi

        resolved = HfApi().model_info(repo_id=model_id, revision=requested_revision).sha
        source = "huggingface_hub_api"
    if not resolved:
        raise RuntimeError(f"无法将 {model_id}@{requested_revision} 解析为 commit hash")
    return str(resolved), source


result = {
    "schema_version": "quantization-mechanism-gpu/v7",
    "chapter": "26",
    "run_mode": RUN_MODE,
    "run_label": RUN_LABEL,
    "environment_profile": ENVIRONMENT_PROFILE,
    "framework": {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": package_version("transformers"),
        "peft": package_version("peft"),
        "bitsandbytes": package_version("bitsandbytes"),
        "datasets": package_version("datasets"),
        "accelerate": package_version("accelerate"),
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
    },
    "workload": {
        "id": WORKLOAD_ID,
        "version": WORKLOAD_VERSION,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "resolved_model_commit": None,
        "revision_resolution_source": None,
        "cache_dir": str(MODEL_CACHE_DIR) if MODEL_CACHE_DIR else None,
        "sequence_lengths": list(SEQUENCE_LENGTHS),
        "batch_size": TRAIN_BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "steps": MAX_STEPS,
        "compute_dtype": COMPUTE_DTYPE,
        "target_modules": list(TARGET_MODULES),
        "lora_rank": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "lora_dropout": LORA_DROPOUT,
        "gradient_checkpointing": USE_GRADIENT_CHECKPOINTING,
        "seed": SEED,
    },
    "baseline": {"name": "bf16_lora"},
    "candidate": {
        "name": "nf4_qlora",
        "quant_type": BNB_QUANT_TYPE,
        "double_quant": USE_DOUBLE_QUANT,
    },
    "measurement_matrix": [],
    "artifact_manifests": [],
    "failure": None,
    "evidence_level": "not_executed",
    "decision": None,
}

failure_stage = "environment_preflight"
if RUN_MODE == "real_gpu":
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("RUN_MODE=real_gpu 但 CUDA 不可用")

        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )

        failure_stage = "model_and_data_loading"
        resolved_commit, resolution_source = resolve_model_commit(
            MODEL_ID, MODEL_REVISION, MODEL_CACHE_DIR, LOCAL_FILES_ONLY
        )
        result["workload"]["resolved_model_commit"] = resolved_commit
        result["workload"]["revision_resolution_source"] = resolution_source
        compute_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16}[COMPUTE_DTYPE]

        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            revision=resolved_commit,
            cache_dir=MODEL_CACHE_DIR,
            local_files_only=LOCAL_FILES_ONLY,
            use_fast=True,
        )
        if tokenizer.pad_token is None:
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

        def stable_sample(dataset, count, seed):
            """Filter out empty text and then sample with a fixed random seed."""
            eligible = [index for index, text in enumerate(dataset["text"]) if text and text.strip()]
            selected = random.Random(seed).sample(eligible, count)
            return dataset.select(selected), selected

        def hash_ids(ids):
            """Generate a stable sample ID hash without copying the original text."""
            return hashlib.sha256(",".join(map(str, ids)).encode("utf-8")).hexdigest()

        train_rows, train_ids = stable_sample(raw[TRAIN_SPLIT], TRAIN_SAMPLES, DATA_SEED)
        validation_rows, validation_ids = stable_sample(raw[VALIDATION_SPLIT], VALIDATION_SAMPLES, DATA_SEED + 1)
        test_rows, test_ids = stable_sample(raw[TEST_SPLIT], TEST_SAMPLES, DATA_SEED + 2)
        result["dataset"].update({
            "train_ids_hash": hash_ids(train_ids),
            "validation_ids_hash": hash_ids(validation_ids),
            "test_ids_hash": hash_ids(test_ids),
            "filter": "non_empty_text",
        })

        def tokenize_dataset(dataset, sequence_length):
            """Tokenize the fixed data splits; the Trainer uses a PyTorch DataLoader internally."""
            return dataset.map(
                lambda batch: tokenizer(
                    batch["text"],
                    truncation=True,
                    padding="max_length",
                    max_length=sequence_length,
                ),
                batched=True,
                remove_columns=["text"],
            )

        def run_path(path_name, sequence_length):
            """Run BF16 LoRA or NF4 QLoRA at one sequence length."""
            torch.manual_seed(SEED)
            quantized = path_name == "nf4_qlora"
            load_kwargs = {
                "revision": resolved_commit,
                "cache_dir": MODEL_CACHE_DIR,
                "local_files_only": LOCAL_FILES_ONLY,
                "device_map": {"": 0},
            }
            if quantized:
                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type=BNB_QUANT_TYPE,
                    bnb_4bit_use_double_quant=USE_DOUBLE_QUANT,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
            else:
                load_kwargs["dtype"] = compute_dtype

            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
            model.config.use_cache = False
            if quantized:
                model = prepare_model_for_kbit_training(
                    model, use_gradient_checkpointing=USE_GRADIENT_CHECKPOINTING
                )
            elif USE_GRADIENT_CHECKPOINTING:
                model.gradient_checkpointing_enable()
            model = get_peft_model(
                model,
                LoraConfig(
                    r=LORA_RANK,
                    lora_alpha=LORA_ALPHA,
                    lora_dropout=LORA_DROPOUT,
                    target_modules=list(TARGET_MODULES),
                    task_type="CAUSAL_LM",
                ),
            )
            trainable_parameters = sum(
                parameter.numel() for parameter in model.parameters() if parameter.requires_grad
            )
            total_parameters = sum(parameter.numel() for parameter in model.parameters())
            base_parameters_frozen = all(
                ("lora_" in name) or (not parameter.requires_grad)
                for name, parameter in model.named_parameters()
            )
            params4bit_count = sum(
                parameter.numel()
                for parameter in model.parameters()
                if type(parameter).__name__ == "Params4bit"
            )

            train_dataset = tokenize_dataset(train_rows, sequence_length)
            validation_dataset = tokenize_dataset(validation_rows, sequence_length)
            test_dataset = tokenize_dataset(test_rows, sequence_length)
            trainer = Trainer(
                model=model,
                train_dataset=train_dataset,
                eval_dataset=validation_dataset,
                data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
                args=TrainingArguments(
                    output_dir=str(
                        PART02_ROOT
                        / f"benchmarks/results/26_lora_qlora_tmp/{RUN_LABEL}/{path_name}_{sequence_length}"
                    ),
                    per_device_train_batch_size=TRAIN_BATCH_SIZE,
                    per_device_eval_batch_size=TRAIN_BATCH_SIZE,
                    max_steps=MAX_STEPS,
                    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
                    bf16=COMPUTE_DTYPE == "bfloat16",
                    fp16=COMPUTE_DTYPE == "float16",
                    learning_rate=LEARNING_RATE,
                    logging_strategy="no",
                    disable_tqdm=True,
                    save_strategy="no",
                    report_to=[],
                    seed=SEED,
                    data_seed=DATA_SEED,
                ),
            )
            initial_validation_loss = float(trainer.evaluate()["eval_loss"])
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            base_allocated_bytes = int(torch.cuda.memory_allocated())
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            train_output = trainer.train()
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
            incremental_peak_allocated_bytes = max(
                0, peak_allocated_bytes - base_allocated_bytes
            )
            final_validation_loss = float(trainer.evaluate()["eval_loss"])
            final_test_loss = float(
                trainer.evaluate(test_dataset, metric_key_prefix="test")["test_loss"]
            )
            adapter_path = ADAPTER_ROOT / f"{path_name}_{sequence_length}"
            adapter_path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(adapter_path, safe_serialization=True)
            adapter_files = sorted(
                file.name for file in adapter_path.iterdir() if file.is_file()
            )
            artifact_manifest = {
                "path": adapter_path.relative_to(REPO_ROOT).as_posix(),
                "files": adapter_files,
                "has_config": "adapter_config.json" in adapter_files,
                "has_weights": any(name.endswith((".safetensors", ".bin")) for name in adapter_files),
                "base_model_id": MODEL_ID,
                "base_model_commit": resolved_commit,
                "base_representation": "nf4" if quantized else COMPUTE_DTYPE,
                "target_modules": list(TARGET_MODULES),
            }
            record = {
                "path": path_name,
                "sequence_length": sequence_length,
                "initial_validation_loss": initial_validation_loss,
                "final_validation_loss": final_validation_loss,
                "validation_loss_change": final_validation_loss - initial_validation_loss,
                "final_test_loss": final_test_loss,
                "train_loss": float(train_output.training_loss),
                "training_ms": elapsed_ms,
                "training_ms_per_step": elapsed_ms / MAX_STEPS,
                "base_allocated_bytes": base_allocated_bytes,
                "peak_allocated_bytes": peak_allocated_bytes,
                "incremental_peak_allocated_bytes": incremental_peak_allocated_bytes,
                "trainable_parameters": trainable_parameters,
                "total_parameters": total_parameters,
                "base_parameters_frozen": base_parameters_frozen,
                "params4bit_count": params4bit_count,
                "path_confirmed": (
                    base_parameters_frozen
                    and ((params4bit_count > 0) if quantized else (params4bit_count == 0))
                ),
                "artifact_manifest": artifact_manifest,
            }
            del trainer, model, train_dataset, validation_dataset, test_dataset
            gc.collect()
            torch.cuda.empty_cache()
            return record

        failure_stage = "paired_training"
        matrix = []
        for sequence_length in SEQUENCE_LENGTHS:
            matrix.append(run_path("bf16_lora", sequence_length))
            matrix.append(run_path("nf4_qlora", sequence_length))

        comparisons = []
        for sequence_length in SEQUENCE_LENGTHS:
            baseline = next(
                row for row in matrix
                if row["sequence_length"] == sequence_length and row["path"] == "bf16_lora"
            )
            candidate = next(
                row for row in matrix
                if row["sequence_length"] == sequence_length and row["path"] == "nf4_qlora"
            )
            comparisons.append({
                "sequence_length": sequence_length,
                "peak_memory_saved_bytes": (
                    baseline["peak_allocated_bytes"] - candidate["peak_allocated_bytes"]
                ),
                "peak_memory_reduction_ratio": 1.0 - candidate["peak_allocated_bytes"] / max(
                    1, baseline["peak_allocated_bytes"]
                ),
                "incremental_training_peak_ratio": (
                    candidate["incremental_peak_allocated_bytes"] / max(
                        1, baseline["incremental_peak_allocated_bytes"]
                    )
                ),
                "step_time_ratio": candidate["training_ms_per_step"] / max(
                    1e-9, baseline["training_ms_per_step"]
                ),
                "final_test_loss_ratio": candidate["final_test_loss"] / max(
                    1e-9, baseline["final_test_loss"]
                ),
                "trainable_parameter_match": (
                    candidate["trainable_parameters"] == baseline["trainable_parameters"]
                ),
            })

        failure_stage = "artifact_and_decision"
        paths_confirmed = all(row["path_confirmed"] for row in matrix)
        trainable_parameters_matched = all(
            row["trainable_parameter_match"] for row in comparisons
        )
        memory_improved = all(row["peak_memory_reduction_ratio"] > 0 for row in comparisons)
        quality_allowed = all(
            row["final_test_loss_ratio"] <= MAX_TEST_LOSS_RATIO for row in comparisons
        )
        artifact_manifests = [row["artifact_manifest"] for row in matrix]
        artifacts_complete = all(
            item["has_config"] and item["has_weights"] for item in artifact_manifests
        )
        result.update({
            "measurement_matrix": matrix,
            "comparisons": comparisons,
            "artifact_manifests": artifact_manifests,
            "evidence_level": "matched_bf16_lora_nf4_qlora_sequence_matrix",
            "decision": (
                "accept_qlora_candidate"
                if paths_confirmed and trainable_parameters_matched
                and memory_improved and quality_allowed and artifacts_complete
                else "tune_qlora_protocol"
            ),
        })
    except Exception as exc:
        result.update({
            "failure": {
                "stage": failure_stage,
                "type": type(exc).__name__,
                "message": str(exc),
            },
            "evidence_level": "failed_real_gpu_attempt",
            "decision": "reject_until_failure_resolved",
        })

OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print({
    "result_path": OUTPUT_JSON.relative_to(REPO_ROOT).as_posix(),
    "failure": result.get("failure"),
    "evidence_level": result.get("evidence_level"),
    "decision": result.get("decision"),
})

```

### 5.3 Read the results

The reading cell only displays the sequence length matrix, paired comparisons, failure status, and evidence level of the two training paths; it does not reload the model or start training.


```python
# 5.3 Only reads the JSON saved by 5.2 and presents it in layers by run identity, training matrix, and adapter delivery.
if OUTPUT_JSON.exists():
    saved = json.loads(OUTPUT_JSON.read_text(encoding="utf-8"))
    workload = saved.get("workload", {})
    print("运行身份与决策")
    print({
        "run_label": saved.get("run_label"),
        "model_id": workload.get("model_id"),
        "resolved_model_commit": workload.get("resolved_model_commit"),
        "steps": workload.get("steps"),
        "failure": saved.get("failure"),
        "evidence_level": saved.get("evidence_level"),
        "decision": saved.get("decision"),
    })
    comparisons = saved.get("comparisons", [])
    print(f"\nLoRA / QLoRA 配对摘要（{len(comparisons)} 个长度）")
    for row in comparisons:
        print(row)
    manifests = saved.get("artifact_manifests", [])
    print(f"\nadapter 产物（{len(manifests)} 个）")
    for item in manifests:
        print({
            "path": item.get("path"),
            "base_representation": item.get("base_representation"),
            "complete": bool(item.get("has_config") and item.get("has_weights")),
        })
else:
    print(f"等待 LoRA / QLoRA 配对矩阵：{OUTPUT_JSON}")

```

### 5.4 Interpret the evidence and decision

First confirm that the BF16 path has no `Params4bit`, that the NF4 path really contains 4-bit parameters, and that both paths update only LoRA parameters. Then compare peak memory, per-step training time, and final test loss point by point, and finally check whether the adapter configuration and weight files are complete; an advantage at a single length cannot replace the complete matrix.

The 0.5B matrix of `default1` only confirmed the real 4-bit path and adapter delivery: although NF4 reduces resident base memory, the total peak, per-step time, and test loss all failed admission. After `default2` kept the training protocol unchanged and switched to the 1.5B model, the total peak memory at the three sequence lengths dropped by 14.8%–26.7%, test loss increased by 3.8%–4.2%, and all six adapters were complete, so QLoRA is accepted as a candidate for capacity-constrained scenarios.

This is not free acceleration: QLoRA's per-step training time increases by 18.1%–41.4%, and the incremental training workspace reaches 1.74–2.92 times that of BF16 LoRA. Only after scaling up the model does the resident base saving of NF4 cover the additional workspace. The current results support using QLoRA as a capacity-constrained adapter-training candidate; long-run convergence, adapter merging, and deployment loading need to be verified in complete training and the target inference backend.

| Observation item | Fields read | Conclusion that should be formed locally | Cannot be extrapolated to |
|---|---|---|---|
| Run identity | `resolved_model_commit`, the three sample ID hashes, `failure` | Whether the two paths share the model and mutually exclusive data splits | Other models, data, or training budgets |
| Path confirmation | `params4bit_count`, `base_parameters_frozen`, `path_confirmed` | Whether the NF4 base and the LoRA update responsibility really hold | Deployment quantized artifacts such as GPTQ/AWQ |
| Resource gain | `peak_memory_saved_bytes`, `peak_memory_reduction_ratio`, `incremental_training_peak_ratio`, `step_time_ratio` | How much QLoRA reduces resident-plus-training peak at each length and how much training time it adds | Multi-GPU training and long-run throughput |
| Quality constraint | `final_test_loss_ratio` | Whether QLoRA passes the fixed test loss ceiling | Business tasks and generation quality |
| Adapter delivery | `artifact_manifests`, `trainable_parameter_match` | Whether the trainable parameters of the two paths match and whether the configuration, weights, and base commit are complete | Compatibility of the merged model with the Serving backend |
| Decision | `evidence_level`, `decision` | Accept the candidate or continue adjusting the training protocol | Production training stability and final deployment gains |

## Related Reading

Continue comparing adapter training and delivery; for real low-bit loading and compute precision configuration, refer to the official implementations.

- [The original QLoRA paper](https://arxiv.org/abs/2305.14314)
- [Transformers: bitsandbytes quantization](https://huggingface.co/docs/transformers/main/quantization/bitsandbytes)
- [PEFT: LoRA](https://huggingface.co/docs/peft/main/package_reference/lora)
- [65. QLoRA Selection Project](./65_QLoRA_Selection_Project.md): compare quality, resources, and adapter delivery constraints.
- [62. Instruction Fine-Tuning Project](./62_Instruction_Fine_Tuning_Project.md)
