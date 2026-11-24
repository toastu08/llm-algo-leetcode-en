# 14. LoRA Tutorial | 低秩适配教程

**Difficulty:** Medium | **Environment:** [CPU-first, GPU optional](#runtime-environment) | **Tags:** `training fine-tuning`, `LoRA`, `PEFT` | **Audience:** learners of training mechanisms

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/14_LoRA_Tutorial.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

The most direct way to fine-tune a large model is to update all parameters, but this rapidly amplifies memory pressure: besides the model weights, gradients and optimizer state must also be stored. In many scenarios, what we really need is not to rewrite the entire model, but to make a small adaptation on top of the existing capabilities.

Parameter-efficient fine-tuning (PEFT) adapts the model by training only some parameters or adding a small number of new parameters. Low-Rank Adaptation (LoRA) is one such method: freeze the original weights and add a trainable low-rank bypass.

The labels and loss of SFT determine what the model learns, and LoRA determines which parameters are updated during training. Here, an adapter refers to the newly added trainable low-rank branch, and its mounting position is the target linear layer into which that branch is connected. This section first selects the linear layers to modify, then computes the output of the low-rank branch, and finally merges the increment back into the base model; from this you can compute how many parameters are added, check the first-step gradients, and compare the inference output before and after merging.

**Keywords:** `LoRA`, `PEFT`, `adapter`, `target modules`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) by default and runs the [Step 4 questions and tests](#mechanism-practice).
- **Framework check:** To check PEFT's LoRA injection and merge behavior, use [`PT-CPU`](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart); this environment already contains the basic-exercise dependencies, so you can run the [framework consistency check](#framework-check) directly after completing Step 4.
- **Real GPU measurement:** To verify the target-module hit rate, update resources, and merge error on a real model, read [Step 5](#gpu-experiment); the experiment environment and fixed workload are described in 5.1.

---
## Prerequisite Reading

**Overview:** First understand module parameters and the SFT supervision contract, then see how LoRA restricts the trainable path.
- [P0: 09. PyTorch nn.Module Basics](../00_Prerequisites/09_PyTorch_nn_Module_Basics.md)
- [13. SFT Supervision and Loss](../02_PyTorch_Algorithms/13_SFT_Training_Loop.md)

---
## Step 1: How LoRA selects the update path and carries it through training and deployment

Full-parameter fine-tuning updates all trainable weights in the model. LoRA keeps the base linear transformations frozen and adds a low-rank branch beside selected linear layers only; the attention projections handle information interaction such as queries and content reading, and the feed-forward network (MLP) projections handle per-Token channel transformations; choosing which layers carry the adapter determines where the trainable increment is added, and it can be merged back into the base weights before deployment.

| Location | Adaptable projection range | Representation path changed | Suitable starting point |
| --- | --- | --- | --- |
| Attention | Query and value projections | Query and content aggregation path | Basic choice when the parameter budget is very tight |
| Attention | Query, key, value, and output projections | A more complete attention representation | When more attention adaptation capacity is needed |
| Feed-forward network | Gate, expansion, and back-projection | Per-Token feed-forward representation | When more feed-forward adaptation capacity is needed |

![LoRA training bypass and deployment merge diagram](../public/02_PyTorch_Algorithms/14_lora_adapter.svg)

## Step 2: How low-rank parameters, scaling, and zero initialization determine the training starting point

Once the mounting positions are fixed, three questions remain to be answered: whether the low-rank bypass can preserve the input and output dimensions of the original layer, whether it perturbs the frozen base at the start of training, and how to control the increment magnitude under different ranks. The rank of a matrix can be understood as the number of independent directions; LoRA uses fewer directions to describe the weight change, and the configured rank gives the upper bound of the increment rank. Below, the shapes of A/B are first determined from the dimensions, and then scaling and zero initialization are introduced.

Let the layer input be $x\in\mathbb{R}^{d_{in}}$, the layer output be $h\in\mathbb{R}^{d_{out}}$, and the frozen weight be $W_0\in\mathbb{R}^{d_{out}\times d_{in}}$. LoRA connects two small matrices in parallel beside the main transformation: $A$ maps the input to rank $r$, and $B$ maps it back to the output space; $\Delta W$ denotes the low-rank weight increment, and $\alpha$ is the scaling hyperparameter that controls the increment magnitude. The standard scaling takes $s=\alpha/r$, so the weight increment and the forward output are respectively:

$$\Delta W=sBA, \qquad h=W_0x+\Delta Wx=W_0x+\frac{\alpha}{r}BAx$$

The number of trainable parameters added by a single linear layer is:

$$N_{\mathrm{LoRA}}=r d_{in}+d_{out}r=r(d_{in}+d_{out})$$

At the start of training, set $B=0$, so $\Delta W=0$ and the module output matches the frozen base. At this point $B$ can obtain gradients in the first backward pass, while the gradient of $A$ is temporarily zero because it is multiplied by $B$; only after $B$ leaves zero does $A$ begin to receive non-zero gradients. This is the expected update order brought by zero initialization and does not mean that the gradient path is disconnected. The bypass can also use Dropout: randomly mask some input features during training to reduce overfitting, and disable it during evaluation and merge checks.

| Object | Shape or definition | Role during training |
| --- | --- | --- |
| Base weight $W_0$ | $d_{out} \times d_{in}$ | Frozen; preserves the original capability |
| Down-projection matrix $A$ | $r \times d_{in}$ | Compresses the input into the low-rank space |
| Up-projection matrix $B$ | $d_{out} \times r$ | Restores the output dimension; initialized to zero |
| Rank $r$ | Width of the low-rank space | Controls the bypass capacity and parameter count |
| Scaling coefficient $s$ | $\alpha/r$ in standard LoRA | Controls the update magnitude of the bypass relative to the base |
| Dropout | Applies only to the bypass input | Reduces overfitting when adapting on small data |

![LoRA zero initialization and the gradient start order](../public/02_PyTorch_Algorithms/14_lora_gradient_start.svg)

## Step 3: How the forward increment is merged at deployment

When not merged, the input passes through both the frozen main branch and the low-rank bypass. Before deployment, the increment can be written back into the main weight:

$$W_{\mathrm{merged}}=W_0+\frac{\alpha}{r}BA, \qquad W_{\mathrm{merged}}x=W_0x+\frac{\alpha}{r}BAx$$

This way, deployment no longer performs the two extra bypass matrix multiplications. Merge equivalence should be checked in evaluation mode or with the bypass Dropout disabled; Dropout in training mode makes outputs differ from run to run and cannot be used directly as the merge error. The implementation must also ensure that the same increment is written back only once.

| Path | Computation | Fact that needs verification |
| --- | --- | --- |
| Training / unmerged | Adds the main-branch output and the low-rank increment | Updates occur only in the low-rank bypass |
| Initial state | The up-projection matrix is zero | The output equals the frozen base output |
| Inference after merge | The main weight has absorbed the low-rank increment | The output matches the unmerged inference path |
| Repeated merge | No longer changes the main weight | The same increment can be written back only once |

<a id="mechanism-practice"></a>

## Step 4: Implement the low-rank bypass and the merge invariant

The problem area implements a minimal `LoRALinear`: first establish the frozen base and the trainable A/B parameters, then implement the addition of the main branch and the low-rank bypass, and finally write the same increment back into the base in one go. The initialization rules are provided by the skeleton so that attention stays on the three mechanisms that change LoRA behavior.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Establish the low-rank parameter path<br>`LoRALinear.__init__` | Create the frozen base and the trainable A/B parameters | The parameter shapes match rank, the $\alpha/r$ scaling is explicit, the base is frozen, and A/B are trainable | Check that the base is frozen, the A/B shapes, the trainable parameter count, and that the initial weight increment is zero |
| TODO 2: Compute the bypass increment<br>`LoRALinear.forward` | Superimpose the low-rank bypass in the unmerged state | The main branch and the bypass use the same input and the same scaling rule | Check that the bypass formula matches numerically and verify that the first-step gradients enter A/B along the expected path |
| TODO 3: Generate the merge increment<br>`LoRALinear.merge_weights` | Obtain the weight to be written back from A/B and the scaling | The increment shape matches the base, and it is written back only in the unmerged state | Check that the merge increment is correct, the outputs before and after merging agree, and repeated merging no longer changes the weight |


```python
import torch
import torch.nn as nn
import math
```


```python
def count_trainable_parameters(module: nn.Module) -> int:
    """Count the parameters with requires_grad=True in the module."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class LoRALinear(nn.Module):
    """LoRA module that adds a trainable low-rank increment beside a linear layer.

    The main linear layer is frozen; `lora_A` and `lora_B` learn the increment, and `merged` records whether the increment has been written back to the main weight.

    Args:
        in_features: Input feature dimension.
        out_features: Output feature dimension.
        r: LoRA low-rank dimension, must be positive.
        lora_alpha: Scaling coefficient that controls the bypass increment.
        lora_dropout: Dropout probability applied only to the input of the unmerged LoRA branch.

    Note:
        When `merged=False`, the main branch and the LoRA bypass are executed; when `merged=True`, only the updated main branch is executed.
    """
    def __init__(self, in_features: int, out_features: int, r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.0):
        """Freeze the base linear layer and train only the low-rank LoRA bypass."""
        super().__init__()
        if any(type(value) is not int or value <= 0 for value in (in_features, out_features)):
            raise ValueError('in_features 和 out_features 必须为正数')
        if type(r) is not int or r <= 0:
            raise ValueError('r 必须为正数')
        if not math.isfinite(lora_alpha) or lora_alpha <= 0:
            raise ValueError('lora_alpha 必须为正数')
        if lora_dropout < 0.0 or lora_dropout > 1.0:
            raise ValueError('lora_dropout 必须位于 [0, 1]')
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = self.lora_alpha / self.r
        self.lora_dropout = nn.Dropout(lora_dropout)
        self.merged = False  # Records whether the LoRA increment has been merged into the main weight
        
        # ==========================================
        # TODO 1: Establish the frozen base and the trainable low-rank bypass
        # ==========================================
        # self.linear = ???  # Base linear layer without bias
        # self.linear.weight.requires_grad = ???  # Whether the base weight may receive gradients
        # self.lora_A = ???  # [r, in_features], reduces the dimension first
        # self.lora_B = ???  # [out_features, r], then increases the dimension
        raise NotImplementedError("TODO 1：建立冻结基座与 LoRA 低秩参数")
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize the parameters according to the rules of the base layer and the LoRA bypass respectively."""
        # Skeleton initialization: B is zero, ensuring that ΔW = BA = 0 at the start of training.
        nn.init.kaiming_uniform_(self.linear.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the base linear-layer output and superimpose the LoRA increment when not merged."""
        result = self.linear(x)
        if self.merged:
            return result

        # ==========================================
        # TODO 2: Compute the low-rank bypass increment in the unmerged state
        # ==========================================
        # adapter_input = ???  # Apply dropout only to the bypass input.
        # adapter_delta = ???  # Output increment after passing through A/B and applying the scaling.
        raise NotImplementedError("TODO 2：实现 LoRA 旁路前向")
        return result + adapter_delta

    def merge_weights(self):
        """Merge the LoRA increment into the base weight and make repeated calls safe."""
        if self.merged:
            return

        # ==========================================
        # TODO 3: Generate a merge increment with the same shape as the base
        # ==========================================
        # delta_weight = ???  # Obtained from A/B and the scaling, without modifying A/B.
        raise NotImplementedError("TODO 3：生成 LoRA 合并增量")
        with torch.no_grad():
            self.linear.weight.add_(delta_weight)
        self.merged = True

```

## Test

Run the CPU mechanism test below to check parameter freezing, low-rank matrix shapes, the gradient path, the bypass forward formula, and the merge invariant.

```python
def _build_lora_test_case():
    """Construct a fixed-size CPU-first LoRA test sample."""
    torch.manual_seed(42)
    in_dim, out_dim = 128, 256
    layer = LoRALinear(in_dim, out_dim, r=8, lora_alpha=16, lora_dropout=0.0)
    x = torch.randn(32, 10, in_dim)
    return layer, x, in_dim, out_dim

def _assert_parameter_contract(layer, in_dim, out_dim):
    """Verify the frozen main weight, the LoRA shapes, and the trainable parameter count."""
    assert not layer.linear.weight.requires_grad, "主权重应该被冻结"
    assert count_trainable_parameters(layer) == 8 * (in_dim + out_dim), "LoRA 可训练参数量统计错误"
    assert layer.lora_A.shape == (8, in_dim), "lora_A 形状错误"
    assert layer.lora_B.shape == (out_dim, 8), "lora_B 形状错误"

def _assert_gradient_route(layer, x):
    """Verify the gradient order under zero initialization and that the base stays frozen."""
    layer(x).sum().backward()
    assert layer.lora_B.grad is not None and torch.any(layer.lora_B.grad != 0), "零初始化时 B 应先获得非零梯度"
    assert layer.lora_A.grad is not None and torch.all(layer.lora_A.grad == 0), "B 为零时 A 的首步梯度应为零"
    assert layer.linear.weight.grad is None, "冻结主权重不应该获得梯度"

    layer.zero_grad(set_to_none=True)
    with torch.no_grad():
        layer.lora_B.normal_(0, 0.02)
    layer(x).sum().backward()
    assert layer.lora_A.grad is not None and torch.any(layer.lora_A.grad != 0), "B 离开零点后 A 应获得非零梯度"
    assert layer.lora_B.grad is not None and torch.any(layer.lora_B.grad != 0), "B 应持续获得非零梯度"
    layer.zero_grad(set_to_none=True)
    with torch.no_grad():
        layer.lora_B.zero_()

def _assert_forward_and_merge(layer, x):
    """Verify the LoRA forward formula and the equivalence before and after merge."""
    with torch.no_grad():
        out_base = layer.linear(x)
        out_initial = layer(x)
        assert torch.allclose(out_initial, out_base), "初始化错误：lora_B 应为零"
        layer.lora_B.normal_(0, 0.02)
        out_separate = layer(x)
        manual = layer.linear(x) + (x @ layer.lora_A.T) @ layer.lora_B.T * layer.scaling
        assert torch.allclose(out_separate, manual, atol=1e-6), "LoRA 前向公式或缩放实现错误"
        layer.eval()
        layer.merge_weights()
        out_merged = layer(x)
        assert layer.merged, "merge 后应记录 merged 状态"
        assert torch.allclose(out_separate, out_merged, atol=1e-5), "merge 后输出与分离路径不一致"
        merged_weight = layer.linear.weight.detach().clone()
        layer.merge_weights()
        assert torch.allclose(layer.linear.weight, merged_weight), "重复 merge 改变了主权重"

def _assert_lora_boundaries(in_dim, out_dim, x):
    """Verify invalid arguments and the training/evaluation behavior of dropout."""
    for kwargs in ({'r': 0}, {'r': 1.5}, {'r': True}, {'lora_alpha': 0}, {'lora_alpha': float('inf')}, {'lora_alpha': float('nan')}, {'lora_dropout': 1.1}):
        try:
            LoRALinear(in_dim, out_dim, **kwargs)
        except ValueError:
            continue
        raise AssertionError("非法参数没有触发 ValueError")

    dropout_layer = LoRALinear(in_dim, out_dim, r=4, lora_dropout=0.5)
    with torch.no_grad():
        dropout_layer.lora_B.normal_(0, 0.02)
    dropout_layer.eval()
    assert torch.allclose(dropout_layer(x), dropout_layer(x)), "eval 模式输出应保持稳定"
    dropout_layer.train()
    assert not torch.allclose(dropout_layer(x), dropout_layer(x)), "train 模式应启用 LoRA dropout"


def _assert_frozen_base_input_gradient():
    """After the base parameters are frozen, input activations still receive gradients through the base transformation."""
    layer = LoRALinear(4, 3, r=2)
    x = torch.randn(2, 4, requires_grad=True)
    layer(x).sum().backward()
    expected = layer.linear.weight.detach().sum(dim=0).expand_as(x)
    torch.testing.assert_close(x.grad, expected)
    assert layer.linear.weight.grad is None


def test_lora():
    """Check freezing, initialization gradients, the forward pass, and idempotent merging."""
    layer, x, in_dim, out_dim = _build_lora_test_case()
    _assert_parameter_contract(layer, in_dim, out_dim)
    _assert_gradient_route(layer, x)
    layer.zero_grad(set_to_none=True)
    _assert_forward_and_merge(layer, x)
    _assert_lora_boundaries(in_dim, out_dim, x)
    _assert_frozen_base_input_gradient()
    print("PASSED: LoRA参数、梯度路径和合并不变量核对通过。")


test_lora()

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code yourself and get the tests passing first.<br>
> If you are running in Colab and get stuck without any idea, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---
## Reference Code and Analysis

### Code


```python
def count_trainable_parameters(module: nn.Module) -> int:
    """Count the parameters with requires_grad=True in the module."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


class LoRALinear(nn.Module):
    """LoRA module that adds a trainable low-rank increment beside a linear layer.

    The main linear layer is frozen; `lora_A` and `lora_B` learn the increment, and `merged` records whether the increment has been written back to the main weight.

    Args:
        in_features: Input feature dimension.
        out_features: Output feature dimension.
        r: LoRA low-rank dimension, must be positive.
        lora_alpha: Scaling coefficient that controls the bypass increment.
        lora_dropout: Dropout probability applied only to the input of the unmerged LoRA branch.

    Note:
        When `merged=False`, the main branch and the LoRA bypass are executed; when `merged=True`, only the updated main branch is executed.
    """
    def __init__(self, in_features: int, out_features: int, r: int = 8, lora_alpha: int = 16, lora_dropout: float = 0.0):
        """Freeze the base linear layer and train only the low-rank LoRA bypass."""
        super().__init__()
        if any(type(value) is not int or value <= 0 for value in (in_features, out_features)):
            raise ValueError('in_features 和 out_features 必须为正数')
        if type(r) is not int or r <= 0:
            raise ValueError('r 必须为正数')
        if not math.isfinite(lora_alpha) or lora_alpha <= 0:
            raise ValueError('lora_alpha 必须为正数')
        if lora_dropout < 0.0 or lora_dropout > 1.0:
            raise ValueError('lora_dropout 必须位于 [0, 1]')
        self.r = r
        self.lora_alpha = lora_alpha
        self.scaling = self.lora_alpha / self.r
        self.lora_dropout = nn.Dropout(lora_dropout)
        self.merged = False  # Records whether the LoRA increment has been merged into the main weight
        
        # TODO 1: Establish the frozen base and the trainable low-rank bypass
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.linear.weight.requires_grad = False
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.empty(out_features, r))
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize the parameters according to the rules of the base layer and the LoRA bypass respectively."""
        # Skeleton initialization: B is zero, ensuring that ΔW = BA = 0 at the start of training.
        nn.init.kaiming_uniform_(self.linear.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the base linear-layer output and superimpose the LoRA increment when not merged."""
        result = self.linear(x)
        if self.merged:
            return result

        # TODO 2: Compute the low-rank bypass increment in the unmerged state
        adapter_input = self.lora_dropout(x)
        adapter_delta = (adapter_input @ self.lora_A.T) @ self.lora_B.T * self.scaling
        return result + adapter_delta

    def merge_weights(self):
        """Merge the LoRA increment into the base weight and make repeated calls safe."""
        if self.merged:
            return

        # TODO 3: Generate a merge increment with the same shape as the base
        delta_weight = (self.lora_B @ self.lora_A) * self.scaling
        with torch.no_grad():
            self.linear.weight.add_(delta_weight)
        self.merged = True

```

### Analysis

#### TODO 1: Establish the frozen base and the low-rank parameters

- A maps the input into the rank space, and B maps it back to the output space, so their shapes are `[r, in_features]` and `[out_features, r]` respectively. The base weight is frozen, and only the two newly added matrices count toward the trainable parameters.
- The answer creates the frozen linear layer and the trainable parameters separately. The parameter-contract test checks the shapes and the count; the zero-initialization test confirms that the initial output keeps the base result, that B obtains non-zero gradients first, and that A starts updating only afterwards.

#### TODO 2: Compute the low-rank bypass

- The bypass applies dropout, A, B, and the scaling to the input in sequence, and then adds the result to the main branch. Freezing a weight only prevents that weight from updating; the gradient with respect to the input activations must still be preserved.
- The answer keeps both branches sharing the input; an explicit reference formula checks the numerics, the gradient test checks the A/B start order and the input gradients, and the dropout test checks training and evaluation mode respectively.

#### TODO 3: Merge the weights

- At deployment, writing the scaled low-rank increment back into the base can remove the extra bypass computation. The comparison between merged and unmerged outputs uses evaluation mode to exclude dropout.
- The answer generates an increment with the same shape as the base, and the skeleton performs the single write-back and records the state. The forward and merge test compares both the output and the weight after the second call to prevent repeated accumulation.
<a id="framework-check"></a>

## Framework Consistency Check (Optional)

Using the same base weights, A/B parameters, rank, and scaling, compare the parameter state, bypass output, and merge results of the Step 4 teaching implementation and PEFT LoRA.

| Item checked | Step 4 teaching implementation | Mature framework CPU path | Shared input and passing condition |
| --- | --- | --- | --- |
| Injection and freezing | Freeze `linear.weight` and train A/B | `get_peft_model` injects the target linear layers | The base is frozen, and the A/B shapes, scaling, and trainable parameter count agree |
| Bypass computation | $W_0x+(\alpha/r)BAx$ | Same rank, alpha, and A/B weights | The initial output and the bypass output under controlled A/B agree respectively |
| Deployment merge | One write-back of $(\alpha/r)BA$ | `merge_and_unload` | The merged output and the merged main weight both follow the formula in this section |


```python
from importlib.metadata import version

try:
    from peft import LoraConfig, get_peft_model
except ImportError:
    framework_check = {
        "status": "skipped",
        "reason": "请使用 PT-CPU 环境运行本单元",
    }
else:
    class _TinyProjectionModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 3, bias=False)

        def forward(self, x):
            return self.proj(x)

    def check_lora_framework_conformance():
        """Check the parameter, bypass, and merge contracts of the minimal LoRA implementation and PEFT."""
        torch.manual_seed(42)
        rank, alpha = 2, 4
        local_layer = LoRALinear(4, 3, r=rank, lora_alpha=alpha, lora_dropout=0.0).eval()
        base_model = _TinyProjectionModel()
        with torch.no_grad():
            base_model.proj.weight.copy_(local_layer.linear.weight)
        peft_model = get_peft_model(base_model, LoraConfig(
            r=rank, lora_alpha=alpha, lora_dropout=0.0,
            target_modules=["proj"], bias="none",
        )).eval()
        # Read the injected layer directly so that the A/B and scaling saved by PEFT for the default adapter can be compared.
        peft_layer = peft_model.base_model.model.proj
        inputs = torch.randn(5, 4)

        with torch.no_grad():
            initial_local = local_layer(inputs)
            initial_framework = peft_model(inputs)
            controlled_A = torch.tensor([
                [0.1, -0.2, 0.3, -0.4],
                [-0.3, 0.2, 0.1, 0.5],
            ])
            controlled_B = torch.tensor([
                [0.2, -0.1], [-0.4, 0.3], [0.1, 0.25],
            ])
            # Both paths write the same set of controlled parameters to avoid random initialization hiding differences in the forward formula.
            local_layer.lora_A.copy_(controlled_A)
            local_layer.lora_B.copy_(controlled_B)
            peft_layer.lora_A["default"].weight.copy_(controlled_A)
            peft_layer.lora_B["default"].weight.copy_(controlled_B)
            local_output = local_layer(inputs)
            framework_output = peft_model(inputs)

        local_trainable = count_trainable_parameters(local_layer)
        framework_trainable = sum(
            parameter.numel() for parameter in peft_model.parameters() if parameter.requires_grad
        )
        merged_model = peft_model.merge_and_unload().eval()
        with torch.no_grad():
            merged_output = merged_model(inputs)
            expected_weight = (
                local_layer.linear.weight
                + (local_layer.lora_B @ local_layer.lora_A) * local_layer.scaling
            )

        checks = {
            "base_weight_frozen": not peft_layer.base_layer.weight.requires_grad,
            "adapter_shapes_match": (
                tuple(peft_layer.lora_A["default"].weight.shape) == tuple(local_layer.lora_A.shape)
                and tuple(peft_layer.lora_B["default"].weight.shape) == tuple(local_layer.lora_B.shape)
            ),
            "scaling_match": math.isclose(
                float(peft_layer.scaling["default"]), float(local_layer.scaling)
            ),
            "trainable_parameter_count_match": local_trainable == framework_trainable,
            "initial_output_match": bool(torch.allclose(
                initial_local, initial_framework, atol=1e-6, rtol=1e-6
            )),
            "adapter_output_match": bool(torch.allclose(
                local_output, framework_output, atol=1e-6, rtol=1e-6
            )),
            "merge_output_match": bool(torch.allclose(
                framework_output, merged_output, atol=1e-6, rtol=1e-6
            )),
            "merged_weight_match": bool(torch.allclose(
                merged_model.proj.weight, expected_weight, atol=1e-6, rtol=1e-6
            )),
        }
        failed_checks = [name for name, passed in checks.items() if not passed]
        if failed_checks:
            raise AssertionError(f"框架一致性核对失败：{failed_checks}")

        return {
            "status": "passed",
            "versions": {"peft": version("peft")},
            "framework_path": "get_peft_model + merge_and_unload",
            "checks": checks,
            "rank": rank,
            "alpha": alpha,
            "scaling": local_layer.scaling,
            "trainable_parameters": local_trainable,
            "merge_max_abs_error": float((framework_output - merged_output).abs().max().item()),
        }

    framework_check = check_lora_framework_conformance()

framework_check
```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment — LoRA injection and merging on a real model

The CPU problems confirm the low-rank bypass formula, the gradient path, and the merge invariant; the GPU experiment uses PEFT to scan three target-module sets on a real model and checks the actual matching range, the trainable parameters, the update resources, and the merge equivalence.

| Learning question | Already confirmed on CPU | To confirm on GPU and use later |
| --- | --- | --- |
| What changes when the LoRA mounting range is expanded | The low-rank increment, freezing, and merge of a single linear layer | Whether real modules are matched, how the trainable parameters and resources change, and whether the PEFT merge preserves the output; the results go to the LoRA variant project for re-measurement |

<a id="gpu-experiment-setup"></a>

### 5.1 Environment and fixed workload

This experiment uses [`PT-SFT-CUDA`](../gpu_environment_assets.md#pt-sft-cuda). On the first run, complete the [post-training experiment Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-sft-cuda-quickstart) first; an existing environment only needs to pass the Profile pre-check and start JupyterLab from the same interpreter. For the page, workload, and result status, see the [post-training optimization experiment asset table](../topic_discussion/post_training_optimization/experiment_assets.md).

| Configuration layer | Fixed convention in this section | Modification rule |
| --- | --- | --- |
| Runtime environment | `PT-SFT-CUDA`; a single NVIDIA GPU; reference memory 8 GiB | Stop the experiment when the pre-check fails; do not add quantization or Serving dependencies to the environment |
| Model / data source | `Qwen/Qwen2.5-0.5B`; two built-in instruction samples | 5.2 automatically fixes the model commit; this experiment does not download datasets |
| Workload | Length 128; rank 8; 3 updates; three target-module sets | After changing the candidates, rank, length, or number of updates, increment the workload version |
| Paired variable | Query / value projections → all attention projections → attention and MLP projections | Keep the model, inputs, dtype, random seed, and measurement method consistent |
| Measurement method | Module hits, trainable parameters, initial equivalence, gradients, update time, peak memory, and merge error | Do not substitute a single-step loss drop for independent task quality |
| Result asset | `benchmarks/results/pt_lora_targets/pt-lora-targets_<run_label>.json` | Formal re-measurements use a unique label and keep old results |

```python
RUN_MODE = "dry_run"  # Default dry_run: only registers the plan; change to real_gpu to execute the real LoRA candidate matrix.
RUN_LABEL = "default"  # Default default; formal re-measurements use a unique label to avoid overwriting old results.
ENVIRONMENT_PROFILE = "PT-SFT-CUDA"  # Default PT-SFT-CUDA; the same-named Profile pre-check must pass before running.
MODEL_ID = "Qwen/Qwen2.5-0.5B"  # Default base model; after changing the model, do not merge directly with old results.
MODEL_REVISION = "main"  # Default main; 5.2 automatically resolves and records the actual model commit.
WORKLOAD_ID = "pt-lora-targets"  # Stable workload identity; does not change with the run label.
WORKLOAD_VERSION = "v3"  # v3 separates training-mechanism admission, BF16 merge admission, and the two kinds of peak memory.
MAX_LENGTH = 128  # Default 128 tokens; increasing it raises activation occupancy and update time.
LORA_RANK = 8  # Default 8; increasing it raises the adaptation capacity and the trainable parameter count.
LORA_ALPHA = 16  # Default 16; together with rank, determines the bypass scaling.
UPDATE_STEPS = 3  # Default 3; only used to form an observable adapter increment and does not mean the model has converged.
LEARNING_RATE = 1e-3  # Default 1e-3; used for short-range mechanism updates and not as a formal training recipe.
MIN_MERGE_COSINE = 0.999  # Default 0.999; constrains the directional consistency of the full logits before and after merging.
MIN_MERGE_TOP1_AGREEMENT = 0.98  # Default 0.98; constrains the per-position greedy prediction agreement rate before and after merging.
MAX_MERGE_LOSS_DIFF = 0.02  # Default 0.02; constrains the absolute loss difference on the same supervision batch.
SEED = 42  # Default 42; fixes initialization, input order, and candidate comparison.
LOCAL_FILES_ONLY = False  # Default False; when the same commit is already cached and running offline, change to True.
TARGET_MODULE_SETS = {
    "attention_qv": ["q_proj", "v_proj"],
    "attention_all": ["q_proj", "k_proj", "v_proj", "o_proj"],
    "attention_mlp": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
}  # Default three mounting ranges; after changing the keys or module sets, increment WORKLOAD_VERSION.
OUTPUT_RELATIVE_PATH = f"benchmarks/results/pt_lora_targets/{WORKLOAD_ID}_{RUN_LABEL}.json"  # Repository-relative path derived from the run label.
```

### 5.2 Execute and save the JSON

5.2 consumes only the configuration from 5.1. The three candidates are reloaded from the same model commit respectively, complete short-range updates on the same batch of supervision inputs, and then the outputs before and after PEFT injection and before and after merge are compared.

```python
import gc
import math
import platform
import time

import torch
from tools.notebook_runtime import failure_record, package_version, resolve_model_commit, save_json
from tools.project_runtime import resolve_project_root
from tools.training_mechanism_runtime import cuda_hardware_snapshot, gradient_l2_norm, logit_agreement, median_and_p95

REPO_ROOT = resolve_project_root()
OUTPUT_PATH = REPO_ROOT / OUTPUT_RELATIVE_PATH
result = {
    "schema_version": "post-training-mechanism-gpu/v1",
    "semantic_id": "PT-LORA-TARGETS",
    "environment_profile": ENVIRONMENT_PROFILE,
    "run_mode": RUN_MODE,
    "run_label": RUN_LABEL,
    "framework": {"python": platform.python_version(), "torch": torch.__version__, "transformers": package_version("transformers"), "peft": package_version("peft")},
    "hardware": {"cuda_available": torch.cuda.is_available(), "cuda": torch.version.cuda},
    "model": {"id": MODEL_ID, "requested_revision": MODEL_REVISION, "resolved_commit": None},
    "workload": {"id": WORKLOAD_ID, "version": WORKLOAD_VERSION, "max_length": MAX_LENGTH, "rank": LORA_RANK, "alpha": LORA_ALPHA, "update_steps": UPDATE_STEPS, "learning_rate": LEARNING_RATE, "target_module_sets": TARGET_MODULE_SETS, "merge_thresholds": {"min_cosine": MIN_MERGE_COSINE, "min_top1_agreement": MIN_MERGE_TOP1_AGREEMENT, "max_loss_diff": MAX_MERGE_LOSS_DIFF}, "seed": SEED},
    "baseline": "attention_qv", "candidates": [], "failure": None,
    "evidence_level": "dry_run", "decision": "not_measured", "merge_decision": "not_measured",
}

execution_stage = "environment_preflight"
if RUN_MODE == "real_gpu":
    model = merged_model = optimizer = None
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("RUN_MODE=real_gpu，但 CUDA 不可用")
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        device = torch.device("cuda")
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        execution_stage = "revision_and_workload"
        model_commit, revision_source = resolve_model_commit(MODEL_ID, MODEL_REVISION, local_files_only=LOCAL_FILES_ONLY)
        result["model"].update({"resolved_commit": model_commit, "resolution_source": revision_source})
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=model_commit, local_files_only=LOCAL_FILES_ONLY)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        prompts = ["Instruction: Summarize why gradients accumulate.\nResponse:", "Instruction: Explain low-rank adaptation briefly.\nResponse:"]
        responses = [" Gradients add before one optimizer update.", " It learns a small low-rank weight update."]
        full_texts = [prompt + response + tokenizer.eos_token for prompt, response in zip(prompts, responses)]
        encoded = tokenizer(full_texts, add_special_tokens=False, padding="max_length", truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        labels = encoded["input_ids"].clone()
        for row, prompt in enumerate(prompts):
            prompt_len = min(len(tokenizer(prompt, add_special_tokens=False)["input_ids"]), MAX_LENGTH)
            labels[row, :prompt_len] = -100
        labels[encoded["attention_mask"] == 0] = -100
        batch = {"input_ids": encoded["input_ids"].to(device), "attention_mask": encoded["attention_mask"].to(device), "labels": labels.to(device)}

        for candidate_name, target_modules in TARGET_MODULE_SETS.items():
            execution_stage = f"candidate:{candidate_name}"
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(SEED)
            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=model_commit, local_files_only=LOCAL_FILES_ONLY, dtype=dtype).to(device)
            model.config.use_cache = False
            matched_modules = [name for name, module in model.named_modules() if isinstance(module, torch.nn.Linear) and name.rsplit(".", 1)[-1] in target_modules]
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                base_logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            config = LoraConfig(r=LORA_RANK, lora_alpha=LORA_ALPHA, lora_dropout=0.0, target_modules=target_modules, bias="none", task_type=TaskType.CAUSAL_LM)
            model = get_peft_model(model, config)
            trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
            trainable_params = sum(parameter.numel() for parameter in trainable)
            total_params = sum(parameter.numel() for parameter in model.parameters())
            base_frozen = all(("lora_" in name) or (not parameter.requires_grad) for name, parameter in model.named_parameters())
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                initial_logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            initial_max_abs_diff = float((initial_logits - base_logits).abs().max().item())
            del initial_logits, base_logits

            optimizer = torch.optim.AdamW(trainable, lr=LEARNING_RATE)
            update_times_ms, losses, gradient_norms = [], [], []
            model.train()
            for _ in range(UPDATE_STEPS):
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.autocast("cuda", dtype=dtype):
                    loss = model(**batch).loss
                loss.backward()
                gradient_norms.append(gradient_l2_norm(trainable))
                optimizer.step()
                torch.cuda.synchronize()
                update_times_ms.append((time.perf_counter() - started) * 1000)
                losses.append(float(loss.detach().item()))
            training_peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
            training_peak_reserved_bytes = int(torch.cuda.max_memory_reserved())
            training_check_passed = len(matched_modules) > 0 and base_frozen and initial_max_abs_diff <= 1e-3 and trainable_params > 0 and all(math.isfinite(value) for value in losses + gradient_norms)
            torch.cuda.reset_peak_memory_stats()
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                adapter_output = model(**batch)
                adapter_logits = adapter_output.logits
            merged_model = model.merge_and_unload().eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                merged_output = merged_model(**batch)
                merged_logits = merged_output.logits
            merge_agreement = logit_agreement(adapter_logits, merged_logits)
            merge_loss_abs_diff = abs(float(adapter_output.loss.item()) - float(merged_output.loss.item()))
            merge_peak_allocated_bytes = int(torch.cuda.max_memory_allocated())
            merge_peak_reserved_bytes = int(torch.cuda.max_memory_reserved())
            merge_check_passed = merge_agreement["cosine_similarity"] >= MIN_MERGE_COSINE and merge_agreement["top1_agreement"] >= MIN_MERGE_TOP1_AGREEMENT and merge_loss_abs_diff <= MAX_MERGE_LOSS_DIFF
            median_update_ms, p95_update_ms = median_and_p95(update_times_ms)
            result["candidates"].append({"name": candidate_name, "target_modules": target_modules, "matched_module_count": len(matched_modules), "trainable_params": trainable_params, "trainable_ratio": trainable_params / total_params, "base_frozen": base_frozen, "initial_max_abs_diff": initial_max_abs_diff, "losses": losses, "gradient_norms": gradient_norms, "median_update_ms": median_update_ms, "p95_update_ms": p95_update_ms, "training_peak_allocated_bytes": training_peak_allocated_bytes, "training_peak_reserved_bytes": training_peak_reserved_bytes, "training_check_passed": training_check_passed, "merge_agreement": merge_agreement, "merge_loss_abs_diff": merge_loss_abs_diff, "merge_peak_allocated_bytes": merge_peak_allocated_bytes, "merge_peak_reserved_bytes": merge_peak_reserved_bytes, "merge_check_passed": merge_check_passed})
            del optimizer, merged_model, model, adapter_output, merged_output, adapter_logits, merged_logits
            optimizer = merged_model = model = None

        mechanism_passed = all(item["training_check_passed"] for item in result["candidates"])
        merge_passed = all(item["merge_check_passed"] for item in result["candidates"])
        result.update({"hardware": cuda_hardware_snapshot(), "evidence_level": "real_model_lora_mechanism_benchmark", "decision": "accept_mechanism" if mechanism_passed else "tune", "merge_decision": "accept_merge" if merge_passed else "tune"})
    except Exception as error:
        result["failure"] = failure_record(execution_stage, error)
        result["evidence_level"] = "failed_real_gpu_attempt"
        result["decision"] = "reject_until_fixed"
        result["merge_decision"] = "reject_until_fixed"
    finally:
        del optimizer, merged_model, model
        gc.collect()
        torch.cuda.empty_cache()
elif RUN_MODE != "dry_run":
    raise ValueError("RUN_MODE 只能是 dry_run 或 real_gpu")

save_json(OUTPUT_PATH, result)
print(OUTPUT_PATH)
print(result["decision"], result["merge_decision"], result["failure"])
```

### 5.3 Read the candidate matrix

First check the failure stage and the model commit, then compare the training-mechanism decision, the merged-artifact decision, the update time, and the two kinds of peak memory for training and merging across the three candidates.

```python
import json

if not OUTPUT_PATH.exists():
    print(f"尚未找到结果文件：{OUTPUT_PATH}")
else:
    record = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    print(json.dumps({key: record.get(key) for key in ("run_label", "model", "failure", "evidence_level", "decision", "merge_decision")}, ensure_ascii=False, indent=2))
    for candidate in record.get("candidates", []):
        print({key: candidate.get(key) for key in ("name", "matched_module_count", "trainable_params", "trainable_ratio", "base_frozen", "initial_max_abs_diff", "median_update_ms", "p95_update_ms", "training_peak_allocated_bytes", "training_check_passed", "merge_agreement", "merge_loss_abs_diff", "merge_peak_allocated_bytes", "merge_check_passed")})
```

### 5.4 Interpret the injection, update, and merge evidence

First check `failure` and the model commit; once the conventions are comparable, read the two layers of decisions for the training mechanism and the merged artifact separately. The `rtx5070ti_lora_targets_v3` measurement on the RTX 5070 Ti has completed: the three training paths pass, and the BF16 merge of `attention_qv` remains a candidate pending tuning.

| Observation item | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run and convention | `failure`, model commit, target module sets | No failure; the three candidates reuse a fixed commit and inputs | The current candidate matrix can be compared in pairs |
| Mechanism and path | `matched_module_count`, `base_frozen`, `training_check_passed` | 48 / 96 / 168 layers matched; the base is frozen in all cases; all three candidates pass | The LoRA injection, update, and initial-equivalence mechanisms hold |
| Correctness or quality | `merge_agreement`, `merge_loss_abs_diff`, `merge_check_passed` | `attention_all` and `attention_mlp` pass; the loss difference of `attention_qv` is 0.0228, not passing the 0.02 threshold | Do not relax the threshold; keep the unmerged adapter for `attention_qv` and re-measure the merge accuracy before delivery |
| Resources and performance | Both kinds of peak memory, update time | Training peak about 1.67 / 1.70 / 1.82 GiB; merge peak about 1.97 / 1.98 / 2.02 GiB; median update 35.2 / 39.2 / 58.7 ms | Expanding the mounting range increases the training parameters and time; the three update times serve only as directional evidence |
| Evidence and decision | `decision`, `merge_decision` | `accept_mechanism`; `tune` | Accept the training-mechanism evidence while keeping the separate merge risk |
## Related Reading

First connect the bypass to the effective update, then compare variants and quantized bases; the project experiments further check adapter delivery and task quality.

- [15. SFT Effective Updates and the Training Loop](./15_End_to_End_Fine_Tuning_Experiment.md): keep the supervision Token weights and check the update and evaluation state.
- [31. LoRA Variant Scaling and Budget](./31_LoRA_Variants_Theory.md): distinguish rank, scaling, and magnitude parameters.
- [26. QLoRA and 4-bit Quantization](./26_QLoRA_and_4bit_Quantization.md): observe the training path after the frozen base changes its storage representation.
- [63. LoRA Variant Benchmark Comparison](./63_LoRA_Variants_Benchmark.md): compare candidates under the same task and budget.
- [The original LoRA paper](https://arxiv.org/abs/2106.09685) and [PEFT LoRA documentation](https://huggingface.co/docs/peft/en/developer_guides/lora): compare the low-rank parameterization, injection, and merge implementations.