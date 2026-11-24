# 31. LoRA Variants Theory | LoRA Variant Scaling and Budget
**Difficulty:** Medium | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `training fine-tuning`, `LoRA`, `low-rank adaptation` | **Audience:** learners of training mechanisms

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/31_LoRA_Variants_Theory.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

With the rank set to 8 as well, LoRA and rsLoRA use different incremental scaling, and DoRA adds another set of magnitude parameters. If you compare the training results directly, the difference you see may come from the update scale or from the added parameters, not just from the name of the scheme.

This section first distinguishes rank, scaling, and magnitude, then compares two conditions: the same rank and the same parameter cap. You will be able to compute how many parameters each scheme actually trains, what rank the budget allows, and explain why a similar parameter count does not guarantee similar memory usage and speed.

**Keywords:** `LoRA`, `rsLoRA`, `DoRA`, `parameter budget`

---

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) by default and runs the [Step 4 questions and tests](#mechanism-practice).
- **Framework check:** To check PEFT's rsLoRA and DoRA configuration, scaling, and trainable parameter count, use [`PT-CPU`](../topic_discussion/post_training_optimization/quickstart.md#pt-cpu-quickstart) and run the [framework consistency check](#framework-check).
- **GPU measurement:** To verify the variant path, parameter budget, and resource differences on a real model, read [Step 5](#gpu-experiment); the experiment environment and fixed workload are described in 5.1 there.

---
## Prerequisite Reading

**Introduction:** Before starting this section, first be able to explain how the LoRA bypass, scaling, and merging work.
- [14. LoRA Tutorial](./14_LoRA_Tutorial.md)

---

## Step 1: What the LoRA variants each change

Low-rank adaptation involves three distinct objects at the same time: the rank determines the width of the low-rank space, the scaling determines the factor by which the increment is multiplied, and the target scope determines which linear transforms can be adapted. Increasing the rank not only adds parameters but may also change the update scale, so when comparing variants these changes need to be separated.

Rank-stabilized LoRA (rsLoRA) changes the scaling rule that varies with rank; Weight-Decomposed Low-Rank Adaptation (DoRA) treats the weight of each output channel as a vector and further separates its direction from its magnitude: the magnitude is the length of the vector, and the direction describes the relative proportions of the components; dividing the vector by its own length to obtain the unit direction is called normalization. It uses a low-rank increment to adjust the direction and adds a trainable magnitude for each output channel. Both can be used for the selected projections, but the same rank does not mean the same parameter count or the same change in output.

| Scheme | Structure retained | Main change | What to observe together when comparing |
|:---|:---|:---|:---|
| LoRA | Frozen base and low-rank bypass | Serves as the standard scaling baseline | Rank, target scope, and increment magnitude |
| rsLoRA | Low-rank matrices of the same shape | The scaling varies with rank at a different rate | Same parameter count, but a different update scale |
| DoRA | Low-rank directional increment and frozen base | Adds a per-output-channel magnitude parameter | Parameter budget and extra computation |

![LoRA variant comparison mechanism chain](../public/02_PyTorch_Algorithms/31_lora_variants_map.svg)
## Step 2: How the target scope and magnitude parameters consume the budget

A linear layer has input and output dimensions $d_{\mathrm{in}}$ and $d_{\mathrm{out}}$. At rank $r$, the two sets of low-rank matrices contain $r(d_{\mathrm{in}}+d_{\mathrm{out}})$ parameters in total; DoRA additionally stores one magnitude parameter for each output channel. For a set of target modules $T$, the total parameter count is

$$
N_{\mathrm{LoRA}}(T,r)=r\sum_{\ell\in T}(d_{\mathrm{in},\ell}+d_{\mathrm{out},\ell}),\qquad
N_{\mathrm{DoRA}}(T,r)=N_{\mathrm{LoRA}}(T,r)+\sum_{\ell\in T}d_{\mathrm{out},\ell}.
$$

where $\ell$ is the target module index and $N$ denotes the total number of trainable parameters. If the parameter cap is $P$, with $\delta_{\mathrm{DoRA}}\in\{0,1\}$ indicating whether DoRA is enabled, first subtract the magnitude parameters, then compute how many ranks of low-rank parameters still fit:

$$
r_{\max}=\left\lfloor
\frac{P-\delta_{\mathrm{DoRA}}\sum_{\ell\in T}d_{\mathrm{out},\ell}}
{\sum_{\ell\in T}(d_{\mathrm{in},\ell}+d_{\mathrm{out},\ell})}
\right\rfloor.
$$

$\lfloor\cdot\rfloor$ denotes rounding down; if the result is less than 1, the budget cannot even fit rank 1. For example, two target layers have input/output dimensions of 16/16 and 16/8; each additional rank requires 56 parameters, and DoRA requires another 24 magnitude parameters. With a cap of 248, both can take rank 4; with a cap of 224, LoRA can take 4 while DoRA can only take 3. Whether DoRA lowers the usable rank depends on the remaining budget, not on the name of the scheme.

| Target scope | Main change | Budget change |
|:---|:---|:---|
| Query and value projections | Query and content-reading paths | Fewest parameters among these three scopes |
| All attention projections | Query, key, value, and output adapted together | Adds low-rank matrices and possibly magnitude parameters |
| Attention and feed-forward projections | Information interaction and channel transform adapted together | The sum of target dimensions grows, so the usable rank must be recomputed |

![LoRA target module scope and parameter capacity](../public/02_PyTorch_Algorithms/31_lora_target_scope.svg)
## Step 3: What the same rank and the same budget can each compare

With the rank fixed, the low-rank matrices of LoRA and rsLoRA have the same shape but different scaling. Let the scaling hyperparameter be $\alpha>0$ and the increment coefficient be $s$; then $s_{\mathrm{LoRA}}=\alpha/r$ and $s_{\mathrm{rsLoRA}}=\alpha/\sqrt r$. For example, with $r=4$ and $\alpha=8$, the two are 2 and 4 respectively; even with the same low-rank matrices, the increment magnitude differs.

DoRA also changes how the effective weight is constructed. Let the frozen base be $W$, the low-rank matrices be $A,B$, and the per-output-channel magnitude be $m$. The vector 2-norm is the square root of the sum of the squares of the components, used here to compute the length of each weight row. For example, the weight row $(3,4)$ has length 5 and a normalized direction of $(0.6,0.8)$; when the magnitude is changed to 10, the weight becomes $(6,8)$ and the direction stays the same. Its effective weight is

$$
W'=m\odot\frac{W+sBA}{\lVert W+sBA\rVert_{2,\mathrm{row}}}.
$$

The denominator computes the 2-norm along each weight row, and $\odot$ denotes per-output-channel scaling; the DoRA on this page uses the standard LoRA scaling. Direction normalization and magnitude learning add computation and state, so the same parameter cap only controls the parameter budget and cannot directly control peak memory or update time. With the base, target scope, supervision input, and number of updates fixed, the two comparisons answer different questions.

| Comparison condition | What is controlled | What can be explained | What still needs observation |
|:---|:---|:---|:---|
| Same rank | The width of the low-rank space is identical | Differences introduced by scaling or magnitude parameterization | The extra parameters and normalization cost of DoRA |
| Same parameter cap | The total trainable parameters do not exceed the same cap | How each scheme chooses within limited capacity | Actual rank, budget headroom, memory, and time |
| Initialization and merge check | The same base and deterministic inputs | Differences at the starting point and before/after deployment | Precision, dropout, and merge error |
| Task-quality comparison | A frozen evaluation set and training budget | Which scheme is more suitable for the current task | Independent metrics and variation across random seeds |
<a id="mechanism-practice"></a>

## Step 4: Implement the parameter budget, variant specification, and rank alignment

The exercises give the target layer shapes and the parameter cap, and compare the same-rank and same-parameter-cap conditions. The skeleton provides the candidate configuration and result structure; you will compute the adapter parameter count of each layer and of all target layers, the scaling coefficient of each variant, and derive the maximum rank the budget allows. The tests check the computation of the three variants and the handling of unknown modules, invalid configurations, and insufficient budgets.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|:---|:---|:---|:---|
| TODO 1: Compute module adapter parameters<br>`count_adapter_parameters` | Accumulate the LoRA / DoRA trainable parameters by module shape | Count only target modules; DoRA additionally includes the magnitude state | The parameter count matches the formula; unknown, duplicate, or invalid modules are rejected |
| TODO 2: Build the variant specification<br>`build_lora_variant_spec` | Compute the LoRA / rsLoRA scaling and parameter count | rank, alpha, variant, and target modules must be valid | The three variants use the correct scaling and produce a complete parameter ledger |
| TODO 3: Derive the rank the budget allows<br>`max_rank_for_budget` | Find the maximum rank from the target module shapes and the parameter cap | DoRA subtracts the magnitude parameters first; the result must not exceed the budget | The maximum rank does not exceed the budget; reject when rank 1 cannot fit |

```python
import math
from typing import Dict, List

```


```python
def count_adapter_parameters(
    module_shapes: Dict[str, tuple[int, int]],
    target_modules: List[str],
    rank: int,
    use_dora: bool,
) -> int:
    """Compute the LoRA / DoRA trainable parameters on the target modules."""
    if type(rank) is not int or rank <= 0:
        raise ValueError("rank 必须为正数")
    if not target_modules:
        raise ValueError("目标模块不能为空")
    if len(set(target_modules)) != len(target_modules):
        raise ValueError("目标模块不能重复")
    adapter_params = 0
    for name in target_modules:
        if name not in module_shapes:
            raise KeyError(f"未知目标模块：{name}")
        in_features, out_features = module_shapes[name]
        if any(type(dimension) is not int or dimension <= 0 for dimension in (in_features, out_features)):
            raise ValueError("模块输入和输出维度必须为正数")
        # ==========================================
        # TODO 1: Compute module adapter parameters
        # ==========================================
        # module_params = ???  # Integer parameter count of the current module; DoRA also includes the magnitude state of each output channel.
        raise NotImplementedError("TODO 1：计算模块适配器参数")
        adapter_params += module_params
    return adapter_params


def build_lora_variant_spec(
    variant: Dict[str, object], module_shapes: Dict[str, tuple[int, int]]
) -> Dict[str, object]:
    """Generate a unified variant specification containing the scaling and parameter count."""
    rank = variant["rank"]
    alpha = float(variant["alpha"])
    variant_type = str(variant.get("variant", "lora")).lower()
    target_modules = list(variant.get("target_modules", []))
    if variant_type not in {"lora", "rslora", "dora"}:
        raise ValueError(f"未知 LoRA 变体：{variant_type}")
    if type(rank) is not int or rank <= 0 or not math.isfinite(alpha) or alpha <= 0 or not target_modules:
        raise ValueError("rank、alpha 必须为正数且 target_modules 不能为空")
    # ==========================================
    # TODO 2: Build the variant specification
    # ==========================================
    # scaling = ???  # Positive scalar; preserve the rank-scaling semantics as defined by the variant.
    # trainable_params = ???  # Total adapter parameter count of all target modules.
    raise NotImplementedError("TODO 2：建立变体规格")
    return {**variant, "rank": rank, "alpha": alpha, "variant": variant_type, "target_modules": target_modules, "scaling": scaling, "trainable_params": trainable_params}


def max_rank_for_budget(
    module_shapes: Dict[str, tuple[int, int]],
    target_modules: List[str],
    max_trainable_params: int,
    use_dora: bool,
) -> Dict[str, object]:
    """Find the maximum rank usable by the target modules within a fixed parameter cap."""
    if type(max_trainable_params) is not int or max_trainable_params <= 0 or not target_modules:
        raise ValueError("参数上限必须为正数且 target_modules 不能为空")
    if len(set(target_modules)) != len(target_modules):
        raise ValueError("目标模块不能重复")
    for name in target_modules:
        if name not in module_shapes:
            raise KeyError(f"未知目标模块：{name}")
        if any(type(dimension) is not int or dimension <= 0 for dimension in module_shapes[name]):
            raise ValueError("模块输入和输出维度必须为正数")
    rank_unit = sum(sum(module_shapes[name]) for name in target_modules)
    fixed_params = sum(module_shapes[name][1] for name in target_modules) if use_dora else 0
    # ==========================================
    # TODO 3: Derive the rank the budget allows
    # ==========================================
    # max_rank = ???  # Integer; subtract the fixed state first, then round down by the per-rank increment capacity.
    raise NotImplementedError("TODO 3：反推预算允许的 rank")
    if max_rank < 1:
        return {"max_rank": 0, "trainable_params": 0, "decision": "reject"}
    trainable_params = count_adapter_parameters(module_shapes, target_modules, max_rank, use_dora)
    return {"max_rank": max_rank, "trainable_params": trainable_params, "decision": "accept"}
```

## Test

Run the CPU mechanism tests below to check the parameter ledger, variant scaling, and rank alignment under a fixed budget.


```python
def test_parameter_budget_and_scaling() -> None:
    """Module shapes, DoRA magnitude, and scaling rules should explicitly enter the specification."""
    shapes = {"q_proj": (16, 16), "v_proj": (16, 8)}
    assert count_adapter_parameters(shapes, ["q_proj", "v_proj"], 4, False) == 224
    assert count_adapter_parameters(shapes, ["q_proj", "v_proj"], 4, True) == 248
    lora = build_lora_variant_spec({"name": "lora", "rank": 4, "alpha": 8, "target_modules": ["q_proj"], "variant": "lora"}, shapes)
    rslora = build_lora_variant_spec({"name": "rslora", "rank": 4, "alpha": 8, "target_modules": ["q_proj"], "variant": "rslora"}, shapes)
    assert lora["scaling"] == 2.0
    assert rslora["scaling"] == 4.0


def test_budget_aligned_rank() -> None:
    """DoRA's fixed magnitude state consumes budget; the maximum rank only drops when the budget headroom is insufficient."""
    shapes = {"q_proj": (16, 16), "v_proj": (16, 8)}
    lora = max_rank_for_budget(shapes, ["q_proj", "v_proj"], 248, use_dora=False)
    dora = max_rank_for_budget(shapes, ["q_proj", "v_proj"], 248, use_dora=True)
    assert lora == {"max_rank": 4, "trainable_params": 224, "decision": "accept"}
    assert dora == {"max_rank": 4, "trainable_params": 248, "decision": "accept"}
    tighter_dora = max_rank_for_budget(shapes, ["q_proj", "v_proj"], 224, use_dora=True)
    assert tighter_dora["max_rank"] == 3
    assert lora["trainable_params"] <= 248 and dora["trainable_params"] <= 248
    assert tighter_dora["trainable_params"] <= 224


def _assert_raises(error_type, fn) -> None:
    """Assert that the call raises the specified exception."""
    try:
        fn()
    except error_type:
        return
    raise AssertionError(f"预期抛出 {error_type.__name__}")


def test_invalid_variant_inputs() -> None:
    """Invalid rank, target modules, and variant names must be rejected."""
    shapes = {"q_proj": (16, 16)}
    _assert_raises(ValueError, lambda: count_adapter_parameters(shapes, ["q_proj"], 0, False))
    _assert_raises(KeyError, lambda: count_adapter_parameters(shapes, ["k_proj"], 4, False))
    _assert_raises(ValueError, lambda: count_adapter_parameters(shapes, ["q_proj", "q_proj"], 4, False))
    _assert_raises(ValueError, lambda: count_adapter_parameters({"q_proj": (16, 0)}, ["q_proj"], 4, False))
    bad = {"name": "bad", "variant": "unknown", "rank": 4, "alpha": 8, "target_modules": ["q_proj"]}
    _assert_raises(ValueError, lambda: build_lora_variant_spec(bad, shapes))
    empty = {"name": "empty", "variant": "lora", "rank": 4, "alpha": 8, "target_modules": []}
    _assert_raises(ValueError, lambda: build_lora_variant_spec(empty, shapes))


def test_insufficient_budget() -> None:
    """When even rank=1 cannot fit, an explainable rejection result should be returned."""
    shapes = {"q_proj": (16, 16)}
    result = max_rank_for_budget(shapes, ["q_proj"], 31, use_dora=False)
    assert result == {"max_rank": 0, "trainable_params": 0, "decision": "reject"}



def test_integer_and_finite_configuration():
    """Reject fractional or boolean ranks, non-integer budgets, non-finite scaling, and invalid shapes."""
    shapes = {"q_proj": (16, 16)}
    base = {"variant": "lora", "rank": 4, "alpha": 8, "target_modules": ["q_proj"]}
    for rank in (1.5, True, "4"):
        _assert_raises(ValueError, lambda: count_adapter_parameters(shapes, ["q_proj"], rank, False))
        _assert_raises(ValueError, lambda: build_lora_variant_spec({**base, "rank": rank}, shapes))
    for alpha in (float("nan"), float("inf"), 0):
        _assert_raises(ValueError, lambda: build_lora_variant_spec({**base, "alpha": alpha}, shapes))
    for budget in (31.5, True, 0):
        _assert_raises(ValueError, lambda: max_rank_for_budget(shapes, ["q_proj"], budget, False))
    _assert_raises(ValueError, lambda: count_adapter_parameters(shapes, [], 4, False))
    _assert_raises(ValueError, lambda: count_adapter_parameters({"q_proj": (16, 2.5)}, ["q_proj"], 4, False))


def test_budget_maximality():
    """The returned rank fits the budget, while one more rank must exceed it."""
    shapes = {"q_proj": (16, 16), "v_proj": (16, 8)}
    for budget in (1, 55, 56, 79, 80, 224, 248, 1000):
        for use_dora in (False, True):
            result = max_rank_for_budget(shapes, list(shapes), budget, use_dora)
            if result["decision"] == "accept":
                rank = result["max_rank"]
                assert result["trainable_params"] <= budget
                assert count_adapter_parameters(shapes, list(shapes), rank + 1, use_dora) > budget
            else:
                assert count_adapter_parameters(shapes, list(shapes), 1, use_dora) > budget


test_parameter_budget_and_scaling()
test_budget_aligned_rank()
test_invalid_variant_inputs()
test_insufficient_budget()
test_integer_and_finite_configuration()
test_budget_maximality()
print("PASSED: LoRA变体缩放、参数预算及最大可用秩核对通过。")

```

---

🛑 **STOP HERE** 🛑
<br><br><br><br><br><br><br><br><br><br>
> Try to complete the code yourself and get the tests passing first.<br>
> If you encounter difficulties and have no idea, you can scroll down to view the reference answer.
<br><br><br><br><br><br><br><br><br><br>

---

## Reference Code and Analysis

### Code


```python
def count_adapter_parameters(
    module_shapes: Dict[str, tuple[int, int]],
    target_modules: List[str],
    rank: int,
    use_dora: bool,
) -> int:
    """Compute the LoRA / DoRA trainable parameters on the target modules."""
    if type(rank) is not int or rank <= 0:
        raise ValueError("rank 必须为正数")
    if not target_modules:
        raise ValueError("目标模块不能为空")
    if len(set(target_modules)) != len(target_modules):
        raise ValueError("目标模块不能重复")
    adapter_params = 0
    for name in target_modules:
        if name not in module_shapes:
            raise KeyError(f"未知目标模块：{name}")
        in_features, out_features = module_shapes[name]
        if any(type(dimension) is not int or dimension <= 0 for dimension in (in_features, out_features)):
            raise ValueError("模块输入和输出维度必须为正数")
        # TODO 1: Compute module adapter parameters
        module_params = rank * (in_features + out_features) + (out_features if use_dora else 0)
        adapter_params += module_params
    return adapter_params


def build_lora_variant_spec(
    variant: Dict[str, object], module_shapes: Dict[str, tuple[int, int]]
) -> Dict[str, object]:
    """Generate a unified variant specification containing the scaling and parameter count."""
    rank = variant["rank"]
    alpha = float(variant["alpha"])
    variant_type = str(variant.get("variant", "lora")).lower()
    target_modules = list(variant.get("target_modules", []))
    if variant_type not in {"lora", "rslora", "dora"}:
        raise ValueError(f"未知 LoRA 变体：{variant_type}")
    if type(rank) is not int or rank <= 0 or not math.isfinite(alpha) or alpha <= 0 or not target_modules:
        raise ValueError("rank、alpha 必须为正数且 target_modules 不能为空")
    # TODO 2: Build the variant specification
    scaling = alpha / math.sqrt(rank) if variant_type == "rslora" else alpha / rank
    trainable_params = count_adapter_parameters(module_shapes, target_modules, rank, use_dora=variant_type == "dora")
    return {**variant, "rank": rank, "alpha": alpha, "variant": variant_type, "target_modules": target_modules, "scaling": scaling, "trainable_params": trainable_params}


def max_rank_for_budget(
    module_shapes: Dict[str, tuple[int, int]],
    target_modules: List[str],
    max_trainable_params: int,
    use_dora: bool,
) -> Dict[str, object]:
    """Find the maximum rank usable by the target modules within a fixed parameter cap."""
    if type(max_trainable_params) is not int or max_trainable_params <= 0 or not target_modules:
        raise ValueError("参数上限必须为正数且 target_modules 不能为空")
    if len(set(target_modules)) != len(target_modules):
        raise ValueError("目标模块不能重复")
    for name in target_modules:
        if name not in module_shapes:
            raise KeyError(f"未知目标模块：{name}")
        if any(type(dimension) is not int or dimension <= 0 for dimension in module_shapes[name]):
            raise ValueError("模块输入和输出维度必须为正数")
    rank_unit = sum(sum(module_shapes[name]) for name in target_modules)
    fixed_params = sum(module_shapes[name][1] for name in target_modules) if use_dora else 0
    # TODO 3: Derive the rank the budget allows
    max_rank = (max_trainable_params - fixed_params) // rank_unit
    if max_rank < 1:
        return {"max_rank": 0, "trainable_params": 0, "decision": "reject"}
    trainable_params = count_adapter_parameters(module_shapes, target_modules, max_rank, use_dora)
    return {"max_rank": max_rank, "trainable_params": trainable_params, "decision": "accept"}
```

### Analysis

#### TODO 1: Compute module adapter parameters

- Each target layer has two sets of low-rank matrices; DoRA also has a per-output-channel magnitude parameter. Duplicate targets would be counted twice, so the skeleton first checks module identity and dimensions.
- The answer computes the parameter count per layer and then accumulates it. The parameter test compares LoRA and DoRA, and the invalid-configuration tests cover unknown, duplicate, and empty targets as well as non-integer shapes.

#### TODO 2: Build the variant specification

- What rsLoRA changes is the rule by which scaling varies with rank; its matrix parameter count is the same as that of LoRA at the same rank; DoRA uses the standard scaling but must include the magnitude parameters.
- The answer computes the scaling and the total parameter count of the target modules separately. The specification test checks the values; the added-input tests reject fractional ranks and non-finite scaling, avoiding a self-contradictory specification returned after silent truncation.

#### TODO 3: Derive the rank the budget allows

- The trainable budget first subtracts the fixed magnitude parameters, then divides by the parameter count required for each additional rank and rounds down. Reject when the headroom is insufficient to fit one rank.
- The answer finds the maximum integer rank. `test_budget_maximality` simultaneously verifies that the current rank does not exceed the budget and that one more rank necessarily exceeds it; the boundary test shows that DoRA's magnitude parameters may either lower the usable rank or be absorbed by the budget headroom.
<a id="framework-check"></a>

## Framework Consistency Check (Optional)

Using the same miniature Llama configuration, target modules, rank, and scaling parameters, compare the Step 4 theoretical computation with PEFT's LoRA, rsLoRA, and DoRA state.

| Check object | Step 4 teaching implementation | Mature framework CPU path | Shared input and pass condition |
| --- | --- | --- | --- |
| LoRA scaling | $\alpha/r$ | `LoraConfig(r, lora_alpha)` | The scaling value of the target projection equals the theoretical value |
| rsLoRA scaling | $\alpha/\sqrt r$ | `use_rslora=True` | The scaling value of the target projection equals the theoretical value |
| DoRA state | Each target module adds $d_{out}$ magnitude parameters | `use_dora=True` | The magnitude parameters exist, and the trainable parameter count matches the budget |
| Parameter count | Counts only the trainable adapter parameters of the target modules | Total parameters with `requires_grad=True` | The theoretical specification equals the actual trainable count; the DoRA injected with the budget-derived rank also stays within the cap |

```python
from importlib.metadata import version

try:
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
except ImportError:
    framework_check = {
        "status": "skipped",
        "reason": "请使用 PT-CPU 环境运行本单元",
    }
else:
    def check_peft_lora_variant_conformance():
        """Check the scaling rules and parameter budgets of the three PEFT adapters."""
        rank, alpha, hidden_size = 4, 8, 16
        target_modules = ["q_proj", "v_proj"]

        def build_variant(adapter_rank=rank, **kwargs):
            """Create a random miniature base and inject the specified variant."""
            config = LlamaConfig(
                vocab_size=32, hidden_size=hidden_size, intermediate_size=32,
                num_hidden_layers=1, num_attention_heads=2,
                num_key_value_heads=2, max_position_embeddings=32,
            )
            model = LlamaForCausalLM(config)
            return get_peft_model(model, LoraConfig(
                r=adapter_rank, lora_alpha=alpha,
                target_modules=target_modules, **kwargs,
            ))

        lora = build_variant()
        rslora = build_variant(use_rslora=True)
        dora = build_variant(use_dora=True)

        def trainable_count(model):
            """Read the number of parameters the framework actually trains."""
            return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

        def q_scaling(model):
            """Read the actual scaling of the injected projection."""
            projection = model.base_model.model.model.layers[0].self_attn.q_proj
            return float(projection.scaling["default"])

        # q_proj and v_proj are two target modules of the same shape; the budget must count both sets of A/B at once.
        shapes = {name: (hidden_size, hidden_size) for name in target_modules}
        specs = {
            name: build_lora_variant_spec({
                "variant": name, "rank": rank, "alpha": alpha,
                "target_modules": target_modules,
            }, shapes) for name in ("lora", "rslora", "dora")
        }
        expected_lora = specs["lora"]["trainable_params"]
        expected_dora = specs["dora"]["trainable_params"]
        aligned = max_rank_for_budget(shapes, target_modules, expected_lora, use_dora=True)
        budget_dora = build_variant(adapter_rank=aligned["max_rank"], use_dora=True)
        checks = {
            "lora_scaling_match": abs(q_scaling(lora) - specs["lora"]["scaling"]) < 1e-8,
            "rslora_scaling_match": abs(q_scaling(rslora) - specs["rslora"]["scaling"]) < 1e-8,
            "lora_parameter_count_match": trainable_count(lora) == expected_lora,
            "rslora_parameter_count_match": trainable_count(rslora) == expected_lora,
            "dora_parameter_count_match": trainable_count(dora) == expected_dora,
            "dora_scaling_match": abs(q_scaling(dora) - specs["dora"]["scaling"]) < 1e-8,
            "budget_rank_fits": aligned["trainable_params"] <= expected_lora,
            "budget_aligned_framework_count_match": trainable_count(budget_dora) == aligned["trainable_params"],
            "dora_magnitude_present": any(
                "lora_magnitude_vector" in name
                for name, parameter in dora.named_parameters() if parameter.requires_grad
            ),
        }
        failed = [name for name, passed in checks.items() if not passed]
        if failed:
            raise AssertionError(f"框架一致性核对失败：{failed}")
        return {
            "status": "passed",
            "versions": {"peft": version("peft"), "transformers": version("transformers")},
            "framework_path": "peft.get_peft_model",
            "checks": checks,
            "trainable_parameters": {
                "lora": trainable_count(lora),
                "rslora": trainable_count(rslora),
                "dora": trainable_count(dora),
            },
        }

    framework_check = check_peft_lora_variant_conformance()

framework_check
```

<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment — real-model variant paths and budget alignment

The CPU exercises confirm the scaling, the parameter ledger, and the rank allowed by the parameter cap; the GPU experiment fixes a real model, target modules, and supervision input, first compares LoRA, rsLoRA, and DoRA at the same rank, then adds a DoRA candidate that does not exceed the same parameter cap. Each candidate records its check results, failed items, and decision separately.

| Learning question | Already confirmed on CPU | To confirm on GPU and use later |
|:---|:---|:---|
| Whether variant parameterization and budget alignment enter the real training path | Scaling formulas, target module parameter count, DoRA magnitude state, and maximum rank | PEFT configuration, actual trainable parameters, short-range gradients and loss, update time, peak memory, and merge equivalence; quality ranking is left to the project in section 63 |

### 5.1 Environment and fixed workload

This experiment reuses [`PT-SFT-CUDA`](../gpu_environment_assets.md#pt-sft-cuda) and does not add a new environment. On the first run, complete the [post-training experiment Quickstart](../topic_discussion/post_training_optimization/quickstart.md#pt-sft-cuda-quickstart) first; an existing environment only needs to pass the Profile preflight, and JupyterLab should be started from the same interpreter. For the page, workload, and result status, see the [post-training optimization experiment asset table](../topic_discussion/post_training_optimization/experiment_assets.md).

| Configuration layer | Fixed condition in this section | Modification rule |
|:---|:---|:---|
| Runtime environment | `PT-SFT-CUDA`; a single NVIDIA GPU | Stop the experiment if the preflight fails; measured peak memory is in 5.4 |
| Model / data source | `Qwen/Qwen2.5-0.5B`; two built-in supervision samples | The model commit is pinned automatically; no dataset is downloaded |
| Fixed-rank matrix | LoRA / rsLoRA / DoRA, all using rank 8 and alpha 16 | Used to isolate scaling and parameterization differences |
| Fixed-budget matrix | Uses the parameter count of LoRA rank 8 as the cap and derives the DoRA rank | Increment the workload version after changing the target modules or the parameter cap |
| Workload | `q_proj + v_proj`; length 128; 5 updates | Model, input, dtype, learning rate, and random seed stay identical |
| Measurement method | Scaling configuration, parameter / adapter bytes, loss / gradient finiteness, update time, peak memory, output difference before and after merge | Do not interpret short-range loss changes as task quality |
| Result artifact | `benchmarks/results/pt_lora_variants/pt-lora-variants_<run_label>.json` | Formal re-runs use a unique label and keep old results |

```python
# Learner entry point: regular re-runs usually change only these two items.
RUN_MODE = "dry_run"  # Default dry_run; change to real_gpu to execute the real LoRA variant matrix.
RUN_LABEL = "default"  # Default default; formal re-runs use a unique label to avoid overwriting old results.

ENVIRONMENT_PROFILE = "PT-SFT-CUDA"  # Default PT-SFT-CUDA; the same-named Profile preflight must pass before running.
MODEL_ID = "Qwen/Qwen2.5-0.5B"  # Default base model; after changing the model, results must not be merged directly with old ones.
MODEL_REVISION = "main"  # Default main; 5.2 resolves and records the actual model commit automatically.
WORKLOAD_ID = "pt-lora-variants"  # Fixed workload identity; does not change with the run label.
WORKLOAD_VERSION = "v3"  # v3 records per-item checks, failure reasons, and decisions for each candidate.
MAX_LENGTH = 128  # Default 128 tokens; increasing it raises activation usage and update time.
FIXED_RANK = 8  # Default 8; the shared rank in the fixed-rank matrix.
LORA_ALPHA = 16  # Default 16; fixes the alpha of the three variants.
UPDATE_STEPS = 5  # Default 5; used to check short-range numerics and resources, not to indicate model convergence.
LEARNING_RATE = 1e-3  # Default 1e-3; all candidates use the same short-range learning rate.
MIN_OUTPUT_COSINE = 0.999  # Default 0.999; constrains the direction consistency of the full logits initially and before/after merge.
MIN_OUTPUT_TOP1_AGREEMENT = 0.98  # Default 0.98; constrains the per-position greedy-prediction agreement rate.
MAX_OUTPUT_LOSS_DIFF = 0.02  # Default 0.02; constrains the absolute loss difference on the same supervision batch.
SEED = 42  # Default 42; fixes initialization, input, and candidate comparison.
LOCAL_FILES_ONLY = False  # Default False; change to True when the same commit is cached and running offline.
TARGET_MODULES = ["q_proj", "v_proj"]  # Fixes q/v to avoid duplicating the target-scope experiment in section 14.
OUTPUT_RELATIVE_PATH = f"benchmarks/results/pt_lora_variants/{WORKLOAD_ID}_{RUN_LABEL}.json"

```

### 5.2 Execute the dual-criteria variant matrix and save JSON

5.2 constructs supervision input from the same model commit, first reads the real q/v module shapes, then generates three fixed-rank candidates and one DoRA candidate aligned to the parameter cap. Each candidate is reloaded from the same base, and the initial output, short-range updates, merged output, and parameter cap are checked in turn, with `checks`, `failed_checks`, and the candidate decision written out.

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
    "semantic_id": "PT-LORA-VARIANTS",
    "environment_profile": ENVIRONMENT_PROFILE,
    "run_mode": RUN_MODE,
    "run_label": RUN_LABEL,
    "framework": {"python": platform.python_version(), "torch": torch.__version__, "transformers": package_version("transformers"), "peft": package_version("peft")},
    "hardware": {"cuda_available": torch.cuda.is_available(), "cuda": torch.version.cuda},
    "model": {"id": MODEL_ID, "requested_revision": MODEL_REVISION, "resolved_commit": None},
    "workload": {"id": WORKLOAD_ID, "version": WORKLOAD_VERSION, "max_length": MAX_LENGTH, "fixed_rank": FIXED_RANK, "alpha": LORA_ALPHA, "update_steps": UPDATE_STEPS, "learning_rate": LEARNING_RATE, "target_modules": TARGET_MODULES, "output_thresholds": {"min_cosine": MIN_OUTPUT_COSINE, "min_top1_agreement": MIN_OUTPUT_TOP1_AGREEMENT, "max_loss_diff": MAX_OUTPUT_LOSS_DIFF}, "seed": SEED},
    "budget": None, "candidates": [], "failure": None,
    "evidence_level": "dry_run", "decision": "not_measured",
}

execution_stage = "environment_preflight"
if RUN_MODE == "real_gpu":
    model = merged_model = optimizer = inspection_model = None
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
        prompts = ["Instruction: Explain gradient accumulation.\nResponse:", "Instruction: Explain low-rank adaptation.\nResponse:"]
        responses = [" It combines gradients before one optimizer update.", " It trains a small low-rank weight update."]
        full_texts = [prompt + response + tokenizer.eos_token for prompt, response in zip(prompts, responses)]
        encoded = tokenizer(full_texts, add_special_tokens=False, padding="max_length", truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        labels = encoded["input_ids"].clone()
        for row, prompt in enumerate(prompts):
            prompt_len = min(len(tokenizer(prompt, add_special_tokens=False)["input_ids"]), MAX_LENGTH)
            labels[row, :prompt_len] = -100
        labels[encoded["attention_mask"] == 0] = -100
        batch = {"input_ids": encoded["input_ids"].to(device), "attention_mask": encoded["attention_mask"].to(device), "labels": labels.to(device)}

        inspection_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=model_commit, local_files_only=LOCAL_FILES_ONLY, dtype=dtype)
        matched_shapes = [(name, (module.in_features, module.out_features)) for name, module in inspection_model.named_modules() if isinstance(module, torch.nn.Linear) and name.rsplit(".", 1)[-1] in TARGET_MODULES]
        if not matched_shapes:
            raise ValueError("目标模块未命中真实线性层")
        rank_unit = sum(in_features + out_features for _, (in_features, out_features) in matched_shapes)
        dora_fixed_params = sum(out_features for _, (_, out_features) in matched_shapes)
        parameter_budget = FIXED_RANK * rank_unit
        budget_aligned_dora_rank = (parameter_budget - dora_fixed_params) // rank_unit
        if budget_aligned_dora_rank < 1:
            raise ValueError("当前参数预算无法容纳 DoRA rank=1")
        result["budget"] = {"matched_module_count": len(matched_shapes), "rank_unit_params": rank_unit, "dora_fixed_params": dora_fixed_params, "parameter_budget": parameter_budget, "budget_aligned_dora_rank": budget_aligned_dora_rank}
        del inspection_model
        inspection_model = None
        gc.collect()

        candidate_specs = [
            {"name": "lora_r8", "variant": "lora", "rank": FIXED_RANK, "roles": ["fixed_rank", "fixed_budget"]},
            {"name": "rslora_r8", "variant": "rslora", "rank": FIXED_RANK, "roles": ["fixed_rank", "fixed_budget"]},
            {"name": "dora_r8", "variant": "dora", "rank": FIXED_RANK, "roles": ["fixed_rank"]},
            {"name": f"dora_r{budget_aligned_dora_rank}", "variant": "dora", "rank": budget_aligned_dora_rank, "roles": ["fixed_budget"]},
        ]

        for spec in candidate_specs:
            execution_stage = f"candidate:{spec['name']}"
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(SEED)
            model = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=model_commit, local_files_only=LOCAL_FILES_ONLY, dtype=dtype).to(device)
            model.config.use_cache = False
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                base_output = model(**batch)
                base_logits = base_output.logits
            config = LoraConfig(r=spec["rank"], lora_alpha=LORA_ALPHA, lora_dropout=0.0, target_modules=TARGET_MODULES, bias="none", task_type=TaskType.CAUSAL_LM, use_rslora=spec["variant"] == "rslora", use_dora=spec["variant"] == "dora")
            model = get_peft_model(model, config)
            trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
            trainable_params = sum(parameter.numel() for parameter in trainable)
            adapter_bytes = sum(parameter.numel() * parameter.element_size() for parameter in trainable)
            base_frozen = all((not parameter.requires_grad) or ("lora_" in name) or ("magnitude" in name) for name, parameter in model.named_parameters())
            scaling_values = []
            for module in model.modules():
                scaling = getattr(module, "scaling", None)
                if isinstance(scaling, dict) and "default" in scaling:
                    scaling_values.append(float(scaling["default"]))
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                initial_output = model(**batch)
                initial_logits = initial_output.logits
            initial_agreement = logit_agreement(base_logits, initial_logits)
            initial_loss_abs_diff = abs(float(base_output.loss.item()) - float(initial_output.loss.item()))
            del base_output, initial_output, initial_logits, base_logits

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
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                premerge_output = model(**batch)
                premerge_logits = premerge_output.logits
            merged_model = model.merge_and_unload()
            merged_model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
                merged_output = merged_model(**batch)
                merged_logits = merged_output.logits
            merge_agreement = logit_agreement(premerge_logits, merged_logits)
            merge_loss_abs_diff = abs(float(premerge_output.loss.item()) - float(merged_output.loss.item()))
            median_ms, p95_ms = median_and_p95(update_times_ms)
            checks = {
                "finite_loss_and_gradients": all(math.isfinite(value) for value in losses + gradient_norms),
                "base_parameters_frozen": base_frozen and trainable_params > 0,
                "initial_output_equivalent": initial_agreement["cosine_similarity"] >= MIN_OUTPUT_COSINE and initial_agreement["top1_agreement"] >= MIN_OUTPUT_TOP1_AGREEMENT and initial_loss_abs_diff <= MAX_OUTPUT_LOSS_DIFF,
                "merged_output_equivalent": merge_agreement["cosine_similarity"] >= MIN_OUTPUT_COSINE and merge_agreement["top1_agreement"] >= MIN_OUTPUT_TOP1_AGREEMENT and merge_loss_abs_diff <= MAX_OUTPUT_LOSS_DIFF,
            }
            if "fixed_budget" in spec["roles"]:
                checks["within_parameter_budget"] = trainable_params <= parameter_budget
            failed_checks = [name for name, passed in checks.items() if not passed]
            candidate_decision = "accept_candidate" if not failed_checks else "tune_candidate"
            result["candidates"].append({**spec, "actual_scaling": scaling_values[0] if scaling_values else None, "trainable_params": trainable_params, "adapter_bytes": adapter_bytes, "base_frozen": base_frozen, "initial_agreement": initial_agreement, "initial_loss_abs_diff": initial_loss_abs_diff, "losses": losses, "gradient_norms": gradient_norms, "median_update_ms": median_ms, "p95_update_ms": p95_ms, "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()), "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()), "merge_agreement": merge_agreement, "merge_loss_abs_diff": merge_loss_abs_diff, "checks": checks, "failed_checks": failed_checks, "decision": candidate_decision})
            del premerge_output, merged_output, premerge_logits, merged_logits, merged_model, model, optimizer
            merged_model = model = optimizer = None

        result["hardware"] = cuda_hardware_snapshot()
        result["evidence_level"] = "local_mechanism_benchmark"
        result["decision"] = "accept_mechanism" if all(item["decision"] == "accept_candidate" for item in result["candidates"]) else "tune"
    except Exception as error:
        result["failure"] = failure_record(execution_stage, error)
        result["evidence_level"] = "failed_real_gpu_attempt"
        result["decision"] = "reject_until_fixed"
    finally:
        del model, merged_model, optimizer, inspection_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
else:
    result["decision"] = "ready_to_measure"

save_json(OUTPUT_PATH, result)
print(f"结果已保存：{OUTPUT_PATH}")

```

### 5.3 Read the dual-criteria candidate matrix

First check the failure stage and model commit, then verify the parameter cap, actual rank, PEFT scaling, short-range update resources, merge error, and each candidate's `checks`, `failed_checks`, and `decision`.

```python
import json

if not OUTPUT_PATH.exists():
    print(f"尚未找到结果文件：{OUTPUT_PATH}")
else:
    record = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
    print(json.dumps({key: record.get(key) for key in ("run_label", "model", "budget", "failure", "evidence_level", "decision")}, ensure_ascii=False, indent=2))
    for candidate in record.get("candidates", []):
        print({key: candidate.get(key) for key in ("name", "roles", "rank", "actual_scaling", "trainable_params", "adapter_bytes", "initial_agreement", "initial_loss_abs_diff", "median_update_ms", "p95_update_ms", "peak_allocated_bytes", "merge_agreement", "merge_loss_abs_diff", "checks", "failed_checks", "decision")})

```

### 5.4 Interpret the variant, budget, and resource evidence

First check `failure`, the model commit, and the parameter cap; after confirming that the candidates come from the same base and input, compare the two sets of evidence: fixed rank and fixed parameter cap. `rtx5070ti_lora_variants_v3` already records candidate-level `checks`, `failed_checks`, and `decision`, so you can locate the mechanism conditions that did not pass directly.

| Observation | Field to read | Current result | Interpretation and action |
|:---|:---|:---|:---|
| Run and comparison conditions | `failure`, model commit, target modules, roles | No failures; the four candidates reuse the q/v modules, the fixed input, and the model commit | The two sets of results, fixed rank and fixed parameter cap, are comparable |
| Mechanism and path | variant, rank, `actual_scaling`, `checks` | LoRA / rsLoRA rank 8; DoRA rank 8 / 7; all four keep the base frozen and have finite loss and gradients | The variant, scaling, and parameter-budget paths are correct |
| Numerics and equivalence | `initial_agreement`, `merge_agreement`, `failed_checks` | The first three pass; the merge cosine of `dora_r7` is 0.99839, below 0.999 | The fixed-budget DoRA fails `merged_output_equivalent` and cannot be adopted directly |
| Resources and performance | `trainable_params`, update time, peak memory | 0.50M–0.57M; median update 38.3–50.8 ms; highest peak allocation about 1.97 GiB | DoRA adds magnitude parameters and update time; the memory difference is small in this round |
| Evidence and decision | `evidence_level`, candidate `decision`, overall `decision` | Three are `accept_candidate`, `dora_r7` is `tune_candidate`; the overall decision is `tune` | Keep the mechanism evidence of the first three; adjust the rank, precision, or merge threshold of the fixed-budget DoRA and re-measure |
## Related Reading

After completing the variant specifications and comparison metrics, you can continue with the original LoRA paper, the PEFT implementation, and the project benchmarks to check whether a scheme suits a specific training budget.

- [The original LoRA paper: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [Hugging Face PEFT official repository](https://github.com/huggingface/peft)
- [63. LoRA Variant Benchmark Comparison](./63_LoRA_Variants_Benchmark.md)
- [65. QLoRA Selection Project](./65_QLoRA_Selection_Project.md)
