# 19. Triton PyTorch Op Integration | 将 Triton kernel 接入 PyTorch

**Difficulty:** Advanced | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `torch.library`, `autograd` | **Audience:** learners who can already write a Triton kernel and need to integrate it with autograd and compilation

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/19_Triton_PyTorch_Op_Integration.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

A Triton kernel that computes correctly on its own does not yet mean the framework knows whether it modifies the input, how to propagate gradients, or whether tracing can continue at compile time. With the same forward result, why can it still behave differently in training or graph compilation?

This section uses elementwise scaling to connect operator semantics, the chain rule, and compilation visibility. The output value, the input gradient, and the call in the graph each express different requirements, and none of them can replace the other two.


<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA PyTorch, Triton, and PyTorch's Triton operator registration interface; plain calls and full-graph calls check the forward and backward separately.

## Prerequisite Reading

First understand tail coverage of a logical block, then review what it means for the upstream gradient to propagate along the computation graph.

- [01 Vector addition](./01_Triton_Vector_Addition.md): Program indexing and tail masking.
- [Part 00 · 07 Autograd](../00_Prerequisites/07_PyTorch_Autograd_and_Backward.md): upstream gradient and the chain rule.

## Step 1: What the scale operator must expose to PyTorch

The input tensor is $x$, the scalar is $\alpha$, and the output is $y=\alpha x$. The operator does not modify the input and does not return an alias of the input; an alias is another tensor sharing the same underlying storage, and equal values do not necessarily mean an alias. The pure-function convention here means that given inputs and a coefficient it produces an independent output without implicitly modifying external state, so that PyTorch can handle the operator call unambiguously.

![Forward, independent output, and upstream gradient propagation of the scale operator](../public/03_Triton_Kernels/19_scale_forward_backward.svg)

## Step 2: How the operator boundary preserves internal computation relationships

Graph tracing records tensor operations and their dependencies for the compiler to analyze further. An operator can enter the graph as a whole while its internal implementation stays opaque; for example, an opaque wrapper exposes only the inputs, outputs, and mutation contract of the scale call, and the compiler does not continue expanding the internal computation across this boundary. So “can be called by compiled code” and “internal computation can be traced” are two different properties.

A traceable Triton wrapper lets the compiler keep seeing the output allocation and the kernel call. The `triton_op` used on this page is this kind of interface, while `custom_op` provides an opaque boundary; both can express a custom operator, and the former is not necessarily faster. If full-graph capture is required, an operation that cannot enter the graph may also make capture fail instead of silently falling back to ordinary execution. Being traceable only provides an opportunity for analysis; whether fusion happens still has to be checked in the generated result, and the backward pass still has to be defined separately.

![Analysis scope of an opaque operator boundary and a traceable Triton wrapper](../public/03_Triton_Kernels/19_operator_boundary_visibility.svg)

## Step 3: How the upstream gradient travels back to the input through scaling

For $y_i=\alpha x_i$, if the upstream gradient is $g_i=\partial L/\partial y_i$, the chain rule gives $\partial L/\partial x_i=\alpha g_i$. For example, with $\alpha=0.5$ and $g=(-2,0,3)$, the input gradient is $(-1,0,1.5)$; returning only the constant 0.5 would lose the loss's different influence at each position.

When the output is summed directly, the upstream gradient at every position is 1, and only then is the input gradient exactly all α. This is a special loss, not the general backward formula of a scale operator. Compilation should preserve the forward and backward semantics for the given inputs and coefficient, while whether the code is traceable, whether the results are correct, and whether it runs faster remain separate judgments.

<a id="mechanism-practice"></a>

## Step 4: Wire the forward and backward of the scale operator

Complete three local mechanism points. The skeleton provides operator registration, independent output allocation, tail masking, device protection, and the launch; inputs are restricted to non-empty, contiguous CUDA FP32 tensors, the scale coefficient is a finite Python float, and the coefficient itself does not require gradients. The backward pass is implemented with PyTorch operations, so no separate Triton backward kernel is needed.

The tests cover zero, positive, and negative coefficients, full blocks and tail blocks, and non-uniform and zero upstream gradients; plain calls and full-graph compiled calls check the forward and input gradient separately, while also checking that the input is unchanged and the output does not share storage.

| TODO / function | Mechanism to implement | Constraint to satisfy | Test evidence |
| --- | --- | --- | --- |
| TODO 1 / `scale_kernel` | Compute the elementwise scale | Use the current coefficient and write only valid positions | Reference comparison across five lengths and four coefficients |
| TODO 2 / `setup_context` | Save the current scale coefficient | The backward reads the coefficient of the same forward | Input gradients with positive, negative, and zero coefficients |
| TODO 3 / `backward` | Multiply the upstream gradient by the coefficient | Preserve the different gradients at each position, and return None for the scalar | Non-uniform and zero upstream gradients, and compiled backward comparison |


```python
import math

import torch
import triton
import triton.language as tl
from torch.library import triton_op, wrap_triton

```


```python
@triton.jit
def scale_kernel(X, Y, N, alpha: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask, other=0.0)
    # TODO 1: Scale the current element; y = ???, the coefficient at valid positions comes from alpha.
    tl.static_assert(False, "TODO 1：补全 y 并移除此断言")
    tl.store(Y + offsets, y, mask=mask)


@triton_op("part03_lesson19::scale", mutates_args={})
def triton_scale(x: torch.Tensor, alpha: float) -> torch.Tensor:
    """Scale a non-empty contiguous CUDA FP32 tensor into an independent output, preserving the input."""
    if not x.is_cuda or x.dtype != torch.float32 or not x.is_contiguous() or x.numel() == 0:
        raise ValueError("输入必须是非空连续 CUDA float32 张量")
    if type(alpha) is not float or not math.isfinite(alpha):
        raise ValueError("alpha 必须是有限 Python float")
    output = torch.empty_like(x)
    block = 256
    grid = (triton.cdiv(x.numel(), block),)
    with torch.cuda.device(x.device):
        wrap_triton(scale_kernel)[grid](x, output, x.numel(), alpha, BLOCK=block)
    return output


def setup_context(ctx, inputs, output):
    """Save the scalar needed by the backward pass; this operator does not need to save the input tensor."""
    _, alpha = inputs
    # TODO 2: Save this call's scale coefficient; saved_alpha = ???, obtained from inputs.
    saved_alpha = None
    if saved_alpha is None:
        raise NotImplementedError("TODO 2：填写 saved_alpha")
    ctx.alpha = saved_alpha


def backward(ctx, grad_output):
    """Pass an arbitrary upstream gradient back to the input; the Python scalar does not require a gradient."""
    # TODO 3: Apply the chain rule; grad_input = ???, using grad_output and ctx.alpha.
    grad_input = None
    if grad_input is None:
        raise NotImplementedError("TODO 3：填写 grad_input")
    return grad_input, None


triton_scale.register_autograd(backward, setup_context=setup_context)

```

## Correctness Tests

First run the numerical and gradient matrix of plain calls, then check the full-graph compiled call. Before the exercise is completed, the tests should stop at the local TODO; device, compilation, or numerical errors stay as failures.


```python
def check_scale_behavior(function, size, alpha):
    """Use non-uniform and zero upstream gradients to check the forward, backward, aliasing, and input invariance."""
    x = torch.randn(size, device="cuda", dtype=torch.float32, requires_grad=True)
    original = x.detach().clone()
    actual = function(x, alpha)
    torch.testing.assert_close(actual, original * alpha, atol=1e-6, rtol=1e-6)
    assert actual.shape == x.shape and actual.dtype == x.dtype and actual.device == x.device
    assert actual.data_ptr() != x.data_ptr(), "输出不能与输入共享存储"
    torch.testing.assert_close(x.detach(), original, atol=0, rtol=0)
    upstream = torch.linspace(-2.0, 3.0, size, device="cuda")
    gradient, = torch.autograd.grad(actual, x, grad_outputs=upstream, retain_graph=True)
    torch.testing.assert_close(gradient, alpha * upstream, atol=1e-6, rtol=1e-6)
    zero_gradient, = torch.autograd.grad(actual, x, grad_outputs=torch.zeros_like(actual))
    torch.testing.assert_close(zero_gradient, torch.zeros_like(x), atol=0, rtol=0)
    return float((gradient - alpha * upstream).abs().max())


def test_triton_op_integration():
    """Check plain calls, compiled forward/backward, and invalid inputs separately; no performance timing is performed."""
    if not torch.cuda.is_available():
        print("SKIPPED: 前向、梯度及编译核对需要 NVIDIA GPU。")
        return {"status": "skipped"}
    torch.manual_seed(19)
    errors = [check_scale_behavior(triton_scale, size, alpha)
              for size in (1, 255, 256, 257, 1003)
              for alpha in (0.0, 1.0, -0.5, 0.375)]
    # Do not use detach: let the compiled candidate also accept an arbitrary upstream gradient.
    compiled = torch.compile(triton_scale, fullgraph=True)
    compiled_errors = [check_scale_behavior(compiled, 1003, alpha)
                       for alpha in (0.375, -0.5)]
    invalid = [
        (torch.ones(3), 0.5),
        (torch.ones(3, device="cuda", dtype=torch.float16), 0.5),
        (torch.ones(6, device="cuda")[::2], 0.5),
        (torch.empty(0, device="cuda"), 0.5),
        (torch.ones(3, device="cuda"), float("nan")),
        (torch.ones(3, device="cuda"), float("inf")),
    ]
    for x, alpha in invalid:
        try:
            triton_scale(x, alpha)
        except ValueError:
            pass
        else:
            raise AssertionError("非法类型、布局或系数未被拒绝")
    report = {"status": "passed", "eager_cases": len(errors),
              "compiled_forward_backward_cases": len(compiled_errors),
              "invalid_cases": len(invalid), "max_gradient_error": max(errors + compiled_errors)}
    print(report)
    return report


test_triton_op_integration()

```

---

🛑 **STOP HERE** 🛑

Complete the exercise and pass the tests before looking at the reference implementation.

## Reference Code and Analysis

### Code


```python
@triton.jit
def scale_kernel(X, Y, N, alpha: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    x = tl.load(X + offsets, mask=mask, other=0.0)
    # TODO 1: Scale the current element; y = ???, the coefficient at valid positions comes from alpha.
    y = alpha * x
    tl.store(Y + offsets, y, mask=mask)


@triton_op("part03_lesson19::scale", mutates_args={})
def triton_scale(x: torch.Tensor, alpha: float) -> torch.Tensor:
    """Scale a non-empty contiguous CUDA FP32 tensor into an independent output, preserving the input."""
    if not x.is_cuda or x.dtype != torch.float32 or not x.is_contiguous() or x.numel() == 0:
        raise ValueError("输入必须是非空连续 CUDA float32 张量")
    if type(alpha) is not float or not math.isfinite(alpha):
        raise ValueError("alpha 必须是有限 Python float")
    output = torch.empty_like(x)
    block = 256
    grid = (triton.cdiv(x.numel(), block),)
    with torch.cuda.device(x.device):
        wrap_triton(scale_kernel)[grid](x, output, x.numel(), alpha, BLOCK=block)
    return output


def setup_context(ctx, inputs, output):
    """Save the scalar needed by the backward pass; this operator does not need to save the input tensor."""
    _, alpha = inputs
    # TODO 2: Save this call's scale coefficient; saved_alpha = ???, obtained from inputs.
    saved_alpha = alpha
    if saved_alpha is None:
        raise NotImplementedError("TODO 2：填写 saved_alpha")
    ctx.alpha = saved_alpha


def backward(ctx, grad_output):
    """Pass an arbitrary upstream gradient back to the input; the Python scalar does not require a gradient."""
    # TODO 3: Apply the chain rule; grad_input = ???, using grad_output and ctx.alpha.
    grad_input = grad_output * ctx.alpha
    if grad_input is None:
        raise NotImplementedError("TODO 3：填写 grad_input")
    return grad_input, None


triton_scale.register_autograd(backward, setup_context=setup_context)

```

### Analysis

#### TODO 1: The coefficient participates in the computation of every valid element

- Each valid position multiplies the input by the current coefficient, and the result is written to the independent output allocated by the skeleton.
- Zero, negative, and unit coefficients check zeroing, sign, and storage independence respectively; the five lengths cover full blocks and tail blocks, preventing a direct return of the input or a hard-coded coefficient.

#### TODO 2: The backward needs the coefficient of the same forward

- The local derivative of scaling depends only on the coefficient, so saving this scalar from the same forward is enough; the whole input need not be saved.
- The gradient comparisons with positive, negative, and zero coefficients require each forward's own coefficient; fixing one constant cannot pass all these cases.

#### TODO 3: Preserve the per-position differences of the upstream gradient

- The chain rule requires multiplying the upstream gradient at each position by the forward coefficient and returning None for the Python scalar that does not require a gradient.
- Non-uniform and zero upstream gradients can expose the error of returning only a constant; the full-graph call still keeps input differentiation and checks the same formula separately, rather than comparing only the forward.

## Related Reading

When you need to check the specific conditions of the registration and compilation interfaces, consult the official documentation.

- [PyTorch: Triton kernels and torch.compile tutorial](https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html): compare the wrapper and backward registration examples; the interface conditions follow this page's fixed environment and the version documentation below.
- [PyTorch 2.11: triton_op](https://docs.pytorch.org/docs/2.11/library.html#torch.library.triton_op): check the traceable wrapper, the input mutation contract, and the calling requirements of wrap_triton.
