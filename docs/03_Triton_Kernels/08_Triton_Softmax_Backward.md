# 08. Triton Softmax Backward | Triton Softmax 反向梯度

**Difficulty:** Hard | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `Softmax`, `backpropagation` | **Audience:** learners who understand Softmax and the chain rule

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/08_Triton_Softmax_Backward.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

The probabilities across the columns of a Softmax row jointly satisfy a row sum of 1. Changing one input score simultaneously changes the probabilities of other positions, so can backpropagation simply multiply the two numbers at the corresponding position?

The forward probabilities and the gradient passed in by the loss jointly determine a correction term shared by an entire row, from which each column then obtains its input gradient. This section expands this relationship from the chain rule and explains why "a uniform shift of the whole row does not change the probabilities" constrains the backward result.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA PyTorch, and Triton.

## Prerequisite Reading

First understand how the probabilities of one row are normalized together, then review the upstream gradient in the chain rule.

- [07 Softmax Forward](./07_Triton_Fused_Softmax.md): row-wise maximum, exponential sum, and reduction.
- [Part00·07 Autograd and Backward](../00_Prerequisites/07_PyTorch_Autograd_and_Backward.md): how the output gradient is passed back to the input along the computation graph.

## Step 1: Why the gradient of one position depends on the whole row of probabilities

Let a row of scores be $x_i$, the Softmax probabilities be $y_i$, and the loss be L; the upstream gradient $g_i=\partial L/\partial y_i$ represents the gradient of the subsequent computation with respect to the current probability position. All probabilities share the denominator, so changing one score affects the whole row of outputs; the matrix recording the derivatives of each output with respect to each input is called the Jacobian matrix, whose elements are $\partial y_j/\partial x_i=y_j(\mathbf{1}_{i=j}-y_i)$, where the indicator is 1 when the indices are equal and 0 otherwise. Multiplying the contribution of each output by the upstream gradient and summing over the output index, the chain rule gives:

$$
\frac{\partial L}{\partial x_i}=\sum_j g_j\frac{\partial y_j}{\partial x_i}
=y_i\left(g_i-\sum_j y_jg_j\right).
$$

First compute the shared scalar $d=\sum_j y_jg_j$ for each row, then have each column compute $y_i(g_i-d)$; this retains all gradient contributions brought by the normalization denominator without explicitly storing the whole Jacobian matrix. Computing only $y_i g_i$ would miss this correction term related to the whole row of probabilities.

![Forward probabilities and the upstream gradient jointly form a shared correction term](../public/03_Triton_Kernels/08_softmax_backward_row_dot.svg)

## Step 2: How the same row dot product corrects each column's gradient

For example, with $y=(1/4,3/4)$ and $g=(2,-1)$, multiply column by column to get $(1/2,-3/4)$ and sum to get $d=-1/4$. The gradient of the first column is $(1/4)(2+1/4)=9/16$, and of the second column is $(3/4)(-1+1/4)=-9/16$. Both columns use the same $d$, but their own probabilities and upstream gradients differ; the product of one column cannot be used as the whole-row correction term.

One Program is responsible for one row; it first loads that row's probabilities and upstream gradients, reduces the products, and then applies the scalar $d$ to each column — this step is called broadcasting. After the row width is padded to a regular block width, both inputs of the invalid columns are set to zero so that they do not contribute to the dot product; only valid columns are written back. If each row is processed in a contiguous 2D layout, the row start is determined by the real row width; a non-contiguous view must take the actual stride into account, or have its storage rearranged first. Neither treatment should change the row-wise correspondence between probabilities and gradients.

## Step 3: How to check the backward result with shift invariance

Adding the same constant to the whole row of inputs leaves the Softmax probabilities unchanged, so the loss derivative along this common direction of change should be zero, that is, $\sum_i \partial L/\partial x_i=0$. This does not require the gradient at each position to be zero; rather, the positive and negative contributions of the whole row cancel each other; the $9/16$ and $-9/16$ in the example above satisfy exactly this relationship.

Another directly checkable input is a whole row whose upstream gradients are all the constant $c$: because $\sum_i y_i=1$, the shared term is $d=c$, so $y_i(c-d)$ is zero for every column. An implementation that omits the row dot product subtraction cannot pass such inputs even if its output shape is correct. A zero row gradient sum is only a necessary condition; it does not uniquely determine the gradient at each position. These relationships presuppose valid forward probabilities, and finite precision introduces small deviations; padded positions are not real probabilities or legal outputs.

![Two backward invariants derived from probability normalization](../public/03_Triton_Kernels/08_softmax_backward_invariants.svg)

<a id="mechanism-practice"></a>

## Step 4: Implement the row dot product and the input gradient

The inputs are same-device, same-shape, non-empty 2D CUDA FP32 tensors holding valid Softmax probabilities and upstream gradients respectively; the row width does not exceed 4096. The skeleton provides contiguization, addressing, the tail mask, and the launcher; complete the two TODOs for the row dot product and the per-column correction. The tests compare against automatic differentiation and cover non-divisible row widths, non-contiguous layouts, constant gradients, and probabilities concentrated near a single point. After filling in the variables, remove the corresponding local assertions; the problems and the answer share the given launcher.

| TODO / function | Mechanism to implement | Constraint to satisfy | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Reduce the row dot product<br>`softmax_backward_kernel` | Aggregate the products of this row's probabilities and upstream gradients | Each row independent; padded columns contribute zero | Multiple rows, non-divisible row widths, and two view inputs compared with automatic differentiation |
| TODO 2: Correct the per-column gradient<br>`softmax_backward_kernel` | Compute the input gradient with the row-shared dot product | Each column uses its own probability and upstream gradient | Constant/zero upstream gradient, row gradient sum, and concentrated probability checks |


```python
import torch
import triton
import triton.language as tl
```


```python
@triton.jit
def softmax_backward_kernel(
    grad_input_ptr, softmax_output_ptr, grad_output_ptr,
    row_stride, n_cols, BLOCK_SIZE: tl.constexpr,
):
    """Reduce the row dot product first, then write back the input gradient of that row."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    row_offset = row * row_stride
    y = tl.load(softmax_output_ptr + row_offset + cols, mask=mask, other=0.0)
    grad_y = tl.load(grad_output_ptr + row_offset + cols, mask=mask, other=0.0)

    # TODO 1: Reduce the shared scalar from this row's y and grad_y.
    # row_dot = ???  # Sum the per-column products; do not cross into other rows.
    tl.static_assert(False, "TODO 1：请填写 row_dot 并移除此断言")

    # TODO 2: Each column corrects its gradient with its own probability and the same row_dot.
    # grad_x = ???  # Use y, grad_y, and this row's row_dot.
    tl.static_assert(False, "TODO 2：请填写 grad_x 并移除此断言")
    tl.store(grad_input_ptr + row_offset + cols, grad_x, mask=mask)


def triton_softmax_backward(softmax_output: torch.Tensor, grad_output: torch.Tensor) -> torch.Tensor:
    """Compute the input gradient from 2D CUDA FP32 probabilities and upstream gradients; supports non-contiguous views."""
    if softmax_output.ndim != 2 or grad_output.shape != softmax_output.shape:
        raise ValueError("两个输入必须是形状相同的二维张量")
    if softmax_output.device != grad_output.device or not softmax_output.is_cuda:
        raise ValueError("两个输入必须位于同一 CUDA 设备")
    if softmax_output.dtype != torch.float32 or grad_output.dtype != torch.float32:
        raise TypeError("本练习仅支持 float32 输入")
    rows, columns = softmax_output.shape
    if rows < 1 or not 1 <= columns <= 4096:
        raise ValueError("输入须非空且行宽为 1–4096")
    y = softmax_output.contiguous()
    grad_y = grad_output.contiguous()
    grad_x = torch.empty_like(y)
    with torch.cuda.device(y.device):
        softmax_backward_kernel[(rows,)](
            grad_x, y, grad_y, y.stride(0), columns,
            BLOCK_SIZE=triton.next_power_of_2(columns),
        )
    return grad_x

```

## Correctness Tests

```python
def _check_backward_case(logits, upstream, layout="contiguous"):
    """With the same probabilities and upstream gradients, compare against automatic differentiation and check the row invariants."""
    logits = logits.detach().requires_grad_(True)
    probabilities = torch.softmax(logits, dim=-1)
    expected, = torch.autograd.grad(probabilities, logits, grad_outputs=upstream)
    y, grad_y = probabilities.detach(), upstream
    if layout == "transpose":
        y = y.t().contiguous().t()
        grad_y = grad_y.t().contiguous().t()
    elif layout == "slice":
        storage_y = torch.empty((y.shape[0], y.shape[1] * 2), device=y.device)
        storage_g = torch.empty_like(storage_y)
        y_view, g_view = storage_y[:, ::2], storage_g[:, ::2]
        y_view.copy_(y)
        g_view.copy_(grad_y)
        y, grad_y = y_view, g_view
    before_y, before_g = y.clone(), grad_y.clone()
    actual = triton_softmax_backward(y, grad_y)
    assert actual.shape == y.shape and actual.dtype == y.dtype and actual.device == y.device
    assert actual.is_contiguous() and torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5,
                               msg=f"shape={tuple(y.shape)}, layout={layout}")
    torch.testing.assert_close(actual.sum(dim=-1), torch.zeros(y.shape[0], device=y.device), atol=2e-5, rtol=0)
    torch.testing.assert_close(y, before_y, atol=0, rtol=0)
    torch.testing.assert_close(grad_y, before_g, atol=0, rtol=0)


def test_softmax_backward():
    """Cover whole-row reduction, special upstream gradients, numeric ranges, and non-contiguous layouts."""
    if not torch.cuda.is_available():
        print("SKIPPED: Softmax 反向核对需要 NVIDIA GPU。")
        return {"status": "skipped"}
    torch.manual_seed(42)
    shapes = [(1, 1), (3, 3), (3, 17), (5, 256), (2, 513), (2, 4096)]
    for rows, columns in shapes:
        logits = torch.randn(rows, columns, device="cuda")
        _check_backward_case(logits, torch.randn_like(logits))
    for layout in ("transpose", "slice"):
        logits = torch.randn(3, 17, device="cuda")
        _check_backward_case(logits, torch.randn_like(logits), layout)
    for mode in ("uniform", "peaked", "constant_gradient", "zero_gradient"):
        logits = torch.randn(3, 17, device="cuda")
        upstream = torch.randn_like(logits)
        if mode == "uniform":
            logits.zero_()
        elif mode == "peaked":
            logits.fill_(-80)
            logits[:, 0] = 80
        elif mode == "constant_gradient":
            upstream.fill_(2)
        else:
            upstream.zero_()
        _check_backward_case(logits, upstream)
    print("PASSED: Softmax 反向 12 组数值、布局与行不变量核对通过。")
    return {"status": "passed", "numeric_cases": 12}


def test_backward_input_contract():
    """Reject wrong shapes, devices, types, and empty inputs before launching the kernel."""
    if not torch.cuda.is_available():
        print("SKIPPED: 输入契约核对需要 NVIDIA GPU。")
        return {"status": "skipped"}
    y = torch.ones((2, 3), device="cuda") / 3
    bad = [(y.cpu(), y), (y, y.cpu()), (y.flatten(), y.flatten()),
           (y, y[:, :2]), (y.double(), y), (y, y.half()),
           (y[:0], y[:0]), (y[:, :0], y[:, :0]),
           (y.unsqueeze(0), y.unsqueeze(0)),
           (torch.empty((1, 4097), device="cuda"), torch.empty((1, 4097), device="cuda"))]
    for index, (left, right) in enumerate(bad, 1):
        try:
            triton_softmax_backward(left, right)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"非法输入 {index} 未被拒绝")
    print(f"PASSED: Softmax 反向 {len(bad)} 组输入约束核对通过。")
    return {"status": "passed", "invalid_cases": len(bad)}


test_softmax_backward()
test_backward_input_contract()

```

## Reference Code and Analysis

### Code


```python
@triton.jit
def softmax_backward_kernel(
    grad_input_ptr, softmax_output_ptr, grad_output_ptr,
    row_stride, n_cols, BLOCK_SIZE: tl.constexpr,
):
    """Reduce the row dot product first, then write back the input gradient of that row."""
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    row_offset = row * row_stride
    y = tl.load(softmax_output_ptr + row_offset + cols, mask=mask, other=0.0)
    grad_y = tl.load(grad_output_ptr + row_offset + cols, mask=mask, other=0.0)

    # TODO 1: Reduce the shared scalar from this row's y and grad_y.
    row_dot = tl.sum(y * grad_y, axis=0)

    # TODO 2: Each column corrects its gradient with its own probability and the same row_dot.
    grad_x = y * (grad_y - row_dot)
    tl.store(grad_input_ptr + row_offset + cols, grad_x, mask=mask)


def triton_softmax_backward(softmax_output: torch.Tensor, grad_output: torch.Tensor) -> torch.Tensor:
    """Compute the input gradient from 2D CUDA FP32 probabilities and upstream gradients; supports non-contiguous views."""
    if softmax_output.ndim != 2 or grad_output.shape != softmax_output.shape:
        raise ValueError("两个输入必须是形状相同的二维张量")
    if softmax_output.device != grad_output.device or not softmax_output.is_cuda:
        raise ValueError("两个输入必须位于同一 CUDA 设备")
    if softmax_output.dtype != torch.float32 or grad_output.dtype != torch.float32:
        raise TypeError("本练习仅支持 float32 输入")
    rows, columns = softmax_output.shape
    if rows < 1 or not 1 <= columns <= 4096:
        raise ValueError("输入须非空且行宽为 1–4096")
    y = softmax_output.contiguous()
    grad_y = grad_output.contiguous()
    grad_x = torch.empty_like(y)
    with torch.cuda.device(y.device):
        softmax_backward_kernel[(rows,)](
            grad_x, y, grad_y, y.stride(0), columns,
            BLOCK_SIZE=triton.next_power_of_2(columns),
        )
    return grad_x

```

### Analysis

#### TODO 1: Reduce the dot product of this row's probabilities and gradients

- The columns are coupled through a common denominator, so the row-shared term must include `y * grad_y` at every valid position; it cannot take one column or accumulate only the upstream gradients.
- `tl.sum(y * grad_y, axis=0)` yields the scalar for the current row; after the given skeleton loads non-divisible row widths and non-contiguous inputs, compare element by element with automatic differentiation.

#### TODO 2: Correct the per-column gradient with the shared term

- The probability of this column multiplies `grad_y - row_dot`, retaining the local influence and subtracting the whole-row contribution; omitting the subtraction breaks shift invariance.
- Constant/zero upstream gradients should yield zero output, and ordinary inputs must also satisfy a row gradient sum close to zero; these assertions are checked together with the reference gradient and cannot replace each other.

## Related Reading

Continue by connecting the current row-gradient formula to blockwise attention and the model's backward path.

- [Part02·10: Attention Backward and Custom Autograd](../02_PyTorch_Algorithms/10_Attention_Backward_and_Custom_Autograd.md): how the Softmax gradient continues to Q, K, and V.
- [11 FlashAttention](./11_Triton_Flash_Attention.md): how the cross-block normalization state is preserved when the forward probabilities are not fully written out.
