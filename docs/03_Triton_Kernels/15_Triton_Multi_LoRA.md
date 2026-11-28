# 15. Triton Multi LoRA | Triton Token 路由与低秩增量

**Difficulty:** Hard | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `LoRA`, `Token routing` | **Audience:** learners who understand low-rank matrix multiplication

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/15_Triton_Multi_LoRA.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Four input rows select adapters [2,0,1,2] respectively; the last row and the first row share weights but do not share inputs. How can each row read the matching A, B, complete two low-rank multiplications, and avoid routing the entire batch incorrectly to the same group of weights?

Multiple adapter groups can be stacked into a read-only weight pool, and each input row selects a pair of matrices by its own index. Routing decides which weights to read, and two low-rank reductions decide how the increment is formed; sharing weights does not merge the inputs or outputs of each row.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA PyTorch, and Triton.

## Prerequisite Reading

First clarify the two multiplications of a low-rank update, then review address computation for multi-dimensional weights.

- [Part02·14 LoRA](../02_PyTorch_Algorithms/14_LoRA_Tutorial.md): the relationship between base weights and the low-rank increment.
- [02 Layouts and Matrix Transpose](./02_Triton_Layouts_and_Memory_Access.md): logical coordinates, strides, and non-contiguous views.

## Step 1: How each row generates its increment with its own adapter

The input $X\in\mathbb R^{M\times D_{in}}$ contains M rows of token features, and the routing vector $r\in\mathbb Z^M$ assigns an adapter index to each row. The A pool has shape $(L,R,D_{in})$ and the B pool has shape $(L,D_{out},R)$; L is the number of adapters, R is the low-rank dimension, and $D_{in},D_{out}$ are the input and output widths. Row i computes in order

$$
h_i=X_iA_{r_i}^{\mathsf T},\qquad \Delta Y_i=h_iB_{r_i}^{\mathsf T}.
$$

Both multiplications must select the same $r_i$. For example, with routing [2,0,1,2], rows 0 and 3 both read A₂ and B₂, but they still use their own inputs to form the intermediate vector h; if weights are selected only by the first item of the batch, the other routes are ignored. An adapter here is a pair of low-rank update matrices, not another complete base model. The output is only the increment $\Delta Y$ and does not include the base projection $XW^{\mathsf T}$; if the common $\alpha/R$ coefficient has been folded into B in advance, the later computation must not multiply by it again; whether the scaling has already been absorbed is a necessary condition for understanding the increment values.

![Different tokens select matching adapters and generate increments independently](../public/03_Triton_Kernels/15_lora_token_routes.svg)

## Step 2: How one Program completes two low-rank reductions

The two-dimensional grid first selects the token row i, then selects the output column block. Each Program reads $r_i$ and locates the same adapter with the A and B pool strides respectively; A and B have different shapes, so their pool strides also differ and cannot share one fixed offset. It then blocks along the input width and accumulates R intermediate values h; then it reduces h and the B of the current output column block along the R dimension to obtain the increment output for this block.

For example, with $D_{in}=70,R=3,D_{out}=65$, the input is split into two rounds of 64 columns, and the second round adds only the last 6 items; the output is split into three 32-column blocks, and the last block writes only column 64. R=3 is padded to 4 during computation; the fourth item does not belong to the model, and both A and B loads should mask it out. If each round overwrites rather than accumulates h, the contribution of the first 64 input columns disappears. The current implementation, launched separately per output block, recomputes h for different output blocks of the same token. It avoids writing out the full intermediate tensor but introduces repeated first-stage computation; fusion reduces intermediate tensor writes but may increase computation, so the elapsed time must be compared with a complete call.

![Multiple input rounds accumulate h, which then forms output blocks along the low-rank dimension](../public/03_Triton_Kernels/15_lora_two_reductions.svg)

## Step 3: Which correspondences must hold when routing changes

Routing must be an integer with $0\le r_i<L$; it only selects the adapter and does not change the identity of the input row. If the input rows and routing are permuted together, the output should be permuted accordingly; permuting only the input without moving the routing changes the pairing between inputs and weights, and usually changes the output. Routing computation handles the given row-to-weight mapping; request scheduling must still decide which requests enter the same batch and when they execute.

If the adapter order of the A/B pools is also rearranged and the routing indices are updated by the inverse mapping, the actual matrices read by each row remain unchanged, and the increment should also remain unchanged. Rearranging only one of the A and B pools breaks the pairing. Duplicate routing allows multiple rows to share the same pair of matrices, but their intermediate vectors h cannot be merged; a zero A or zero B makes the corresponding increment zero. Rank padding also does not add a real low-rank component; both loads must exclude the padded positions so that they do not enter the reduction.

<a id="mechanism-practice"></a>

## Step 4: Implement adapter addressing and the two low-rank multiplications

The skeleton provides input checks, the two-dimensional grid, and the blocking loop. Complete the four kernel mechanisms and preserve the ownership of each token and each output block; the reference implementation selects A/B row by row to compute the increment. Local assertions next to the variable hints are removed after completion.

This problem supports only FP32 forward computation, with rank 1–32; inputs and weights may be strided views, and the routing is made contiguous first. Before launch, check for non-emptiness, the same device, matching shapes, and valid routing, and reject inputs that require automatic differentiation; scaling is agreed to be folded into B, and the output does not include the base projection.

| TODO / function | Mechanism to implement | Constraint to satisfy | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `fused_multi_lora_kernel` routing | Read the index and locate the base addresses of both pools | A/B use the same adapter, each with its own stride | Mixed routing, adapter reordering |
| TODO 2 · `fused_multi_lora_kernel` input reduction | Accumulate h along all input blocks | Input and rank tails masked | Multiple input rounds, non-power-of-2 rank |
| TODO 3 · `fused_multi_lora_kernel` rank reduction | Multiply h by the current output block B | Sum only along the rank, keep the output columns | Row-by-row reference, zero A/B |
| TODO 4 · `fused_multi_lora_kernel` write-back | Locate the output block of the current token | Tail columns do not go out of bounds | Output width not a whole block, row permutation |


```python
import torch
import triton
import triton.language as tl

```


```python
@triton.jit
def fused_multi_lora_kernel(
    x_ptr, out_ptr, lora_a_pool_ptr, lora_b_pool_ptr, lora_indices_ptr,
    IN_DIM: tl.constexpr, OUT_DIM: tl.constexpr, R: tl.constexpr,
    stride_x_m, stride_x_in, stride_out_m, stride_out_dim,
    stride_a_pool, stride_a_r, stride_a_in,
    stride_b_pool, stride_b_out, stride_b_r,
    BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr, BLOCK_R: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_n = tl.program_id(1) * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    offs_r = tl.arange(0, BLOCK_R)
    # TODO 1: Both base addresses use the same routing index but different pool strides.
    # lora_idx = ???  # Read the index of the current pid_m from lora_indices_ptr.
    # a_base = ???  # The adapter index times the A pool stride.
    # b_base = ???  # The same index times the B pool stride.
    tl.static_assert(False, "TODO 1：补全适配器基址并移除此断言")
    h_r = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for block_in in range(tl.cdiv(IN_DIM, BLOCK_IN)):
        offs_in = block_in * BLOCK_IN + tl.arange(0, BLOCK_IN)
        x_val = tl.load(x_ptr + pid_m * stride_x_m + offs_in * stride_x_in,
                        mask=offs_in < IN_DIM, other=0).to(tl.float32)
        # TODO 2: Each real rank component accumulates along all input blocks.
        # a_ptrs = ???  # Use a_base, the rank and input indices, and the corresponding strides.
        # a_val = ???  # Mask both the input tail and the rank padding.
        # h_r = ???  # Sum along the input axis, then add the existing h_r.
        tl.static_assert(False, "TODO 2：补全输入归约并移除此断言")
    # TODO 3: Within an output block, each column is summed independently along the low-rank axis.
    # b_ptrs = ???  # Use b_base, the output columns, and the rank index.
    # b_val = ???  # Mask both the output tail and the rank padding.
    # acc = ???  # Weight b_val by h_r, then sum along the rank axis.
    tl.static_assert(False, "TODO 3：补全秩归约并移除此断言")
    # TODO 4: The output tail of the current token is masked separately.
    # out_ptrs = ???  # Use the current token, the output column index, and the strides.
    # tl.store(???, ???, mask=???)  # Write only the real output columns.
    tl.static_assert(False, "TODO 4：补全输出写回并移除此断言")


def triton_multi_lora_forward(x, lora_a_pool, lora_b_pool, lora_indices):
    """Compute the FP32 low-rank increment with per-token routing; does not include the base projection or extra scaling."""
    if x.ndim != 2 or lora_a_pool.ndim != 3 or lora_b_pool.ndim != 3:
        raise ValueError("X为二维，A/B池为三维")
    tensors = (x, lora_a_pool, lora_b_pool)
    if any(size == 0 for t in tensors for size in t.shape):
        raise ValueError("全部特征和池维度必须非空")
    m, in_dim = x.shape
    adapters, rank, a_in = lora_a_pool.shape
    b_adapters, out_dim, b_rank = lora_b_pool.shape
    if in_dim != a_in or adapters != b_adapters or rank != b_rank or not 1 <= rank <= 32:
        raise ValueError("输入、秩和池大小须匹配，R为1–32")
    if not x.is_cuda or any(t.device != x.device for t in (*tensors, lora_indices)):
        raise ValueError("全部输入必须位于同一CUDA设备")
    if any(t.dtype != torch.float32 for t in tensors):
        raise TypeError("输入与A/B池使用FP32")
    if any(t.requires_grad for t in tensors):
        raise ValueError("本接口仅支持前向计算")
    if lora_indices.shape != (m,) or lora_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("路由为长度M的int32或int64向量")
    if torch.any((lora_indices < 0) | (lora_indices >= adapters)).item():
        raise ValueError("路由编号超出适配器池")
    indices = lora_indices.contiguous()
    output = torch.empty((m, out_dim), device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device):
        fused_multi_lora_kernel[(m, triton.cdiv(out_dim, 32))](
            x, output, lora_a_pool, lora_b_pool, indices, in_dim, out_dim, rank,
            *x.stride(), *output.stride(), *lora_a_pool.stride(), *lora_b_pool.stride(),
            BLOCK_IN=64, BLOCK_OUT=32, BLOCK_R=triton.next_power_of_2(rank),
        )
    return output

```

## Correctness Tests


```python
def reference_multi_lora(x, a, b, indices):
    """Reference with a per-token double-precision multiplication, then convert back to the FP32 increment."""
    return torch.stack([(x[i].double() @ a[int(route)].double().t() @ b[int(route)].double().t()).float()
                        for i, route in enumerate(indices.tolist())])


def _check_lora(x, a, b, indices):
    """Check the routed values, output properties, and input invariance."""
    originals = [t.clone() for t in (x, a, b, indices)]
    actual = triton_multi_lora_forward(x, a, b, indices)
    torch.testing.assert_close(actual, reference_multi_lora(x, a, b, indices), atol=1e-3, rtol=2e-4)
    assert actual.shape == (x.shape[0], b.shape[1]) and actual.dtype == x.dtype and actual.device == x.device
    assert actual.is_contiguous() and torch.isfinite(actual).all()
    for t, original in zip((x, a, b, indices), originals):torch.testing.assert_close(t, original, atol=0, rtol=0)
    return actual


def test_multi_lora():
    """Check non-whole-block features, a non-power-of-2 rank, mixed routing, and the two kinds of permutation invariants."""
    if not torch.cuda.is_available():
        print("SKIPPED: Multi-LoRA需要NVIDIA GPU。")
        return
    torch.manual_seed(42);count = 0
    for in_dim, out_dim, rank in [(1, 1, 1), (7, 5, 3), (64, 32, 8), (70, 65, 7), (128, 256, 16), (137, 67, 32)]:
        x = torch.randn(4, in_dim, device="cuda") * 0.2
        a = torch.randn(3, rank, in_dim, device="cuda") * 0.2
        b = torch.randn(3, out_dim, rank, device="cuda") * 0.2
        routes = torch.tensor([2, 0, 1, 2], device="cuda", dtype=torch.int32)
        _check_lora(x, a, b, routes);count += 1
    x = torch.randn(4, 140, device="cuda")[:, ::2]
    a = torch.randn(3, 70, 7, device="cuda").transpose(1, 2)
    b = torch.randn(3, 7, 65, device="cuda").transpose(1, 2)
    routes = torch.tensor([2, 0, 0, 0, 1, 0, 2, 0], device="cuda", dtype=torch.int64)[::2]
    original = _check_lora(x, a, b, routes);count += 1
    order = torch.tensor([3, 1, 0, 2], device="cuda")
    changed = _check_lora(x[order], a, b, routes[order]);count += 1
    torch.testing.assert_close(changed, original[order], atol=0, rtol=0)
    permutation = torch.tensor([2, 0, 1], device="cuda")
    inverse = torch.argsort(permutation)
    changed = _check_lora(x, a[permutation], b[permutation], inverse[routes]);count += 1
    torch.testing.assert_close(changed, original, atol=0, rtol=0)
    for zero_a in (True, False):
        result = _check_lora(x, torch.zeros_like(a) if zero_a else a, b if zero_a else torch.zeros_like(b), routes);count += 1
        torch.testing.assert_close(result, torch.zeros_like(result), atol=0, rtol=0)
    x = torch.ones(4, 7, device="cuda");a = torch.ones(3, 3, 7, device="cuda")
    b = torch.arange(1, 4, device="cuda", dtype=torch.float32).view(3, 1, 1).expand(3, 5, 3)
    result = _check_lora(x, a, b, routes);count += 1
    torch.testing.assert_close(result, (21 * (routes.float() + 1))[:, None].expand_as(result))
    print(f"PASSED: Multi-LoRA {count}组数值、布局与机制不变量。")


def test_lora_input_contract():
    """Confirm that invalid routing is rejected before reading the weight pools."""
    if not torch.cuda.is_available():
        print("SKIPPED: Multi-LoRA输入约束需要NVIDIA GPU。")
        return
    x = torch.ones(2, 7, device="cuda");a = torch.ones(3, 3, 7, device="cuda");b = torch.ones(3, 5, 3, device="cuda")
    routes = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
    good = (x, a, b, routes);bad = []
    for index in range(4):
        args = list(good);args[index] = args[index].cpu();bad.append(tuple(args))
    replacements = [(0, x[0]), (1, a[0]), (2, b[0]), (0, x[:0]), (1, a[:0]),
                    (1, a[..., :6]), (2, b[:2]), (2, b[..., :2]), (0, x.half()),
                    (1, a.half()), (2, b.half()), (3, routes.float()), (3, routes[:1]),
                    (0, x.clone().requires_grad_()), (1, a.clone().requires_grad_()), (2, b.clone().requires_grad_())]
    for index, value in replacements:
        args = list(good);args[index] = value;bad.append(tuple(args))
    for value in (-1, 3):bad.append((x, a, b, torch.tensor([value, 0], device="cuda")))
    bad.append((x, torch.ones(3, 33, 7, device="cuda"), torch.ones(3, 5, 33, device="cuda"), routes))
    for index, args in enumerate(bad):
        try:
            triton_multi_lora_forward(*args)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"Multi-LoRA非法输入{index}未拒绝")
    print(f"PASSED: Multi-LoRA {len(bad)}组输入约束。")


test_multi_lora()
test_lora_input_contract()

```

## Reference Code and Analysis
### Code

```python
@triton.jit
def fused_multi_lora_kernel(
    x_ptr, out_ptr, lora_a_pool_ptr, lora_b_pool_ptr, lora_indices_ptr,
    IN_DIM: tl.constexpr, OUT_DIM: tl.constexpr, R: tl.constexpr,
    stride_x_m, stride_x_in, stride_out_m, stride_out_dim,
    stride_a_pool, stride_a_r, stride_a_in,
    stride_b_pool, stride_b_out, stride_b_r,
    BLOCK_IN: tl.constexpr, BLOCK_OUT: tl.constexpr, BLOCK_R: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_n = tl.program_id(1) * BLOCK_OUT + tl.arange(0, BLOCK_OUT)
    offs_r = tl.arange(0, BLOCK_R)
    # TODO 1: Both base addresses use the same routing index but different pool strides.
    lora_idx = tl.load(lora_indices_ptr + pid_m)
    a_base = lora_a_pool_ptr + lora_idx * stride_a_pool
    b_base = lora_b_pool_ptr + lora_idx * stride_b_pool
    h_r = tl.zeros((BLOCK_R,), dtype=tl.float32)
    for block_in in range(tl.cdiv(IN_DIM, BLOCK_IN)):
        offs_in = block_in * BLOCK_IN + tl.arange(0, BLOCK_IN)
        x_val = tl.load(x_ptr + pid_m * stride_x_m + offs_in * stride_x_in,
                        mask=offs_in < IN_DIM, other=0).to(tl.float32)
        # TODO 2: Each real rank component accumulates along all input blocks.
        a_ptrs = a_base + offs_r[:, None] * stride_a_r + offs_in[None, :] * stride_a_in
        a_val = tl.load(a_ptrs, mask=(offs_r[:, None] < R) & (offs_in[None, :] < IN_DIM), other=0).to(tl.float32)
        h_r += tl.sum(x_val[None, :] * a_val, axis=1)
    # TODO 3: Within an output block, each column is summed independently along the low-rank axis.
    b_ptrs = b_base + offs_n[:, None] * stride_b_out + offs_r[None, :] * stride_b_r
    b_val = tl.load(b_ptrs, mask=(offs_n[:, None] < OUT_DIM) & (offs_r[None, :] < R), other=0).to(tl.float32)
    acc = tl.sum(h_r[None, :] * b_val, axis=1)
    # TODO 4: The output tail of the current token is masked separately.
    out_ptrs = out_ptr + pid_m * stride_out_m + offs_n * stride_out_dim
    tl.store(out_ptrs, acc, mask=offs_n < OUT_DIM)


def triton_multi_lora_forward(x, lora_a_pool, lora_b_pool, lora_indices):
    """Compute the FP32 low-rank increment with per-token routing; does not include the base projection or extra scaling."""
    if x.ndim != 2 or lora_a_pool.ndim != 3 or lora_b_pool.ndim != 3:
        raise ValueError("X为二维，A/B池为三维")
    tensors = (x, lora_a_pool, lora_b_pool)
    if any(size == 0 for t in tensors for size in t.shape):
        raise ValueError("全部特征和池维度必须非空")
    m, in_dim = x.shape
    adapters, rank, a_in = lora_a_pool.shape
    b_adapters, out_dim, b_rank = lora_b_pool.shape
    if in_dim != a_in or adapters != b_adapters or rank != b_rank or not 1 <= rank <= 32:
        raise ValueError("输入、秩和池大小须匹配，R为1–32")
    if not x.is_cuda or any(t.device != x.device for t in (*tensors, lora_indices)):
        raise ValueError("全部输入必须位于同一CUDA设备")
    if any(t.dtype != torch.float32 for t in tensors):
        raise TypeError("输入与A/B池使用FP32")
    if any(t.requires_grad for t in tensors):
        raise ValueError("本接口仅支持前向计算")
    if lora_indices.shape != (m,) or lora_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("路由为长度M的int32或int64向量")
    if torch.any((lora_indices < 0) | (lora_indices >= adapters)).item():
        raise ValueError("路由编号超出适配器池")
    indices = lora_indices.contiguous()
    output = torch.empty((m, out_dim), device=x.device, dtype=x.dtype)
    with torch.cuda.device(x.device):
        fused_multi_lora_kernel[(m, triton.cdiv(out_dim, 32))](
            x, output, lora_a_pool, lora_b_pool, indices, in_dim, out_dim, rank,
            *x.stride(), *output.stride(), *lora_a_pool.stride(), *lora_b_pool.stride(),
            BLOCK_IN=64, BLOCK_OUT=32, BLOCK_R=triton.next_power_of_2(rank),
        )
    return output

```

### Analysis

#### TODO 1: Locate the two weight pools separately with the same routing

- The token index indexes the routing vector; A/B use the same adapter index multiplied by their respective pool strides, and the element span of one pool cannot be used to locate the other.
- The mixed-routing and adapter-renumbering tests check the pairing; the host-side safety checks reject negative or out-of-range indices first, so routing cannot be tested by relying on an invalid access.

#### TODO 2: Preserve each input block's contribution to the intermediate vector

- The rank and input indices of A together form the address; the sum along the input axis is added to the existing h. Padded input and rank components are filled with zero.
- A 70-dimensional input takes two rounds, and a non-power-of-2 rank additionally checks the rank mask; a strided A view prevents a contiguous layout from hiding address errors.

#### TODO 3: Project the low-rank intermediate value back into the current output block

- B is addressed by output column and rank; each column is multiplied with h element by element and then summed along the rank, giving the increment of that output column.
- Zero A, zero B, and a row-by-row double-precision reference check the two stages of multiplication separately; the current Program already fuses both stages, but different output blocks still repeat the first stage.

#### TODO 4: Write only the columns owned by the current token

- The output address includes both the token row and the output column stride; the final block is masked by the true output width.
- When input rows and routing are permuted together, the output should be permuted accordingly; the output is not a complete base-model prediction and does not multiply by the LoRA scaling an extra time.

## Related Reading

Continue by studying how the kernel is integrated into the framework, and how to check the output of a complete component after replacing the computation.

- [19 PyTorch Operator Integration](./19_Triton_PyTorch_Op_Integration.md): the differences between the forward interface, gradient connection, and compilation checks.
- [20 Block Integration](./20_Triton_Llama3_Block_Project.md): checking a target kernel replacement under the same weights and inputs.
