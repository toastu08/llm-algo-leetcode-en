# 13. Triton PagedAttention | KV Cache 间接寻址

**Difficulty:** Hard | **Environment:** [NVIDIA GPU required](#runtime-environment) | **Tags:** `Triton`, `PagedAttention`, `KV Cache` | **Audience:** learners who understand attention and tensor indexing

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/03_Triton_Kernels/13_Triton_PagedAttention.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

The first two history K/V blocks of one request sit in physical page 5 and page 1, and another request can read the same page 5. A logically contiguous context no longer occupies contiguous addresses: how do you find each position, and how do you keep the attention result unchanged when the page placement changes?

The page table separates logical order from physical placement: one query follows the logical block number to find the K/V pages, then merges each page's contribution into the same attention state. This section explains that process along logical positions, in-page offsets, and effective length, and shows why results can still stay consistent when pages are not contiguous.

<a id="runtime-environment"></a>

## Runtime Environment

- **GPU exercise:** use the [operator environment](../topic_discussion/operator_optimization/quickstart.md#triton-environment) and run the [problems and tests](#mechanism-practice). Requires an NVIDIA GPU, CUDA PyTorch, and Triton.
- **Performance measurement (optional):** reuse the above environment and run [performance measurement](#performance-measurement).

## Prerequisite Reading

First distinguish logical blocks from physical pages, then review the state that must be preserved when normalizing across blocks.

- [Part02·22 PagedAttention](../02_PyTorch_Algorithms/22_vLLM_PagedAttention.md): how the page table and the cache pool decouple logical order from physical location.
- [11 Chunked Attention Forward](./11_Triton_Flash_Attention.md): when the maximum changes, the historical denominator and the weighted sum are rescaled together.

## Step 1: How a logical position finds its physical KV page

The decoding query Q has shape $(B,H,D)$, with one D-dimensional vector per request and per head. The K/V cache pool has shape $(P,C,H,D)$, where P is the number of physical pages and C is the number of token slots per page; one slot stores the keys and values of all heads at that position. One row of the page table T belongs to one request, the column number represents the logical block, and the table entry is the physical page number.

For logical position t of request b, first split it into the logical block number $\ell=\lfloor t/C\rfloor$ and the in-page offset $r=t\bmod C$, then look up the physical page $p=T_{b,\ell}$. The key read by the current head h is $K_{p,r,h,:}$, and the value uses the same position. Indirect addressing means exactly this: read the table entry first, then use the entry to compute the real data address, instead of accessing the cache pool linearly by t. For example, with C=4 and a request page table of [5,1,7], position 6 belongs to logical block 1 with an in-page offset of 2, so it reads slot 2 of physical page 1, not physical page 6, and not slot 6 of physical page 1. Changing only the physical page placement while updating the page table accordingly should not change the logical context or the output.

![A logical position is first split into block number and offset, then the table lookup finds the physical page](../public/03_Triton_Kernels/13_paged_logical_physical.svg)

## Step 2: How to walk the page table by effective length

Each Program handles one head of one request, keeps Q unchanged, and reads the page table by logical block number. L effective positions need $\lceil L/C\rceil$ entries; the traversal order is decided by the logical block number, not by sorting the physical page numbers. Two blocks that are adjacent in a contiguous cache can be far apart here, and can also be shared read-only by other requests. When loading padded slots, fill them with zero and still set the score to negative infinity so that the weight becomes zero.

With C=4 and L=6, the page table [5,1,7] uses only the first two entries: the four slots of page 5 are valid, only slots 0 and 1 of page 1 are valid, and page 7 is not read at all. The validity condition of the tail page uses the global logical position $t=\ell C+r<L$, instead of only checking $r<C$; the latter always holds and would bring the empty slots of the tail page into the Softmax. Unused columns of the page table may hold the sentinel value -1, because the kernel never reads them; once such a column enters the effective context, illegal physical page numbers must be rejected first. An effective entry pointing to a real cache page is the precondition for safe reads; if the host waits for the check result from the device, it also incurs an extra synchronization cost.

![Six effective positions use only two physical pages, and only two cells of the tail page join normalization](../public/03_Triton_Kernels/13_paged_tail_mask.svg)

## Step 3: Why the same Softmax state must still be merged after a page switch

The output of each head is still $O=\sum_{t<L}\operatorname{softmax}(q\cdot k_t/\sqrt D)v_t$. A page is only a read unit, not an independent normalization range; doing Softmax within each page first and then averaging would assign wrong weights to pages of different length or with different scores. The kernel keeps the historical maximum m, the exponential sum l, and the weighted sum a, computes the new baseline $m'=\max(m,\max s)$ after reading a new page, uses $\alpha=e^{m-m'}$ to correct the old l and the old a at the same time, and then adds the current page's contribution. Only after all pages are processed does it output a/l.

For example, if the old page's maximum score is 0 and the new page's maximum score is $\ln2$, both the old denominator and the old weighted sum must be multiplied by 1/2; missing either correction would change the relative weight of the historical positions and the new positions. Paging changes addressing, not this normalization rule. Here the computation uses FP32 dot products and state for finite FP16/FP32 inputs; the output is rounded back to the query type and compared within a tolerance against a reference result that rebuilds the contiguous context. A read-only shared page allows multiple requests to reference the same K/V segment, but each request still uses its own query and Softmax state. Sharing does not mean these states are merged; appending, releasing, or rewriting a shared page also involves allocation, reference management, and copy-on-write, and these mechanisms have different responsibilities from the read-only table lookup computation.

<a id="mechanism-practice"></a>

## Step 4: Implement table lookup reads and cross-page state merging

Given Q, a read-only KV cache pool, a page table, effective lengths, and page capacity. The input checks and the launcher are provided; complete five kernel computations. The tests rebuild the contiguous context of each request as the reference and change the physical placement to check whether the output stays consistent.

Q and the K/V caches use contiguous FP16/FP32 tensors of the same type on the same device, with matching head count and feature dimension; the head dimension is 1–128, and the page capacity is a power of two from 1 to 64. The page table may be a strided view, and the lengths are made contiguous first; before launch the checks cover the empty context, automatic differentiation requirements, and effective physical page numbers. The cache is read-only, and allocation or reclamation is not implemented.

| TODO / Function | Mechanism to implement | Constraints that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1 · `paged_attention_decoding_kernel` page lookup | the logical block number indexes the current request's page table | the table entry is the physical page number; account for the page table stride | non-contiguous physical pages and a strided page table view |
| TODO 2 · `paged_attention_decoding_kernel` read K/V | combine the physical page, in-page position, head, and feature offsets | use the same layout and read only effective slots | multiple heads, a short head dimension, and physical renumbering |
| TODO 3 · `paged_attention_decoding_kernel` compute scores | feature dot product and logical-position mask | invalid tail-page positions must not enter the denominator | partial pages, a single position, and padding perturbation |
| TODO 4 · `paged_attention_decoding_kernel` update the denominator | merge the maximum and the exponential sum | the historical denominator moves to a common baseline | a new maximum across pages |
| TODO 5 · `paged_attention_decoding_kernel` update the weighted sum | correct the historical a and accumulate the current weighted V | use the same correction factor as the denominator | the contiguous reference and the constant-V invariant |


```python
import math
import statistics
import time
import torch
import triton
import triton.language as tl


def reference_paged_attention(q, k_cache, v_cache, table, lengths, block_size):
    """Rebuild the effective contiguous context from the page table and use direct FP32 attention as the reference."""
    out = torch.empty_like(q)
    for batch, length in enumerate(lengths.tolist()):
        pages = table[batch, :(length + block_size - 1) // block_size].long()
        k = k_cache[pages].reshape(-1, q.shape[1], q.shape[2])[:length].float()
        v = v_cache[pages].reshape(-1, q.shape[1], q.shape[2])[:length].float()
        scores = torch.einsum('hd,thd->ht', q[batch].float(), k) / math.sqrt(q.shape[-1])
        out[batch] = torch.einsum('ht,thd->hd', scores.softmax(-1), v)
    return out

```


```python
@triton.jit
def paged_attention_decoding_kernel(
    out_ptr, q_ptr, k_cache_ptr, v_cache_ptr,
    block_tables_ptr, context_lens_ptr, sm_scale,
    stride_k_block, stride_k_seq, stride_k_head, stride_k_dim,
    stride_bt_batch, stride_bt_block,
    BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    context_len = tl.load(context_lens_ptr + batch_idx)
    num_logical_blocks = tl.cdiv(context_len, BLOCK_SIZE)
    dims = tl.arange(0, BLOCK_D)
    q_offset = (batch_idx * tl.num_programs(1) + head_idx) * HEAD_DIM + dims
    q = tl.load(q_ptr + q_offset, mask=dims < HEAD_DIM, other=0).to(tl.float32)
    m_i = -float('inf')
    l_i = 0.0
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for logical_block_idx in range(num_logical_blocks):
        # TODO 1: The table column is the logical block number; the table entry is the physical page number.
        # bt_offset = ???  # Use batch_idx, logical_block_idx, and the two page table strides.
        # physical_block_idx = ???  # Read the table entry from block_tables_ptr.
        tl.static_assert(False, "TODO 1：补全物理页查表并移除此断言")
        token_offsets = tl.arange(0, BLOCK_SIZE)
        logical_positions = logical_block_idx * BLOCK_SIZE + token_offsets
        valid_tokens = logical_positions < context_len
        load_mask = valid_tokens[:, None] & (dims[None, :] < HEAD_DIM)

        # TODO 2: Contiguous K/V of the same shape use the same element offsets.
        # k_offset = ???  # Combine the element offsets of the physical page, in-page position, head, and feature.
        # k = ???  # Load under load_mask, convert to FP32, and zero invalid positions.
        # v = ???  # V uses the same element offsets and mask.
        tl.static_assert(False, "TODO 2：补全缓存读取并移除此断言")

        # TODO 3: Padded slots must not increase the Softmax denominator.
        # qk = ???  # Dot q with k along the feature axis and multiply by sm_scale.
        # qk = ???  # Set scores outside valid_tokens to negative infinity.
        tl.static_assert(False, "TODO 3：补全分数掩码并移除此断言")

        # TODO 4: First move the historical denominator to the new maximum baseline.
        # m_new = ???  # The maximum of the historical m_i and this page's score maximum.
        # alpha = ???  # Correction factor that moves the historical state to m_new.
        # p = ???  # This page's unnormalized exponential weights.
        # l_new = ???  # The corrected historical l_i plus this page's exponential sum.
        tl.static_assert(False, "TODO 4：补全在线分母并移除此断言")

        # TODO 5: The historical weighted sum uses the same correction factor.
        # acc = ???  # Correct the historical acc, then accumulate p-weighted v along the position axis.
        tl.static_assert(False, "TODO 5：补全加权和并移除此断言")
        m_i = m_new
        l_i = l_new

    tl.store(out_ptr + q_offset, acc / l_i, mask=dims < HEAD_DIM)


def triton_paged_attention_decode(q, k_cache, v_cache, block_tables, context_lens, block_size):
    """Compute paged decoding after checking the read-only page table; the checks include a device-to-host wait."""
    if not isinstance(block_size, int) or isinstance(block_size, bool) or not 1 <= block_size <= 64 or block_size & (block_size - 1):
        raise ValueError("block_size 必须是 1–64 的二次幂整数")
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("q 为 [B,H,D]，K/V 为同形状 [P,C,H,D]")
    if any(size == 0 for tensor in (q, k_cache, v_cache) for size in tensor.shape):
        raise ValueError("查询与缓存维度必须非空")
    batch, heads, dim = q.shape
    pages, capacity, cache_heads, cache_dim = k_cache.shape
    if capacity != block_size or (heads, dim) != (cache_heads, cache_dim) or not 1 <= dim <= 128:
        raise ValueError("页容量、头数和特征维度必须匹配，D 为 1–128")
    tensors = (q, k_cache, v_cache, block_tables, context_lens)
    if not q.is_cuda or any(x.device != q.device for x in tensors):
        raise ValueError("全部输入必须位于同一 CUDA 设备")
    if q.dtype not in (torch.float16, torch.float32) or k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
        raise TypeError("Q/K/V 必须使用相同的 FP16 或 FP32")
    if any(not x.is_contiguous() for x in (q, k_cache, v_cache)):
        raise ValueError("查询与缓存必须连续")
    if any(x.requires_grad for x in (q, k_cache, v_cache)):
        raise ValueError("本接口仅支持前向计算")
    if block_tables.ndim != 2 or block_tables.shape[0] != batch or block_tables.shape[1] < 1:
        raise ValueError("页表必须为非空的 [B,最大逻辑块数]")
    if block_tables.dtype not in (torch.int32, torch.int64) or context_lens.dtype not in (torch.int32, torch.int64):
        raise TypeError("页表与长度必须为 int32 或 int64")
    if context_lens.shape != (batch,):
        raise ValueError("长度向量必须为 [B]")
    if torch.any((context_lens < 1) | (context_lens > block_tables.shape[1] * block_size)).item():
        raise ValueError("有效长度必须为正且不超过页表容量")
    active_counts = (context_lens.to(torch.int64) + block_size - 1) // block_size
    active = torch.arange(block_tables.shape[1], device=q.device)[None, :] < active_counts[:, None]
    if torch.any(active & ((block_tables < 0) | (block_tables >= pages))).item():
        raise ValueError("有效页表项必须指向缓存池中的物理页")
    lengths = context_lens.to(torch.int32).contiguous()
    out = torch.empty_like(q)
    with torch.cuda.device(q.device):
        paged_attention_decoding_kernel[(batch, heads)](
            out, q, k_cache, v_cache, block_tables, lengths, 1.0 / math.sqrt(dim),
            *k_cache.stride(), *block_tables.stride(),
            BLOCK_SIZE=block_size, HEAD_DIM=dim, BLOCK_D=triton.next_power_of_2(dim),
        )
    return out

```

## Correctness Tests


```python
def _check_paged(q, k, v, table, lengths, block_size):
    """Check the values, output attributes, and invariance of the read-only inputs."""
    originals = [x.clone() for x in (q, k, v, table, lengths)]
    actual = triton_paged_attention_decode(q, k, v, table, lengths, block_size)
    expected = reference_paged_attention(q, k, v, table, lengths, block_size)
    tol = 2e-3 if q.dtype == torch.float16 else 2e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    assert actual.shape == q.shape and actual.dtype == q.dtype and actual.device == q.device
    assert actual.is_contiguous() and torch.isfinite(actual).all()
    for x, original in zip((q, k, v, table, lengths), originals):
        torch.testing.assert_close(x, original, atol=0, rtol=0, equal_nan=True)
    return actual


def test_paged_attention():
    """Check the page table, shared pages, tail-page masking, head-dimension padding, and physical renumbering."""
    if not torch.cuda.is_available():
        print("SKIPPED: PagedAttention 数值测试需要 NVIDIA GPU。")
        return
    torch.manual_seed(42)
    count = 0
    for dtype in (torch.float16, torch.float32):
        for block_size, dim in [(1, 1), (2, 7), (4, 16), (16, 48), (32, 64), (64, 128)]:
            q = torch.randn(2, 3, dim, device="cuda", dtype=dtype)
            k = torch.randn(9, block_size, 3, dim, device="cuda", dtype=dtype)
            v = torch.randn_like(k)
            table = torch.tensor([[5, 1, 7], [5, 6, 2]], device="cuda", dtype=torch.int64)
            lengths = torch.tensor([max(1, block_size - 1), 2 * block_size + 1], device="cuda", dtype=torch.int32)
            table[0, 1:] = -1
            _check_paged(q, k, v, table, lengths, block_size); count += 1
        # Both the page table and the lengths use strided views; the cache keeps a contiguous layout.
        q = torch.randn(2, 3, 7, device="cuda", dtype=dtype)
        k = torch.randn(9, 4, 3, 7, device="cuda", dtype=dtype); v = torch.randn_like(k)
        raw_table = torch.full((2, 6), -1, device="cuda", dtype=torch.int32)
        table = raw_table[:, ::2]; table[:] = torch.tensor([[5, 1, -1], [5, 6, 2]], device="cuda")
        lengths = torch.tensor([6, 0, 9, 0], device="cuda", dtype=torch.int64)[::2]
        original = _check_paged(q, k, v, table, lengths, 4); count += 1
        # Corrupt only the invalid slots of the tail page; the shared first page keeps its original values.
        k[1, 2:] = float('nan'); v[1, 2:] = float('nan')
        k[2, 1:] = float('nan'); v[2, 1:] = float('nan')
        changed = _check_paged(q, k, v, table, lengths, 4); count += 1
        torch.testing.assert_close(original, changed, atol=0, rtol=0)
        permutation = torch.randperm(9, device="cuda")
        inverse = torch.argsort(permutation)
        moved_table = torch.where(table >= 0, inverse[table.clamp_min(0).long()], -1)
        moved = _check_paged(q, k[permutation], v[permutation], moved_table, lengths, 4); count += 1
        torch.testing.assert_close(original, moved, atol=0, rtol=0)
        # The new page scores higher, so the old denominator and the old weighted sum must be rescaled in step.
        q = torch.ones(1, 1, 7, device="cuda", dtype=dtype)
        k = torch.full((3, 4, 1, 7), -1, device="cuda", dtype=dtype); k[1] = 1
        v = torch.full_like(k, 2); v[1] = 4
        table = torch.tensor([[2, 1]], device="cuda", dtype=torch.int32)
        lengths = torch.tensor([6], device="cuda", dtype=torch.int32)
        _check_paged(q, k, v, table, lengths, 4); count += 1
        # The weighted average of a constant V is still that constant, regardless of the key scores.
        v.fill_(3)
        actual = _check_paged(q, k, v, table, lengths, 4); count += 1
        torch.testing.assert_close(actual, torch.full_like(q, 3), atol=2e-3, rtol=2e-3)
    print(f"PASSED: PagedAttention {count} 组数值、布局与机制不变量核对。")


def test_paged_input_contract():
    """Confirm that an invalid page table is rejected before the GPU reads the cache."""
    if not torch.cuda.is_available():
        print("SKIPPED: PagedAttention 输入约束测试需要 NVIDIA GPU。")
        return
    q = torch.zeros(2, 3, 7, device="cuda")
    k = torch.zeros(9, 4, 3, 7, device="cuda"); v = torch.zeros_like(k)
    table = torch.tensor([[5, 1, -1], [5, 6, 2]], device="cuda", dtype=torch.int32)
    lengths = torch.tensor([6, 9], device="cuda", dtype=torch.int32)
    good = (q, k, v, table, lengths, 4)
    bad = []
    for index in range(5):
        args = list(good); args[index] = args[index].cpu(); bad.append(tuple(args))
    for size in (0, 3, 128, True, 4.0):bad.append((*good[:5], size))
    replacements = [(0, q[0]), (1, k[0]), (2, v[..., :6]), (0, q[:0]),
                    (0, q[:, :0]), (0, q.double()), (1, k.half()), (3, table.float()),
                    (4, lengths.float()), (3, table[:1]), (3, table[:, :0]),
                    (4, lengths[:1]), (4, torch.tensor([0, 9], device="cuda")),
                    (4, torch.tensor([6, 13], device="cuda")),
                    (0, q.clone().requires_grad_()), (1, k.clone().requires_grad_()),
                    (2, v.clone().requires_grad_())]
    for index, value in replacements:
        args = list(good);args[index] = value;bad.append(tuple(args))
    for value in (-1, 9):
        invalid = table.clone();invalid[0, 0] = value
        bad.append((q, k, v, invalid, lengths, 4))
    for index in (0, 1, 2):
        args = list(good); source = args[index]
        args[index] = torch.zeros(*source.shape[:-1], source.shape[-1] * 2, device="cuda")[..., ::2]
        bad.append(tuple(args))
    wide_q = torch.zeros(2, 3, 129, device="cuda")
    wide_k = torch.zeros(9, 4, 3, 129, device="cuda")
    bad.append((wide_q, wide_k, wide_k, table, lengths, 4))
    for index, args in enumerate(bad):
        try:
            triton_paged_attention_decode(*args)
        except (ValueError, TypeError):
            continue
        raise AssertionError(f"分页非法输入 {index} 未被拒绝")
    print(f"PASSED: PagedAttention {len(bad)} 组输入约束核对。")


test_paged_attention()
test_paged_input_contract()

```

## Reference Code and Analysis
### Code

```python
@triton.jit
def paged_attention_decoding_kernel(
    out_ptr, q_ptr, k_cache_ptr, v_cache_ptr,
    block_tables_ptr, context_lens_ptr, sm_scale,
    stride_k_block, stride_k_seq, stride_k_head, stride_k_dim,
    stride_bt_batch, stride_bt_block,
    BLOCK_SIZE: tl.constexpr, HEAD_DIM: tl.constexpr, BLOCK_D: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    context_len = tl.load(context_lens_ptr + batch_idx)
    num_logical_blocks = tl.cdiv(context_len, BLOCK_SIZE)
    dims = tl.arange(0, BLOCK_D)
    q_offset = (batch_idx * tl.num_programs(1) + head_idx) * HEAD_DIM + dims
    q = tl.load(q_ptr + q_offset, mask=dims < HEAD_DIM, other=0).to(tl.float32)
    m_i = -float('inf')
    l_i = 0.0
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for logical_block_idx in range(num_logical_blocks):
        # TODO 1: The table column is the logical block number; the table entry is the physical page number.
        bt_offset = batch_idx * stride_bt_batch + logical_block_idx * stride_bt_block
        physical_block_idx = tl.load(block_tables_ptr + bt_offset)
        token_offsets = tl.arange(0, BLOCK_SIZE)
        logical_positions = logical_block_idx * BLOCK_SIZE + token_offsets
        valid_tokens = logical_positions < context_len
        load_mask = valid_tokens[:, None] & (dims[None, :] < HEAD_DIM)

        # TODO 2: Contiguous K/V of the same shape use the same element offsets.
        k_offset = physical_block_idx * stride_k_block + token_offsets[:, None] * stride_k_seq + head_idx * stride_k_head + dims[None, :] * stride_k_dim
        k = tl.load(k_cache_ptr + k_offset, mask=load_mask, other=0).to(tl.float32)
        v = tl.load(v_cache_ptr + k_offset, mask=load_mask, other=0).to(tl.float32)

        # TODO 3: Padded slots must not increase the Softmax denominator.
        qk = tl.sum(q[None, :] * k, axis=1) * sm_scale
        qk = tl.where(valid_tokens, qk, -float('inf'))

        # TODO 4: First move the historical denominator to the new maximum baseline.
        m_new = tl.maximum(m_i, tl.max(qk, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new)
        l_new = l_i * alpha + tl.sum(p, axis=0)

        # TODO 5: The historical weighted sum uses the same correction factor.
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new
        l_i = l_new

    tl.store(out_ptr + q_offset, acc / l_i, mask=dims < HEAD_DIM)


def triton_paged_attention_decode(q, k_cache, v_cache, block_tables, context_lens, block_size):
    """Compute paged decoding after checking the read-only page table; the checks include a device-to-host wait."""
    if not isinstance(block_size, int) or isinstance(block_size, bool) or not 1 <= block_size <= 64 or block_size & (block_size - 1):
        raise ValueError("block_size 必须是 1–64 的二次幂整数")
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("q 为 [B,H,D]，K/V 为同形状 [P,C,H,D]")
    if any(size == 0 for tensor in (q, k_cache, v_cache) for size in tensor.shape):
        raise ValueError("查询与缓存维度必须非空")
    batch, heads, dim = q.shape
    pages, capacity, cache_heads, cache_dim = k_cache.shape
    if capacity != block_size or (heads, dim) != (cache_heads, cache_dim) or not 1 <= dim <= 128:
        raise ValueError("页容量、头数和特征维度必须匹配，D 为 1–128")
    tensors = (q, k_cache, v_cache, block_tables, context_lens)
    if not q.is_cuda or any(x.device != q.device for x in tensors):
        raise ValueError("全部输入必须位于同一 CUDA 设备")
    if q.dtype not in (torch.float16, torch.float32) or k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
        raise TypeError("Q/K/V 必须使用相同的 FP16 或 FP32")
    if any(not x.is_contiguous() for x in (q, k_cache, v_cache)):
        raise ValueError("查询与缓存必须连续")
    if any(x.requires_grad for x in (q, k_cache, v_cache)):
        raise ValueError("本接口仅支持前向计算")
    if block_tables.ndim != 2 or block_tables.shape[0] != batch or block_tables.shape[1] < 1:
        raise ValueError("页表必须为非空的 [B,最大逻辑块数]")
    if block_tables.dtype not in (torch.int32, torch.int64) or context_lens.dtype not in (torch.int32, torch.int64):
        raise TypeError("页表与长度必须为 int32 或 int64")
    if context_lens.shape != (batch,):
        raise ValueError("长度向量必须为 [B]")
    if torch.any((context_lens < 1) | (context_lens > block_tables.shape[1] * block_size)).item():
        raise ValueError("有效长度必须为正且不超过页表容量")
    active_counts = (context_lens.to(torch.int64) + block_size - 1) // block_size
    active = torch.arange(block_tables.shape[1], device=q.device)[None, :] < active_counts[:, None]
    if torch.any(active & ((block_tables < 0) | (block_tables >= pages))).item():
        raise ValueError("有效页表项必须指向缓存池中的物理页")
    lengths = context_lens.to(torch.int32).contiguous()
    out = torch.empty_like(q)
    with torch.cuda.device(q.device):
        paged_attention_decoding_kernel[(batch, heads)](
            out, q, k_cache, v_cache, block_tables, lengths, 1.0 / math.sqrt(dim),
            *k_cache.stride(), *block_tables.stride(),
            BLOCK_SIZE=block_size, HEAD_DIM=dim, BLOCK_D=triton.next_power_of_2(dim),
        )
    return out

```

### Analysis

#### TODO 1: The logical block number is only used for the table lookup

- The page table offset consists of the request-row stride and the logical-block column stride, and the entry read is the cache pool page number. The strided page table test keeps a contiguous layout from accidentally hiding an addressing error.
- Read only the entries that the current effective length needs. The unused -1 sentinel does not represent an accessible page; a negative or out-of-range page number in an effective column must be rejected before launch.

#### TODO 2: Combine element addresses within the physical page

- The page number locates the cache block, and the in-page position, head number, and feature number are then each multiplied by their own stride; the Q head number corresponds one-to-one with the cache head.
- Only when K/V are contiguous and have the same shape and type can the same set of element offsets be reused. The position and feature masks are set together at load time, and the intermediate computation is converted to FP32.

#### TODO 3: The tail page must not contribute padded probability

- Summing over the feature dimension gives the dot-product score of each logical position, and the scaling uses the real head dimension, not the padded width.
- The mask condition is that the logical position is less than the effective length, not that the in-page position is less than the page capacity. Zero-padding only the cache still leaves a nonzero exponential weight for invalid positions.

#### TODO 4: Keep a common maximum baseline across pages

- The new maximum considers the history and the current page at the same time; `alpha` moves the historical denominator to this baseline, and `p` is the exponential weight of the current page under the new baseline.
- Each page cannot be normalized independently and then averaged. The test in which a later page has a larger score checks whether the historical sum is corrected correctly.

#### TODO 5: Correct the historical weighted sum the same way

- The historical `acc` and the historical denominator are multiplied by the same `alpha`, and then the current page's weighted V is added; after the loop everything is divided by the final denominator once.
- Rearranging the physical pages and updating the page table in step leaves the logical data unchanged, so the output should also be unchanged; read-only shared pages must not merge the states of different requests.

<a id="performance-measurement"></a>

## Performance Measurement (optional)

Measure the complete safe interface, including the input checks, the effective page table verification, allocation, and the kernel call; the device-to-host wait in the page table check is also counted. Input preparation, the reference result, and the first compilation are left outside the timing. This short-context measurement has no comparison backend, so it is not used to compute a speedup or to infer serving throughput.


```python
def benchmark_paged_attention():
    """Measure the complete paged interface with synchronized windows and keep the per-round samples."""
    if not torch.cuda.is_available():
        print("SKIPPED: PagedAttention benchmark 需要 NVIDIA GPU。")
        return {"status": "skipped"}
    torch.manual_seed(42)
    batch, heads, dim, capacity, length = 4, 4, 64, 16, 128
    pages_per_request = length // capacity
    q = torch.randn(batch, heads, dim, device="cuda", dtype=torch.float16)
    k = torch.randn(batch * pages_per_request, capacity, heads, dim, device="cuda", dtype=q.dtype)
    v = torch.randn_like(k)
    lengths = torch.full((batch,), length, device="cuda", dtype=torch.int32)
    table = torch.randperm(k.shape[0], device="cuda").to(torch.int32).reshape(batch, pages_per_request)
    call = lambda: triton_paged_attention_decode(q, k, v, table, lengths, capacity)
    actual = call()
    expected = reference_paged_attention(q, k, v, table, lengths, capacity)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
    warmup, iterations, repeats = 3, 20, 5
    for _ in range(warmup):call()
    samples = []
    for repeat in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(iterations):call()
        torch.cuda.synchronize()
        samples.append({"repeat": repeat + 1, "completion_ms": (time.perf_counter() - start) * 1000 / iterations})
    result = {"status": "measured", "scope": "validated_python_interface", "device": torch.cuda.get_device_name(),
              "torch": torch.__version__, "triton": triton.__version__, "dtype": str(q.dtype),
              "batch": batch, "heads": heads, "head_dim": dim, "block_size": capacity, "context_len": length,
              "warmup": warmup, "iterations": iterations, "repeats": repeats,
              "timing": "host wall-clock with device synchronization at window boundaries; validation and allocation included",
              "median_ms": statistics.median(row["completion_ms"] for row in samples), "samples": samples}
    print(result)
    return result


benchmark_paged_attention()

```

## Related Reading

Continue from cache reads to compare how query heads share key/value heads, and how cache precision affects attention results.

- [12 Variable-Length GQA](./12_Triton_Variable_Length_GQA.md): the mapping from query heads to shared key/value heads in a contiguous cache.
- [16 KV Cache Quantized Decode](./16_Triton_KV_Cache_Quantized_Decode.md): dequantization and numerical error after the cache read.
