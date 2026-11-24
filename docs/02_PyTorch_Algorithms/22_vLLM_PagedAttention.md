# 22. vLLM PagedAttention | vLLM 分页注意力
**Difficulty:** Hard | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `inference optimization`, `KV Cache`, `PagedAttention` | **Audience:** learners who understand attention and KV Cache

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/22_vLLM_PagedAttention.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

In an online inference service, requests do not start and finish neatly together: some prompts are short, some contexts are long, some have finished generating, and some are still decoding token by token. If each request still reserves a whole block of KV Cache according to the maximum length, the unused reserved capacity will limit the number of requests that can be held at the same time.

PagedAttention places the key-value cache (KV Cache) into fixed-size physical blocks and uses a block table to record the mapping from request positions to physical storage. After understanding on-demand allocation, cross-block growth, and release, you can compute the tail-block remainder and judge where the space benefit comes from.

**Keywords:** `PagedAttention`, `KV cache`, `block table`

---

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Use [BASE-CPU](../guide.md#base-cpu) to run the problems and tests on this page.

## Prerequisite Reading

First understand how the capacity of the KV Cache changes as the sequence length grows, and how MHA/GQA determines the K/V state stored per token; then observe how paged Blocks manage these states.
- [Part 01 · 11. KV Cache and Memory Growth](../01_Hardware_Math_and_Systems/11_KV_Cache_and_Memory_Growth.md)
- [Part 02 · 04. MHA / GQA](./04_Attention_MHA_GQA.md)

---

## Step 1: How PagedAttention organizes logical and physical KV Cache
Online requests do not have the same length or finish time. If every request reserves a contiguous KV Cache according to the maximum length, unused tails and hard-to-reuse free space appear at the same time. The inputs of PagedAttention are the request tokens and the cache budget; the processing approach is to allocate fixed-size physical Blocks on demand and use a Block Table to record the mapping from logical positions to physical Blocks; the output is a cache layout that can keep growing and can be reclaimed.
The block here is a storage unit that holds the K/V of several tokens; it is not a Transformer model block, nor a CUDA thread block. Logical positions within a page are contiguous, while physical block numbers may be non-contiguous.

| Management approach | How KV Cache is allocated | Main problem or benefit |
|---|---|---|
| Contiguous reservation | Allocate contiguous space once according to `max_len` | Tail waste and holes appear when the length is unknown |
| Virtual memory analogy | Access physical storage using logical positions | Logical addresses and physical addresses can be separated |
| Fixed Block | Each Block holds a fixed number of tokens, for example 16 | Uniform allocation granularity, convenient for reclamation and reuse |
| Paged management | Allocate fixed-size physical Blocks on demand | Physical blocks may be non-contiguous, and space is easier to reuse |
| Block Table | Record the mapping from logical Blocks to physical Blocks | The cache can still be accessed in logical token order during computation |

![PagedAttention KV Cache management overview](../public/02_PyTorch_Algorithms/22_paged_attention_overview.svg)

## Step 2: How the effective cache length triggers block allocation

Prefill processes the prompt and establishes the initial cache; decode processes a new position and appends its K/V. Suppose each block holds four tokens: six effective positions occupy two blocks, processing the seventh and eighth positions still uses the tail block, and only processing the ninth position requires a third block. Sampling a new token is not the same as its K/V having already been written; the two are offset by one processing step in the generation loop.

The block table is responsible for the mapping from logical positions to physical storage, and the allocator is responsible for obtaining and returning physical blocks. If one growth attempt fails due to insufficient capacity, the request length and the block table should remain as they were; updating only one of them is not allowed.

| Stage | Input | State change | Boundary to check |
| --- | --- | --- | --- |
| Prefill | Already processed prompt length | Round up according to the block size and allocate | Insufficient resources leave no partial allocation |
| Decode append | Newly processed position | Request a new block after the tail block is full | Failure does not increase the effective length |
| Release | A request that is no longer used | Clear the mapping and return the exclusive blocks | Repeated release should raise an error |
| Reallocation | A new request | Use free physical blocks in the pool | Physical numbers are not required to be contiguous |

## Step 3: How the Block Table maps logical access to physical cache

A paged cache needs to correspond the logical token order to non-contiguous physical space. The physical Block pool stores the cache, the mapping table stores the relation from logical positions to physical positions, and the allocator obtains and releases physical Blocks on demand; for example, if the block size is four and the effective length is six, even if the block table is `[7,2]`, the first four positions also come from physical block 7 and the last two positions come from physical block 2; they must not be sorted by physical number. This describes blocks exclusively owned by each request; sharing across requests also requires adding reference management.

| Data structure | Role | Invariant to maintain |
|---|---|---|
| Physical Block pool | Store physical KV Blocks | One physical index corresponds to one Block in the pool |
| Logical—physical mapping table | Record the mapping from logical Blocks to physical Blocks | No invalid or duplicate indices appear in the exclusive allocation of this page |
| Free Block set | Manage physical Blocks not yet allocated | An allocated Block should not also appear in it |
| Logical sequence length | Determine the tail block and the Decode growth boundary | Consistent with the current number of logical tokens |

![PagedAttention block table diagram](../public/02_PyTorch_Algorithms/22_paged_attention_blocks.svg)

## Step 4: Implement and verify the paged cache manager

This problem uses CPU tensors to simulate a fixed block pool; the theoretical capacity function includes the full K/V dimensions, while the storage pool keeps only two-dimensional teaching data used to check position order. You need to complete Prefill allocation, Decode cross-block growth, and logical cache restoration according to capacity, boundaries, and logical order; the release skeleton is already provided, and the tests check whether the state stays consistent.

| TODO / Function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|---|---|---|---|
| TODO 1<br>`estimate_kv_cache_bytes` | Compute the capacity of a single token, a single Block, and the total | Account for both K/V, the number of layers, KV Heads, and the data type at the same time | Capacity ledger test |
| TODO 2<br>`allocate_for_prefill` | Round up and select the physical blocks to commit | OOM and repeated allocation do not change the request or the free pool | Prefill and atomic OOM tests |
| TODO 3<br>`allocate_for_decode` | Identify whether the appended token crosses a Block boundary | Allocate only when crossing the boundary; on failure the length and block table stay unchanged | Decode boundary and rollback tests |
| TODO 4<br>`get_physical_cache` | Restore the cache order according to the logical mapping table | Do not sort by physical index, and truncate the tail block | Non-contiguous physical block restoration test |



```python
import torch
from typing import Dict, List, Tuple
```


```python
def estimate_kv_cache_bytes(num_blocks: int, block_size: int, num_layers: int, num_kv_heads: int, head_dim: int, dtype_bytes: int = 2) -> Dict[str, int]:
    """Estimate the theoretical KV Cache capacity; this does not represent the actual peak of the vLLM allocator."""
    values = (num_blocks, block_size, num_layers, num_kv_heads, head_dim, dtype_bytes)
    if any(value <= 0 for value in values):
        raise ValueError('所有容量维度和 dtype_bytes 都必须为正数')
    # TODO 1 (capacity ledger): compute the theoretical capacity of a single token, a single Block, and the whole pool in sequence.
    # kv_bytes_per_token = ???
    # kv_bytes_per_block = ???
    # total_cache_bytes = ???
    raise NotImplementedError('TODO 1：请完成 KV Cache 容量账本')
    layout_shape = [num_layers, 2, num_kv_heads, block_size, head_dim]
    return {'kv_bytes_per_token': kv_bytes_per_token, 'kv_bytes_per_block': kv_bytes_per_block, 'total_cache_bytes': total_cache_bytes, 'layout_shape': layout_shape}


class Request:
    """Record the logical sequence length and the mapping from logical Blocks to physical Blocks.

    `block_table[i]` is the physical index corresponding to the i-th logical Block; physical indices are not required to be contiguous."""

    def __init__(self, request_id: int, prompt_len: int):
        if request_id < 0 or prompt_len <= 0:
            raise ValueError('request_id 必须非负，prompt_len 必须为正数')
        self.request_id = request_id
        self.seq_len = prompt_len
        # Record the physical Block indices occupied by this request
        self.block_table: List[int] = []

class KVCacheManager:
    """Simulate KV Cache allocation, growth, release, and restoration with a free-block list.

    The physical pool here only stores teaching tensors and is not equivalent to the real KV Cache layout of vLLM."""
    def __init__(self, num_blocks: int, block_size: int, head_dim: int):
        if num_blocks <= 0 or block_size <= 0 or head_dim <= 0:
            raise ValueError('num_blocks、block_size 和 head_dim 必须为正数')
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.head_dim = head_dim
        
        # Simulate pre-allocating a large memory pool (vLLM allocates several GB on the GPU)
        # Shape: [num_blocks, block_size, head_dim]
        self.physical_kv_cache = torch.zeros(num_blocks, block_size, head_dim)
        
        # Track which physical blocks are occupied
        self.free_blocks: List[int] = list(range(num_blocks))
    def allocate_for_prefill(self, req: Request):
        """
        When a request first arrives (Prefill stage), allocate all Blocks required for its Prompt length
        """
        if req.block_table:
            raise ValueError('请求已经完成 Prefill，不能重复分配')
        # TODO 2 (Prefill allocation): first compute the target number of blocks, then select the physical blocks to commit.
        # needed_blocks = ???
        # allocated_blocks = ???
        raise NotImplementedError('TODO 2：请完成 Prefill 原子分配')
        if len(self.free_blocks) < needed_blocks:
            raise RuntimeError('OOM')
        del self.free_blocks[:needed_blocks]
        req.block_table.extend(allocated_blocks)

    def allocate_for_decode(self, req: Request):
        """
        During autoregressive generation (Decode stage), check the sequence length.
        If the current last Block is full, allocate 1 new Block on demand.
        """
        # TODO 3 (Decode growth): compute the length after appending, and determine whether a new Block is entered.
        # new_seq_len = ???
        # is_new_block_needed = ???
        raise NotImplementedError('TODO 3：请判断 Decode 是否跨越 Block 边界')
        if is_new_block_needed:
            if not self.free_blocks:
                raise RuntimeError('OOM')
            req.block_table.append(self.free_blocks.pop(0))
        req.seq_len = new_seq_len

    def allocation_report(self, req: Request) -> Dict[str, float]:
        """Report logical tokens, allocated tokens, tail-block waste, and utilization."""
        allocated_tokens = len(req.block_table) * self.block_size
        unused_tail_tokens = allocated_tokens - req.seq_len
        utilization = req.seq_len / allocated_tokens if allocated_tokens else 0.0
        return {'logical_tokens': req.seq_len, 'allocated_tokens': allocated_tokens, 'unused_tail_tokens': unused_tail_tokens, 'utilization': utilization}

    def release_request(self, req: Request):
        """Release the physical blocks occupied by the request and clear its block table."""
        released_block_ids = list(req.block_table)
        if not released_block_ids:
            raise ValueError('请求没有可释放的物理块，可能已经释放')
        if len(set(released_block_ids)) != len(released_block_ids):
            raise ValueError('block_table 不能包含重复物理块')
        if any(block_id < 0 or block_id >= self.num_blocks for block_id in released_block_ids):
            raise ValueError('请求包含越界物理块')
        if any(block_id in self.free_blocks for block_id in released_block_ids):
            raise ValueError('请求包含已释放的物理块')
        self.free_blocks.extend(released_block_ids)
        self.free_blocks.sort()
        req.block_table.clear()

    def get_physical_cache(self, req: Request) -> torch.Tensor:
        """Restore a logically contiguous KV Cache according to the block table."""
        if not req.block_table:
            raise ValueError('请求没有可读取的物理块')
        if any(block_id < 0 or block_id >= self.num_blocks for block_id in req.block_table):
            raise ValueError('block_table 包含越界物理块')
        # TODO 4 (logical restoration): read in Block Table order and concatenate along the token dimension.
        # blocks = ???
        # cat_blocks = ???
        raise NotImplementedError('TODO 4：请恢复逻辑连续的 KV Cache')
        return cat_blocks[:req.seq_len]


```

## Test

Run the test cells below to confirm that all three links—prefill, decode, and cache assembly—are correct.

```python
# Mechanism tests: capacity, cross-block growth, logical mapping, atomic failure, and release.
def test_request_and_ledger_contract():
    """Verify the request input contract and the KV Cache capacity ledger."""
    for bad_request in ((-1, 2), (1, 0)):
        try:
            Request(request_id=bad_request[0], prompt_len=bad_request[1])
        except ValueError:
            continue
        raise AssertionError('非法请求参数应被拒绝')
    ledger = estimate_kv_cache_bytes(4, 4, 2, 8, 16, 2)
    assert ledger['kv_bytes_per_token'] == 1024
    assert ledger['total_cache_bytes'] == 16384

def test_prefill_and_decode_growth():
    """Verify Prefill allocation and Decode growth across Block boundaries."""
    manager = KVCacheManager(num_blocks=4, block_size=4, head_dim=8)
    req = Request(request_id=1, prompt_len=4)
    manager.allocate_for_prefill(req)
    assert len(req.block_table) == 1
    manager.allocate_for_decode(req)
    assert req.seq_len == 5 and len(req.block_table) == 2

def test_logical_cache_reconstruction():
    """Verify that non-contiguous physical blocks are restored in logical Block order."""
    manager = KVCacheManager(num_blocks=4, block_size=2, head_dim=2)
    req = Request(request_id=2, prompt_len=3)
    req.block_table = [3, 1]
    manager.physical_kv_cache[3].fill_(3.0)
    manager.physical_kv_cache[1].fill_(1.0)
    cache = manager.get_physical_cache(req)
    assert cache.shape == (3, 2)
    assert torch.all(cache[:2] == 3.0) and torch.all(cache[2:] == 1.0)

def test_oom_is_atomic():
    """Verify that a Prefill OOM does not leave a partially allocated state."""
    manager = KVCacheManager(num_blocks=1, block_size=4, head_dim=8)
    req = Request(request_id=3, prompt_len=5)
    free_before = list(manager.free_blocks)
    try:
        manager.allocate_for_prefill(req)
    except RuntimeError as error:
        assert 'OOM' in str(error)
    else:
        raise AssertionError('资源不足时应抛出 OOM')
    assert req.block_table == [] and manager.free_blocks == free_before

def test_release_and_reuse():
    """Verify the tail-block ledger, release, and physical Block reuse."""
    manager = KVCacheManager(num_blocks=3, block_size=4, head_dim=8)
    req = Request(request_id=4, prompt_len=5)
    manager.allocate_for_prefill(req)
    report = manager.allocation_report(req)
    assert report['unused_tail_tokens'] == 3
    manager.release_request(req)
    assert req.block_table == [] and manager.free_blocks == [0, 1, 2]

def test_single_token_blocks_and_decode_rollback():
    """A block size of one grows at every position; OOM does not change the length or the mapping."""
    manager = KVCacheManager(num_blocks=2, block_size=1, head_dim=2)
    req = Request(request_id=6, prompt_len=1)
    manager.allocate_for_prefill(req)
    manager.allocate_for_decode(req)
    assert req.seq_len == 2 and len(req.block_table) == 2
    before = (req.seq_len, list(req.block_table), list(manager.free_blocks))
    try:
        manager.allocate_for_decode(req)
    except RuntimeError:
        pass
    else:
        raise AssertionError("跨块扩容应报告 OOM")
    assert (req.seq_len, req.block_table, manager.free_blocks) == before


def test_paged_attention_manager():
    """Run the capacity, growth, mapping, OOM, and release tests of the paged cache together."""
    test_request_and_ledger_contract()
    test_prefill_and_decode_growth()
    test_logical_cache_reconstruction()
    test_oom_is_atomic()
    test_release_and_reuse()
    test_single_token_blocks_and_decode_rollback()
    print('✅ PagedAttention 机制测试通过：账本、扩容、映射、OOM 和回收均通过。')


test_paged_attention_manager()

```

---

🛑 **STOP HERE**

First complete the problem and run the tests, then expand the reference code.

<br><br><br><br><br><br><br><br><br><br>
## Reference Code and Explanation

### Code

```python
class Request:
    """Record the logical sequence length and the mapping from logical Blocks to physical Blocks.

    `block_table[i]` is the physical index corresponding to the i-th logical Block; physical indices are not required to be contiguous."""

    def __init__(self, request_id: int, prompt_len: int):
        if request_id < 0 or prompt_len <= 0:
            raise ValueError('request_id 必须非负，prompt_len 必须为正数')
        self.request_id = request_id
        self.seq_len = prompt_len
        self.block_table: List[int] = []

def estimate_kv_cache_bytes(num_blocks: int, block_size: int, num_layers: int, num_kv_heads: int, head_dim: int, dtype_bytes: int = 2) -> Dict[str, int]:
    """Estimate the theoretical KV Cache capacity; this does not represent the actual peak of the vLLM allocator."""
    values = (num_blocks, block_size, num_layers, num_kv_heads, head_dim, dtype_bytes)
    if any(value <= 0 for value in values):
        raise ValueError('所有容量维度和 dtype_bytes 都必须为正数')
    kv_bytes_per_token = 2 * num_layers * num_kv_heads * head_dim * dtype_bytes
    kv_bytes_per_block = block_size * kv_bytes_per_token
    total_cache_bytes = num_blocks * kv_bytes_per_block
    layout_shape = [num_layers, 2, num_kv_heads, block_size, head_dim]
    return {'kv_bytes_per_token': kv_bytes_per_token, 'kv_bytes_per_block': kv_bytes_per_block, 'total_cache_bytes': total_cache_bytes, 'layout_shape': layout_shape}


class KVCacheManager:
    """Simulate KV Cache allocation, growth, release, and restoration with a free-block list.

    The physical pool here only stores teaching tensors and is not equivalent to the real KV Cache layout of vLLM."""
    def __init__(self, num_blocks: int, block_size: int, head_dim: int):
        if num_blocks <= 0 or block_size <= 0 or head_dim <= 0:
            raise ValueError('num_blocks、block_size 和 head_dim 必须为正数')
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.head_dim = head_dim
        
        # Given implementation: simulate pre-allocating a large memory pool
        self.physical_kv_cache = torch.zeros(num_blocks, block_size, head_dim)
        
        # Track which physical blocks are occupied
        self.free_blocks: List[int] = list(range(num_blocks))
    def allocate_for_prefill(self, req: Request):
        """
        When a request first arrives (Prefill stage), allocate all Blocks required for its Prompt length
        """
        if req.block_table:
            raise ValueError('请求已经完成 Prefill，不能重复分配')
        # TODO 2 (Prefill allocation): first compute the target number of blocks, then select the physical blocks to commit.
        needed_blocks = (req.seq_len + self.block_size - 1) // self.block_size
        
        if len(self.free_blocks) < needed_blocks:
            raise RuntimeError("OOM")
        
        allocated_blocks = self.free_blocks[:needed_blocks]
        del self.free_blocks[:needed_blocks]
        req.block_table.extend(allocated_blocks)

    def allocate_for_decode(self, req: Request):
        """
        During autoregressive generation (Decode stage), check the sequence length.
        If the current last Block is full, allocate 1 new Block on demand.
        """
        if not req.block_table:
            raise ValueError("Decode 追加前必须先分配请求块")
        new_seq_len = req.seq_len + 1
        
        # TODO 3 (Decode growth): compute the length after appending, and determine whether a new Block is entered.
        is_new_block_needed = (new_seq_len + self.block_size - 1) // self.block_size > len(req.block_table)
        
        if is_new_block_needed:
            if not self.free_blocks:
                raise RuntimeError("OOM")
            block_id = self.free_blocks.pop(0)
            req.block_table.append(block_id)
        req.seq_len = new_seq_len

    def allocation_report(self, req: Request) -> Dict[str, float]:
        """Report the effective length, number of allocated positions, tail-block remainder, and utilization."""
        allocated_tokens = len(req.block_table) * self.block_size
        unused_tail_tokens = allocated_tokens - req.seq_len
        utilization = req.seq_len / allocated_tokens if allocated_tokens else 0.0
        return {'logical_tokens': req.seq_len, 'allocated_tokens': allocated_tokens, 'unused_tail_tokens': unused_tail_tokens, 'utilization': utilization}

    def release_request(self, req: Request):
        """Return the blocks exclusive to the request; reject invalid indices and repeated release."""
        released_block_ids = list(req.block_table)
        if not released_block_ids:
            raise ValueError('请求没有可释放的物理块，可能已经释放')
        if len(set(released_block_ids)) != len(released_block_ids):
            raise ValueError('block_table 不能包含重复物理块')
        if any(block_id < 0 or block_id >= self.num_blocks for block_id in released_block_ids):
            raise ValueError('请求包含越界物理块')
        if any(block_id in self.free_blocks for block_id in released_block_ids):
            raise ValueError('请求包含已释放的物理块')
        self.free_blocks.extend(released_block_ids)
        self.free_blocks.sort()
        req.block_table.clear()

    def get_physical_cache(self, req: Request) -> torch.Tensor:
        """Restore a logically contiguous KV Cache according to the block table."""
        # TODO 4 (logical restoration): read in Block Table order and concatenate along the token dimension.
        if not req.block_table:
            raise ValueError('请求没有可读取的物理块')
        if any(block_id < 0 or block_id >= self.num_blocks for block_id in req.block_table):
            raise ValueError('block_table 包含越界物理块')
        blocks = [self.physical_kv_cache[block_id] for block_id in req.block_table]
        cat_blocks = torch.cat(blocks, dim=0)
        
        # Return only the actual seq_len length
        return cat_blocks[:req.seq_len]


```

### Explanation

#### TODO 1: KV Cache capacity ledger

- The capacity of a single token includes both K and V, then is multiplied by the number of layers, the number of KV Heads, the Head dimension, and the number of bytes per element. The capacities of a single token, a single Block, and the whole physical pool should be equal at each successive level.
- The capacity ledger test checks the results at the three levels.

#### TODO 2: Prefill atomic allocation

- The request length is rounded up according to the Block size, and then the required physical Blocks are obtained in one go. When capacity is insufficient, neither the request mapping nor the free Block set may be left in a partially allocated state.
- The Prefill allocation and atomic OOM tests check both the success and failure paths.

#### TODO 3: Decode cross-block growth

- After appending a token, a new physical Block is requested only when the current Block boundary is crossed. An ordinary append does not change the number of Blocks; if growth fails, the length and mapping stay unchanged.
- Tests for appending within the tail block, appending across the boundary, and having no free Block cover these conditions respectively.

#### TODO 4: Restore the logical cache

- Read the physical Blocks in the order of the logical mapping table, then truncate to the actual logical sequence length. Physical indices may be non-contiguous, but the restored token order must be contiguous.
- The non-contiguous physical mapping and tail-block truncation tests check the restoration result.
## Related Reading

Continue by observing how shared references restrict reclamation, and how the prefix index finds reusable state.

- [Efficient Memory Management for Large Language Model Serving with PagedAttention original paper](https://arxiv.org/abs/2309.06180)
- [vLLM official repository](https://github.com/vllm-project/vllm)
- [vLLM official documentation](https://docs.vllm.ai/en/latest/)
- [24. Prefix Cache Matching and Reuse](./24_Prefix_Cache_Matching_and_Reuse.md)
- [34. SGLang RadixAttention](./34_SGLang_RadixAttention.md)
- [37. KV Cache Lifecycle and Capacity Control](./37_KV_Cache_Lifecycle_and_Capacity_Control.md)
