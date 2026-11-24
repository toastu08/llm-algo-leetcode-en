# 37. KV Cache Lifecycle and Capacity Control | KV Cache 生命周期与容量控制
**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `inference optimization`, `KV Cache`, `lifecycle` | **Audience:** readers who understand attention and KV Cache

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/37_KV_Cache_Lifecycle_and_Capacity_Control.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

The key-value cache (KV Cache) is allocated as prefill proceeds and appended during decode, and it may also be shared by multiple requests; when a request ends, capacity runs short, or state migrates, reference release, eviction, preemption, and reclamation also occur. After PagedAttention provides physical blocks and a mapping table, this section continues to track request state, reference changes, and capacity actions.

This section builds the capacity ledger along the order 'allocation → append → sharing and references → capacity pressure → eviction or preemption → reclamation'. After studying it, you should be able to determine when a request occupies or releases blocks, and how the cache capacity state constrains serving scheduling.

**Keywords:** `KV Cache lifecycle`, `reference counting`, `capacity control`, `eviction and reclamation`

---

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [`BASE-CPU`](../guide.md#base-cpu) and runs this page's exercises and tests.
- **Real serving experiment:** Uses [INF-VLLM-011-CU128](../topic_discussion/inference_optimization/quickstart.md#inf-vllm-quickstart); see Step 5 for the service parameters and evidence scope.

## Prerequisite Reading

Before entering this section, first understand how paged blocks map a logical sequence to physical cache; this section tracks the full lifecycle on top of that physical layout.

- [Part 02 · 22. vLLM PagedAttention](./22_vLLM_PagedAttention.md)

---

## Step 1: How KV Cache changes over the request lifecycle

Prefill establishes the initial K/V, and decode appends to the tail block when it processes a new position. The active reference count indicates how many requests still need that cache object; on a prefix hit, the new request references an existing block instead of copying the same state. A request ending only decrements the reference; after the reference count reaches zero, the cache may be kept as reusable state, or it may be evicted or reclaimed.

| Lifecycle event | State change | Capacity ledger change |
|---|---|---|
| Allocation | Obtains the first batch of blocks for a new request | Allocated blocks increase |
| Append | Writes a token into the tail block; requests a new block when crossing the boundary | May only increase valid tokens, or may also increase blocks |
| Sharing and references | Another request reuses the same prefix | Reference count increases; physical blocks are not duplicated |
| Reference release | The request ends or is cancelled | Reference count decreases; blocks are not necessarily released immediately |
| Eviction and reclamation | Retires unreferenced cache or actively releases state | Allocated blocks decrease; available capacity increases |

![KV Cache lifecycle, cache state, and capacity decisions](../public/02_PyTorch_Algorithms/37_kv_cache_scheduling_map.svg)

## Step 2: References, tail blocks, and the capacity ledger

For example, a six-token prefix occupies two blocks of four positions each, and when two requests share it, it still occupies only two blocks; ending one request only lowers the active reference count from two to one. The suffixes of the two requests must be written to their own private state, and the already-shared prefix cannot be modified jointly. Capacity decisions therefore cannot look only at 'how many cache entries there are'. The system must also distinguish valid tokens, tail-block headroom, physical blocks, and active references: when the tail block still has room, an append does not increase physical occupancy; when the same prefix is shared by multiple requests, the reference count increases but the block count stays the same.

| State quantity | Physical meaning | Decision affected |
|---|---|---|
| Valid token count | Valid tokens covered by the current cache | Whether the tail block is full |
| Occupied block count | Number of physical blocks currently occupied | Capacity and the amount of new allocation |
| Active reference count | Number of requests still using that state | Eviction is forbidden while it is greater than zero |
| Historical hit count | Number of times the prefix has been reused | Estimates retention value after the reference count reaches zero |
| Last access time | Timestamp of the most recent access | Distinguishes hot cache from cold cache |
| Free block count | Total blocks minus allocated blocks | Provides the capacity constraint for admission and append |

## Step 3: How to choose an action when capacity is insufficient

When a new request or an append needs blocks, the system first checks the free capacity, then selects a reclamation target from caches whose reference count is zero. Active cache cannot be evicted directly just to admit a new request; if capacity is still insufficient after safe reclamation, the scheduling layer can only queue, preempt, or reject the request.

| Action | Applicable condition | State result | Main cost |
|---|---|---|---|
| Reclamation | No active references, in-flight accesses have ended, and retention is not needed | Releases blocks immediately | Loses later reuse |
| Eviction | No active references, in-flight accesses have ended, and capacity must be reclaimed | Releases cold cache according to reuse value | A later hit requires recomputing prefill |
| Preempt and swap out | The active request may be paused and external capacity exists | Active state moves off the GPU | Transfer and resume latency |
| Preempt and recompute | Re-executing prefill is acceptable | Discards state after pausing and recording resume progress | History recomputation, generation gaps, and end-to-end latency |
| Queue or reject | No safe release path | Does not change active cache | Queuing or failure |

![KV Cache capacity constraints and safe reclamation order](../public/02_PyTorch_Algorithms/37_kv_cache_score_heap.svg)

## Step 4: Implement the KV Cache lifecycle state machine

This exercise simulates the cache pool with discrete block counts and active references; the prefix string is a state identity supplied by the caller, and it neither validates actual tokens nor performs GPU access. You will handle token-to-block rounding, shared references, appends that cross the tail block, and release transitions; the skeleton only allows appending to an exclusively active record; when multiple parties share a prefix, a private suffix must be established first, and this exercise protects shared state by rejecting in-place appends. The evictor only reclaims records with no active references; real execution must also wait for in-flight reads and writes to finish.

| TODO / function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|:---|:---|:---|:---|
| TODO 1<br>`_blocks_for_tokens` | Rounds the token count up to a physical block count | A partial block still occupies one block | Tail-block boundary and invalid input |
| TODO 2<br>`acquire` | On a prefix hit, increases the reference count, hit count, and access time | Does not allocate physical blocks again | Shared references and capacity conservation |
| TODO 3<br>`append` | Requests new blocks only for the part that crosses the tail-block boundary | Tokens, block count, and total capacity stay consistent | Append within the tail block and append across blocks |
| TODO 4<br>`release` | After the reference count reaches zero, converts to reusable state or reclaims immediately | References must not be negative, and active records cannot be evicted | Multi-reference release and immediate reclamation |


```python
import heapq
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

```


```python
@dataclass
class CacheRecord:
    """Logical state and physical block ledger for one shareable prefix."""

    prefix: str
    used_tokens: int
    block_count: int
    ref_count: int = 1
    hits: int = 1
    last_used: int = 0


class KVCacheLifecycleSim:
    """Simulate allocate, append, share, release, evict, and reclaim."""

    def __init__(self, total_blocks: int = 16, block_size_tokens: int = 4):
        if total_blocks <= 0 or block_size_tokens <= 0:
            raise ValueError('total_blocks and block_size_tokens must be positive')
        self.total_blocks = total_blocks
        self.block_size_tokens = block_size_tokens
        self.time = 0
        self.records: Dict[str, CacheRecord] = {}
        self.log: List[str] = []

    @property
    def allocated_blocks(self) -> int:
        """Return the number of blocks still occupied by active requests or reusable cache."""
        return sum(record.block_count for record in self.records.values())

    @property
    def free_blocks(self) -> int:
        """Return the number of blocks that can be allocated immediately."""
        return self.total_blocks - self.allocated_blocks

    def _blocks_for_tokens(self, token_count: int) -> int:
        """Round the token count up to block granularity."""
        if token_count <= 0:
            raise ValueError('token_count must be positive')
        # ==========================================
        # TODO 1 (physical allocation): compute how many blocks token_count needs at least.
        # Note: when the division is not exact, the tail block must still be kept; the result must be a positive integer.
        # Available variables: token_count, self.block_size_tokens
        # ==========================================
        # block_count = ???
        raise NotImplementedError("请完成 TODO 1：block_count")
        return block_count

    def _eviction_candidates(self) -> List[CacheRecord]:
        """Return only caches not referenced by requests; cold, low-reuse records come first."""
        candidates = [record for record in self.records.values() if record.ref_count == 0]
        return sorted(candidates, key=lambda record: (record.hits, record.last_used, -record.block_count))

    def _ensure_capacity(self, needed_blocks: int) -> None:
        """Evict unreferenced cache; do not delete state still referenced by active requests."""
        for record in self._eviction_candidates():
            if self.free_blocks >= needed_blocks:
                break
            self.records.pop(record.prefix)
            self.log.append(f'evict:{record.prefix}:{record.block_count}')
        if self.free_blocks < needed_blocks:
            raise RuntimeError('insufficient blocks: queue, preempt, or reject the request')

    def acquire(self, prefix: str, prompt_tokens: int) -> CacheRecord:
        """Allocate a prefix for a new request, or share an already existing prefix state."""
        if not isinstance(prefix, str) or not prefix:
            raise ValueError('prefix must be a non-empty string')
        if prompt_tokens <= 0:
            raise ValueError("prompt_tokens must be positive")
        if prefix in self.records and self.records[prefix].used_tokens != prompt_tokens:
            raise ValueError("同一前缀身份的有效长度必须一致")
        self.time += 1
        if prefix in self.records:
            record = self.records[prefix]
            # ==========================================
            # TODO 2 (shared references): update the existing prefix's reference count, hit count, and access time.
            # Note: sharing does not change used_tokens, block_count, or total physical occupancy.
            # ==========================================
            # record.ref_count = ???
            # record.hits = ???
            # record.last_used = ???
            raise NotImplementedError("请完成 TODO 2：引用、命中与访问时间")
            self.log.append(f'share:{prefix}')
            return record

        block_count = self._blocks_for_tokens(prompt_tokens)
        self._ensure_capacity(block_count)
        record = CacheRecord(prefix, prompt_tokens, block_count, last_used=self.time)
        self.records[prefix] = record
        self.log.append(f'allocate:{prefix}:{block_count}')
        return record

    def append(self, prefix: str, new_tokens: int) -> int:
        """Append decode tokens and return the number of physical blocks added by this call."""
        if prefix not in self.records or self.records[prefix].ref_count == 0:
            raise ValueError('append requires an active cache record')
        if new_tokens <= 0:
            raise ValueError('new_tokens must be positive')
        if self.records[prefix].ref_count != 1:
            raise ValueError("共享前缀不能原地追加；请使用私有后缀")
        self.time += 1
        record = self.records[prefix]
        target_tokens = record.used_tokens + new_tokens
        target_blocks = self._blocks_for_tokens(target_tokens)
        # ==========================================
        # TODO 3 (tail-block append): compute the incremental blocks, confirm capacity, then update the record.
        # Note: added_blocks should be 0 while the tail block is not yet full; when crossing a boundary, request only the difference.
        # ==========================================
        # added_blocks = ???
        # self._ensure_capacity(???)
        # record.used_tokens = ???
        # record.block_count = ???
        raise NotImplementedError("请完成 TODO 3：追加容量与状态")
        record.last_used = self.time
        self.log.append(f'append:{prefix}:{new_tokens}:{added_blocks}')
        return added_blocks

    def release(self, prefix: str, *, keep_reusable: bool = True) -> int:
        """Release one request reference and return the remaining reference count."""
        if prefix not in self.records or self.records[prefix].ref_count <= 0:
            raise ValueError('release requires an active reference')
        self.time += 1
        record = self.records[prefix]
        # ==========================================
        # TODO 4 (release and reclamation): decrement the reference; remove the record immediately when it reaches zero and retention is not requested.
        # Note: reclaim must not happen while other references remain, and ref_count must not go below 0.
        # ==========================================
        # record.ref_count = ???
        # if ???:
        #     self.records.pop(prefix)
        #     self.log.append(...)
        # else:
        #     record.last_used = self.time
        #     self.log.append(...)
        raise NotImplementedError("请完成 TODO 4：释放引用与回收")
        return record.ref_count

    def snapshot(self) -> List[Dict[str, int | str]]:
        """Export capacity, reference, and cache state so invariants can be checked."""
        return [
            {
                'prefix': record.prefix,
                'state': 'active' if record.ref_count > 0 else 'reusable',
                'used_tokens': record.used_tokens,
                'block_count': record.block_count,
                'ref_count': record.ref_count,
                'hits': record.hits,
            }
            for record in sorted(self.records.values(), key=lambda item: item.prefix)
        ]

```

## Test

Run the mechanism tests below to locate problems in block rounding, shared references, tail-block append, release and reclamation, and capacity protection.


```python
# Mechanism tests: separately verify allocation granularity, shared references, tail-block append, and safe reclamation.
def _expect_error(error_type, action, label):
    """Verify that an invalid state raises the specified exception."""
    try:
        action()
    except error_type:
        return
    raise AssertionError(f'{label} 应抛出 {error_type.__name__}')


def test_block_rounding_and_input_contract():
    """Verify token-to-block rounding and the input contract."""
    sim = KVCacheLifecycleSim(total_blocks=6, block_size_tokens=4)
    assert sim._blocks_for_tokens(1) == 1
    assert sim._blocks_for_tokens(4) == 1
    assert sim._blocks_for_tokens(5) == 2
    _expect_error(ValueError, lambda: sim._blocks_for_tokens(0), '零 token')
    _expect_error(ValueError, lambda: sim.acquire('', 4), '空 prefix')


def test_shared_reference_does_not_duplicate_blocks():
    """Verify that prefix sharing only increases references, not physical blocks."""
    sim = KVCacheLifecycleSim(total_blocks=6, block_size_tokens=4)
    first = sim.acquire('shared', 6)
    blocks_before = sim.allocated_blocks
    second = sim.acquire('shared', 6)
    assert first is second
    assert second.ref_count == 2 and second.hits == 2
    assert sim.allocated_blocks == blocks_before == 2


def test_append_allocates_only_at_tail_boundary():
    """Verify that append increases blocks only when crossing the tail-block boundary."""
    sim = KVCacheLifecycleSim(total_blocks=6, block_size_tokens=4)
    sim.acquire('decode', 3)
    assert sim.append('decode', 1) == 0
    assert sim.append('decode', 1) == 1
    record = sim.records['decode']
    assert (record.used_tokens, record.block_count) == (5, 2)
    assert sim.allocated_blocks == 2


def test_release_reclaim_and_active_protection():
    """Verify that reusable state can be evicted while active references are protected."""
    sim = KVCacheLifecycleSim(total_blocks=5, block_size_tokens=4)
    sim.acquire('cold', 8)       # 2 blocks
    sim.release('cold')          # reusable
    sim.acquire('active', 8)     # 2 blocks, remains referenced
    sim.acquire('new', 8)        # evicts cold, then allocates 2 blocks
    assert 'cold' not in sim.records
    assert sim.records['active'].ref_count == 1
    assert sim.allocated_blocks == 4 and sim.free_blocks == 1
    sim.release('new', keep_reusable=False)
    assert 'new' not in sim.records and sim.allocated_blocks == 2
    _expect_error(ValueError, lambda: sim.append('new', 1), '已回收记录')


def test_capacity_failure_preserves_active_records():
    """Verify that allocation is rejected when there is no safe reclamation target and the capacity ledger is not broken."""
    sim = KVCacheLifecycleSim(total_blocks=3, block_size_tokens=4)
    sim.acquire('a', 8)
    sim.acquire('b', 4)
    _expect_error(RuntimeError, lambda: sim.acquire('c', 4), '活动缓存占满容量')
    assert set(sim.records) == {'a', 'b'}
    assert sim.allocated_blocks == sim.total_blocks


def test_shared_state_is_immutable_and_identity_is_consistent():
    """A shared prefix cannot be appended in place, and the same identity cannot point to a different valid length."""
    sim = KVCacheLifecycleSim(total_blocks=6, block_size_tokens=4)
    sim.acquire('shared', 6)
    sim.acquire('shared', 6)
    before = sim.snapshot()
    _expect_error(ValueError, lambda: sim.append('shared', 1), '共享状态追加')
    _expect_error(ValueError, lambda: sim.acquire('shared', 7), '前缀身份长度错配')
    assert sim.snapshot() == before
    sim.release('shared')
    assert sim.records['shared'].ref_count == 1


def test_kv_cache_lifecycle():
    """Aggregate the lifecycle mechanism tests while preserving the specific failure context."""
    try:
        test_block_rounding_and_input_contract()
        test_shared_reference_does_not_duplicate_blocks()
        test_append_allocates_only_at_tail_boundary()
        test_release_reclaim_and_active_protection()
        test_capacity_failure_preserves_active_records()
        test_shared_state_is_immutable_and_identity_is_consistent()
        print('✅ KV Cache 生命周期测试通过：分配、共享、追加、释放和容量保护均符合预期。')
    except NotImplementedError:
        raise


test_kv_cache_lifecycle()

```

---

🛑 **STOP HERE**

First complete the exercises and run the tests, then expand the reference code.

<br><br><br><br><br><br><br><br><br><br>
## Reference Code and Analysis

### Code


```python
# TODO: below is the reference implementation for the exercise section.

@dataclass
class CacheRecord:
    """Logical state and physical block ledger for one shareable prefix."""

    prefix: str
    used_tokens: int
    block_count: int
    ref_count: int = 1
    hits: int = 1
    last_used: int = 0


class KVCacheLifecycleSim:
    """Simulate allocate, append, share, release, evict, and reclaim."""

    def __init__(self, total_blocks: int = 16, block_size_tokens: int = 4):
        if total_blocks <= 0 or block_size_tokens <= 0:
            raise ValueError('total_blocks and block_size_tokens must be positive')
        self.total_blocks = total_blocks
        self.block_size_tokens = block_size_tokens
        self.time = 0
        self.records: Dict[str, CacheRecord] = {}
        self.log: List[str] = []

    @property
    def allocated_blocks(self) -> int:
        """Return the number of blocks still occupied by active requests or reusable cache."""
        return sum(record.block_count for record in self.records.values())

    @property
    def free_blocks(self) -> int:
        """Return the number of blocks that can be allocated immediately."""
        return self.total_blocks - self.allocated_blocks

    def _blocks_for_tokens(self, token_count: int) -> int:
        """Round the token count up to block granularity."""
        if token_count <= 0:
            raise ValueError('token_count must be positive')
        # ==========================================
        # TODO 1 (physical allocation): compute how many blocks token_count needs at least.
        # Note: when the division is not exact, the tail block must still be kept; the result must be a positive integer.
        # Available variables: token_count, self.block_size_tokens
        # ==========================================
        block_count = (token_count + self.block_size_tokens - 1) // self.block_size_tokens
        return block_count

    def _eviction_candidates(self) -> List[CacheRecord]:
        """Return only caches not referenced by requests; cold, low-reuse records come first."""
        candidates = [record for record in self.records.values() if record.ref_count == 0]
        return sorted(candidates, key=lambda record: (record.hits, record.last_used, -record.block_count))

    def _ensure_capacity(self, needed_blocks: int) -> None:
        """Evict unreferenced cache; do not delete state still referenced by active requests."""
        for record in self._eviction_candidates():
            if self.free_blocks >= needed_blocks:
                break
            self.records.pop(record.prefix)
            self.log.append(f'evict:{record.prefix}:{record.block_count}')
        if self.free_blocks < needed_blocks:
            raise RuntimeError('insufficient blocks: queue, preempt, or reject the request')

    def acquire(self, prefix: str, prompt_tokens: int) -> CacheRecord:
        """Allocate a prefix for a new request, or share an already existing prefix state."""
        if not isinstance(prefix, str) or not prefix:
            raise ValueError('prefix must be a non-empty string')
        if prompt_tokens <= 0:
            raise ValueError("prompt_tokens must be positive")
        if prefix in self.records and self.records[prefix].used_tokens != prompt_tokens:
            raise ValueError("同一前缀身份的有效长度必须一致")
        self.time += 1
        if prefix in self.records:
            record = self.records[prefix]
            # ==========================================
            # TODO 2 (shared references): update the existing prefix's reference count, hit count, and access time.
            # Note: sharing does not change used_tokens, block_count, or total physical occupancy.
            # ==========================================
            record.ref_count += 1
            record.hits += 1
            record.last_used = self.time
            self.log.append(f'share:{prefix}')
            return record

        block_count = self._blocks_for_tokens(prompt_tokens)
        self._ensure_capacity(block_count)
        record = CacheRecord(prefix, prompt_tokens, block_count, last_used=self.time)
        self.records[prefix] = record
        self.log.append(f'allocate:{prefix}:{block_count}')
        return record

    def append(self, prefix: str, new_tokens: int) -> int:
        """Append decode tokens and return the number of physical blocks added by this call."""
        if prefix not in self.records or self.records[prefix].ref_count == 0:
            raise ValueError('append requires an active cache record')
        if new_tokens <= 0:
            raise ValueError('new_tokens must be positive')
        if self.records[prefix].ref_count != 1:
            raise ValueError("共享前缀不能原地追加；请使用私有后缀")
        self.time += 1
        record = self.records[prefix]
        target_tokens = record.used_tokens + new_tokens
        target_blocks = self._blocks_for_tokens(target_tokens)
        # ==========================================
        # TODO 3 (tail-block append): compute the incremental blocks, confirm capacity, then update the record.
        # Note: added_blocks should be 0 while the tail block is not yet full; when crossing a boundary, request only the difference.
        # ==========================================
        added_blocks = target_blocks - record.block_count
        self._ensure_capacity(added_blocks)
        record.used_tokens = target_tokens
        record.block_count = target_blocks
        record.last_used = self.time
        self.log.append(f'append:{prefix}:{new_tokens}:{added_blocks}')
        return added_blocks

    def release(self, prefix: str, *, keep_reusable: bool = True) -> int:
        """Release one request reference and return the remaining reference count."""
        if prefix not in self.records or self.records[prefix].ref_count <= 0:
            raise ValueError('release requires an active reference')
        self.time += 1
        record = self.records[prefix]
        # ==========================================
        # TODO 4 (release and reclamation): decrement the reference; remove the record immediately when it reaches zero and retention is not requested.
        # Note: reclaim must not happen while other references remain, and ref_count must not go below 0.
        # ==========================================
        record.ref_count -= 1
        if record.ref_count == 0 and not keep_reusable:
            self.records.pop(prefix)
            self.log.append(f'reclaim:{prefix}:{record.block_count}')
        else:
            record.last_used = self.time
            state = 'reusable' if record.ref_count == 0 else 'active'
            self.log.append(f'release:{prefix}:{state}:{record.ref_count}')
        return record.ref_count

    def snapshot(self) -> List[Dict[str, int | str]]:
        """Export capacity, reference, and cache state so invariants can be checked."""
        return [
            {
                'prefix': record.prefix,
                'state': 'active' if record.ref_count > 0 else 'reusable',
                'used_tokens': record.used_tokens,
                'block_count': record.block_count,
                'ref_count': record.ref_count,
                'hits': record.hits,
            }
            for record in sorted(self.records.values(), key=lambda item: item.prefix)
        ]

```

### Analysis

#### TODO 1: Rounding tokens up to blocks

- Compute the minimum physical block count from the token count and the block size. As long as the token count is greater than zero, a partial tail of less than one block must also occupy one block.
- Tests cover a single token, the exact-division boundary, crossing the boundary, and invalid input.

#### TODO 2: Share an existing prefix

- On a hit against an existing prefix, increase the active reference count and the historical hit count, and update the time. Sharing does not change the valid token count, the block count, or total physical occupancy.
- The tests compare object identity, the reference count, and the total block count at the same time.

#### TODO 3: Append decode tokens

- First compute the target block count after the append, then request the difference from the current occupancy. An append within the tail block does not add blocks; when crossing a boundary, only the necessary blocks are added, and the original state is unchanged on failure.
- Tests cover appends within the tail block, appends across the boundary, insufficient capacity, and the prohibition on in-place modification of shared records.

#### TODO 4: Release references and reclaim

- When a request ends, decrement the active reference count; once it reaches zero, the state either stays resident or is reclaimed immediately according to the retention policy. References cannot be negative, and cache that still has active references cannot be evicted.
- Tests cover multi-reference release, immediate reclamation, and capacity eviction.

## Step 5: Optional real serving experiment — prefix reuse and capacity pressure

The CPU state machine checks allocation, sharing, exclusive append, and reclamation; the real serving experiment observes prefix reuse and capacity pressure and does not directly expose the references of each physical block.

### 5.1 Environment, configuration, and fixed conditions

This experiment uses a separate `INF-VLLM-011-CU128` serving environment and is not installed in `INF-CUDA-MECHANISM`. First start the service according to the [inference optimization experiment asset table](../topic_discussion/inference_optimization/experiment_assets.md#外部服务准备) and confirm that Prefix Cache is enabled. The shared-prefix pairing fixes the request count, concurrency, output limit, and approximate prompt length; the capacity pressure matrix fixes the service configuration and output length and sweeps only the context length and concurrency.

| Experiment | Comparison or sweep variable | Fixed conditions | Main evidence |
|:---|:---|:---|:---|
| Shared-prefix pairing | Unique prefix versus shared long prefix | Model, request count, concurrency, output length, and approximate prompt length | TTFT, TPOT, throughput, failures, and available cache metrics |
| Capacity pressure matrix | Prompt token length and concurrency | Model, service configuration, output length, and repeat count | P99, throughput, failures, preemptions, and cache counters |

### 5.2 Run the two experiment groups

First generate the JSONL workload for the shared-prefix pairing and save the summary JSON, then run the capacity pressure matrix. Both experiment groups keep the raw request results and the Prometheus metrics that the backend can provide.

#### Shared-prefix pairing


```python
# 5.1 Learner entry point: after the service is started, first verify the run mode, result label, and sweep matrix.
RUN_MODE = "dry_run"  # Default dry_run: only registers the plan; change to real_backend once the service is ready.
RUN_LABEL = "default"  # Default: use a unique label for a formal re-measurement so historical results are not overwritten.

ENVIRONMENT_PROFILE = "INF-VLLM-011-CU128"  # Separate Serving Profile; not mixed with the mechanism environment.
WORKLOAD_ID = "inference-kv-prefix-lifecycle"  # Stable workload identity.
WORKLOAD_VERSION = "v3"  # v3 fixes the approximately equal-length pairing, raw metrics, and summary result contract.
BACKEND_BASE_URL = "http://127.0.0.1:8000"  # Address of the already-started OpenAI-compatible vLLM service.
MODEL_ID = "Qwen/Qwen3-0.6B"  # Model actually loaded by the service; the resolved revision must also be recorded in the results.
MODEL_REVISION = "main"  # The tokenizer and the served model use the same requested revision; the actual commit is written to the results.
NUM_PROMPTS = 12  # Keep the request count identical for both groups.
CONCURRENCY = 4  # A capacity-pressure re-measurement changes only one of concurrency or context length.
MAX_TOKENS = 32  # Fixed output limit so generation length does not mask cache differences.
REPEATS = 1  # A single round prevents the same prompt from hitting the cache directly through repeated runs.
RUN_ORDER = "baseline_then_candidate"  # Can be changed to candidate_then_baseline for a swapped-order re-measurement.
OUTPUT_RELATIVE_PATH = f"benchmarks/results/37_kv_cache_lifecycle/{WORKLOAD_ID}_{RUN_LABEL}.json"  # Summary result path.

# Capacity pressure matrix configuration.
PRESSURE_RUN_MODE = RUN_MODE  # Inherits RUN_MODE by default.
PRESSURE_RUN_LABEL = "default"  # Default: use a new unique label for a capacity-pressure re-measurement.
PRESSURE_CONTEXT_LENGTHS = (512, 1024, 1536)  # Target prompt token lengths to sweep.
PRESSURE_CONCURRENCIES = (4, 8, 16, 32)  # Concurrency steps to sweep; start from smaller steps when capacity is insufficient.
PRESSURE_MAX_TOKENS = 32  # Fixed output limit to isolate the output length variable.
PRESSURE_REPEATS = 1  # Run only one round per step so repeated requests do not change the cache state.

```


```python
# 5.2 Generate the paired workload, execute real backend requests, and save the summary JSON.
import json
import urllib.request
from pathlib import Path

from tools.inference_project_runtime import locate_repo_root, run_backend_benchmark

root = locate_repo_root()
output_path = root / OUTPUT_RELATIVE_PATH
result_dir = output_path.parent
workload_dir = result_dir / f"workloads_{RUN_LABEL}"

result = {
    "schema_version": "inference-mechanism-backend/v1",
    "semantic_id": "INF-KV-LIFECYCLE",
    "environment_profile": ENVIRONMENT_PROFILE,
    "run_mode": RUN_MODE,
    "run_label": RUN_LABEL,
    "workload": {
        "id": WORKLOAD_ID,
        "version": WORKLOAD_VERSION,
        "model_id": MODEL_ID,
        "num_prompts": NUM_PROMPTS,
        "concurrency": CONCURRENCY,
        "max_tokens": MAX_TOKENS,
        "repeats": REPEATS,
    },
    "baseline": None,
    "candidate": None,
    "metrics_artifacts": {},
    "failure": None,
    "evidence_level": "dry_run",
    "decision": "not_measured",
}


def read_metrics():
    """Read the backend's raw Prometheus text; keep the failure reason when it is unavailable."""
    try:
        with urllib.request.urlopen(
            BACKEND_BASE_URL.rstrip("/") + "/metrics", timeout=10
        ) as response:
            return response.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return f"# metrics unavailable: {exc}"


if RUN_MODE == "real_backend":
    try:
        workload_dir.mkdir(parents=True, exist_ok=True)
        shared_context = "KV Cache 生命周期包括分配、追加、共享、释放、驱逐与回收。" * 32
        suffix_template = "\n请求编号 {index}：请概括上述生命周期。"
        unique_path = workload_dir / "unique_prefix.jsonl"
        shared_path = workload_dir / "shared_prefix.jsonl"
        unique_rows = [
            {"prompt": f"独立前缀 {index * 7919}。" + shared_context + suffix_template.format(index=index)}
            for index in range(NUM_PROMPTS)
        ]
        shared_rows = [
            {"prompt": shared_context + suffix_template.format(index=index)}
            for index in range(NUM_PROMPTS)
        ]
        unique_path.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in unique_rows),
            encoding="utf-8",
        )
        shared_path.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in shared_rows),
            encoding="utf-8",
        )

        before_path = result_dir / f"metrics_before_{RUN_LABEL}.prom"
        after_baseline_path = result_dir / f"metrics_after_baseline_{RUN_LABEL}.prom"
        after_candidate_path = result_dir / f"metrics_after_candidate_{RUN_LABEL}.prom"
        before_path.write_text(read_metrics(), encoding="utf-8")
        if RUN_ORDER not in {"baseline_then_candidate", "candidate_then_baseline"}:
            raise ValueError("RUN_ORDER 必须是 baseline_then_candidate 或 candidate_then_baseline")
        cases = {
            "baseline": ("unique_prefix", unique_path),
            "candidate": ("shared_prefix", shared_path),
        }
        order = ["baseline", "candidate"]
        if RUN_ORDER == "candidate_then_baseline":
            order.reverse()
        reports = {}
        for role in order:
            label_prefix, workload_path = cases[role]
            reports[role] = run_backend_benchmark(
                project="37",
                base_url=BACKEND_BASE_URL,
                model=MODEL_ID,
                label=f"{label_prefix}_{RUN_LABEL}",
                output=result_dir / f"{label_prefix}_{RUN_LABEL}.json",
                workload=str(workload_path.relative_to(root)),
                num_prompts=NUM_PROMPTS,
                max_tokens=MAX_TOKENS,
                concurrency=CONCURRENCY,
                warmup=1,
                repeats=REPEATS,
                backend="vllm",
                cache_policy="prefix_cache_enabled",
                role=role,
            )
            normalized = reports[role].get("normalized_result")
            if normalized is not None:
                normalized["status"] = "measured"
                normalized["evidence_level"] = "backend_mechanism_benchmark"
                normalized["decision"] = {"decision": "measured"}
            snapshot_path = after_baseline_path if role == "baseline" else after_candidate_path
            snapshot_path.write_text(read_metrics(), encoding="utf-8")
        baseline = reports["baseline"]
        candidate = reports["candidate"]
        result.update({
            "baseline": baseline,
            "candidate": candidate,
            "pairing_contract": {
                "prompt_body": "same approximate body and suffix; only the leading prefix differs",
                "baseline": "unique prefix before the same body",
                "candidate": "shared prefix before the same suffix",
                "cache_policy": "prefix_cache_enabled",
                "run_order": RUN_ORDER,
            },
            "metrics_artifacts": {
                "before": str(before_path.relative_to(root)),
                "after_baseline": str(after_baseline_path.relative_to(root)),
                "after_candidate": str(after_candidate_path.relative_to(root)),
            },
            "evidence_level": "backend_mechanism_benchmark",
            "decision": "tune",
        })
    except Exception as exc:
        result.update({
            "failure": {"type": type(exc).__name__, "message": str(exc)},
            "evidence_level": "failed_real_backend_attempt",
            "decision": "reject_until_environment_fixed",
        })

output_path.parent.mkdir(parents=True, exist_ok=True)
output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
```

#### Capacity pressure matrix

The matrix uses request-level and block-level nonces to reduce long shared prefixes, but the tokenizer and common text structure may still produce a few cache hits. Therefore, capacity judgment uses latency, throughput, failed requests, and preemptions as the main evidence, and Prefix Cache counters only as auxiliary observations.


```python
# Capacity pressure matrix: reuses the service and sweep configuration from 5.1.
import json
import re
import urllib.request

from transformers import AutoTokenizer

from tools.inference_project_runtime import locate_repo_root, run_backend_benchmark

pressure_root = locate_repo_root() / f"benchmarks/results/37_kv_cache_lifecycle/{PRESSURE_RUN_LABEL}"
pressure_root.mkdir(parents=True, exist_ok=True)
pressure_tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)

def pressure_metrics():
    try:
        with urllib.request.urlopen(BACKEND_BASE_URL.rstrip("/") + "/metrics", timeout=10) as response:
            text = response.read().decode("utf-8", errors="replace")
    except Exception as exc:
        return {"metrics_error": str(exc)}
    values = {}
    for metric in ("kv_cache_usage_perc", "prefix_cache_queries_total", "prefix_cache_hits_total", "num_preemptions_total"):
        match = re.search(rf"vllm:{metric}[^\n]*\s+([0-9.]+)", text)
        values[metric] = float(match.group(1)) if match else None
    return values

def make_pressure_workload(context_length, concurrency):
    # Use request-level and block-level nonces to reduce long shared prefixes; common template tokens may still produce a few hits.
    path = pressure_root / f"unique_c{context_length}_n{concurrency}.jsonl"
    rows = []
    prompt_token_counts = []
    for request_index in range(concurrency):
        blocks = [
            f"pressure_request_{request_index}_block_{block_index}_nonce_{(request_index + 1) * 7919 + block_index * 104729}"
            for block_index in range(max(1, context_length // 8 + 2))
        ]
        candidate = " ".join(blocks)
        token_ids = pressure_tokenizer.encode(candidate, add_special_tokens=False)
        prompt = pressure_tokenizer.decode(
            token_ids[:context_length], clean_up_tokenization_spaces=False
        )
        actual_tokens = len(pressure_tokenizer.encode(prompt, add_special_tokens=False))
        if actual_tokens + PRESSURE_MAX_TOKENS > 2048:
            raise ValueError(
                f"压力 Prompt 超过服务 max_model_len：requested={context_length}, actual={actual_tokens}"
            )
        rows.append({"prompt": prompt})
        prompt_token_counts.append(actual_tokens)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    return path, prompt_token_counts

pressure_report = {
    "schema_version": "inference-kv-capacity-pressure/v1",
    "semantic_id": "INF-KV-LIFECYCLE",
    "environment_profile": ENVIRONMENT_PROFILE,
    "run_mode": PRESSURE_RUN_MODE,
    "run_label": PRESSURE_RUN_LABEL,
    "workload": {"model_id": MODEL_ID, "max_tokens": PRESSURE_MAX_TOKENS, "context_lengths_requested": PRESSURE_CONTEXT_LENGTHS, "concurrencies": PRESSURE_CONCURRENCIES, "prefix_mode": "unique_per_block", "max_model_len_guard": 2048},
    "cases": [],
    "failure": None,
}
if PRESSURE_RUN_MODE != "real_backend":
    pressure_report["evidence_level"] = "dry_run"
    pressure_report["decision"] = "not_measured"
else:
    try:
        for context_length in PRESSURE_CONTEXT_LENGTHS:
            for concurrency in PRESSURE_CONCURRENCIES:
                workload_path, prompt_token_counts = make_pressure_workload(context_length, concurrency)
                before = pressure_metrics()
                label = f"kv_pressure_c{context_length}_n{concurrency}_{PRESSURE_RUN_LABEL}"
                report = run_backend_benchmark(
                    project="37", base_url=BACKEND_BASE_URL, model=MODEL_ID, label=label,
                    output=pressure_root / f"{label}.json", workload=str(workload_path.relative_to(locate_repo_root())),
                    num_prompts=concurrency, max_tokens=PRESSURE_MAX_TOKENS, concurrency=concurrency,
                    warmup=0, repeats=PRESSURE_REPEATS, backend="vllm",
                    cache_policy="prefix_cache_enabled", role="candidate",
                )
                after = pressure_metrics()
                pressure_report["cases"].append({
                    "context_length_requested": context_length,
                    "prompt_tokens_actual": prompt_token_counts,
                    "concurrency": concurrency,
                    "workload": str(workload_path.relative_to(locate_repo_root())),
                    "benchmark": report,
                    "metrics_before": before,
                    "metrics_after": after,
                    "counter_delta": {key: (after.get(key) - before.get(key)) if after.get(key) is not None and before.get(key) is not None else None for key in ("prefix_cache_queries_total", "prefix_cache_hits_total", "num_preemptions_total")},
                })
        pressure_report["evidence_level"] = "backend_capacity_matrix"
        pressure_report["decision"] = "tune"
    except Exception as exc:
        pressure_report["failure"] = {"type": type(exc).__name__, "message": str(exc)}
        pressure_report["evidence_level"] = "failed_capacity_matrix_attempt"
        pressure_report["decision"] = "reject_until_fixed"

pressure_output = pressure_root / f"kv_capacity_pressure_{PRESSURE_RUN_LABEL}.json"
pressure_output.write_text(json.dumps(pressure_report, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(pressure_report, ensure_ascii=False, indent=2))
```

### 5.3 Read the two result groups

First verify the model, request scope, cache policy, and failure status, then read the shared-prefix pairing and the capacity pressure matrix. When cache-hit or preemption metrics are absent, record them as unavailable; internal events must not be inferred backward from latency.


```python
# 5.3 Read the shared-prefix pairing results without re-requesting the backend.
import json
from tools.inference_project_runtime import locate_repo_root

output_path = locate_repo_root() / OUTPUT_RELATIVE_PATH
if not output_path.exists():
    print(f"等待 KV 生命周期 backend 结果：{output_path}")
else:
    report = json.loads(output_path.read_text(encoding="utf-8"))
    print(json.dumps({
        key: report.get(key)
        for key in (
            "schema_version", "environment_profile", "workload", "failure",
            "evidence_level", "decision",
        )
    }, ensure_ascii=False, indent=2))
    for label in ("baseline", "candidate"):
        item = report.get(label) or {}
        print(label, item.get("metrics", {}))

```


```python
# 5.3 Read the capacity pressure matrix results without re-requesting the backend.
import json
from tools.inference_project_runtime import locate_repo_root

pressure_output = (
    locate_repo_root()
    / f"benchmarks/results/37_kv_cache_lifecycle/{PRESSURE_RUN_LABEL}"
    / f"kv_capacity_pressure_{PRESSURE_RUN_LABEL}.json"
)
if not pressure_output.exists():
    print(f"等待容量压力矩阵结果：{pressure_output}")
else:
    pressure_record = json.loads(pressure_output.read_text(encoding="utf-8"))
    cases = pressure_record.get("cases", [])
    summary = {
        "run_label": pressure_record.get("run_label"),
        "failure": pressure_record.get("failure"),
        "evidence_level": pressure_record.get("evidence_level"),
        "decision": pressure_record.get("decision"),
        "case_count": len(cases),
        "failed_case_count": sum(
            1 for case in cases if (case.get("benchmark") or {}).get("failure")
        ),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))

```

### 5.4 Interpret prefix reuse and capacity evidence

First check `failure` and the request scope, then compare the shared-prefix pairing with the capacity pressure matrix. A TTFT improvement counts as Prefix Cache reuse evidence only when backend metrics explicitly record a hit; the capacity matrix relies mainly on latency, throughput, failures, and preemptions across different contexts and concurrencies.

| Observation | Field or asset read | Current result | Conclusion |
|:---|:---|:---|:---|
| Run and scope | `workload`, the two JSONL files, `failure` | v3 pairing passed | The two prompt lengths are close, and the main change is whether the prefix is shared |
| Prefix reuse | Cache metrics, time to first token, time per output token, throughput | In two swapped-order re-measurements, the shared prefix had a lower time-to-first-token P95 both times, and the backend recorded prefix hits | Supports a reuse benefit under the current request distribution; these observations do not directly measure per-block active references |
| Capacity pressure | v4_03 matrix, P99, throughput, failures, and preemptions | 12/12 pressure steps succeeded and preemptions were 0; the first step at 512 tokens with concurrency 4 contains an obvious cold-start anomaly | Only the overall pressure trend is used; the current matrix did not trigger eviction, preemption, or rejection, so the capacity ceiling cannot be determined from it |
| Evidence and decision | v3_01, v3_02, v4_03, `evidence_level`, `decision` | `tune` | The current evidence supports the mechanism conclusion but cannot prove a capacity ceiling or a production SLO |

## Related Reading

After completing the lifecycle state machine, you can continue with prefix matching, radix indexing, serving admission, and scheduling results.

- [PagedAttention original paper: Efficient Memory Management for Large Language Model Serving](https://arxiv.org/abs/2309.06180)
- [vLLM official Prefix Caching documentation](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)
- [24. Prefix Cache Matching and Reuse](./24_Prefix_Cache_Matching_and_Reuse.md)
- [34. SGLang RadixAttention](./34_SGLang_RadixAttention.md)
- [38. Prefill/Decode Scheduling](./38_Prefill_Decode_Scheduling.md)
- [69. Prefix Caching Benchmark](./69_Prefix_Caching_Benchmark.md)
- [70. Serving Scheduler Benchmark](./70_Serving_Scheduler_Benchmark.md)
