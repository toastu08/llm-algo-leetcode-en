# 24. Prefix Cache Matching and Reuse | Prefix Cache 匹配与复用
**Difficulty:** Hard | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `inference optimization`, `KV Cache`, `Prefix Cache` | **Audience:** learners who understand attention and KV caching

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/24_Prefix_Cache_Matching_and_Reuse.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

Many requests share a system prompt, tool instructions, or the beginning of a multi-turn history. If prefill is executed again every time, the KV Cache corresponding to this identical input is recomputed; the task of the prefix cache is to identify a contiguous shared prefix and let subsequent requests reuse the existing state directly.

This section follows “register → longest match → reuse ledger → write back new state” to understand the prefix cache. From this, distinguish the matched token range, the computation that can actually be skipped, and the capacity still occupied by the cache.

**Keywords:** `prefix cache`, `longest prefix matching`, `cache reuse`
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Use [BASE-CPU](../guide.md#base-cpu) to run the problems and tests on this page.

## Prerequisite Reading

First understand how the KV Cache stores the state of processed tokens, then observe why multiple requests can only reuse input that is identical contiguously from the beginning.

- [Part 01 · 11. KV Cache and Memory Growth](../01_Hardware_Math_and_Systems/11_KV_Cache_and_Memory_Growth.md)
- [Part 02 · 22. vLLM PagedAttention](./22_vLLM_PagedAttention.md)
## Step 1: Why a shared prefix is worth reusing

Prefill processes the input tokens and forms the key-value cache (KV Cache). When the model weights, adapters, position numbering, and cache representation are the same and permissions allow sharing, if multiple requests have identical tokens contiguously from the beginning, this segment of state can be registered in the prefix cache; subsequent requests do not need to compute it again after a hit. The content after the first mismatching token is the suffix that still needs to be processed for this request.

| Concept | Its meaning in the request path | How this request handles it |
|---|---|---|
| Request input | May contain repeated system prompts, tool instructions, or historical context | Compared with the registered path |
| Shared prefix | The token range that is contiguously identical from the beginning of the request | Reuse the corresponding KV Cache state |
| Missed suffix | The remaining content starting from the first mismatching token | Continue prefill and produce new state |
| New state | The newly added KV Cache corresponding to this suffix | Write back to the prefix cache or enter decode |

![Prefix identity, object matching, and suffix computation](../public/02_PyTorch_Algorithms/24_prefix_chunk_overview.svg)

## Step 2: How longest prefix matching determines the reuse range

The longest common prefix describes the range in which two sequences are identical from the beginning; the actual reusable length also depends on which cache objects have been registered and are resident. If only `[1,2,3]` is registered, the request `[1,2,9]`, although it has two common tokens, still returns zero under the model on this page that registers complete objects; only after separately registering `[1,2]` can it hit two. An identical middle substring does not constitute a prefix hit.

$$
\text{prompt} = \text{reusable\_prefix} + \text{suffix}
$$

The above equation represents the concatenation of the input sequence, not numerical addition. After matching determines the candidate range, the computation conditions, residency, and access permissions of the corresponding K/V still need to be confirmed; the reusable granularity of real backends may differ.

| Mechanism quantity | Meaning | Later use |
|---|---|---|
| Hit length | Number of tokens that hit contiguously from the beginning of the request | Determine the reusable state range |
| Reusable prefix | The cached prefix that hits | Skip this segment of prefill |
| Missed suffix | The remaining part after the first mismatching token | Produce the newly added state for this request |
| No hit | Hit length is zero | The entire input still requires prefill |


![Complete object registration and hit granularity](../public/02_PyTorch_Algorithms/24_prefix_hit_plan.svg)

## Step 3: Use the reuse ledger to judge the new work of this request

A hit does not make the request “have no computation”; it shrinks the work of this request from the complete input to the missed suffix. Only by recording hit tokens, missed tokens, and the reuse ratio can you estimate the reduced input work. A full hit does not automatically mean zero first-token cost either: if the scores needed to generate the next token are still missing, the executor still has work; the actual number of skipped steps must be read from backend counters.

| Ledger quantity | Meaning | What other evidence to view it with |
|---|---|---|
| Hit token count | The prefix length reusable for this request | Backend KV occupancy and TTFT |
| Uncached token count | The suffix length that still requires prefill | Prefill latency and throughput |
| Reuse ratio | Hit token count divided by input token count | Hit-rate distribution under the matched workload |
| New state | The KV Cache written after suffix computation | Eviction, migration, and lifecycle records |


## Step 4: Implement matching, splitting, and the reuse ledger

The `PrefixCacheManager` in this problem uses integer token sequences and complete registered objects to demonstrate matching, and does not store real K/V. You will complete input checking, deduplicated registration, longest effective hit, splitting, and the ledger; the tests distinguish “common tokens exist” from “a reusable object already exists”.

| TODO / Function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|---|---|---|---|
| TODO 1: Normalize token input<br>`_normalize` | Unify the token container and validate integer input | Preserve order; invalid tokens must not enter the cache index | Input contract |
| TODO 2: Register shared prefixes<br>`add_prefix` | Register non-empty and non-duplicate shared prefixes | Repeated registration does not add an index entry | Registration and deduplication |
| TODO 3: Compute the longest hit<br>`match_prefix` | Select the longest contiguous hit from the beginning of the request | An identical middle substring cannot count as a hit | Longest hit and zero hit |
| TODO 4: Split the request input<br>`split_prompt` | Split out the reusable prefix and the missed suffix according to the hit length | Concatenating the two segments must restore the original input | Prefix/suffix contract |
| TODO 5: Generate the reuse ledger<br>`cache_stats` | Count hits, misses, and the reuse ratio | Empty input returns `0.0`, and the token count is conserved | Ledger and empty input |



```python
from typing import List, Sequence, Tuple

```


```python
class PrefixCacheManager:
    """Register complete prefix objects and compute the logical reuse range; does not store real K/V."""

    def __init__(self):
        self.cached_prefixes: List[Tuple[int, ...]] = []

    def _normalize(self, tokens: Sequence[int]) -> List[int]:
        """Convert the token container and reject non-integer elements."""
        # ==========================================
        # TODO 1: Preserve order and unify the token container.
        # ==========================================
        # normalized = ???  # List of tokens arranged in the original order.
        raise NotImplementedError("请完成 TODO 1：normalized")
        if any(not isinstance(token, int) for token in normalized):
            raise TypeError('tokens 必须是整数序列')
        return normalized

    def add_prefix(self, prefix_tokens: Sequence[int]) -> None:
        """Register complete prefix objects; an empty object fails and duplicate objects are deduplicated."""
        # ==========================================
        # TODO 2: Normalize and register complete prefix objects.
        # ==========================================
        # prefix = ???  # Normalized token tuple that preserves the input order.
        raise NotImplementedError("请完成 TODO 2：prefix")
        if not prefix:
            raise ValueError('prefix_tokens 不能为空')
        if prefix not in self.cached_prefixes:
            self.cached_prefixes.append(prefix)

    def match_prefix(self, prompt_tokens: Sequence[int]) -> int:
        """Return the length of the longest complete registered object that matches the beginning of the request."""
        prompt = self._normalize(prompt_tokens)
        best_len = 0
        for cached_prefix in self.cached_prefixes:
            if len(cached_prefix) > len(prompt):
                continue
            # ==========================================
            # TODO 3: Determine whether the complete object matches the beginning of the request.
            # ==========================================
            # is_match = ???  # True when the current complete object matches an equally long beginning of the request.
            raise NotImplementedError("请完成 TODO 3：is_match")
            if is_match:
                best_len = max(best_len, len(cached_prefix))
        return best_len

    def split_prompt(self, prompt_tokens: Sequence[int]) -> Tuple[List[int], List[int], int]:
        """Split the request according to the hit length, ensuring that concatenating the two segments restores the original input."""
        prompt = self._normalize(prompt_tokens)
        hit_len = self.match_prefix(prompt)
        # ==========================================
        # TODO 4: Split out the reusable prefix and the suffix to be processed.
        # ==========================================
        # reusable_prefix = ???  # The beginning of the request covered by the hit range.
        # suffix = ???  # All remaining tokens after the hit boundary.
        raise NotImplementedError("请完成 TODO 4：reusable_prefix、suffix")
        return reusable_prefix, suffix, hit_len

    def cache_stats(self, prompt_tokens: Sequence[int]) -> dict:
        """Return the logical reuse ledger; do not interpret token counts as measured performance."""
        prompt = self._normalize(prompt_tokens)
        # ==========================================
        # TODO 5: Count hits, misses, and the token reuse ratio.
        # ==========================================
        # hit_tokens = ???  # Longest hit token count provided by complete objects.
        # uncached_tokens = ???  # Number of input tokens that still need processing.
        # reuse_ratio = ???  # Hit count as a share of input count; 0.0 for empty input.
        raise NotImplementedError("请完成 TODO 5：词元复用账本")
        return {'hit_tokens': hit_tokens, 'uncached_tokens': uncached_tokens, 'reuse_ratio': reuse_ratio}

```

## Test


```python
# Mechanism tests: separately locate problems in the input contract, registration deduplication, longest hit, request splitting, and the reuse ledger.
# The test entry points split by mechanism are used below.
def _prefix_cache_fixture():
    manager = PrefixCacheManager()
    manager.add_prefix([1, 2, 3])
    manager.add_prefix([1, 2, 9])
    manager.add_prefix([1, 2, 3])
    return manager


def test_prefix_input_contract():
    """Verify that empty prefixes and non-integer tokens are rejected."""
    manager = PrefixCacheManager()
    for invalid_prefix in ([], [1, 'bad']):
        try:
            manager.add_prefix(invalid_prefix)
        except (ValueError, TypeError):
            pass
        else:
            raise AssertionError('空前缀或非整数 token 应被拒绝')

def test_prefix_registration_and_deduplication():
    """Verify non-empty prefix registration and duplicate prefix deduplication."""
    manager = _prefix_cache_fixture()
    assert manager.cached_prefixes == [(1, 2, 3), (1, 2, 9)]

def test_longest_prefix_match():
    """Verify that the longest contiguous hit is computed only from the beginning of the prompt."""
    manager = _prefix_cache_fixture()
    assert manager.match_prefix([1, 2, 3, 9]) == 3
    assert manager.match_prefix([1, 2, 9, 8]) == 3
    assert manager.match_prefix([1, 2, 0]) == 0
    manager.add_prefix([1, 2])
    assert manager.match_prefix([1, 2, 0]) == 2
    assert manager.match_prefix([0, 1, 2, 3]) == 0

def test_prefix_suffix_split_and_stats():
    """Verify prefix/suffix splitting and the token-level reuse ledger."""
    manager = _prefix_cache_fixture()
    prefix, suffix, hit_len = manager.split_prompt([1, 2, 3, 9])
    assert (prefix, suffix, hit_len) == ([1, 2, 3], [9], 3)
    assert manager.cache_stats([1, 2, 3, 9]) == {'hit_tokens': 3, 'uncached_tokens': 1, 'reuse_ratio': 0.75}
    assert manager.cache_stats([]) == {'hit_tokens': 0, 'uncached_tokens': 0, 'reuse_ratio': 0.0}

def test_prefix_cache_manager():
    test_prefix_input_contract()
    test_prefix_registration_and_deduplication()
    test_longest_prefix_match()
    test_prefix_suffix_split_and_stats()
    print('✅ PrefixCacheManager 机制测试通过')

test_prefix_cache_manager()
```

---

🛑 **STOP HERE**

First complete the problem and run the tests, then expand the reference code.

<br><br><br><br><br><br><br><br><br><br>
## Reference Code and Explanation

### Code


```python
class PrefixCacheManager:
    """Register shared prefixes and compute the token ledger of what can be reused and what still requires Prefill for one request.

    `cached_prefixes` is a logical index; this problem does not implement real KV Tensors, physical blocks, or an eviction policy.
    """

    def __init__(self):
        self.cached_prefixes: List[Tuple[int, ...]] = []

    def _normalize(self, tokens: Sequence[int]) -> List[int]:
        """Convert the token container in the original order and reject non-integer elements."""
        # TODO 1: Unify the token representation to facilitate prefix matching
        normalized = list(tokens)
        if any(not isinstance(token, int) for token in normalized):
            raise TypeError('tokens 必须是整数序列')
        return normalized

    def add_prefix(self, prefix_tokens: Sequence[int]) -> None:
        """Register a non-empty complete prefix object; an identical object is kept only once."""
        # TODO 2: Register a reusable shared prefix
        prefix = tuple(self._normalize(prefix_tokens))
        if not prefix:
            raise ValueError('prefix_tokens 不能为空')
        if prefix not in self.cached_prefixes:
            self.cached_prefixes.append(prefix)

    def match_prefix(self, prompt_tokens: Sequence[int]) -> int:
        """Select the longest complete registered object that matches the beginning of the request."""
        # TODO 3: Return the length of the longest cached prefix that the prompt can hit
        prompt = self._normalize(prompt_tokens)
        best_len = 0
        for cached_prefix in self.cached_prefixes:
            if len(cached_prefix) > len(prompt):
                continue
            is_match = prompt[:len(cached_prefix)] == list(cached_prefix)
            if is_match:
                best_len = max(best_len, len(cached_prefix))
        return best_len

    def split_prompt(self, prompt_tokens: Sequence[int]) -> Tuple[List[int], List[int], int]:
        """Split the request according to the hit boundary, preserving token order and count conservation."""
        # TODO 4: Split out the reusable prefix and the suffix to be processed
        prompt = self._normalize(prompt_tokens)
        hit_len = self.match_prefix(prompt)
        reusable_prefix = prompt[:hit_len]
        suffix = prompt[hit_len:]
        return reusable_prefix, suffix, hit_len

    def cache_stats(self, prompt_tokens: Sequence[int]) -> dict:
        """Return the token-level reuse ledger; this does not represent real KV memory savings or throughput."""
        # TODO 5: Count hits, misses, and the reuse ratio
        prompt = self._normalize(prompt_tokens)
        hit_tokens = self.match_prefix(prompt)
        uncached_tokens = len(prompt) - hit_tokens
        reuse_ratio = hit_tokens / len(prompt) if prompt else 0.0
        return {'hit_tokens': hit_tokens, 'uncached_tokens': uncached_tokens, 'reuse_ratio': round(reuse_ratio, 4)}
```

### Explanation

#### TODO 1: Unify the token representation

- Convert the input into an integer token sequence that preserves order. Invalid tokens must not enter the cache index, and the token order before and after conversion stays unchanged.
- The input contract test covers valid sequences, invalid elements, and empty input.

#### TODO 2: Register shared prefixes

- Register a non-empty prefix as a reusable candidate. An identical prefix is registered only once, and an empty prefix does not enter the index.
- The registration and deduplication test checks the number of index entries.

#### TODO 3: Return the longest contiguous hit length

- Accept only the case where a complete registered object matches the beginning of the request, and select the longest among these objects. A token that happens to be identical in the middle cannot constitute a prefix hit.
- The test compares an unregistered common prefix with an explicitly registered short prefix, checking the reuse granularity.

#### TODO 4: Split the request

- Split out the reusable prefix and the missed suffix according to the hit length. Concatenating the two segments again must restore the original prompt.
- Full-hit, partial-hit, and zero-hit tests check the split result.

#### TODO 5: Generate the reuse ledger

- Count hit tokens, uncached tokens, and the reuse ratio. The sum of hit and uncached token counts equals the prompt length, and the reuse ratio of an empty prompt is zero.
- The ledger and empty-input tests check token count conservation.
## Related Reading

Next, organize complete prefix objects into a compressed tree and verify hits and first-token latency in a real service.

- [SGLang original paper: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)
- [vLLM Automatic Prefix Caching documentation](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching.html)
- [34. SGLang RadixAttention](./34_SGLang_RadixAttention.md)
- [Cache lifecycle and capacity control](./37_KV_Cache_Lifecycle_and_Capacity_Control.md): reference protection and safe reclamation.
- [69. Prefix Caching Benchmark](./69_Prefix_Caching_Benchmark.md)