# 34. SGLang RadixAttention | SGLang 基数注意力
**Difficulty:** Hard | **Environment:** [CPU mainline](#runtime-environment) | **Tags:** `inference optimization`, `KV Cache`, `RadixAttention` | **Audience:** learners who understand attention and KV Cache

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/34_SGLang_RadixAttention.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

In real inference services, requests are often not independent of one another: multi-turn conversations repeatedly carry historical context, and agents and tool calls also share very long system prompts. If every request recomputes these common prefixes, the KV Cache is occupied repeatedly and the time to first token also rises.

A radix tree compresses a contiguous, non-branching token path into a single edge. RadixAttention uses such an index to organize reusable prefix state; the tree structure handles lookup, and cache management must also guarantee state residency and safe references. When a new request arrives, the system first looks for the longest prefix that can currently be reused: the part that hits reuses the existing state, and the missed suffix enters prefill.

**Keywords:** `RadixAttention`, `prefix tree`, `multi-turn requests`

---
<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Use [BASE-CPU](../guide.md#base-cpu) to run the problems and tests on this page.

## Prerequisite Reading

First understand how the KV Cache is stored and how the longest prefix hit works, then observe how RadixAttention organizes a large number of shared prefixes into a searchable path.
- [Part 02 · 22. vLLM PagedAttention](./22_vLLM_PagedAttention.md)
- [Part 02 · 24. Prefix Cache Matching and Reuse](./24_Prefix_Cache_Matching_and_Reuse.md)

---

## Step 1: How RadixAttention organizes common-prefix reuse

System prompts or historical context that appear repeatedly cause requests to execute the same prefill over and over. RadixAttention receives registered token prefixes and a new request, searches for the longest path along the radix tree, and, together with the registered cache boundaries, returns the reusable range and the missed suffix that still needs to be computed.

| Concept | What it records | Effect on request execution |
|---|---|---|
| Common prefix | The token sequence that is identical at the start of multiple requests | Serves as a candidate cache range for reuse |
| Radix tree | Organizes shared edges by token path and supports longest prefix matching | Quickly finds the range that the current request can reuse |
| Missed suffix | The remaining sequence starting from the first mismatching token | Continues prefill and is registered as a new branch |
| PagedAttention contrast | Manages the KV Cache by physical block; RadixAttention organizes shared paths by token prefix | The two are different mechanism layers, not mutually exclusive engine capabilities; a paged system can also support prefix indexing |

![RadixAttention prefix tree diagram](../public/02_PyTorch_Algorithms/34_radix_attention_tree.svg)

## Step 2: Insertion, splitting, and matching in the radix tree

A compressed edge stores a contiguous run of tokens rather than a single character. When inserting `[1,2,3]` and `[1,2,4]`, the original edge is split into the shared segment `[1,2]` and the subsequent branches; the end marker and the cache reference of the old path must be retained together with the corresponding suffix. If `[1,2]` is registered again, the shared node itself also becomes the end position of a complete cache object.

| Operation | Input | Change to the tree | Result to observe |
|---|---|---|---|
| Insert | New token path | Create a new edge, or split an existing edge at the first mismatching position | The common prefix keeps only one shared path |
| Match | New request input | Compare tokens segment by segment along the edges | Return the longest hit length |
| Split | Hit length and request input | Cut out the hit prefix and the missed suffix | The missed suffix enters the subsequent prefill |


## Step 3: How a shared path corresponds to a reusable object boundary

The longest common prefix (LCP) length only describes whether tokens are identical; it cannot by itself prove that the corresponding state has been saved. The index on this page marks the end node of a fully registered path as a terminal node; let these objects form a set $C$, and let the request token sequence be $P$. The returnable hit length is:

$$
H=\max\left(\{0\}\cup\{|c|:c\in C,\ c=P[:|c|]\}\right).
$$

Here $|c|$ is the number of tokens in the object, and $P[:|c|]$ denotes the segment at the beginning of the request with the same length. For example, when there are only the two objects `[1,2,3]` and `[1,2,4]`, `[1,2,9]` passes through the shared edge but cannot hit a complete object; only after registering `[1,2]` does it hit two. A real cache can split objects at other valid boundaries, but each must confirm that the corresponding state is readable; the K/V pointer is not an actual tensor in the index exercise on this page.

| Object of observation | Meaning | Follow-up action |
| --- | --- | --- |
| Shared path | The token segment that is identical from the beginning | Continue searching; it cannot directly serve as proof of residency |
| Complete object boundary | The registered state ends at this node | Update the current longest valid hit |
| Hit prefix | The request beginning covered by a reusable object | The executor reads it after confirming residency and references |
| Missed suffix | The remaining input after the hit boundary | Continue prefill and register a new object when done |

![Index hits and real-state checks jointly determine reuse](../public/02_PyTorch_Algorithms/34_radix_match_flow.svg)

## Step 4: Implement and verify the prefix cache index

This problem reproduces the logical index with compressed edges and complete-path terminal markers, and keeps the cache pointer as an interface placeholder. You need to complete edge splitting, longest common prefix judgment, complete path hits, and request splitting, and check through tests whether the shared path and the input tokens stay consistent.

| TODO / Function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|---|---|---|---|
| TODO 1: Split a partially overlapping edge<br>`insert` | Split a partially overlapping edge into a shared prefix and the old suffix | Retain the old edge's child nodes, terminal state, and cache reference | Shared-edge and edge-splitting test |
| TODO 2: Compute the longest common prefix<br>`_lcp_len` | Judge whether the token at the current position still matches | Stop immediately at the first mismatching position | Longest common prefix boundary test |
| TODO 3: Record complete path hits<br>`match_prefix` | Update the hit length only at the end of a complete cache path | Incomplete edges and non-terminal nodes cannot be reused | Longest hit and miss test |
| TODO 4: Split the request input<br>`split_prompt` | Split prefix and suffix according to the hit length | Safe fallback for empty input and zero hits | Prefix/suffix contract test |



```python
import torch
```


```python
class TreeNode:
    """Represents a compressed edge and its sub-paths; `terminal` indicates that a complete path ends here."""
    def __init__(self, key_tokens, terminal=False):
        self.key_tokens = list(key_tokens)  # Token sequence on this edge
        self.children = []            # List of child nodes
        self.kv_cache_ptr = None      # Simulated pointer to the physical KV Cache
        self.terminal = terminal      # Whether a complete request ends here

class SimpleRadixCache:
    """Use a compressed Radix Tree to simulate registration and matching of common token prefixes."""
    def __init__(self):
        # The root node is empty
        self.root = TreeNode([])

    def _find_child(self, node, token):
        """Return the child edge whose first token matches; no duplicate first token should appear under the same node."""
        return next((child for child in node.children if child.key_tokens and child.key_tokens[0] == token), None)
        
    def insert(self, tokens):
        """Insert a path; split the old edge when a partially overlapping edge is encountered."""
        tokens = list(tokens)
        if not tokens:
            raise ValueError('tokens 不能为空')
        node = self.root
        offset = 0
        while offset < len(tokens):
            child = self._find_child(node, tokens[offset])
            # If there is no child with the same first token, mark the new leaf node with terminal=True,
            # because this complete token path is already registered and can serve as a reuse candidate later.
            if child is None:
                node.children.append(TreeNode(tokens[offset:], terminal=True))
                return
            common = self._lcp_len(child.key_tokens, tokens[offset:])
            if common == len(child.key_tokens):
                node, offset = child, offset + common
                continue
            # TODO 1 (edge split): cut out the shared prefix and the remaining suffix of the old edge.
            # shared_tokens = ???
            # old_suffix_tokens = ???
            raise NotImplementedError('TODO 1：请拆分部分重叠的压缩边')
            shared = TreeNode(shared_tokens)
            old_suffix = TreeNode(old_suffix_tokens, terminal=child.terminal)
            old_suffix.children = child.children
            old_suffix.kv_cache_ptr = child.kv_cache_ptr
            shared.children.append(old_suffix)
            node.children[node.children.index(child)] = shared
            if offset + common == len(tokens):
                shared.terminal = True
            else:
                shared.children.append(TreeNode(tokens[offset + common:], terminal=True))
            return
        node.terminal = True
        
    def _lcp_len(self, cached_tokens, prompt_tokens):
        """Compute the longest common prefix length of two token sequences."""
        match_len = 0
        for cached_token, prompt_token in zip(cached_tokens, prompt_tokens):
            # TODO 2 (common prefix): judge whether the current position still matches.
            # tokens_match = ???
            raise NotImplementedError('TODO 2：请判断当前位置 token 是否匹配')
            if not tokens_match:
                break
            match_len += 1
        return match_len
        
    def match_prefix(self, prompt_tokens):
        """
        In the existing tree, find the longest matching prefix for the new prompt_tokens.
        Only returns the terminal position of a registered complete object; this function does not check real K/V residency.
        """
        best_match_len = 0
        node = self.root
        offset = 0
        while offset < len(prompt_tokens):
            child = self._find_child(node, prompt_tokens[offset])
            common = self._lcp_len(child.key_tokens, prompt_tokens[offset:]) if child is not None else 0
            if child is None or common < len(child.key_tokens):
                break
            offset += common
            node = child
            # TODO 3 (complete path): only a terminal node updates the reusable length.
            if node.terminal:
                # best_match_len = ???
                raise NotImplementedError('TODO 3：请更新完整路径的命中长度')
        return best_match_len

    def split_prompt(self, prompt_tokens):
        """Split the prompt into a reusable prefix and a suffix that needs to be recomputed.

        `hit_prefix` must come from the beginning of the prompt, and `miss_suffix` starts from the first missed token."""
        # TODO 4 (perform the split): split out the reusable prefix and the suffix to be computed according to the hit length.
        # hit_len = ???
        # hit_prefix = ???
        # miss_suffix = ???
        raise NotImplementedError('TODO 4：请拆分命中前缀与未命中后缀')
        return hit_prefix, miss_suffix, hit_len
```

## Test


```python
# Split the tests by mechanism so that a failure can be located directly in LCP, splitting, matching, or prompt splitting.
def _build_radix_cache():
    cache = SimpleRadixCache()
    cache.insert([0, 1, 2, 3])
    cache.insert([0, 1, 2, 3, 4])
    cache.insert([9, 9, 9])
    return cache

def test_lcp_contract():
    """Verify the stopping condition of the longest common prefix."""
    cache = SimpleRadixCache()
    assert cache._lcp_len([1, 2, 3], [1, 2, 4]) == 2
    assert cache._lcp_len([7, 8], [7, 8, 9, 10]) == 2

def test_insert_and_split():
    """Verify sharing of common edges and splitting of partially overlapping edges."""
    cache = _build_radix_cache()
    assert len(cache.root.children) == 2, "公共前缀没有被合并为共享边"
    shared = next(child for child in cache.root.children if child.key_tokens[0] == 0)
    assert shared.key_tokens == [0, 1, 2, 3]
    assert shared.terminal is True
    assert len(shared.children) == 1 and shared.children[0].key_tokens == [4]
    assert shared.children[0].terminal is True

    reverse_cache = SimpleRadixCache()
    reverse_cache.insert([4, 5, 6, 7])
    reverse_cache.insert([4, 5])
    assert reverse_cache.match_prefix([4, 5, 8]) == 2

def test_register_existing_internal_prefix():
    """A shared internal path becomes a reusable object only after it is explicitly registered."""
    cache = SimpleRadixCache()
    cache.insert([1, 2, 3])
    marker = object()
    cache.root.children[0].kv_cache_ptr = marker
    cache.insert([1, 2, 4])
    shared = cache.root.children[0]
    old_suffix = next(child for child in shared.children if child.key_tokens == [3])
    assert old_suffix.kv_cache_ptr is marker
    assert cache.match_prefix([1, 2, 9]) == 0
    cache.insert([1, 2])
    assert cache.match_prefix([1, 2, 9]) == 2
    assert cache.match_prefix([1, 2, 3]) == 3


def test_match_prefix_contract():
    """Verify that only a complete terminal path counts toward the hit length."""
    cache = _build_radix_cache()
    assert cache.match_prefix([0, 1, 2, 3, 4, 5]) == 5
    assert cache.match_prefix([9, 9, 9]) == 3
    assert cache.match_prefix([7, 6, 5]) == 0

def test_split_prompt_contract():
    """Verify the split contract between the hit prefix and the suffix to be computed."""
    cache = _build_radix_cache()
    assert cache.split_prompt([0, 1, 2, 3, 4, 5]) == ([0, 1, 2, 3, 4], [5], 5)
    assert cache.split_prompt([0, 1, 2, 3, 4]) == ([0, 1, 2, 3, 4], [], 5)
    assert cache.split_prompt([7, 6, 5]) == ([], [7, 6, 5], 0)

def test_empty_prompt_and_path():
    """Verify empty prompt, empty path, and zero-hit fallback."""
    cache = _build_radix_cache()
    assert cache.match_prefix([]) == 0
    assert cache.split_prompt([]) == ([], [], 0)
    try:
        cache.insert([])
    except ValueError:
        pass
    else:
        raise AssertionError("空 token 路径不能登记")

def test_radix_attention():
    """Run the common prefix, edge splitting, complete hit, and prompt splitting tests together."""
    try:
        test_lcp_contract()
        test_insert_and_split()
        test_register_existing_internal_prefix()
        test_match_prefix_contract()
        test_split_prompt_contract()
        test_empty_prompt_and_path()
        print("✅ RadixAttention 机制测试通过：LCP、共享边、最长命中和 prompt 拆分均通过。")
    except NotImplementedError:
        print("请先完成 TODO 部分的代码！")
        raise
    except Exception as error:
        print(f"❌ RadixAttention 测试失败: {type(error).__name__}: {error}")
        raise


test_radix_attention()

```

---

🛑 **STOP HERE**

First complete the problem and run the tests, then expand the reference code.

<br><br><br><br><br><br><br><br><br><br>
## Reference Code and Analysis

### Code

```python
class TreeNode:
    """Represents a compressed edge and its sub-paths; `terminal` indicates that a complete path ends here."""
    def __init__(self, key_tokens, terminal=False):
        self.key_tokens = list(key_tokens)
        self.children = []
        self.kv_cache_ptr = None
        self.terminal = terminal

class SimpleRadixCache:
    """Use a compressed Radix Tree to simulate registration and matching of common token prefixes."""
    def __init__(self):
        self.root = TreeNode([])
        
    def _find_child(self, node, token):
        """Return the child edge whose first token matches; no duplicate first token should appear under the same node."""
        return next((child for child in node.children if child.key_tokens and child.key_tokens[0] == token), None)

    def insert(self, tokens):
        """Insert a path; split the edge on partial overlap, and the common edge is shared by multiple requests."""
        tokens = list(tokens)
        if not tokens:
            raise ValueError('tokens 不能为空')
        node, offset = self.root, 0
        while offset < len(tokens):
            child = self._find_child(node, tokens[offset])
            if child is None:
                node.children.append(TreeNode(tokens[offset:], terminal=True))
                return
            common = self._lcp_len(child.key_tokens, tokens[offset:])
            if common == len(child.key_tokens):
                node, offset = child, offset + common
                continue
            # TODO 1 (edge split): cut out the shared prefix and the remaining suffix of the old edge.
            shared_tokens = child.key_tokens[:common]
            old_suffix_tokens = child.key_tokens[common:]
            shared = TreeNode(shared_tokens)
            old_suffix = TreeNode(old_suffix_tokens, terminal=child.terminal)
            old_suffix.children = child.children
            old_suffix.kv_cache_ptr = child.kv_cache_ptr
            shared.children.append(old_suffix)
            child_index = node.children.index(child)
            node.children[child_index] = shared
            if offset + common == len(tokens):
                shared.terminal = True
            else:
                shared.children.append(TreeNode(tokens[offset + common:], terminal=True))
            return
        node.terminal = True
        
    def _lcp_len(self, cached_tokens, prompt_tokens):
        """Compare tokens position by position and return the common length before the first divergence."""
        match_len = 0
        for cached_token, prompt_token in zip(cached_tokens, prompt_tokens):
            # TODO 2 (common prefix): judge whether the current position still matches.
            tokens_match = cached_token == prompt_token
            if not tokens_match:
                break
            match_len += 1
        return match_len
        
    def match_prefix(self, prompt_tokens):
        """
        In the existing tree, find the longest matching prefix for the new prompt_tokens.
        """
        prompt_tokens = list(prompt_tokens)
        node, offset, best_match_len = self.root, 0, 0
        while offset < len(prompt_tokens):
            child = self._find_child(node, prompt_tokens[offset])
            if child is None:
                break
            common = self._lcp_len(child.key_tokens, prompt_tokens[offset:])
            if common < len(child.key_tokens):
                break
            offset += common
            node = child
            # TODO 3 (complete path): only a terminal node updates the reusable length.
            if node.terminal:
                best_match_len = offset
        return best_match_len

    def split_prompt(self, prompt_tokens):
        """Split the prompt into a reusable prefix and a suffix that needs to be recomputed."""
        # TODO 4 (perform the split): split out the reusable prefix and the suffix to be computed according to the hit length.
        hit_len = self.match_prefix(prompt_tokens)
        hit_prefix = prompt_tokens[:hit_len]
        miss_suffix = prompt_tokens[hit_len:]
        return hit_prefix, miss_suffix, hit_len
```

### Analysis

#### TODO 1: Split a partially overlapping edge

- Promote the common prefix to a shared parent edge, then put the old suffix and the new suffix on two branches. The old edge's child nodes, terminal state, and cache reference must be retained together with the old suffix.
- The shared-edge, reverse-insertion, and edge-splitting tests check that both paths can continue to hit.

#### TODO 2: Compute the longest common prefix

- Compare the two paths token by token and stop at the first mismatching position. The returned length cannot exceed either input sequence, and for a complete match it equals the length of the shorter sequence.
- The LCP test covers different first tokens, mid-way divergence, and different lengths.

#### TODO 3: Record complete path hits

- Update the reusable length only after completely traversing a registered path and reaching a terminal node. Incomplete edges and non-terminal nodes cannot be treated as reusable cache objects.
- The complete hit, partial path, and miss tests check the hit boundary.

#### TODO 4: Split the hit prefix and the missed suffix

- Split the reusable prefix and the suffix that still needs computation according to the hit length. Rejoining the two segments must equal the original prompt.
- The complete hit, partial hit, zero hit, and empty prompt tests check the split result.

## Related Reading

Continue by checking reference protection beyond the index, then relate the hit range to real service latency.

- [SGLang original paper: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)
- [SGLang official repository](https://github.com/sgl-project/sglang)
- [SGLang official documentation](https://docs.sglang.ai/)
- [37. KV Cache Lifecycle and Capacity Control](./37_KV_Cache_Lifecycle_and_Capacity_Control.md)
- [69. Prefix Caching Benchmark](./69_Prefix_Caching_Benchmark.md)
