# 04. Bank Conflict Deep Dive | Bank 冲突与共享内存布局
**Difficulty:** Advanced | **Environment:** [CPU-first](#runtime-environment) | **Tags:** `shared memory`, `address mapping`, `Bank Conflict` | **Audience:** learners who understand CUDA thread-block indexing and want to analyze shared-memory access layouts

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/04_Bank_Conflict_Deep_Dive.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

Adjacent threads reading a row of a shared array and reading one of its columns may both obtain the correct values, yet they are not necessarily equally efficient to access in parallel. The problem lies not only in the array size but also in which storage group each thread's address falls into. Following the row and column position, the word address, and the bank number explains why adding one padding column can sometimes spread out conflicts, and why reading the same word should be considered separately.

**Keywords:** shared memory, bank mapping, row stride, padding
<a id="runtime-environment"></a>

## Runtime Environment

- **Base exercise:** use the [base CPU environment](../guide.md#base-cpu) and run the [problems and tests](#mechanism-practice). Only the Python standard library is required; interpret access groups under a 32-bit word-address model.

## Prerequisite Reading

First distinguish the scope of thread cooperation from that of shared memory, then analyze the access addresses of the same Warp.

- [Part 01 · 16 Warp, Block, and Shared Memory](../01_Hardware_Math_and_Systems/16_Warp_Block_SharedMemory_Basics.md)
## Step 1: How thread accesses map to a bank

Shared memory consists of multiple independently accessible storage groups, called banks. The following uses an address model with 32 banks where each element is a 32-bit word; if the word-address offset is $w$, the bank number is $w\bmod32$. Here the offset is measured in words, not bytes; one FP32 element occupies one word.

In a row-major array, the word address of row $r$, column $c$ is $rR+c$, where $R$ is the number of words between the starts of adjacent rows. The lane first determines the row and column, and the word address then determines the bank; conflicts cannot be judged from the shape of the two-dimensional array alone.

![Row stride changes the word addresses and bank distribution of same-column accesses](../public/04_CUDA_and_System_Optimization/shared_bank_stride_mapping.svg)
## Step 2: Why the same bank is not necessarily a conflict

When the row stride is 32, lane $l$ reads row $l$, column 0, the word address is $32l$, and the bank number is zero for all lanes. Different threads requesting different words in the same bank must be processed in separate batches. Conversely, fixing row 0 and letting the lane correspond to the column spreads addresses 0–31 across all 32 banks.

Multiple lanes reading the same word, however, can be broadcast, for example when all read row 0, column 0. This is not the same as the “same bank, different words” case above; counting only the number of identical bank numbers cannot distinguish the two cases. Broadcast also does not imply that multiple threads writing the same address is safe.
## Step 3: How one extra column changes same-column access

After the row stride changes from 32 to 33, reading row $l$, column 2 still, the word address becomes $33l+2$ and the bank number is $(l+2)\bmod32$. The bank numbers of adjacent lanes advance one after another, so same-column accesses that were previously concentrated in one bank are spread out.

This requires reserving one extra word per row and making loading and consumption use the same row stride. If the original accesses are already spread out, adding padding may only increase storage demand; for other element widths and instruction access patterns, this scalar model cannot be copied directly either. When interpreting, continue to group by word address inside each bank: the same word read by multiple lanes forms a broadcast group, while different words remain different requests. Whether a layout is worth adopting ultimately also depends on the resources and elapsed time of the full kernel.

<a id="mechanism-practice"></a>

## Step 4: Distinguish broadcast from different-word requests using the address mapping

Complete the four mechanism points: address conversion, bank numbering, and grouping within a bank. The input checks and grouping skeleton are provided, and each element is counted as one 32-bit word; `bank_ids_for_indices` keeps the per-lane numbering, and `analyze_bank_accesses` returns the word addresses sorted by bank, the lane groups, and the access category. The category describes the given scalar model, not a device conflict count.

The tests also check consecutive rows, the same column, padding, same-word broadcast, and multiple broadcast groups in the same bank. The latter two may have exactly the same bank numbers, so the word addresses must still be compared; counting only lanes or duplicate numbers cannot complete the interpretation.

| TODO / function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Compute the word address<br>`bank_ids_for_indices` | Generate `word_offsets` | Use the real row stride in words | Ordinary, padded, and non-default bank counts |
| TODO 2: Map the bank number<br>`bank_ids_for_indices` | Generate `bank_ids` | Wrap around the bank count and preserve lane order | Consecutive, same-column, and empty input |
| TODO 3: Merge lanes by word address<br>`analyze_bank_accesses` | Generate `word_lanes` | Group lanes of the same word and do not merge different words in the same bank | Same-word broadcast, mixed broadcast groups, and input order |
| TODO 4: Interpret the access category<br>`analyze_bank_accesses` | Generate `access_kind` | Distinguish single lane, same-word broadcast, and multiple different words | Same bank list but different category; changed bank count and empty input |


```python
# This section uses only Python built-in containers and operations; no additional imports.

```


```python
def bank_ids_for_indices(rows, cols, row_stride, bank_count=32):
    """Return each lane's bank number under the 32-bit word model; do not infer hardware conflict counts from it."""
    if len(rows) != len(cols):
        raise ValueError("rows和cols长度必须相同")
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
           for value in (row_stride, bank_count)):
        raise ValueError("行跨度与Bank数必须为正整数")
    if any(isinstance(index, bool) or not isinstance(index, int) or index < 0
           for index in (*rows, *cols)):
        raise ValueError("行列坐标必须是非负整数")
    if any(col >= row_stride for col in cols):
        raise ValueError("列坐标必须小于行跨度")
    # TODO 1: Compute the word address from the row and column position.
    # word_offsets = ???  # Use rows, cols, and row_stride; each row starts row_stride words apart.
    word_offsets = None
    if word_offsets is None:
        raise NotImplementedError("请完成 TODO 1：word_offsets")
    # TODO 2: Map the word address to a bank number.
    # bank_ids = ???  # Use word_offsets and bank_count; do not substitute the row stride for the bank count.
    bank_ids = None
    if bank_ids is None:
        raise NotImplementedError("请完成 TODO 2：bank_ids")
    return bank_ids


def analyze_bank_accesses(rows, cols, row_stride, bank_count=32):
    """Return scalar read-request groups sorted by bank, with word addresses and lanes ascending within a group.

    kind is single_lane, broadcast, or multiple_words, describing a single lane,
    same-word broadcast, or multiple different words in the same bank; it gives no real transaction, serialization, or timing counts.
    """
    bank_ids = bank_ids_for_indices(rows, cols, row_stride, bank_count)
    bank_rows = {}
    for lane, (row, col, bank) in enumerate(zip(rows, cols, bank_ids)):
        bank_rows.setdefault(bank, []).append((lane, row * row_stride + col))
    result = []
    for bank, requests in sorted(bank_rows.items()):
        # TODO 3: Each word address corresponds to the lanes that actually request it.
        # word_lanes = ???  # Use the (lane, word) pairs in requests; each lane is grouped only under its own word address.
        word_lanes = None
        if word_lanes is None:
            raise NotImplementedError("请完成 TODO 3：word_lanes")
        # TODO 4: Decide the category from the number of distinct words and requesting lanes.
        # access_kind = ???  # Use word_lanes and requests; see the function description for the category definitions.
        access_kind = None
        if access_kind is None:
            raise NotImplementedError("请完成 TODO 4：access_kind")
        words = tuple(sorted(word_lanes))
        lane_groups = tuple(tuple(word_lanes[word]) for word in words)
        result.append({"bank": bank, "words": words, "lane_groups": lane_groups,
                       "broadcast_groups": tuple(group for group in lane_groups if len(group) > 1),
                       "kind": access_kind})
    return result

```

## Tests

```python
def test_bank_ids_for_indices():
    """Check ordinary, padded, broadcast, empty input, and invalid address parameters."""
    lanes = list(range(32))
    assert bank_ids_for_indices(lanes, [0] * 32, 32) == [0] * 32
    assert bank_ids_for_indices([0] * 32, lanes, 32) == lanes
    assert bank_ids_for_indices(lanes, [2] * 32, 33) == [(lane + 2) % 32 for lane in lanes]
    assert bank_ids_for_indices([0] * 32, [0] * 32, 32) == [0] * 32
    assert bank_ids_for_indices([0, 1, 2], [1, 2, 0], 5, 8) == [1, 7, 2]
    assert bank_ids_for_indices([], [], 32) == []
    rows, cols = [1, 2], [2, 1]
    bank_ids_for_indices(rows, cols, 4)
    assert rows == [1, 2] and cols == [2, 1]
    invalid = (([0], [], 32, 32), ([0], [0], 0, 32),
               ([0], [0], 32, 0), ([0], [32], 32, 32),
               ([-1], [0], 32, 32), ([0.5], [0], 32, 32),
               ([0], [0], True, 32), ([0], [0], 32, 2.5))
    for args in invalid:
        try:
            bank_ids_for_indices(*args)
        except ValueError:
            pass
        else:
            raise AssertionError(f"非法参数应被拒绝：{args}")



def test_bank_address_groups():
    """Check the model interpretation with different words in the same bank, same-word broadcast, and mixed broadcast groups."""
    lanes = list(range(32))
    column = analyze_bank_accesses(lanes, [0] * 32, 32)
    broadcast = analyze_bank_accesses([0] * 32, [0] * 32, 32)
    assert bank_ids_for_indices(lanes, [0] * 32, 32) == bank_ids_for_indices([0] * 32, [0] * 32, 32)
    assert column == [{"bank": 0, "words": tuple(32 * lane for lane in lanes),
                       "lane_groups": tuple((lane,) for lane in lanes),
                       "broadcast_groups": (), "kind": "multiple_words"}]
    assert broadcast == [{"bank": 0, "words": (0,), "lane_groups": (tuple(lanes),),
                          "broadcast_groups": (tuple(lanes),), "kind": "broadcast"}]
    row = analyze_bank_accesses([0] * 32, lanes, 32)
    assert row == [{"bank": lane, "words": (lane,), "lane_groups": ((lane,),),
                    "broadcast_groups": (), "kind": "single_lane"} for lane in lanes]
    padded = analyze_bank_accesses(lanes, [2] * 32, 33)
    assert all(entry["kind"] == "single_lane" for entry in padded)
    assert [entry["bank"] for entry in padded] == lanes
    for entry in padded:
        lane = (entry["bank"] - 2) % 32
        assert entry["words"] == (33 * lane + 2,)
        assert entry["lane_groups"] == ((lane,),)
    rows, cols = [0, 0, 1, 1], [0, 0, 0, 0]
    mixed = analyze_bank_accesses(rows, cols, 32)
    assert mixed == [{"bank": 0, "words": (0, 32), "lane_groups": ((0, 1), (2, 3)),
                      "broadcast_groups": ((0, 1), (2, 3)), "kind": "multiple_words"}]
    assert rows == [0, 0, 1, 1] and cols == [0, 0, 0, 0]
    nondefault = analyze_bank_accesses([0, 1, 2], [1, 2, 0], 5, 8)
    assert nondefault == [
        {"bank": 1, "words": (1,), "lane_groups": ((0,),), "broadcast_groups": (), "kind": "single_lane"},
        {"bank": 2, "words": (10,), "lane_groups": ((2,),), "broadcast_groups": (), "kind": "single_lane"},
        {"bank": 7, "words": (7,), "lane_groups": ((1,),), "broadcast_groups": (), "kind": "single_lane"},
    ]
    assert analyze_bank_accesses([], [], 32) == []
    try:
        analyze_bank_accesses([0], [32], 32)
    except ValueError:
        pass
    else:
        raise AssertionError("分组入口不能绕过地址检查")


test_bank_ids_for_indices()
test_bank_address_groups()
print("PASS: 地址映射、7组Bank分组／广播判读及参数约束通过。")

```

---

🛑 **STOP HERE** 🛑

First complete the problem section, then look at the reference implementation.
## Reference Code and Analysis

### Code

```python
def bank_ids_for_indices(rows, cols, row_stride, bank_count=32):
    """Return each lane's bank number under the 32-bit word model; do not infer hardware conflict counts from it."""
    if len(rows) != len(cols):
        raise ValueError("rows和cols长度必须相同")
    if any(isinstance(value, bool) or not isinstance(value, int) or value <= 0
           for value in (row_stride, bank_count)):
        raise ValueError("行跨度与Bank数必须为正整数")
    if any(isinstance(index, bool) or not isinstance(index, int) or index < 0
           for index in (*rows, *cols)):
        raise ValueError("行列坐标必须是非负整数")
    if any(col >= row_stride for col in cols):
        raise ValueError("列坐标必须小于行跨度")
    # TODO 1: Compute the word address from the row and column position.
    # word_offsets = ???  # Use rows, cols, and row_stride; each row starts row_stride words apart.
    word_offsets = [row * row_stride + col for row, col in zip(rows, cols)]
    if word_offsets is None:
        raise NotImplementedError("请完成 TODO 1：word_offsets")
    # TODO 2: Map the word address to a bank number.
    # bank_ids = ???  # Use word_offsets and bank_count; do not substitute the row stride for the bank count.
    bank_ids = [offset % bank_count for offset in word_offsets]
    if bank_ids is None:
        raise NotImplementedError("请完成 TODO 2：bank_ids")
    return bank_ids


def analyze_bank_accesses(rows, cols, row_stride, bank_count=32):
    """Return scalar read-request groups sorted by bank, with word addresses and lanes ascending within a group.

    kind is single_lane, broadcast, or multiple_words, describing a single lane,
    same-word broadcast, or multiple different words in the same bank; it gives no real transaction, serialization, or timing counts.
    """
    bank_ids = bank_ids_for_indices(rows, cols, row_stride, bank_count)
    bank_rows = {}
    for lane, (row, col, bank) in enumerate(zip(rows, cols, bank_ids)):
        bank_rows.setdefault(bank, []).append((lane, row * row_stride + col))
    result = []
    for bank, requests in sorted(bank_rows.items()):
        # TODO 3: Each word address corresponds to the lanes that actually request it.
        # word_lanes = ???  # Use the (lane, word) pairs in requests; each lane is grouped only under its own word address.
        word_lanes = {word: tuple(lane for lane, candidate in requests if candidate == word)
                      for word in sorted({word for _, word in requests})}
        if word_lanes is None:
            raise NotImplementedError("请完成 TODO 3：word_lanes")
        # TODO 4: Decide the category from the number of distinct words and requesting lanes.
        # access_kind = ???  # Use word_lanes and requests; see the function description for the category definitions.
        access_kind = ("multiple_words" if len(word_lanes) > 1
                       else "broadcast" if len(requests) > 1 else "single_lane")
        if access_kind is None:
            raise NotImplementedError("请完成 TODO 4：access_kind")
        words = tuple(sorted(word_lanes))
        lane_groups = tuple(tuple(word_lanes[word]) for word in words)
        result.append({"bank": bank, "words": words, "lane_groups": lane_groups,
                       "broadcast_groups": tuple(group for group in lane_groups if len(group) > 1),
                       "kind": access_kind})
    return result

```

### Analysis

#### TODO 1: Compute the word address first, then discuss the bank

- Multiply the row index by the real row stride, then add the column index, to obtain the address in units of 32-bit words. The row stride determines how far apart two adjacent rows are; it is not the same parameter as the bank count.
- The padding case with stride 33 checks whether the row start changes with the stride; the case with stride 5 and 8 banks further distinguishes the two parameters and prevents both from being hard-coded as 32.

#### TODO 2: Map each word using the bank count

- Take the word address modulo the bank count to obtain the corresponding bank number, and preserve the original lane order. This step only locates the bank; it cannot yet distinguish same-word broadcast from different-word requests.
- Consecutive rows produce spread-out numbers, while both the same column and same-word broadcast can produce an all-zero list; the same numbers in both groups show that grouping by word address is still required afterward. Empty input should retain an empty result.

#### TODO 3: Continue distinguishing word addresses inside one bank

- Merging lanes by word address inside a bank is what preserves the “which lanes read the same word” relationship. All lanes in the same bank cannot simply be merged into one broadcast group.
- In the mixed case, the four lanes read words 0, 0, 32, and 32, and the expected result has two word groups with their own broadcast groups; the item-by-item comparison checks word addresses, lane membership, and ordering, not just the number of groups.

#### TODO 4: Interpret by different-word requests and the number of lanes

- First check whether there are multiple different words in the same bank; when there is only one word, distinguish broadcast from single_lane by the number of requesting lanes. Two broadcast groups are therefore still classified as multiple_words.
- The same-column and same-word broadcast cases have the same bank list but should receive different categories; the mixed case further checks that a local broadcast does not override the overall different-word request. The category belongs to this problem's scalar model, not to device transaction or conflict counts.

## Related Reading

Put the address derivation back into the loading and consumption of shared data, then check the resource demand that padding adds.

- [Part 04 · 06 Shared-Memory GEMM](./06_CUDA_Shared_Memory_Optimization.md): cross-thread loading, reuse, and two synchronization points.
- [Part 04 · 05 Block Resources and Residency](./05_CUDA_Block_Resources_and_Residency.md): how extra shared memory constrains the number of resident blocks.
