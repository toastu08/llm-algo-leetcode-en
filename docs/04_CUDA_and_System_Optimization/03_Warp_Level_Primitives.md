# 03. Warp Level Primitives | Warp 内归约与线程协作
**Difficulty:** Advanced | **Environment:** [CPU-first](#runtime-environment) | **Tags:** `Warp`, `Shuffle`, `reduction` | **Audience:** learners who understand thread-block indexing and want to analyze data exchange between threads

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/04_CUDA_and_System_Optimization/03_Warp_Level_Primitives.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

32 threads each hold one number; where should the final total go? Making every thread repeatedly read all inputs repeats a lot of work; a tree reduction instead exchanges and merges local values first, then gradually shrinks the participating range. Following the local sums of a single warp and the aggregation of multiple warps makes clear what tail zero-padding, participating threads, and cross-warp transfer each protect.

**Keywords:** lane, shuffle, reduction, active threads

<a id="runtime-environment"></a>

## Runtime Environment

- **Base exercise:** Use the [base CPU environment](../guide.md#base-cpu) and run the [problems and tests](#mechanism-practice). Only the Python standard library is required; the reduction data flow over lists is checked.

## Prerequisite Reading

First distinguish the cooperation scope of thread blocks and warps, then trace how local values are passed to other threads.

- [Part 01 · 16 Warps, Blocks, and Shared Memory](../01_Hardware_Math_and_Systems/16_Warp_Block_SharedMemory_Basics.md)

## Step 1: How a warp reduction exchanges local values

A warp is a group of threads that execute instructions together, and the number within the group is called a lane; a CUDA warp is 32 lanes wide. A reduction combines multiple values into one result with the same operation, for example combining each lane's $x_l$ into $S=\sum_{l=0}^{31}x_l$. Shuffle lets a thread obtain the register value of another lane, thereby exchanging local results within the warp.

Shrinking the observation to four lanes with values $[1,2,3,4]$: first exchange values 2 apart, and the first two lanes get 4 and 6; then exchange the local sums 1 apart, and lane 0 gets 10. Each round reads the local values at the start of that round, not values already updated by other threads in sequence; a full warp instead uses offsets 16, 8, 4, 2, and 1.

![Tree merge within a warp and local-sum handoff across warps](../public/04_CUDA_and_System_Optimization/warp_reduction_and_block_handoff.svg)

## Step 2: How the participation mask works with valid data

The participation mask specifies which lanes perform the exchange together, and it is different from how many valid elements the input has. Taking 19 numbers placed into a full warp as an example, lanes 0–18 hold the input, and lanes 19–31 can hold zero, the neutral value for the sum; all 32 lanes still participate in the exchange, and the tail does not increase the total.

If only some threads actually participate, the exchange must be arranged according to the real participation range, and a valid contribution must not be read from a source lane that does not participate. Masking the final write-back cannot repair invalid values that have already entered the reduction. The CPU array model can check the data flow of each round, but it does not execute the device participation mask.

![Nineteen valid inputs and thirty-two threads participating in the exchange](../public/04_CUDA_and_System_Optimization/03_warp_participation_and_valid_data.svg)

## Step 3: Why a cross-warp reduction needs block-level transfer

When a thread block has 40 valid inputs, it can first form two local sums, one over 32 inputs and one over 8 inputs. The first warp obtains the sum of the first 32 numbers, and the second warp pads the remaining positions with zeros to obtain another local sum; only combining these two results gives the result for the whole thread block.

A real block-level implementation can have each warp write one local sum to shared memory, and after the writes complete, have one warp read and reduce them. Data cannot be consumed before it is written, invalid positions must still be zero-padded when reading the local sums, and an intra-warp exchange cannot serve as a cross-warp barrier.

| Phase | Cooperation scope | Data location | Condition that must hold |
| --- | --- | --- | --- |
| Local reduction | A single warp | Registers | Read the values at the start of the round; padding entries are zero |
| Local-sum transfer | Multiple warps | Shared memory | Each warp writes a different location; wait until ready before reading |
| Aggregation | One warp | Local sums | Each local sum is counted exactly once |

<a id="mechanism-practice"></a>

## Step 4: Implement one round of exchange and aggregate multiple warps

First complete one round of exchange in `shuffle_down_sum_step`, then complete the padding and aggregation in `block_reduce_sum`. The latter receives the full lane values of the current round and an offset, and returns a new list of the same length; when a source is out of bounds it keeps the current value, and it must not modify the input. The simulated width can be any positive power of two, and the real CUDA warp width does not change because of it.

The tests first check the two-round results for four lanes value by value, then check the complete two-level reduction. The same total does not mean every round is correct; the tests also observe whether the aggregation function hands the current round to the exchange function, and whether the old state passed in stays unchanged.

| TODO / function | Mechanism to implement | Constraint that must hold | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Generate the next round's state<br>`shuffle_down_sum_step` | Generate `next_lanes` | Every lane reads the same old state; an out-of-bounds source keeps the current value | All elements of two rounds over four lanes, mixed signs, different offsets, and the old list unchanged |
| TODO 2: Split and pad local values<br>`block_reduce_sum` | Generate `lanes` | Each input piece enters exactly one warp, zero-padded at the end to the simulated width | Empty input, 19/32/40 elements, input unchanged |
| TODO 3: Aggregate the local results<br>`block_reduce_sum` | Generate `total` | Each warp's local sum is accumulated exactly once | Multiple warps and different widths, actual exchange calls, and the state sequence |


```python
# This section uses only Python built-in types and operations; no additional imports.

```


```python
def shuffle_down_sum_step(lanes, offset):
    """Simulate one round of shuffle-down and addition, returning a new list without changing the current round's input."""
    width = len(lanes)
    if width == 0 or width & (width - 1):
        raise ValueError("lane列表长度须为正的2的幂")
    if (isinstance(offset, bool) or not isinstance(offset, int)
            or offset <= 0 or offset >= width or offset & (offset - 1)):
        raise ValueError("偏移须为小于宽度的正的2的幂")
    # TODO 1: Form the next-round values for all lanes.
    # next_lanes = ???  # Use lanes, offset, and width; always read from the old list, and an out-of-bounds source does not contribute.
    next_lanes = None
    if next_lanes is None:
        raise NotImplementedError("请完成 TODO 1：next_lanes")
    return next_lanes


def block_reduce_sum(values, warp_width=32):
    """Simulate the local reduction tree, then aggregate the results of each warp; an empty input returns zero."""
    if (isinstance(warp_width, bool) or not isinstance(warp_width, int)
            or warp_width <= 0 or warp_width & (warp_width - 1)):
        raise ValueError("warp_width必须是正的2的幂整数")
    if not values:
        return 0
    partial_sums = []
    for start in range(0, len(values), warp_width):
        # TODO 2: Slice out the current warp's input and pad it to the simulated width.
        # lanes = ???  # Use values, start, and warp_width without changing the caller's input.
        lanes = None
        if lanes is None:
            raise NotImplementedError("请完成 TODO 2：lanes")
        offset = warp_width // 2
        while offset:
            lanes = shuffle_down_sum_step(lanes, offset)
            offset //= 2
        partial_sums.append(lanes[0])
    # TODO 3: Each local sum participates in one final aggregation.
    # total = ???  # Use partial_sums and do not traverse the original input again.
    total = None
    if total is None:
        raise NotImplementedError("请完成 TODO 3：total")
    return total

```

## Tests


```python
def test_block_reduce_sum():
    """Verify the reduction total, unchanged input, tail, multiple warps, and simulated width."""
    cases = (
        ([], 32), ([1, 2, 3, 4], 4), ([3, -2, 7, -9, 5], 4),
        (list(range(19)), 32), (list(range(32)), 32),
        (list(range(40)), 32), ([0.25, -1.5, 2.0], 2), ([-3, 8, 2], 1),
    )
    for values, width in cases:
        before = values.copy()
        assert block_reduce_sum(values, width) == sum(values), (values, width)
        assert values == before
    for invalid_width in (0, -1, 3, True, 2.5):
        try:
            block_reduce_sum([1, 2], invalid_width)
        except ValueError:
            pass
        else:
            raise AssertionError("非法模拟宽度应被拒绝")


def test_shuffle_round_states():
    """Check every round's state lane by lane, rejecting implementations that return only the total or overwrite the old list."""
    cases = (
        ([1, 2, 3, 4], 2, [4, 6, 3, 4]),
        ([4, 6, 3, 4], 1, [10, 9, 7, 4]),
        ([3, -2, 7, -9], 2, [10, -11, 7, -9]),
        ([10, -11, 7, -9], 1, [-1, -4, -2, -9]),
        ([0.25, -1.5], 1, [-1.25, -1.5]),
        (list(range(8)), 4, [4, 6, 8, 10, 4, 5, 6, 7]),
    )
    for lanes, offset, expected in cases:
        before = lanes.copy()
        actual = shuffle_down_sum_step(lanes, offset)
        assert actual == expected, (lanes, offset, actual)
        assert actual is not lanes and lanes == before
    invalid = (([], 1), ([1, 2, 3], 1), ([1, 2, 3, 4], 0),
               ([1, 2, 3, 4], 4), ([1, 2, 3, 4], 3),
               ([1, 2, 3, 4], True), ([1, 2], 0.5))
    for lanes, offset in invalid:
        try:
            shuffle_down_sum_step(lanes, offset)
        except ValueError:
            pass
        else:
            raise AssertionError("非法轮次参数应被拒绝")


def test_reduction_uses_round_states():
    """Observe each round's input on the real reduction path and check that the two warps each start over."""
    original_step = shuffle_down_sum_step
    observed = []

    def record_step(lanes, offset):
        before = list(lanes)
        result = original_step(lanes, offset)
        observed.append((before, offset, list(result)))
        return result

    globals()["shuffle_down_sum_step"] = record_step
    try:
        assert block_reduce_sum([1, 2, 3, 4, 5], 4) == 15
    finally:
        globals()["shuffle_down_sum_step"] = original_step
    assert observed == [
        ([1, 2, 3, 4], 2, [4, 6, 3, 4]),
        ([4, 6, 3, 4], 1, [10, 9, 7, 4]),
        ([5, 0, 0, 0], 2, [5, 0, 0, 0]),
        ([5, 0, 0, 0], 1, [5, 0, 0, 0]),
    ]


test_shuffle_round_states()
test_block_reduce_sum()
test_reduction_uses_round_states()
print("PASS: 8组归约、6组轮次状态、两Warp实际调用及参数约束通过。")

```

---

🛑 **STOP HERE** 🛑

First complete the exercise section, then look at the reference implementation.

## Reference Code and Analysis

### Code


```python
def shuffle_down_sum_step(lanes, offset):
    """Simulate one round of shuffle-down and addition, returning a new list without changing the current round's input."""
    width = len(lanes)
    if width == 0 or width & (width - 1):
        raise ValueError("lane列表长度须为正的2的幂")
    if (isinstance(offset, bool) or not isinstance(offset, int)
            or offset <= 0 or offset >= width or offset & (offset - 1)):
        raise ValueError("偏移须为小于宽度的正的2的幂")
    # TODO 1: Form the next-round values for all lanes.
    # next_lanes = ???  # Use lanes, offset, and width; always read from the old list, and an out-of-bounds source does not contribute.
    next_lanes = [lanes[lane] + lanes[lane + offset] if lane + offset < width
                  else lanes[lane] for lane in range(width)]
    if next_lanes is None:
        raise NotImplementedError("请完成 TODO 1：next_lanes")
    return next_lanes


def block_reduce_sum(values, warp_width=32):
    """Simulate the local reduction tree, then aggregate the results of each warp; an empty input returns zero."""
    if (isinstance(warp_width, bool) or not isinstance(warp_width, int)
            or warp_width <= 0 or warp_width & (warp_width - 1)):
        raise ValueError("warp_width必须是正的2的幂整数")
    if not values:
        return 0
    partial_sums = []
    for start in range(0, len(values), warp_width):
        # TODO 2: Slice out the current warp's input and pad it to the simulated width.
        # lanes = ???  # Use values, start, and warp_width without changing the caller's input.
        lanes = list(values[start:start + warp_width]) + [0] * max(
            0, warp_width - len(values[start:start + warp_width]))
        if lanes is None:
            raise NotImplementedError("请完成 TODO 2：lanes")
        offset = warp_width // 2
        while offset:
            lanes = shuffle_down_sum_step(lanes, offset)
            offset //= 2
        partial_sums.append(lanes[0])
    # TODO 3: Each local sum participates in one final aggregation.
    # total = ???  # Use partial_sums and do not traverse the original input again.
    total = sum(partial_sums)
    if total is None:
        raise NotImplementedError("请完成 TODO 3：total")
    return total

```

### Analysis

#### TODO 1: Read the entire round from the old state

- Each lane adds the old value at the offset position when the source is valid, otherwise keeps its own value, and puts the result into a new list. The two-round states for four lanes should be [4,6,3,4] and [10,9,7,4], not just the total.
- The per-position expectations and the check that the old list stays unchanged jointly constrain the read and update order; checking only the final total would let through alternative implementations that skip rounds and sum directly.

#### TODO 2: Give each input piece a unique owner, then pad the local slots

- Slice out one local input by its start, then zero-pad it to the simulated width; zero does not change the additive reduction, and the local list does not overwrite the caller's input.
- 19 items in 32 slots need 13 zeros of padding, while 40 items are split into 32 items and 8 items; the tail, multi-warp, and unchanged-input cases check the slice ownership and the padding method.

#### TODO 3: Each warp hands over exactly one local sum

- After each local reduction completes, take lane 0 and accumulate these local sums once each; the next piece must start over from its own input and must not inherit the previous piece's state.
- The actual-call observation requires the second piece to start from [5,0,0,0] and checks all rounds plus the final total. This is a CPU state model; it does not verify the device participation mask, shared-memory visibility, or block-level barriers.

## Related Reading

After placing local results into shared memory, you also need to check cooperative reads and writes and visibility.

- [Part 04 · 06 Shared Memory GEMM](./06_CUDA_Shared_Memory_Optimization.md): block-level synchronization between loading, reading, and overwriting.
- [CUDA 12.8: Warp Shuffle](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#warp-shuffle-functions): check the participation mask, source lane, and conditions for synchronized calls.
