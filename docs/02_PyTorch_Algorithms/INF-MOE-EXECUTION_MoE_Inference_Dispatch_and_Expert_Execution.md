# INF-MOE-EXECUTION. MoE Inference Dispatch and Expert Execution | MoE 推理中的词元分组与专家执行

**Difficulty:** Hard | **Environment:** [CPU mainline, GPU optional](#runtime-environment) | **Tags:** `inference optimization`, `MoE`, `expert execution` | **Audience:** learners who understand Top-K routing and need to compare expert execution styles

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/INF-MOE-EXECUTION_MoE_Inference_Dispatch_and_Expert_Execution.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


## Section Guide

The same tokens are sent to the same experts; per-token calls and per-expert batched calls can produce the same output, yet they form matrices of different sizes and different numbers of tasks. During decode, each round has few tokens, so some experts process only one or two rows; during prefill, there are many tokens, and clear load skew may appear among experts.

After rearranging tokens by expert, it is necessary to keep where each row comes from and which route's weight it uses, so that the original order can be restored after the computation ends. This section follows grouping, expert computation, and weighted combination to explain how the execution batch changes, and why fewer activated parameters do not mean a smaller total weight residency.

**Keywords:** `Top-K routing`, `token grouping`, `SwiGLU`, `load skew`, `weighted combination`

<a id="runtime-environment"></a>

## Runtime Environment

- **Basic exercises:** Uses [BASE-CPU](../guide.md#base-cpu), and runs the [Step 4 problem area and tests](#mechanism-practice).
- **GPU measurement:** [Step 5](#gpu-experiment) uses [INF-CUDA-MECHANISM](../topic_discussion/inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart) to compare a real SwiGLU expert layer under fixed routing.

## Prerequisite Reading

Confirm the meaning of expert selection and intra-layer computation first, then compare the execution styles of the same routing result.

- [MoE Router](./06_MoE_Router.md): Top-K expert IDs and normalized routing weights.
- [SwiGLU](./02_SwiGLU_Activation.md): the gated feed-forward computation inside an expert.
- [MoE Parameters and Compute](../01_Hardware_Math_and_Systems/22_MoE_Parameter_and_Compute.md): the difference between total parameters, activated parameters, and weight residency.

## Step 1: From fixed routing to expert batches and original-order output

The experts of a mixture of experts (MoE) are feed-forward networks that can be selected; the router selects the K highest-scoring experts for each token, which is called Top-K routing. The routing weights indicate how much each expert output accounts for, not the parameters of the expert network. The executor can call these experts token by token, or put the assignments of the same expert together and let that expert process a batch of rows. Both approaches need to save the original token positions and the corresponding weights; sorting changes the execution order but does not change the expert selection.

For example, if two tokens each select two experts, four assignments are formed in total. The two inputs of the same token may appear in two different expert batches; when restoring the output, these two contributions need to be added back to the same position rather than overwriting the former with the latter. Empty experts do not participate in the computation, while experts with assignments must cover all valid rows.

![Fixed routing goes through expert grouping, computation, and weighted restoration to obtain the original-order output](../public/02_PyTorch_Algorithms/inf_moe_execution_flow.svg)

## Step 2: Sorting changes the execution order, while weights and token identities stay aligned

Suppose there are $T$ tokens, and each input $x_t$ has $D$ features; each token selects $K$ different experts, and there are $E$ experts in total. The expert numbered $e_{t,j}$ receives the $j$-th route assignment of the $t$-th token, and the weight $g_{t,j}$ is non-negative and sums to 1 for each token. The expert function is denoted $F_e$, and its output still has $D$ features. The original-order output is:

$$
y_t=\sum_{j=0}^{K-1} g_{t,j}F_{e_{t,j}}(x_t),\qquad 0\leq t<T.
$$

Grouping sorts the $TK$ assignments by expert number, and the expert boundaries are obtained by accumulating the assignment counts of each expert. Sorting must move the inputs, the original token positions, and the weights together. After the computation ends, weighting and accumulating back by the original token positions restores the formula above; if only the positions are restored without restoring the weight correspondence, the output shape may still be correct, but the values have already changed.

If two experts output 2 and 6 for the same token, with corresponding weights 0.75 and 0.25, the combined output is 3. Swapping the weights gives 5, and overwriting on write-back leaves only one route. Even if each route's computation is correct, it cannot make up for a broken combination relationship.

| Execution change | Relationship preserved | Boundary easily missed |
| --- | --- | --- |
| Sort by expert | Assignment count, token identity, expert number, and routing weight move as a group | Empty experts still have a zero-length interval |
| Expert batch computation | Each row uses the expert parameters selected originally | All valid assignments are kept within the same expert |
| Restore the original order | Multiple route contributions of the same token are added | Duplicate token positions must not be overwritten |

## Step 3: How token scale and expert skew change the execution cost

In the same round there are $TK$ assignments, but the number of rows each expert actually receives may differ greatly. Let $c_e$ denote the assignment count of expert $e$; then $\sum_e c_e=TK$. The imbalance can be observed by the ratio of the busiest expert's load to the average load across all experts:

$$
I=\frac{\max_e c_e}{TK/E}.
$$

This formula applies to non-empty input; for empty input the statistic is defined as zero by convention. $I$ is a load description, not a GPU latency prediction: sequential execution of experts on a single card, different matrix efficiencies, and cross-card waiting all change the actual elapsed time. Skew sometimes also reduces the number of active experts, so a larger skew alone cannot justify the claim that a single card is slower.

If an implementation assigns work in blocks of $b$ rows, the number of padded rows required by a non-empty expert is $p_e=b\lceil c_e/b\rceil$, and it is zero for an empty expert. The valid-row ratio is $\sum_e c_e/\sum_e p_e$, where $b$ is an assumed row-block width and does not mean that a particular real kernel has adopted this configuration. Skew and padding are two independent costs.

Prefill often provides more tokens at once, while decode provides only the new tokens of active requests each round, so even with the same number of experts and the same Top-K, different expert matrix shapes are formed. Increasing the token count may improve batched computation efficiency while also increasing the workload and input/output movement; activated parameters refer to the parameters involved by the experts selected in this round, not the activation tensors produced by the forward pass. If all expert weights reside on the device, their capacity will not decline proportionally with the number of activations in this round either.

![Load skew and tiled padding are two independent observations](../public/02_PyTorch_Algorithms/inf_moe_load_and_padding.svg)

<a id="mechanism-practice"></a>

## Step 4: Implement expert grouping, weighted restoration, and load statistics

This problem uses a two-dimensional input, fixed Top-K numbers, and weights to reproduce expert execution. The skeleton provides the input checks and the grouped-result structure; you will complete the grouping order and intervals, the weighted output accumulation, and the padding and skew statistics. The tests use an independent per-token loop to check the results, and cover empty experts, empty input, shuffled order, and invalid routing.

| TODO / Function | Mechanism completed by the learner | Constraint that must be satisfied | Test evidence |
| --- | --- | --- | --- |
| TODO 1: Build a reversible grouping by expert<br>`pack_expert_assignments` | Permute tokens, experts, and weights together and establish the intervals | The total assignment count is conserved, and empty-expert intervals are zero | Normal routing keeps all assignments; empty experts and empty input boundaries are correct |
| TODO 2: Restore the token order and combine contributions<br>`combine_expert_outputs` | Accumulate back to the original token positions by weight | Multiple route contributions are added, not overwritten; the output keeps the original token count | Consistent with the per-token reference; the output stays consistent after shuffling the grouped rows |
| TODO 3: Quantify padding and expert load<br>`expert_load_metrics` | Compute block-width padding, valid-row ratio, and skew | Empty experts are not padded; empty input does not divide by zero | Balanced and skewed load comparison; tail block, negative count, and invalid block width |


```python
import torch

```


```python
def _validate_routes(x, expert_ids, route_weights, num_experts):
    """Check the shape, range, and weights of the fixed Top-K routing without changing the routing selection."""
    if x.ndim != 2 or expert_ids.ndim != 2 or route_weights.shape != expert_ids.shape:
        raise ValueError("需要 x=[T,D]、expert_ids/route_weights=[T,K]")
    if expert_ids.shape[0] != x.shape[0] or not 0 < expert_ids.shape[1] <= num_experts:
        raise ValueError("词元数量或 Top-K 不合法")
    if not isinstance(num_experts, int) or isinstance(num_experts, bool) or num_experts <= 0 or expert_ids.dtype != torch.long:
        raise ValueError("专家数量须为正整数，专家编号须为 int64")
    if expert_ids.device.type != "cpu" or route_weights.device.type != "cpu":
        raise ValueError("固定路由元数据使用 CPU 张量")
    if not torch.isfinite(route_weights).all() or (route_weights < 0).any():
        raise ValueError("路由权重须为有限非负数")
    if x.shape[0] and not torch.allclose(route_weights.sum(1), torch.ones(x.shape[0], dtype=route_weights.dtype)):
        raise ValueError("每个词元的路由权重之和须为 1")
    if expert_ids.numel() and ((expert_ids < 0).any() or (expert_ids >= num_experts).any()):
        raise ValueError("专家编号超出范围")
    sorted_ids = expert_ids.sort(dim=1).values
    if sorted_ids.shape[1] > 1 and (sorted_ids[:, 1:] == sorted_ids[:, :-1]).any():
        raise ValueError("同一词元不能重复选择同一专家")


def pack_expert_assignments(x, expert_ids, route_weights, num_experts):
    """Group stably by expert, preserving the original token identity and the corresponding routing weight."""
    _validate_routes(x, expert_ids, route_weights, num_experts)
    token_count, top_k = expert_ids.shape
    flat_experts = expert_ids.reshape(-1)
    flat_tokens = torch.arange(token_count).repeat_interleave(top_k)
    flat_weights = route_weights.reshape(-1)
    # ==========================================
    # TODO 1: Build a reversible grouping by expert
    # ==========================================
    # order = ???  # [T*K]; assignments of the same expert are arranged consecutively, and the original order is kept within the same group
    # token_ids = ???  # [T*K]; the original token position corresponding to each sorted row
    # counts = ???  # [E]; empty experts are kept, and the total equals T*K
    # offsets = ???  # [E+1]; half-open interval boundaries of each expert, with the first item zero
    raise NotImplementedError("TODO 1: 请按专家建立可逆分组")
    return {
        "inputs": x.index_select(0, token_ids.to(x.device)),
        "token_ids": token_ids,
        "expert_ids": flat_experts[order],
        "weights": flat_weights[order],
        "counts": counts,
        "offsets": offsets,
    }


def combine_expert_outputs(expert_outputs, token_ids, route_weights, token_count):
    """Weight and accumulate expert outputs back to the original token positions; duplicate tokens must not be overwritten."""
    if expert_outputs.ndim != 2 or token_count < 0:
        raise ValueError("专家输出须为二维，词元数量不得为负")
    if token_ids.ndim != 1 or route_weights.shape != token_ids.shape or len(token_ids) != len(expert_outputs):
        raise ValueError("分组输出、位置与权重数量须一致")
    if token_ids.dtype != torch.long or (token_ids < 0).any() or (token_ids >= token_count).any():
        raise ValueError("词元位置不合法")
    if not torch.isfinite(route_weights).all() or (route_weights < 0).any():
        raise ValueError("合并权重须为有限非负数")
    if not torch.isfinite(expert_outputs).all():
        raise ValueError("专家输出须为有限值")
    output = expert_outputs.new_zeros((token_count, expert_outputs.shape[1]))
    # ==========================================
    # TODO 2: Restore the token order and combine contributions
    # ==========================================
    # weighted = ???  # [T*K,D]; each row uses its own routing weight
    # output = ???  # [T,D]; multiple route contributions of the same token are accumulated instead of overwritten
    raise NotImplementedError("TODO 2: 请恢复词元顺序并合并贡献")
    return output


def expert_load_metrics(counts, tile_rows):
    """Compute grouping padding and load skew; empty experts are not assigned a computation block."""
    if counts.ndim != 1 or len(counts) == 0 or counts.dtype != torch.long or (counts < 0).any():
        raise ValueError("counts 须为非空、非负的 int64 向量")
    if not isinstance(tile_rows, int) or isinstance(tile_rows, bool) or tile_rows <= 0:
        raise ValueError("tile_rows 须为正整数")
    total = int(counts.sum())
    mean_load = total / len(counts)
    # ==========================================
    # TODO 3: Quantify padding and expert load
    # ==========================================
    # padded = ???  # [E]; non-empty experts are rounded up to the block width, and empty experts stay zero
    # utilization = ???  # ratio of valid assignments to padded assignments; zero when there are no assignments
    # imbalance = ???  # ratio of the busiest expert load to the average load across all experts; zero for empty input
    raise NotImplementedError("TODO 3: 请量化填充与专家负载")
    return {
        "assignments": total,
        "padded_assignments": int(padded.sum()),
        "padding": int(padded.sum()) - total,
        "utilization": utilization,
        "max_over_mean": imbalance,
        "active_experts": int((counts > 0).sum()),
    }

```

## Testing

The tests separately check the grouping identity, the weighted combination, and the load ledger; the expert output reference is computed by an independent per-token loop.


```python
def _routing_fixture():
    """Construct five tokens and four experts, including an empty expert and different routing weights."""
    x = torch.arange(15, dtype=torch.float64).reshape(5, 3) / 10
    ids = torch.tensor([[2, 0], [0, 2], [2, 1], [1, 0], [0, 1]])
    gates = torch.tensor([[0.2, 0.8], [0.7, 0.3], [0.4, 0.6], [0.1, 0.9], [0.5, 0.5]], dtype=torch.float64)
    return x, ids, gates


def _assert_value_error(call):
    """Confirm that invalid input is explicitly rejected instead of producing a result with a usable appearance."""
    try:
        call()
    except ValueError:
        return
    raise AssertionError("应抛出 ValueError")


def test_dispatch_identity_and_empty_experts():
    """Grouping preserves the token, expert, and weight correspondence, and empty-expert intervals have zero length."""
    x, ids, gates = _routing_fixture()
    packed = pack_expert_assignments(x, ids, gates, 4)
    assert packed["counts"].tolist() == [4, 3, 3, 0]
    assert packed["offsets"].tolist() == [0, 4, 7, 10, 10]
    original = [(t, int(ids[t, k]), float(gates[t, k])) for t in range(5) for k in range(2)]
    observed = list(zip(packed["token_ids"].tolist(), packed["expert_ids"].tolist(), packed["weights"].tolist()))
    assert sorted(original) == sorted(observed)
    torch.testing.assert_close(packed["inputs"], x[packed["token_ids"]])
    assert packed["token_ids"][:4].tolist() == [0, 1, 3, 4]


def test_combine_matches_token_reference():
    """Check the multi-expert weighted result and the restoration order with an independent per-token loop."""
    x, ids, gates = _routing_fixture()
    packed = pack_expert_assignments(x, ids, gates, 4)
    expert_factors = torch.tensor([1., 2., 3., 4.], dtype=x.dtype)
    expert_outputs = packed["inputs"] * expert_factors[packed["expert_ids"]].unsqueeze(1)
    actual = combine_expert_outputs(expert_outputs, packed["token_ids"], packed["weights"], len(x))
    expected = torch.zeros_like(x)
    for t in range(len(x)):
        for k in range(ids.shape[1]):
            expected[t] += gates[t, k] * x[t] * expert_factors[ids[t, k]]
    torch.testing.assert_close(actual, expected)
    reverse = torch.arange(len(expert_outputs) - 1, -1, -1)
    reordered = combine_expert_outputs(expert_outputs[reverse], packed["token_ids"][reverse], packed["weights"][reverse], len(x))
    torch.testing.assert_close(reordered, expected)


def test_load_padding_and_skew():
    """Distinguish empty experts, block-width padding, and hotspots; skew does not necessarily increase padding at the same time."""
    balanced = expert_load_metrics(torch.tensor([4, 4, 4, 4]), 4)
    skewed = expert_load_metrics(torch.tensor([16, 0, 0, 0]), 4)
    tail = expert_load_metrics(torch.tensor([5, 3, 0, 0]), 4)
    assert balanced["max_over_mean"] == 1 and skewed["max_over_mean"] == 4
    assert balanced["padding"] == skewed["padding"] == 0
    assert tail["padding"] == 4 and tail["utilization"] == 8 / 12


def test_empty_input_and_invalid_routes():
    """Empty input keeps an empty output; out-of-range experts, duplicate experts, and non-normalized weights must fail."""
    x = torch.empty((0, 3), dtype=torch.float64)
    ids = torch.empty((0, 2), dtype=torch.long)
    gates = torch.empty((0, 2), dtype=torch.float64)
    packed = pack_expert_assignments(x, ids, gates, 4)
    actual = combine_expert_outputs(x, packed["token_ids"], packed["weights"], 0)
    assert actual.shape == (0, 3) and packed["offsets"].tolist() == [0, 0, 0, 0, 0]
    assert expert_load_metrics(torch.zeros(4, dtype=torch.long), 4)["utilization"] == 0
    x, ids, gates = _routing_fixture()
    bad = ids.clone()
    bad[0, 0] = 4
    _assert_value_error(lambda: pack_expert_assignments(x, bad, gates, 4))
    _assert_value_error(lambda: pack_expert_assignments(x, torch.zeros_like(ids), gates, 4))
    _assert_value_error(lambda: pack_expert_assignments(x, ids, gates * 2, 4))
    _assert_value_error(lambda: combine_expert_outputs(x, torch.full((5,), 5), gates[:, 0], 5))
    _assert_value_error(lambda: combine_expert_outputs(x, torch.arange(5), -gates[:, 0], 5))
    _assert_value_error(lambda: combine_expert_outputs(torch.full_like(x, float("nan")), torch.arange(5), gates[:, 0], 5))
    _assert_value_error(lambda: expert_load_metrics(torch.tensor([1, -1]), 4))
    _assert_value_error(lambda: expert_load_metrics(torch.tensor([1, 0]), 0))


test_dispatch_identity_and_empty_experts()
test_combine_matches_token_reference()
test_load_padding_and_skew()
test_empty_input_and_invalid_routes()
print("PASSED: 专家分组、加权恢复、填充与偏斜、空输入和非法路由核对通过。")

```

---

🛑 **STOP HERE**

Complete the problem and run the tests first, then expand the reference code.

<br><br><br><br><br><br><br><br><br><br>

## Reference Code and Analysis

### Code


```python
def _validate_routes(x, expert_ids, route_weights, num_experts):
    """Check the shape, range, and weights of the fixed Top-K routing without changing the routing selection."""
    if x.ndim != 2 or expert_ids.ndim != 2 or route_weights.shape != expert_ids.shape:
        raise ValueError("需要 x=[T,D]、expert_ids/route_weights=[T,K]")
    if expert_ids.shape[0] != x.shape[0] or not 0 < expert_ids.shape[1] <= num_experts:
        raise ValueError("词元数量或 Top-K 不合法")
    if not isinstance(num_experts, int) or isinstance(num_experts, bool) or num_experts <= 0 or expert_ids.dtype != torch.long:
        raise ValueError("专家数量须为正整数，专家编号须为 int64")
    if expert_ids.device.type != "cpu" or route_weights.device.type != "cpu":
        raise ValueError("固定路由元数据使用 CPU 张量")
    if not torch.isfinite(route_weights).all() or (route_weights < 0).any():
        raise ValueError("路由权重须为有限非负数")
    if x.shape[0] and not torch.allclose(route_weights.sum(1), torch.ones(x.shape[0], dtype=route_weights.dtype)):
        raise ValueError("每个词元的路由权重之和须为 1")
    if expert_ids.numel() and ((expert_ids < 0).any() or (expert_ids >= num_experts).any()):
        raise ValueError("专家编号超出范围")
    sorted_ids = expert_ids.sort(dim=1).values
    if sorted_ids.shape[1] > 1 and (sorted_ids[:, 1:] == sorted_ids[:, :-1]).any():
        raise ValueError("同一词元不能重复选择同一专家")


def pack_expert_assignments(x, expert_ids, route_weights, num_experts):
    """Group stably by expert, preserving the original token identity and the corresponding routing weight."""
    _validate_routes(x, expert_ids, route_weights, num_experts)
    token_count, top_k = expert_ids.shape
    flat_experts = expert_ids.reshape(-1)
    flat_tokens = torch.arange(token_count).repeat_interleave(top_k)
    flat_weights = route_weights.reshape(-1)
    # TODO 1: Build a reversible grouping by expert
    order = torch.argsort(flat_experts, stable=True)
    token_ids = flat_tokens[order]
    counts = torch.bincount(flat_experts, minlength=num_experts)
    offsets = torch.cat([torch.zeros(1, dtype=torch.long), counts.cumsum(0)])
    return {
        "inputs": x.index_select(0, token_ids.to(x.device)),
        "token_ids": token_ids,
        "expert_ids": flat_experts[order],
        "weights": flat_weights[order],
        "counts": counts,
        "offsets": offsets,
    }


def combine_expert_outputs(expert_outputs, token_ids, route_weights, token_count):
    """Weight and accumulate expert outputs back to the original token positions; duplicate tokens must not be overwritten."""
    if expert_outputs.ndim != 2 or token_count < 0:
        raise ValueError("专家输出须为二维，词元数量不得为负")
    if token_ids.ndim != 1 or route_weights.shape != token_ids.shape or len(token_ids) != len(expert_outputs):
        raise ValueError("分组输出、位置与权重数量须一致")
    if token_ids.dtype != torch.long or (token_ids < 0).any() or (token_ids >= token_count).any():
        raise ValueError("词元位置不合法")
    if not torch.isfinite(route_weights).all() or (route_weights < 0).any():
        raise ValueError("合并权重须为有限非负数")
    if not torch.isfinite(expert_outputs).all():
        raise ValueError("专家输出须为有限值")
    output = expert_outputs.new_zeros((token_count, expert_outputs.shape[1]))
    # TODO 2: Restore the token order and combine contributions
    weighted = expert_outputs * route_weights.to(expert_outputs.device, expert_outputs.dtype).unsqueeze(1)
    output.index_add_(0, token_ids.to(expert_outputs.device), weighted)
    return output


def expert_load_metrics(counts, tile_rows):
    """Compute grouping padding and load skew; empty experts are not assigned a computation block."""
    if counts.ndim != 1 or len(counts) == 0 or counts.dtype != torch.long or (counts < 0).any():
        raise ValueError("counts 须为非空、非负的 int64 向量")
    if not isinstance(tile_rows, int) or isinstance(tile_rows, bool) or tile_rows <= 0:
        raise ValueError("tile_rows 须为正整数")
    total = int(counts.sum())
    mean_load = total / len(counts)
    # TODO 3: Quantify padding and expert load
    padded = ((counts + tile_rows - 1) // tile_rows) * tile_rows
    utilization = total / int(padded.sum()) if total else 0.0
    imbalance = float(counts.max()) / mean_load if total else 0.0
    return {
        "assignments": total,
        "padded_assignments": int(padded.sum()),
        "padding": int(padded.sum()) - total,
        "utilization": utilization,
        "max_over_mean": imbalance,
        "active_experts": int((counts > 0).sum()),
    }

```

### Analysis

#### TODO 1: Build a reversible grouping by expert

- Every Top-K assignment carries the token identity and the weight; after a stable sort, the same permutation moves all three, and the counts and prefix sums determine the half-open interval of each expert.
- The grouping test checks the original assignment against the three-way relationship after grouping item by item, and checks that the two boundaries of an empty expert are equal, avoiding checking only the output shape.

#### TODO 2: Restore the token order and combine contributions

- A token may have multiple rows of expert output; accumulating by position is required to restore the weighted sum, and ordinary overwriting loses the contributions of other experts.
- The reference test independently loops to compute the expert weighted sum of each token and shuffles the rows to be combined; the two results being consistent shows that the restoration does not depend on the grouping order.

#### TODO 3: Quantify padding and expert load

- Non-empty experts are rounded up to the assumed block width, and empty experts stay zero; the valid-row ratio uses all padded rows as the denominator, and the skew uses the average load across all experts as the denominator.
- The test keeps the counterexample of "skew increases but padding does not increase", and also checks empty input and invalid block width. Here the logical row ledger is computed; the actual execution cost is measured by the device experiment.

<a id="gpu-experiment"></a>

## Step 5: Optional GPU experiment — expert batch execution under fixed routing

Use the same set of SwiGLU expert parameters to compare per-token execution with per-expert batch execution. The fixed routing plan is constructed in advance and reused; the full GPU call includes rearrangement, expert computation, and combination; the plan-construction time is listed separately, and the results are not extrapolated to the full-model benefit under dynamic routing.

| Learning question | Confirmed on CPU | To be confirmed on GPU and used later |
| --- | --- | --- |
| Under the same routing, can per-expert execution reduce small-matrix calls and improve the full-call time? | Grouping identity, weighted output, empty experts, and the logical load ledger | Actual linear calls and CUDA path, output error, latency, and extra peak; later re-measure together with expert parallelism or model components |

### 5.1 Environment and fixed workload

Use [INF-CUDA-MECHANISM](../topic_discussion/inference_optimization/quickstart.md#inf-cuda-mechanism-quickstart), and complete that Profile pre-check first. The input and expert weights are generated from a fixed seed, with no external model or data download; see the [inference experiment asset table](../topic_discussion/inference_optimization/experiment_assets.md#moe-execution) for registration.

| Configuration layer | Content that must be stated | Modification rule |
| --- | --- | --- |
| Runtime environment | Single GPU, native BF16, INF-CUDA-MECHANISM | When the pre-check fails, save the failure record and do not time |
| Model / data source | Eight SwiGLU experts with dual projection gates and a single output projection; fixed random weights and input | Do not claim task quality; the model layer identity and seed are recorded with the results |
| Workload | 1/16/128 tokens; fixed routing that is balanced or concentrated on two experts | After the scale or routing is modified, old matrices cannot be combined |
| Paired variable | Per-token per-expert → batch execution of the same expert | The weights, routing, precision, and combination semantics are the same; this is not a dedicated grouped GEMM kernel |
| Measurement method | Alternating order, multiple timing rounds, error, linear calls, and CUDA events | CPU plan construction is counted separately; the logical padding ledger is not a measurement of actual kernel padding |
| Result asset | JSON under benchmarks/results/inf_moe_execution at the repository root | real_gpu uses a unique label; existing results are not overwritten |


```python
RUN_MODE = "dry_run"  # Default is dry_run: only print the plan; change to real_gpu to execute the device matrix.
RUN_LABEL = "default"  # Default is default; for a real measurement change it to a unique label and keep existing results.
PROFILE = "INF-CUDA-MECHANISM"  # Default mechanism Profile; do not mix it with serving backends.
TOKEN_COUNTS = (1, 16, 128)  # Default three token tiers; changing them changes the expert matrix row count and the total work.
ROUTING_CASES = ("balanced", "skewed")  # Default balanced and hotspot routing; the two execution paths use the same routing.
NUM_EXPERTS = 8  # Default eight resident experts; increasing it raises weight capacity.
TOP_K = 2  # Default two different experts per token; must satisfy 1 <= TOP_K <= NUM_EXPERTS.
HIDDEN_SIZE = 512  # Default input/output width; increasing it adds projection computation and weights.
FFN_SIZE = 1536  # Default expert intermediate width; increasing it raises computation and workspace requirements.
SEED = 42  # Default fixed seed; both paths share the same instance.
TILE_ROWS = 16  # Default logical row-block width, used only for the padding ledger; does not declare actual kernel tiling.
WARMUP = 3  # Default three warmups per path, not counted in steady-state samples.
ITERATIONS = 5  # Default five executions per measurement, averaged per call.
REPEATS = 3  # Default three alternating-order rounds; results keep each round's samples.
ATOL = 0.02  # Default absolute error tolerance for comparing the fixed BF16 expert layer.
RTOL = 0.02  # Default relative error tolerance; does not replace task quality.
MINIMUM_SPEEDUP = 1.05  # Default: accept this tier as a candidate only when the host-visible median of the full call speeds up by at least 5%.
RESULTS_DIR = "benchmarks/results/inf_moe_execution"  # Default repository-root-relative path; does not change with the notebook working directory.

```

### 5.2 Execute and save JSON

Run the problem area or the reference implementation first, then execute this cell. dry_run does not initialize CUDA and does not save performance results; real_gpu checks for a unique label, measures the two paths alternately, and keeps failed tiers.


```python
import json
import math
import statistics
import time
from pathlib import Path

from tools.notebook_runtime import failure_record
from tools.project_runtime import environment_preflight, resolve_project_root, runtime_snapshot, save_json_record_once


def _make_gpu_case(token_count, routing):
    """Generate a SwiGLU expert layer with the same weights; the routing is fixed, and the full call includes GPU rearrangement and combination."""
    generator = torch.Generator().manual_seed(SEED)
    x_cpu = torch.randn(token_count, HIDDEN_SIZE, generator=generator)
    slots = torch.arange(TOP_K).expand(token_count, -1)
    ids = (torch.arange(token_count).unsqueeze(1) + slots) % NUM_EXPERTS if routing == "balanced" else slots.clone()
    gates = torch.full((token_count, TOP_K), 1.0 / TOP_K)
    started = time.perf_counter()
    plan = pack_expert_assignments(x_cpu, ids, gates, NUM_EXPERTS)
    preparation_ms = (time.perf_counter() - started) * 1000
    device, dtype = "cuda", torch.bfloat16
    x = x_cpu.to(device=device, dtype=dtype)
    experts = []
    for _ in range(NUM_EXPERTS):
        gate = torch.randn(FFN_SIZE, HIDDEN_SIZE, generator=generator) / HIDDEN_SIZE ** 0.5
        up = torch.randn(FFN_SIZE, HIDDEN_SIZE, generator=generator) / HIDDEN_SIZE ** 0.5
        down = torch.randn(HIDDEN_SIZE, FFN_SIZE, generator=generator) / FFN_SIZE ** 0.5
        experts.append(tuple(w.to(device=device, dtype=dtype) for w in (gate, up, down)))
    token_ids = plan["token_ids"].to(device)
    route_weights = plan["weights"].to(device)
    offsets = plan["offsets"].tolist()

    def expert_forward(rows, expert):
        """Execute three linear mappings and the gated activation; the baseline and the candidate share the weights."""
        gate, up, down = experts[expert]
        return torch.nn.functional.linear(
            torch.nn.functional.silu(torch.nn.functional.linear(rows, gate))
            * torch.nn.functional.linear(rows, up), down
        )

    def tokenwise():
        """Execute per token and per expert, preserving the Top-K weighted semantics."""
        result = torch.zeros((token_count, HIDDEN_SIZE), device=device, dtype=torch.float32)
        for token in range(token_count):
            for slot in range(TOP_K):
                expert = int(ids[token, slot])
                value = expert_forward(x[token:token + 1], expert)[0]
                result[token].add_(value.float() * float(gates[token, slot]))
        return result

    def grouped():
        """Each non-empty expert processes one batch; includes input rearrangement and weighted output restoration."""
        packed_input = x.index_select(0, token_ids)
        values = torch.empty_like(packed_input)
        for expert in range(NUM_EXPERTS):
            start, end = offsets[expert:expert + 2]
            if start != end:
                values[start:end] = expert_forward(packed_input[start:end], expert)
        result = torch.zeros((token_count, HIDDEN_SIZE), device=device, dtype=torch.float32)
        result.index_add_(0, token_ids, values.float() * route_weights.unsqueeze(1))
        return result

    return {"tokenwise": tokenwise, "grouped": grouped}, plan, preparation_ms


def _measure_call(call):
    """The synchronization boundary covers the full call; record the host-visible time and the device event time separately."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    wall_start = time.perf_counter()
    start.record()
    for _ in range(ITERATIONS):
        output = call()
        del output
    end.record()
    torch.cuda.synchronize()
    return {
        "wall_ms": (time.perf_counter() - wall_start) * 1000 / ITERATIONS,
        "cuda_ms": start.elapsed_time(end) / ITERATIONS,
        "extra_peak_mb": (torch.cuda.max_memory_allocated() - before) / 1024 ** 2,
    }


def _execution_trace(call):
    """Record the actual number of linear calls and the CUDA event names outside of timing."""
    with torch.profiler.profile(activities=[
        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA
    ]) as prof:
        output = call()
        torch.cuda.synchronize()
    del output
    linear_calls = sum(event.count for event in prof.key_averages() if event.key == "aten::linear")
    cuda_names = sorted({event.name for event in prof.events() if str(event.device_type).endswith("CUDA")})
    return {"linear_calls": linear_calls, "cuda_kernel_names": cuda_names, "cuda_event_observed": bool(cuda_names)}


def run_moe_matrix():
    """Alternately measure three token scales and two fixed routings, without outputting model quality or serving-benefit conclusions."""
    preflight = environment_preflight(
        torch, environment_profile=PROFILE, require_gpu=True, require_native_bf16=True
    )
    result = {
        "schema_version": "moe-inference-execution/v1",
        "semantic_id": "INF-MOE-EXECUTION", "run_label": RUN_LABEL,
        "runtime": runtime_snapshot(torch), "preflight": preflight,
        "evidence_level": "local_mechanism_benchmark",
        "scope": "fixed-routing single-GPU SwiGLU expert layer; CPU dispatch plan prepared once",
        "workload": {"version": 1, "tokens": list(TOKEN_COUNTS), "routes": list(ROUTING_CASES),
                     "experts": NUM_EXPERTS, "top_k": TOP_K, "hidden": HIDDEN_SIZE,
                     "ffn": FFN_SIZE, "seed": SEED, "dtype": "bfloat16",
                     "warmup": WARMUP, "iterations": ITERATIONS, "repeats": REPEATS},
        "thresholds": {"minimum_speedup": MINIMUM_SPEEDUP, "atol": ATOL, "rtol": RTOL},
        "cases": [], "failure": None,
    }
    if not preflight["ready"]:
        raise RuntimeError("环境预检失败：" + str(preflight["reasons"]))
    with torch.inference_mode():
        for token_count in TOKEN_COUNTS:
            for routing in ROUTING_CASES:
                case = {"tokens": token_count, "routing": routing, "status": "failed",
                        "decision": "reject", "failure": None}
                calls = None
                try:
                    calls, plan, preparation_ms = _make_gpu_case(token_count, routing)
                    expected, actual = calls["tokenwise"](), calls["grouped"]()
                    case["max_abs_error"] = float((expected - actual).abs().max())
                    case["finite"] = bool(torch.isfinite(expected).all() and torch.isfinite(actual).all())
                    if not case["finite"]:
                        raise ValueError("候选或基线出现非有限输出")
                    torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
                    del expected, actual
                    for _ in range(WARMUP):
                        for call in calls.values():
                            call()
                    del call
                    samples = {name: [] for name in calls}
                    for repeat in range(REPEATS):
                        order = ("tokenwise", "grouped") if repeat % 2 == 0 else ("grouped", "tokenwise")
                        for name in order:
                            samples[name].append(_measure_call(calls[name]))
                    metrics = {
                        name: {"median_wall_ms": statistics.median(r["wall_ms"] for r in rows),
                               "median_cuda_ms": statistics.median(r["cuda_ms"] for r in rows),
                               "max_extra_peak_mb": max(r["extra_peak_mb"] for r in rows),
                               "samples": rows}
                        for name, rows in samples.items()
                    }
                    traces = {name: _execution_trace(call) for name, call in calls.items()}
                    active = int((plan["counts"] > 0).sum())
                    path_confirmed = (
                        traces["tokenwise"]["linear_calls"] == 3 * token_count * TOP_K
                        and traces["grouped"]["linear_calls"] == 3 * active
                        and all(trace["cuda_event_observed"] for trace in traces.values())
                    )
                    speedup = metrics["tokenwise"]["median_wall_ms"] / metrics["grouped"]["median_wall_ms"]
                    case.update({
                        "status": "measured", "metrics": metrics, "traces": traces,
                        "path_confirmed": path_confirmed, "speedup": speedup,
                        "cpu_plan_once_ms": preparation_ms,
                        "load": expert_load_metrics(plan["counts"], TILE_ROWS),
                        "decision": "accept" if path_confirmed and speedup >= MINIMUM_SPEEDUP else "tune",
                        "next_action": "复测动态路由计划与目标模型层；当前只覆盖固定路由计划复用"
                        if path_confirmed else "先检查 profiler 事件和实际线性调用数量",
                    })
                except Exception as error:
                    case["failure"] = failure_record("case", error)
                finally:
                    calls = None
                    try:
                        torch.cuda.empty_cache()
                    except Exception as cleanup_error:
                        case["cleanup_failure"] = failure_record("cleanup", cleanup_error)
                result["cases"].append(case)
    if any(case["failure"] for case in result["cases"]):
        result["failure"] = {"stage": "matrix", "message": "存在失败档位，读取各档 failure"}
    return result


if not TOKEN_COUNTS or any(not isinstance(t, int) or isinstance(t, bool) or t <= 0 for t in TOKEN_COUNTS):
    raise ValueError("TOKEN_COUNTS 须包含正整数")
if len(set(TOKEN_COUNTS)) != len(TOKEN_COUNTS) or len(set(ROUTING_CASES)) != len(ROUTING_CASES):
    raise ValueError("矩阵档位不得重复")
if not ROUTING_CASES or not set(ROUTING_CASES) <= {"balanced", "skewed"}:
    raise ValueError("路由只能选择 balanced / skewed")
if not all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in (
    NUM_EXPERTS, TOP_K, HIDDEN_SIZE, FFN_SIZE, TILE_ROWS, WARMUP, ITERATIONS, REPEATS
)) or TOP_K > NUM_EXPERTS or REPEATS < 2:
    raise ValueError("层规模和计时次数须为正整数，Top-K 不超过专家数，至少两轮测量")
if not all(math.isfinite(v) and v > 0 for v in (ATOL, RTOL, MINIMUM_SPEEDUP)):
    raise ValueError("误差与速度门槛须为有限正数")
if RUN_MODE not in {"dry_run", "real_gpu"}:
    raise ValueError("RUN_MODE 仅支持 dry_run / real_gpu")
if RUN_MODE == "dry_run":
    print({"status": "planned", "profile": PROFILE,
           "tokens": TOKEN_COUNTS, "routing": ROUTING_CASES,
           "workload": [NUM_EXPERTS, TOP_K, HIDDEN_SIZE, FFN_SIZE],
           "note": "未初始化 CUDA、未执行 GPU；固定路由计划构造成本单列"})
else:
    import re
    if RUN_LABEL == "default" or re.fullmatch(r"[A-Za-z0-9_-]+", RUN_LABEL) is None:
        raise ValueError("真实实验须设置仅含字母、数字、下划线或连字符的唯一 RUN_LABEL")
    output_path = resolve_project_root() / RESULTS_DIR / f"moe_execution_{RUN_LABEL}.json"
    if output_path.exists():
        raise FileExistsError(f"结果已存在，请更换 RUN_LABEL：{output_path}")
    try:
        report = run_moe_matrix()
    except Exception as error:
        report = {"schema_version": "moe-inference-execution/v1",
                  "semantic_id": "INF-MOE-EXECUTION", "run_label": RUN_LABEL,
                  "evidence_level": "execution_failed", "cases": [],
                  "failure": failure_record("preflight_or_matrix", error)}
    save_json_record_once(output_path, report)
    print({"result_path": str(output_path), "failure": report["failure"], "cases": len(report["cases"])})

```

### 5.3 Read the results

Read the results for the existing label, and inspect the status, path, error, and call cost for each tier; the experiment is not re-run here.


```python
import json
from tools.project_runtime import resolve_project_root

read_path = resolve_project_root() / RESULTS_DIR / f"moe_execution_{RUN_LABEL}.json"
if not read_path.exists():
    print({"status": "not_measured", "result_path": str(read_path)})
else:
    saved = json.loads(read_path.read_text(encoding="utf-8"))
    if saved.get("schema_version") != "moe-inference-execution/v1" or saved.get("run_label") != RUN_LABEL:
        raise ValueError("结果版本或标签不匹配")
    print({key: saved.get(key) for key in ("schema_version", "run_label", "runtime", "workload", "thresholds", "evidence_level", "failure")})
    workload = saved.get("workload", {})
    expected_cases = {(t, r) for t in workload.get("tokens", []) for r in workload.get("routes", [])}
    actual_cases = [(r["tokens"], r["routing"]) for r in saved["cases"]]
    if len(actual_cases) != len(set(actual_cases)) or set(actual_cases) != expected_cases:
        raise ValueError("矩阵档位缺失、重复或与保存的工作负载不一致")
    for row in saved["cases"]:
        print({"tokens": row["tokens"], "routing": row["routing"], "status": row["status"],
               "path_confirmed": row.get("path_confirmed"), "error": row.get("max_abs_error"),
               "speedup": row.get("speedup"), "decision": row["decision"],
               "cpu_plan_once_ms": row.get("cpu_plan_once_ms"), "failure": row["failure"]})
        for name, metrics in row.get("metrics", {}).items():
            print({"candidate": name, **metrics, "trace": row["traces"][name]})

```

### 5.4 Interpret the evidence and make decisions

First check whether all tiers succeed, whether the outputs are within tolerance, and whether the actual linear calls and CUDA events match the two paths, then compare the full-call times. Each tier decides separately whether to adopt or adjust; no benefit at a low token count is also a valid result.

| Observation item | Field read | Current result | Interpretation and action |
| --- | --- | --- | --- |
| Run and protocol | failure, workload, runtime | To be verified | Same routing, weights, and precision; the plan-reuse condition is kept with the results |
| Mechanism and path | traces, path_confirmed | To be verified | The per-token path corresponds to three times the assignment count in linear calls, and the grouped path corresponds to three times the number of active experts; check the real CUDA events |
| Correctness | max_abs_error, finite | To be verified | When the tolerance is exceeded or values are non-finite, reject the candidate and locate the grouping, expert computation, or combination |
| Resource and performance | metrics, speedup, cpu_plan_once_ms | To be verified | The full call includes GPU rearrangement and combination, and plan construction is counted separately; do not merge cold start with steady state |
| Evidence and decision | decision, next_action | To be verified | Accept the local candidate only when the tier is correct, the path is confirmed, and the speedup threshold is met; measure the dynamic plan and real components later |

## Related Reading

Continue from single-card execution to cross-card placement and communication, or put this section's local path back into the model forward pass for comparison.

- [MoE Expert Parallel](./46_MoE_Expert_Parallel.md): expert placement, cross-card dispatch, and return.
- [Inference Fusion and Execution Dispatch](./INF-EXECUTION-DISPATCH_Inference_Fusion_and_Backend_Dispatch.md): actual paths and fallback.
- [MoE Expert Parallel Project](./80_MoE_Expert_Parallel_Benchmark.md): comparison of local, balanced cross-card, and skewed routing.
- [PyTorch index_add_](https://docs.pytorch.org/docs/stable/generated/torch.Tensor.index_add_.html): accumulation by index; the floating-point accumulation order on the device may affect the last-bit error.
