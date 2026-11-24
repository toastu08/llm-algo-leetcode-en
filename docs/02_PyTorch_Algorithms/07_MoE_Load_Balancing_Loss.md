# 07. MoE Load Balancing Loss | MoE 负载均衡损失

**Difficulty:** Hard | **Environment:** CPU-first | **Tags:** `model structure`, `MoE`, `load balancing` | **Audience:** learners of model structure

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/07_MoE_Load_Balancing_Loss.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

The router from the previous section can already assign tokens to Top-K experts, but during training it may quickly learn to be lopsided: a large number of tokens are sent to a few experts, while the other experts never receive samples for a long time. In this way MoE nominally has many parameters but in practice degenerates into a few overloaded experts and the remaining idle experts.

The load balancing mechanism must feed routing concentration back to the router: the auxiliary loss constrains both the average preference and the actual assignment through gradients, while the auxiliary-loss-free path adjusts the selection bias for the next round according to the historical load. This section compares the two feedback paths and tracks their relationship with capacity overflow, training quality, and routing stability.

**Keywords:** `MoE`, `load balancing`, `auxiliary loss`

---
## Prerequisite Reading

**Overview:** First understand how the router retains the full probabilities, selects the Top-K experts, and completes renormalization; then compare "preference" and "actual assignment" from the perspective of a batch.

- [06. MoE Router](../02_PyTorch_Algorithms/06_MoE_Router.md)
- Optional review: [15. End-to-End Fine-Tuning Experiment](../02_PyTorch_Algorithms/15_End_to_End_Fine_Tuning_Experiment.md) (use when you need to review how the auxiliary loss enters the total training loss)

### Step 1: Correct routing is not enough — expert congestion must also be avoided

A Top-K router can select experts for an individual token, but it does not guarantee that tokens are evenly distributed within a batch or across multiple training update steps. If most tokens are concentrated on a few experts for a long time, capacity overflow, queuing, cross-GPU communication, and synchronization long tails are all amplified; a balancing mechanism needs to feed this system risk back to the router.

| Observation level | Question to answer | Corresponding signal |
|---|---|---|
| Individual token | Which experts does it prefer | Full probabilities and Top-K expert indices |
| A batch | Whether preference and actual assignment are concentrated | `P_i`, `f_i`, expert counts |
| Multiple steps | Whether the hotspot persists and whether it oscillates | Moving statistics, changes in routing bias |
| System execution | Which experts reach capacity first | Expert capacity, capacity overflow, waiting, and communication payload |

![MoE load balancing: making routing truly trainable](../public/02_PyTorch_Algorithms/07_moe_balance.svg)

### Step 2: Observe routing through three kinds of distributions: preference, dispatch, and capacity

Load balancing needs to look at at least three quantities at the same time: `P_i` is the average probability mass that the router assigns to expert $i$, `f_i` is the proportion of times the expert is actually selected by Top-K, and expert capacity and capacity overflow indicate whether these tokens can still be accepted during execution. Looking at only one of them may hide problems such as "probabilities look uniform but the discrete selection is concentrated" or "the assignment is acceptable but the capacity configuration is still insufficient".

| Quantity | Source | Question answered |
|---|---|---|
| $P_i$ | Token mean of the probabilities of all experts | Is the router's average preference concentrated |
| $f_i$ | Number of occurrences of the Top-K expert indices | Is the actual assignment concentrated |
| Capacity utilization | Accepted count / expert capacity | Is expert slot utilization balanced |
| Overflow rate | Assignments exceeding capacity | Is rerouting, dropping, or capacity expansion needed |

![Preference, dispatch, and capacity signals of MoE routing](../public/02_PyTorch_Algorithms/07_router_distributions.svg)

### Step 3: Different feedback paths of the auxiliary loss and auxiliary-loss-free balancing

The classic auxiliary loss puts the average preference $P_i$ and the actual assignment $f_i$ into the training objective: the penalty grows when preference and dispatch are both concentrated. It directly affects the gradient, so an overly large coefficient may interfere with the main task. Another class of auxiliary-loss-free balancing methods does not add an extra term to the main loss, but instead dynamically adjusts the expert selection bias according to the historical load; this reduces the loss coupling but introduces extra state, update cadence, and stability issues. Capacity fallback only protects the executability of the current batch and cannot replace long-term balancing.

$$
P_i=\frac{1}{T}\sum_t p_{t,i},\qquad
f_i=\frac{1}{TK}\sum_t\mathbf{1}_{i\in\operatorname{TopK}(p_t)},\qquad
L_{balance}=\alpha E\sum_i f_iP_i.
$$

| Path | Where the feedback enters | Advantage | What to watch for |
|---|---|---|---|
| Auxiliary loss | Total training loss and gradients | The mechanism is direct and the statistics are clear | The coefficient affects the main task; balance does not mean the semantic routing is correct |
| Auxiliary-loss-free balancing | Routing selection bias or control state | Does not directly rewrite the main task loss | Bias updates may oscillate; capacity overflow and quality still need monitoring |
| Capacity fallback | Rerouting or dropping during execution | Protects single-step executability | Cannot replace long-term routing training |

### Step 4: Code design and the batch-level load balancing loss

This problem first computes `P_i`, `f_i`, and the auxiliary loss from the full probabilities and the Top-K indices, then performs one step of auxiliary-loss-free bias update using the expert counts. The two functions share the load statistics, but they act on the training loss and the next round of routing bias respectively.

| TODO / Function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|---|---|---|---|
| TODO 1 · `compute_load_balancing_loss` | Aggregate the average routing probability `P_i` of each expert | Take the mean along the token dimension from the full probabilities | `P_i` sums to 1 |
| TODO 2 · `compute_load_balancing_loss` | Count the actual assignment proportion `f_i` of each expert | Count by Top-K indices and normalize by the total number of assignments | `f_i` sums to 1; concentrated routing can be identified |
| TODO 3 · `compute_load_balancing_loss` | Compute the auxiliary balancing loss | Use `P_i` and `f_i` over the same expert dimension | Uniform routing is lower than concentrated routing |
| TODO 4 · `update_router_bias` | Update the expert bias according to the load error | Overloaded experts get a lower bias, underloaded experts get a higher bias | Balanced load is unchanged; the update direction is correct |

```python
import torch
import torch.nn.functional as F

```


```python
def compute_load_balancing_loss(
    router_probs: torch.Tensor,
    selected_experts: torch.Tensor,
    num_experts: int,
    top_k: int,
    alpha: float = 0.01,
    return_stats: bool = False,
):
    """Compute the batch-level load balancing auxiliary loss of a Top-K MoE."""
    if router_probs.ndim != 2 or selected_experts.ndim != 2:
        raise ValueError('router_probs 与 selected_experts 都必须是二维张量')
    total_tokens, probability_experts = router_probs.shape
    if total_tokens == 0 or probability_experts != num_experts:
        raise ValueError('router_probs 的 token 数与专家维必须有效')
    if selected_experts.shape != (total_tokens, top_k):
        raise ValueError('selected_experts 必须是 [tokens, top_k]')
    if not 0 < top_k <= num_experts:
        raise ValueError('top_k 必须在 1 到 num_experts 之间')
    if selected_experts.dtype != torch.long:
        raise ValueError('selected_experts 必须为 torch.long')
    if torch.any((selected_experts < 0) | (selected_experts >= num_experts)):
        raise ValueError('selected_experts 含越界专家索引')

    # ==========================================
    # TODO 1: Compute the average routing probability P_i of each expert.
    # ==========================================
    # P_i = ???
    raise NotImplementedError('TODO 1：请汇总完整概率分布')

    # ==========================================
    # TODO 2: Compute the actual assignment proportion f_i of each expert.
    # ==========================================
    # expert_mask = ???
    # tokens_per_expert = ???
    # f_i = ???
    raise NotImplementedError('TODO 2：请统计 Top-K 分配比例')

    # ==========================================
    # TODO 3: Compute the load balancing auxiliary loss.
    # ==========================================
    # aux_loss = ???
    raise NotImplementedError('TODO 3：请计算辅助损失')
    return (aux_loss, P_i, f_i) if return_stats else aux_loss


def update_router_bias(
    expert_counts: torch.Tensor, router_bias: torch.Tensor, step_size: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Perform one step of auxiliary-loss-free routing bias update based on this round's expert load."""
    if expert_counts.ndim != 1 or router_bias.shape != expert_counts.shape:
        raise ValueError('expert_counts 与 router_bias 必须是一维同形张量')
    if torch.any(expert_counts < 0) or step_size <= 0:
        raise ValueError('专家计数不能为负，step_size 必须为正数')

    # ==========================================
    # TODO 4: Compute the load error relative to the mean, and update the bias in the direction that counteracts congestion.
    # ==========================================
    # load_error = ???
    # updated_bias = ???
    raise NotImplementedError('TODO 4：请完成无辅助偏置反馈')
    return updated_bias, load_error
```


```python
# Test design: verify uniform routing, concentrated routing, preference/dispatch mismatch, and the input contract separately.
# Each test corresponds to one class of batch-level routing phenomenon, avoiding mixing all checks into a single large test.


def test_uniform_routing_statistics():
    """Uniform preference and uniform assignment should yield the theoretical baseline loss."""
    num_experts, top_k, num_tokens, alpha = 8, 2, 80, 0.01
    selected = torch.tensor(
        [[(2 * i) % num_experts, (2 * i + 1) % num_experts] for i in range(num_tokens)],
        dtype=torch.long,
    )
    probs = torch.full((num_tokens, num_experts), 1 / num_experts)
    loss, P_i, f_i = compute_load_balancing_loss(probs, selected, num_experts, top_k, alpha, True)
    assert torch.allclose(P_i, torch.full((num_experts,), 1 / num_experts))
    assert torch.allclose(f_i, torch.full((num_experts,), 1 / num_experts))
    assert torch.allclose(loss, torch.tensor(alpha), atol=1e-6)


def test_concentrated_routing_has_larger_penalty():
    """Routing concentrated on a few experts should produce a larger balancing penalty."""
    num_experts, top_k, num_tokens, alpha = 8, 2, 80, 0.01
    selected = torch.tensor([[0, 1]] * num_tokens, dtype=torch.long)
    probs = torch.zeros(num_tokens, num_experts)
    probs[:, :2] = 0.5
    concentrated = compute_load_balancing_loss(probs, selected, num_experts, top_k, alpha)
    uniform = torch.tensor(alpha)
    assert concentrated > uniform * 2


def test_preference_and_dispatch_can_differ():
    """Even when the probability preference is uniform, the discrete assignment can still be concentrated."""
    num_experts, top_k, num_tokens = 8, 2, 40
    probs = torch.full((num_tokens, num_experts), 1 / num_experts)
    selected = torch.tensor([[0, 1]] * num_tokens, dtype=torch.long)
    _, P_i, f_i = compute_load_balancing_loss(probs, selected, num_experts, top_k, return_stats=True)
    assert torch.allclose(P_i, torch.full((num_experts,), 1 / num_experts))
    assert torch.allclose(f_i[:2], torch.tensor([0.5, 0.5]))
    assert torch.allclose(f_i[2:], torch.zeros(num_experts - 2))


def test_bias_feedback_moves_away_from_overloaded_experts():
    """The bias of overloaded experts should decrease, and the bias of underloaded experts should increase."""
    counts = torch.tensor([8.0, 4.0, 2.0, 2.0])
    bias = torch.zeros(4)
    updated, error = update_router_bias(counts, bias, step_size=0.1)
    assert error[0] > 0 and updated[0] < 0
    assert error[2] < 0 and updated[2] > 0
    balanced, balanced_error = update_router_bias(torch.ones(4), bias, step_size=0.1)
    assert torch.allclose(balanced, bias)
    assert torch.allclose(balanced_error, torch.zeros(4))


def test_load_balance_input_contract():
    """The input must be rejected when the shape, type, index, or Top-K is invalid."""
    probs = torch.full((4, 4), 0.25)
    selected = torch.tensor([[0, 1]] * 4, dtype=torch.long)
    invalid_cases = [
        (probs[:, :3], selected, 4, 2),
        (probs, selected.float(), 4, 2),
        (probs, torch.tensor([[0, 4]] * 4), 4, 2),
        (probs, selected, 4, 0),
    ]
    for args in invalid_cases:
        try:
            compute_load_balancing_loss(*args)
        except ValueError:
            continue
        raise AssertionError('非法路由输入应被拒绝')


def run_load_balance_tests():
    """Run all tests for the load statistics, the auxiliary loss, and the bias feedback."""
    test_uniform_routing_statistics()
    test_concentrated_routing_has_larger_penalty()
    test_preference_and_dispatch_can_differ()
    test_bias_feedback_moves_away_from_overloaded_experts()
    test_load_balance_input_contract()
    print('✅ 负载均衡：辅助损失、偏置反馈与输入契约测试通过')


try:
    run_load_balance_tests()
except NotImplementedError:
    print('请先完成 TODO 1–4，再运行测试。')
    raise
```

🛑 **STOP HERE** 🛑

Please complete TODO 1–4 independently and pass the tests, then expand the reference code and explanation.

## Reference Code and Explanation

### Code


```python
def compute_load_balancing_loss(
    router_probs: torch.Tensor,
    selected_experts: torch.Tensor,
    num_experts: int,
    top_k: int,
    alpha: float = 0.01,
    return_stats: bool = False,
):
    """Compute the batch-level load balancing auxiliary loss of a Top-K MoE."""
    if router_probs.ndim != 2 or selected_experts.ndim != 2:
        raise ValueError('router_probs 与 selected_experts 都必须是二维张量')
    total_tokens, probability_experts = router_probs.shape
    if total_tokens == 0 or probability_experts != num_experts:
        raise ValueError('router_probs 的 token 数与专家维必须有效')
    if selected_experts.shape != (total_tokens, top_k):
        raise ValueError('selected_experts 必须是 [tokens, top_k]')
    if not 0 < top_k <= num_experts:
        raise ValueError('top_k 必须在 1 到 num_experts 之间')
    if selected_experts.dtype != torch.long:
        raise ValueError('selected_experts 必须为 torch.long')
    if torch.any((selected_experts < 0) | (selected_experts >= num_experts)):
        raise ValueError('selected_experts 含越界专家索引')

    # ==========================================
    # TODO 1: Compute the average routing probability P_i of each expert.
    # ==========================================
    # P_i = ???
    P_i = router_probs.mean(dim=0)

    # ==========================================
    # TODO 2: Compute the actual assignment proportion f_i of each expert.
    # ==========================================
    # expert_mask = ???
    # tokens_per_expert = ???
    # f_i = ???
    expert_mask = F.one_hot(selected_experts, num_classes=num_experts)
    tokens_per_expert = expert_mask.sum(dim=(0, 1)).float()
    f_i = tokens_per_expert / (total_tokens * top_k)

    # ==========================================
    # TODO 3: Compute the load balancing auxiliary loss.
    # ==========================================
    # aux_loss = ???
    aux_loss = alpha * num_experts * (f_i * P_i).sum()
    return (aux_loss, P_i, f_i) if return_stats else aux_loss


def update_router_bias(
    expert_counts: torch.Tensor, router_bias: torch.Tensor, step_size: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Perform one step of auxiliary-loss-free routing bias update based on this round's expert load."""
    if expert_counts.ndim != 1 or router_bias.shape != expert_counts.shape:
        raise ValueError('expert_counts 与 router_bias 必须是一维同形张量')
    if torch.any(expert_counts < 0) or step_size <= 0:
        raise ValueError('专家计数不能为负，step_size 必须为正数')

    # ==========================================
    # TODO 4: Compute the load error relative to the mean, and update the bias in the direction that counteracts congestion.
    # ==========================================
    # load_error = ???
    # updated_bias = ???
    mean_load = expert_counts.float().mean()
    load_error = (expert_counts.float() - mean_load) / mean_load.clamp_min(1.0)
    updated_bias = router_bias - step_size * load_error.to(router_bias.dtype)
    return updated_bias, load_error
```

### Explanation

#### TODO 1: Count the average routing preference

- Criterion: $P_i$ comes from the full probabilities, and the sum of the preference mass over all experts should be 1.
- Implementation action: take the mean along the token dimension; `test_uniform_routing_statistics` checks the uniform distribution.

#### TODO 2: Count the actual expert assignment

- Criterion: $f_i$ is normalized by the `tokens × top_k` selections and cannot be replaced by probability mass.
- Implementation action: convert the expert indices into counts and then normalize; `test_preference_and_dispatch_can_differ` verifies that preference and assignment can differ.

#### TODO 3: Compute the auxiliary balancing loss

- Criterion: the baseline for uniform preference and uniform assignment is $\alpha$, and concentrated routing should receive a larger penalty.
- Implementation action: sum $P_i f_i$ over the same expert dimension and multiply by the scale; the two routing tests check the baseline and the concentrated case.

#### TODO 4: Update the auxiliary-loss-free routing bias

- Criterion: the bias of overloaded experts decreases, the bias of underloaded experts increases, and a balanced load does not change.
- Implementation action: normalize the error by the mean load and update in the opposite direction; `test_bias_feedback_moves_away_from_overloaded_experts` checks the direction.

## Related Reading

Load balancing connects the router's statistics to the capacity and communication problems in expert parallelism; the following materials are used to check the formula, the real model, and project-level evidence respectively.

- [Switch Transformers original paper](https://arxiv.org/abs/2101.03961)
- [Mixtral model implementation documentation](https://huggingface.co/docs/transformers/main/en/model_doc/mixtral)
- [80. MoE Expert Parallel Benchmark](../02_PyTorch_Algorithms/80_MoE_Expert_Parallel_Benchmark.md)
- [P1: Communication Topologies and Distributed Foundations](../01_Hardware_Math_and_Systems/05_Communication_Topologies.md)
