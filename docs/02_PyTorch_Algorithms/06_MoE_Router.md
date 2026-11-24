# 06. MoE Router | MoE 路由器

**Difficulty:** Medium | **Environment:** CPU-first | **Tags:** `model structure`, `MoE`, `Router` | **Audience:** learners of model structure

> 🚀 **云端运行环境**
>
> 本章节的实战代码可以点击以下链接在免费 GPU 算力平台上直接运行：
>
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/datawhalechina/llm-algo-leetcode/blob/main/02_PyTorch_Algorithms/06_MoE_Router.ipynb)
> [![Open In Studio](https://img.shields.io/badge/Open%20In-ModelScope-blueviolet?logo=alibabacloud)](https://modelscope.cn/my/mynotebook) *(国内推荐：魔搭社区免费实例)*


---

## Section Guide

The MLP in an ordinary Transformer Block is dense computation: every token passes through the same set of parameters. The larger the model, the larger the computation; but in many cases a token does not need to use the full capacity of all experts and only needs to be sent to the most suitable few branches.

The core of MoE is to split the MLP into multiple experts and then let the router (Router) select a few branches for each token. This section builds a complete mechanism chain along routing probabilities, Top-K selection, expert capacity, dispatch, and merging, helping you understand how sparse activation trades for a larger parameter capacity, and why routing concentration turns into capacity overflow and execution long tails.

**Keywords:** `MoE`, `Router`, `Top-K`, `expert capacity`

---
## Prerequisite Reading

**Overview:** First understand the position of the dense MLP in the decoder block, then observe how MoE lets the router select a few experts for each token and writes the expert output back to the original channel interface.

- [05. LLaMA3 Block Tutorial](../02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.md)
- Optional review: [P0: 09. PyTorch nn.Module Basics](../00_Prerequisites/09_PyTorch_nn_Module_Basics.md) (use when you are not familiar with `ModuleList` and module parameters)

### Step 1: From a dense MLP to sparse expert capacity

In a dense Transformer block, every token passes through the same set of MLP parameters. MoE splits the channel transformation into multiple experts and then lets the router select a few branches for each token, so that the total parameter capacity can grow while the activation computation per token is still controlled by Top-K.

Experts can also be further subdivided: fine-grained experts split the same total capacity into more, smaller branches; shared experts provide a common path for all tokens, while routed experts carry differentiated capabilities. These designs change the parameter capacity and the routing space, but all of them are subject to expert capacity and execution layout constraints.

| Structure | What each token passes through | How capacity scales | New constraint |
|---|---|---|---|
| Dense MLP | One fixed set of parameters | Expand the intermediate dimension | All parameters participate in computation |
| Top-K MoE | A few routed experts | Increase the number of experts | Routing, expert capacity, and dispatch |
| Shared + routed experts | A shared path and a few dedicated paths | Separate shared and dedicated capacity | Shared computation and sparse computation coexist |
| Fine-grained experts | More, smaller experts | Increase the space of combination choices | Routing and cross-device scheduling become more complex |

![Full execution chain comparison of the dense FFN and the MoE FFN](../public/02_PyTorch_Algorithms/06_moe_router.svg)

### Step 2: Routing probabilities, Top-K, and sparse combination

The router first produces routing scores and probabilities for all experts, then retains the Top-K experts. The full probabilities describe the global preference during training, the Top-K indices determine the actual dispatch targets, and the truncated weights are renormalized and used to combine the expert outputs; the three cannot substitute for one another. Top-K only forms a candidate assignment, and capacity gating, expert execution, and output merging jointly determine the final path.

| Intermediate quantity | Shape | Mechanism responsibility |
|---|---|---|
| Routing scores | `[B,T,E]` | Raw scores of a token against all experts |
| Full probabilities | `[B,T,E]` | Retain training statistics and global preference |
| Top-K indices and weights | `[B,T,K]` | Determine the sparse execution path and the combination coefficients |
| Renormalized weights | `[B,T,K]` | Ensure the combination weights of the selected experts sum to 1, and are used to recover the token output by weighting |

### Step 3: From routing preference to capacity, dispatch, and merging

Assume each expert can accept at most a fixed number of tokens in this round. When the number of times an expert is selected exceeds its capacity, the system must drop, reroute, queue, or enable a fallback path; therefore, correct routing probabilities alone are not enough to guarantee that MoE can execute. Shared experts and fine-grained experts must also enter the same capacity ledger.

| Stage | Input | Output | Risk to observe |
|---|---|---|---|
| Top-K selection | Probabilities of all experts | Expert indices and weights | Whether routing is overly concentrated |
| Capacity gating | Token destinations and expert capacity | Accepted and overflow tokens | Dropping, rerouting, and long tails |
| Dispatch | Accepted tokens and target experts | Batches grouped by expert | Cross-GPU communication payload and load imbalance |
| Expert computation | Expert batches | Expert outputs | The slowest expert determines the synchronization point |
| Merging | Expert outputs, original positions, and weights | Main state with the token order restored | Order, weights, and shapes must be conserved |

![MoE router: from probability preference to dispatch and merging](../public/02_PyTorch_Algorithms/06_router_to_dispatch.svg)

### Step 4: Code design and the Top-K router

This problem first constructs the full probabilities, the Top-K selection, and the renormalized weights, then maps the discrete assignment to a capacity plan. The expert computation and merging skeleton remains complete, and the learner only completes the four mechanisms that change where tokens go.

| TODO / Function | Mechanism the learner completes | Constraint that must be satisfied | Test evidence |
|---|---|---|---|
| TODO 1 · `TopKRouter.forward` | Compute the full Softmax probabilities along the expert dimension | Each token covers all `E` experts | Each row of probabilities sums to 1 |
| TODO 2 · `TopKRouter.forward` | Obtain the Top-K weights and expert indices | Shape is `[tokens, K]`; indices lie in `[0, E)` | Selected count, shape, range, and deduplication are correct |
| TODO 3 · `TopKRouter.forward` | Renormalize the retained weights | The sparse combination weights of each token sum to 1 | Consistent with the selected entries of the full probabilities |
| TODO 4 · `build_capacity_plan` | Map the discrete assignment to expert capacity | Each expert accepts the first `capacity` assignments in a stable order | Acceptance mask, capacity overflow, and expert load can be checked |

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
```


```python
class TopKRouter(nn.Module):
    """Route each token to a few experts and retain the full probabilities for batch statistics."""

    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        super().__init__()
        if num_experts <= 0 or not 0 < top_k <= num_experts:
            raise ValueError('top_k 必须在 1 到 num_experts 之间')
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)

    def forward(self, hidden_states: torch.Tensor):
        """Return the full probabilities, the Top-K renormalized weights, and the selected expert indices."""
        if hidden_states.ndim != 3:
            raise ValueError('hidden_states 必须是 [batch, seq_len, hidden_size]')
        _, _, hidden_size = hidden_states.shape
        flat_hidden_states = hidden_states.reshape(-1, hidden_size)
        router_logits = self.gate(flat_hidden_states)

        # ==========================================
        # TODO 1: Compute the routing probabilities for all experts.
        # ==========================================
        # routing_probs = ???  # normalize along the expert dimension and keep the statistics in FP32
        raise NotImplementedError('TODO 1：请计算完整 Router 概率')

        # ==========================================
        # TODO 2: Select the Top-K experts for each token.
        # ==========================================
        # routing_weights = ???
        # selected_experts = ???
        raise NotImplementedError('TODO 2：请选择 Top-K 权重与索引')

        # ==========================================
        # TODO 3: Make the retained weights of each token sum to 1 again.
        # ==========================================
        # routing_weights = ???
        raise NotImplementedError('TODO 3：请重归一化 Top-K 权重')
        return routing_probs, routing_weights.to(hidden_states.dtype), selected_experts


def build_capacity_plan(
    selected_experts: torch.Tensor, num_experts: int, capacity: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the assignment acceptance mask, the expert load, and the overflow count for each expert."""
    if selected_experts.ndim != 2 or selected_experts.dtype != torch.long:
        raise ValueError('selected_experts 必须是二维 torch.long 张量')
    if num_experts <= 0 or capacity <= 0:
        raise ValueError('num_experts 与 capacity 必须为正数')
    if torch.any((selected_experts < 0) | (selected_experts >= num_experts)):
        raise ValueError('selected_experts 含越界专家索引')

    expert_load = torch.bincount(selected_experts.flatten(), minlength=num_experts)
    accepted_mask = torch.zeros_like(selected_experts, dtype=torch.bool)
    for expert_idx in range(num_experts):
        # ==========================================
        # TODO 4: Find the assignment positions of the current expert and keep the assignments within capacity.
        # ==========================================
        # expert_positions = ???
        # accepted_positions = ???
        raise NotImplementedError('TODO 4：请建立专家容量计划')
        if accepted_positions.numel() > 0:
            accepted_mask[accepted_positions[:, 0], accepted_positions[:, 1]] = True
    overflow_per_expert = (expert_load - capacity).clamp_min(0)
    return accepted_mask, expert_load, overflow_per_expert


class SparseMoEBlock(nn.Module):
    """Aggregate token updates by expert using the results of the Top-K Router."""

    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        super().__init__()
        self.router = TopKRouter(hidden_size, num_experts, top_k)
        self.experts = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size) for _ in range(num_experts)]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the sparse expert aggregation result with the same shape as the input."""
        batch_size, seq_len, hidden_size = hidden_states.shape
        _, routing_weights, selected_experts = self.router(hidden_states)
        flat_hidden_states = hidden_states.reshape(-1, hidden_size)
        final_hidden_states = torch.zeros_like(flat_hidden_states)

        for expert_idx, expert in enumerate(self.experts):
            token_idx, kth_expert = torch.where(selected_experts == expert_idx)
            if token_idx.numel() > 0:
                expert_output = expert(flat_hidden_states[token_idx])
                expert_weight = routing_weights[token_idx, kth_expert].unsqueeze(-1)
                final_hidden_states[token_idx] += expert_output * expert_weight
        return final_hidden_states.reshape(batch_size, seq_len, hidden_size)
```


```python
# Test design: verify the full probabilities, the Top-K contract, renormalization, and expert aggregation separately.
# Each test corresponds to exactly one Router responsibility, making it easy to locate unfinished TODOs.


def test_full_probability_distribution():
    """The full probabilities should cover all experts and be normalized along the expert dimension."""
    router = TopKRouter(hidden_size=4, num_experts=5, top_k=2)
    x = torch.randn(2, 3, 4)
    probs, _, _ = router(x)
    assert probs.shape == (6, 5)
    assert probs.dtype == torch.float32
    assert torch.allclose(probs.sum(dim=-1), torch.ones(6))


def test_topk_contract_and_bounds():
    """The Top-K result should keep a fixed shape, valid indices, and distinct experts."""
    router = TopKRouter(hidden_size=4, num_experts=5, top_k=2)
    _, weights, indices = router(torch.randn(2, 3, 4))
    assert weights.shape == indices.shape == (6, 2)
    assert torch.all((indices >= 0) & (indices < 5))
    assert torch.all(indices.sort(dim=-1).values[:, 1:] != indices.sort(dim=-1).values[:, :-1])


def test_renormalized_weights_match_selected_probability():
    """The sparse weights should equal the renormalized result of the selected probabilities."""
    router = TopKRouter(hidden_size=4, num_experts=5, top_k=2)
    probs, weights, indices = router(torch.randn(2, 3, 4))
    selected_probs = probs.gather(dim=-1, index=indices)
    expected = selected_probs / selected_probs.sum(dim=-1, keepdim=True)
    assert torch.allclose(weights.float(), expected)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(6))


def test_capacity_plan_tracks_acceptance_and_overflow():
    """The capacity plan should preserve a stable assignment order and explicitly record overflow."""
    selected = torch.tensor([[0, 1], [0, 1], [0, 2]], dtype=torch.long)
    accepted, load, overflow = build_capacity_plan(selected, num_experts=3, capacity=2)
    assert torch.equal(load, torch.tensor([3, 2, 1]))
    assert torch.equal(overflow, torch.tensor([1, 0, 0]))
    assert accepted[:, 0].tolist() == [True, True, False]
    assert int(accepted.sum()) == 5


def test_sparse_aggregation_uses_router_weights():
    """Identity experts merged with routing weights should restore the original token state."""
    moe = SparseMoEBlock(hidden_size=4, num_experts=5, top_k=2)
    with torch.no_grad():
        for expert in moe.experts:
            expert.weight.copy_(torch.eye(4))
            expert.bias.zero_()
    x = torch.randn(2, 3, 4)
    assert torch.allclose(moe(x), x, atol=1e-5)


def test_router_config_contract():
    """Invalid Top-K configurations must be rejected at construction time."""
    for top_k in (0, 6):
        try:
            TopKRouter(hidden_size=4, num_experts=5, top_k=top_k)
        except ValueError:
            continue
        raise AssertionError('非法 top_k 应被拒绝')


def run_topk_router_tests():
    """Run all tests for the Router, the capacity plan, and the merging path."""
    test_full_probability_distribution()
    test_topk_contract_and_bounds()
    test_renormalized_weights_match_selected_probability()
    test_capacity_plan_tracks_acceptance_and_overflow()
    test_sparse_aggregation_uses_router_weights()
    test_router_config_contract()
    print('✅ Top-K Router：概率、选择、容量计划与聚合测试通过')


try:
    run_topk_router_tests()
except NotImplementedError:
    print('请先完成 TODO 1–4，再运行测试。')
    raise
```

🛑 **STOP HERE** 🛑

Please complete TODO 1–4 independently and pass the tests, then expand the reference code and explanation.
## Reference Code and Explanation

### Code

```python
class TopKRouter(nn.Module):
    """Route each token to a few experts and retain the full probabilities for batch statistics."""

    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        super().__init__()
        if num_experts <= 0 or not 0 < top_k <= num_experts:
            raise ValueError('top_k 必须在 1 到 num_experts 之间')
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)

    def forward(self, hidden_states: torch.Tensor):
        """Return the full probabilities, the Top-K renormalized weights, and the selected expert indices."""
        if hidden_states.ndim != 3:
            raise ValueError('hidden_states 必须是 [batch, seq_len, hidden_size]')
        _, _, hidden_size = hidden_states.shape
        flat_hidden_states = hidden_states.reshape(-1, hidden_size)
        router_logits = self.gate(flat_hidden_states)

        # ==========================================
        # TODO 1: Compute the routing probabilities for all experts.
        # ==========================================
        # routing_probs = ???  # normalize along the expert dimension and keep the statistics in FP32
        routing_probs = F.softmax(router_logits.float(), dim=-1)

        # ==========================================
        # TODO 2: Select the Top-K experts for each token.
        # ==========================================
        # routing_weights = ???
        # selected_experts = ???
        routing_weights, selected_experts = torch.topk(routing_probs, self.top_k, dim=-1)

        # ==========================================
        # TODO 3: Make the retained weights of each token sum to 1 again.
        # ==========================================
        # routing_weights = ???
        routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        return routing_probs, routing_weights.to(hidden_states.dtype), selected_experts


def build_capacity_plan(
    selected_experts: torch.Tensor, num_experts: int, capacity: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the assignment acceptance mask, the expert load, and the overflow count for each expert."""
    if selected_experts.ndim != 2 or selected_experts.dtype != torch.long:
        raise ValueError('selected_experts 必须是二维 torch.long 张量')
    if num_experts <= 0 or capacity <= 0:
        raise ValueError('num_experts 与 capacity 必须为正数')
    if torch.any((selected_experts < 0) | (selected_experts >= num_experts)):
        raise ValueError('selected_experts 含越界专家索引')

    expert_load = torch.bincount(selected_experts.flatten(), minlength=num_experts)
    accepted_mask = torch.zeros_like(selected_experts, dtype=torch.bool)
    for expert_idx in range(num_experts):
        # ==========================================
        # TODO 4: Find the assignment positions of the current expert and keep the assignments within capacity.
        # ==========================================
        # expert_positions = ???
        # accepted_positions = ???
        expert_positions = torch.nonzero(selected_experts == expert_idx, as_tuple=False)
        accepted_positions = expert_positions[:capacity]
        if accepted_positions.numel() > 0:
            accepted_mask[accepted_positions[:, 0], accepted_positions[:, 1]] = True
    overflow_per_expert = (expert_load - capacity).clamp_min(0)
    return accepted_mask, expert_load, overflow_per_expert


class SparseMoEBlock(nn.Module):
    """Aggregate token updates by expert using the results of the Top-K Router."""

    def __init__(self, hidden_size: int, num_experts: int, top_k: int):
        super().__init__()
        self.router = TopKRouter(hidden_size, num_experts, top_k)
        self.experts = nn.ModuleList(
            [nn.Linear(hidden_size, hidden_size) for _ in range(num_experts)]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return the sparse expert aggregation result with the same shape as the input."""
        batch_size, seq_len, hidden_size = hidden_states.shape
        _, routing_weights, selected_experts = self.router(hidden_states)
        flat_hidden_states = hidden_states.reshape(-1, hidden_size)
        final_hidden_states = torch.zeros_like(flat_hidden_states)

        for expert_idx, expert in enumerate(self.experts):
            token_idx, kth_expert = torch.where(selected_experts == expert_idx)
            if token_idx.numel() > 0:
                expert_output = expert(flat_hidden_states[token_idx])
                expert_weight = routing_weights[token_idx, kth_expert].unsqueeze(-1)
                final_hidden_states[token_idx] += expert_output * expert_weight
        return final_hidden_states.reshape(batch_size, seq_len, hidden_size)
```

### Explanation

#### TODO 1: Retain the full expert probabilities

- Criterion: the probabilities of each token along the expert dimension must sum to 1, and the statistics use FP32.
- Implementation action: apply a Softmax along the expert dimension to the routing scores; `test_full_probability_distribution` checks the shape, precision, and normalization.

#### TODO 2: Select the Top-K experts

- Criterion: each token selects exactly K distinct and valid experts.
- Implementation action: obtain the selected probabilities and the expert indices at the same time; `test_topk_contract_and_bounds` checks the count, range, and deduplication.

#### TODO 3: Renormalize the sparse weights

- Criterion: the K truncated weights must sum to 1 again.
- Implementation action: normalize by the sum of the selected probabilities; `test_renormalized_weights_match_selected_probability` checks the values.

#### TODO 4: Build the capacity acceptance plan

- Criterion: each expert accepts at most `capacity` assignments, and demand, acceptance, and overflow must be checkable separately.
- Implementation action: truncate the positions of the current expert in a stable order; `test_capacity_plan_tracks_acceptance_and_overflow` checks the acceptance mask and the overflow count.

## Related Reading

After completing Top-K routing, you can confirm the router implementation from representative models, then follow load balancing and expert parallelism to observe how token destinations turn into system cost.

- [Switch Transformers original paper](https://arxiv.org/abs/2101.03961)
- [Mixtral model implementation documentation](https://huggingface.co/docs/transformers/main/en/model_doc/mixtral)
- [07. MoE Load Balancing Loss](../02_PyTorch_Algorithms/07_MoE_Load_Balancing_Loss.md)
- [80. MoE Expert Parallel Benchmark](../02_PyTorch_Algorithms/80_MoE_Expert_Parallel_Benchmark.md)
- [P1: Communication Topologies and Distributed Foundations](../01_Hardware_Math_and_Systems/05_Communication_Topologies.md)
