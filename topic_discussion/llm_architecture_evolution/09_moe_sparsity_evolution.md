# 09 MoE and Sparse Capacity

## Learning Questions

Giving every token a wider feed-forward network increases both the parameter count and the computation. Mixture of experts (MoE) instead keeps multiple sets of feed-forward parameters, has a router select a subset of the experts for each token, and then combines their outputs. Total parameter capacity and the number of parameters each token actually uses are therefore separated, and routing and execution add new costs.

## Core Mechanism

### How total parameters and per-token computation are separated

A dense FFN has all tokens use the same set of parameters, so the wider the model, the higher the cost per token. MoE increases total parameters through sparse activation, but whether that yields a benefit depends on routing quality, expert capacity, and whether system execution matches.

![MoE sparse capacity: the router selects experts, which are combined after dispatch](../../docs/public/topic_discussion/llm_architecture_evolution/moe_sparsity.svg)

### Selection, capacity, and result combination

Top-$k$ means each token selects $k$ experts. For a batch containing $T$ tokens and $E$ experts, there are $Tk$ token–expert assignments in total; under ideally uniform assignment each expert receives $Tk/E$; actual routing is not necessarily uniform. With a capacity factor $c$, one common rule sets the number a single expert can accept to $\lceil cTk/E\rceil$.

For example, with $T=8,E=4,k=2,c=1$, uniform assignment corresponds to four per expert; if one expert receives seven, then three exceed this capacity rule, and the system must drop, reroute, or otherwise handle them according to policy. Raising capacity reduces such overflow, but it may also increase reserved space. Dispatch sends tokens to the selected experts, and combine then places the expert outputs back at the original token positions according to the routing weights; it is not cache resource reclamation.

Shared experts provide a common computation branch for tokens; fine-grained experts make a single expert smaller, changing the combination space; balancing mechanisms adjust the routing distribution to keep a few experts from being overloaded for long periods. Whether an additional balancing loss or some other adjustment is used affects the trade-off between the main task and load. Once experts are distributed across different devices, the tokens each is responsible for must also be exchanged; All-to-All refers to a communication pattern in which participants send to and receive from other participants their respective data, not a simple copy of all data to every GPU.

| Stage | Mechanism question | Failure symptom |
|:---|:---|:---|
| Router / Top-k | Which experts receive the current token | Routing collapse, experts left idle for long periods |
| Expert capacity / overflow | How many tokens a single expert can receive at most | Token dropping, fallback, or queuing |
| Dispatch / combine | How tokens are sent and results collected | All-to-All exposure, reordering overhead |
| Load-balancing objective | How expert utilization is constrained | Auxiliary loss interferes with the main task, or the constraint is insufficient |

## Selection Conditions and Verification Evidence

Evaluating MoE should record at least Top-k, the number of experts, the capacity factor, capacity overflow, the expert load distribution, dispatch bytes, communication exposure time, and task quality. Reporting only the total parameter count or the theoretical activated parameters cannot determine real throughput and stability.

Total parameters and activated computation are first entered into a ledger by [Part 01 · 22](../../01_Hardware_Math_and_Systems/22_MoE_Parameter_and_Compute.ipynb), while routing, capacity, and load distribution are verified by [Part 02 · 06](../../02_PyTorch_Algorithms/06_MoE_Router.ipynb) and [Part 02 · 07](../../02_PyTorch_Algorithms/07_MoE_Load_Balancing_Loss.ipynb); dispatch, combine, and real multi-GPU evidence go to [Part 02 · 46](../../02_PyTorch_Algorithms/46_MoE_Expert_Parallel.ipynb) and [Part 02 · 80](../../02_PyTorch_Algorithms/80_MoE_Expert_Parallel_Benchmark.ipynb) respectively.

## Related Reading

- [Sparsely-Gated Mixture-of-Experts](https://arxiv.org/abs/1701.06538)
- [Switch Transformers](https://arxiv.org/abs/2101.03961)
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
