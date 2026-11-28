# 07 MLP and FFN Evolution

## Learning Questions

After attention mixes information across tokens, how do each token's own features continue to be transformed? The feed-forward network (FFN, also commonly called MLP in a Transformer) processes each position with linear projections and activations. Gated forms change how features are multiplied, while mixture of experts (MoE) changes which set of feed-forward parameters a token selects; the two can be combined.

## Core Mechanism

### What work does widening the intermediate layer add

Widening the FFN intermediate dimension can increase capacity, but it also increases parameters, computation, and memory access in step. Gated structures add content-dependent modulation at a similar budget; MoE, by contrast, changes "all tokens use the same set of parameters" into "each token activates some of the experts."

![Plain or gated form of a single feed-forward, against dense sharing or expert routing as separate choices](../../docs/public/topic_discussion/llm_architecture_evolution/mlp_evolution.svg)

### How two-projection and gated-projection budgets compare

Let the number of features per token input be $d_{model}$, and the feed-forward intermediate width be $d_{ff}$. A plain FFN first up-projects the features to the intermediate layer, applies an activation, and then down-projects back to the input width; ignoring biases, the parameter count is $2d_{model}d_{ff}$. SwiGLU adds a gating projection: `up` produces the intermediate features, `gate` passes through a SiLU activation and then modulates them element-wise, and `down` maps the product back to the input width, for a parameter count of $3d_{model}d_{ff}$.

For example, with $d_{model}=12$ fixed, a plain FFN with $d_{ff}=24$ has 576 weights; if SwiGLU also takes 24, it has 864. Only by changing the latter's intermediate width to 16 does this constructed example match 576 weights. Fixing the parameter budget and fixing the intermediate width are different comparisons, and actual time is also affected by activations, projection shapes, and the implementation.

A gated FFN changes the channel modulation inside each token; MoE goes further and changes the parameter access pattern, sending different tokens to different experts. The former mainly requires checking activation, parameter, and operator cost; the latter must additionally check routing capacity, dispatch, and load.

| Structure | Main path | Capacity and computation characteristics |
|:---|:---|:---|
| ReLU / GELU FFN | `up → activation → down` | All tokens use the same dense path |
| GLU / SwiGLU | The gating branch multiplies the up-projection, then down-projects | The activation form depends on the specific variant; SwiGLU uses SiLU for the gate |
| MoE-FFN | Router → selected experts → combined output | Total parameters grow quickly, while a single token activates only some experts |

## Selection Conditions and Verification Evidence

The execution rule of a dense FFN is stable, whereas MoE introduces routing, capacity limits, dispatch/combine, and cross-device communication. A structure audit must record "model capacity" and "the activated computation per token" separately, and add evidence for load distribution and capacity overflow.

The gated structure and parameter capacity are verified by [Part 02 · 02](../../02_PyTorch_Algorithms/02_SwiGLU_Activation.ipynb) and put back into a complete Transformer block in [Part 02 · 05](../../02_PyTorch_Algorithms/05_LLaMA3_Block_Tutorial.ipynb); after moving into MoE, use [Part 02 · 06](../../02_PyTorch_Algorithms/06_MoE_Router.ipynb) and [Part 02 · 07](../../02_PyTorch_Algorithms/07_MoE_Load_Balancing_Loss.ipynb) to check expert selection, utilization, and stability.

## Related Reading

- [Gaussian Error Linear Units](https://arxiv.org/abs/1606.08415)
- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- [Switch Transformers](https://arxiv.org/abs/2101.03961)
