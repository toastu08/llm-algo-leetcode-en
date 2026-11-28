# 10 Linear Attention, SSM, and Hybrid Memory

## Learning Questions

The longer the generation, the larger the explicit key-value (KV) history usually becomes. Another class of architectures writes earlier information into a recurrent state, updates it when a new input arrives, and then produces output from it. A state space model (SSM) performs this kind of computation through state transition and input injection; linear attention can also take a recurrent form, but its state source and readout formula differ.

A fixed-shape state saves the per-token history storage, but it may change how information is retained and retrieved. A comparison has to look at both the state size and whether the model can retain the long-range information the task needs, as well as which layers still require explicit attention.

## Core Mechanism

### How history changes from item-by-item storage to recurrent updates

Standard attention keeps K/V for every historical position and retrieves them at the current position with the query vector. This design is good at content addressing and interaction between arbitrary positions, but the state grows with sequence length, and the training stage also faces large-scale computation between tokens.

Let $s_t$ denote the state after processing up to position $t$, and $x_t$ the current input. The simplest accumulation rule $s_t=s_{t-1}+x_t$ makes both input sequences $[1,2]$ and $[2,1]$ leave a state of 3: the storage space is smaller, but the order cannot be recovered from the final sum. More complex recurrences can preserve order and content relations; the effect depends on the update rule and the state capacity, and quality cannot be judged from "fixed state" alone.

### Explicit history, restricted access, and recurrent state

| Memory interface | What is stored | How the current token uses history | Main advantage | Main cost |
|:---|:---|:---|:---|:---|
| Explicit KV history | The K/V of each historical token | The query vector performs content-related retrieval over the historical K/V | Access to arbitrary positions is intuitive and suits complex retrieval relationships | The state grows with length; attention computation and memory-access pressure are high |
| Local / sparse access | Part of the historical K/V or selected blocks | Reads only the window, block, or retrieved history | Reduces the access range and the theoretical connection count | May miss information outside the window or not selected |
| Linear attention / SSM state | A fixed-shape cumulative or selective state | Updates `s_t` recurrently and then produces output from `s_t` | The state does not grow linearly with the sequence, which suits long-sequence scans | Hard to fully reproduce random retrieval of arbitrary historical tokens |

![Memory interfaces of explicit KV, recurrent state, and hybrid layers](../../docs/public/02_PyTorch_Algorithms/arch_hybrid_memory_overview.svg)

### From linear attention to selective state space

Linear attention and SSMs share the property of avoiding the explicit construction of all pairwise token relationships, but their state sources differ:

- Linear attention usually aggregates the historical K/V into a statistic that can be updated recurrently, so that the query vector can read that aggregated state through a feature map;
- An SSM updates its internal state through state transition and input injection, and a selection mechanism then lets different inputs affect the state in different ways;
- Both rewrite "store all history" as "maintain a state", yet neither guarantees full equivalence with full attention.

What is fixed here is the inference state shape of a single layer and a single sequence; it does not mean the training peak is also independent of length: if backpropagation has to save intermediate quantities for each step, length-related storage still grows. A scan means composing state updates along the sequence; whether it can be parallelized depends on the specific rule, and the training path and step-by-step decoding may also use different implementations.

## Selection Conditions and Verification Evidence

### Real-model comparison protocol

Standard attention, SSM, and hybrid models often use different training data, scale, tokenizer, training length, and implementation path, so the comparison type must be declared before comparing; cross-model results can only serve as observational evidence.

| Comparison group | Memory interface | Questions it can answer | Conclusions it cannot directly support |
| --- | --- | --- | --- |
| Explicit KV attention | The K/V of each historical token | How the state, prefill, and decode change as length grows | That it is necessarily better or worse in quality than a recurrent state |
| Linear attention / SSM | A fixed-shape cumulative or selective state | How cost and long-dependency quality trade off when the state does not grow linearly with tokens | That the difference from another model is caused entirely by the memory interface |
| Hybrid architecture | A division of labor between attention layers and recurrent layers | Which layers keep global readout and which switch to recurrence, and whether the end-to-end gain is worth it | That the hybrid ratio can be derived directly from a single metric |

| Comparison design | Precondition | Conclusions it can support | Result label |
| --- | --- | --- | --- |
| Same-family variant (`same_family_variant`) | Model scale, data, training length, and implementation are roughly comparable, with only the memory interface changed or explicitly isolated | Can discuss the relative trade-offs of the candidate structure within that family | Approximate structural comparison |
| Cross-model observation (`cross_model_observational`) | Uses different public model snapshots | Can be used for deployment selection and hypothesis generation | Observational evidence; no single-factor attribution |

A real comparison uses at least three length tiers — short, medium, and long; each tier fixes the prompt template, batch, generation length, data type, execution backend, and hardware. First record whether the prompt falls inside or outside the training length, then report quality, state, and serving cost together.

The record keeps the model and tokenizer versions, the state shape and layer distribution, task quality, and failure examples together, then compares prefill, time per output token during decode (TPOT), throughput, and peak memory. A candidate that is faster but loses long-range information and a candidate with comparable quality but a smaller state cannot be ranked by the same speed ranking alone. See the [experiment asset table](./experiment_assets.md) for the fixed inputs, results, and evidence status.

### Hybrid architectures: putting different memory responsibilities in different layers

Pure attention, pure recurrence, and hybrid architectures cannot be ranked by a single performance metric alone; the three classes of structure carry different memory responsibilities:

| Design | Responsibilities it suits | Risks that still need verification |
|:---|:---|:---|
| Full-attention backbone | Content-related global retrieval and complex context interaction | Long-context state and memory-access cost |
| Local / sparse attention | Near-neighbor patterns or controlled long-range access | Whether the access policy misses key information |
| SSM / recurrent layers | Low-cost long-sequence state updates and streaming scans | Whether the fixed state retains the information the task needs |
| Attention + SSM hybrid | Let some layers keep global retrieval while others carry state recurrence | Whether the layer arrangement, interface switching, and quality gain justify the complexity |

Explicit KV, attention heads, and latent representations determine what is stored; positions and the access range determine what can be read when token history is still stored; recurrence and hybrid memory, in turn, change how history itself is stored.

Mechanism verification starts from the recurrent state ledger of [Part 02 · 45](../../02_PyTorch_Algorithms/45_Linear_Attention_and_Recurrent_State.ipynb) and enters the layer composition of [ARCH-HYBRID-MEMORY](../../02_PyTorch_Algorithms/ARCH-HYBRID-MEMORY_Attention_SSM_Hybrid.ipynb); [Part 02 · 77](../../02_PyTorch_Algorithms/77_Long_Sequence_Memory_Architecture_Benchmark.ipynb) adds quality and cost across length tiers, and [Part 02 · 61](../../02_PyTorch_Algorithms/61_Model_Architecture_Exploration.ipynb) only summarizes structure and evidence levels.


## Related Reading

- [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752): a representative entry point to the selective state space model.
- [Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality](https://arxiv.org/abs/2405.21060): understanding attention and state space models through structural duality.
- [Part 02 · 45 Linear Attention and Recurrent State](../../02_PyTorch_Algorithms/45_Linear_Attention_and_Recurrent_State.ipynb): run the state ledger first, then return to this page to compare the architectural implications.
