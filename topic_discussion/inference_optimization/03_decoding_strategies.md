# 03 Decoding Strategies

## Learning Questions

After the first token has been produced, how does the model repeatedly read historical state, select the next token, and decide when to stop? Once draft candidates are introduced, how can the effective tokens per verification round be increased while preserving the target model's distribution?

## Core Mechanism

### Single-step decoding, stopping, and output checking

Ordinary decoding with a KV Cache takes the not-yet-processed new token as input each round, reads the cache built so far, and computes and appends the K/V for that input position. The model outputs unnormalized prediction scores (logits) for each token in the vocabulary; these are processed by the sampling rule and normalized to obtain the prediction distribution. The token selected afterward is added to the output sequence immediately; its own K/V is usually produced only when the next forward pass processes it. Prefill follows the same ordering: after the prompt has been processed, the first output token can be sampled, and at that point the cache mainly corresponds to the prompt positions already processed.

Greedy decoding selects the token with the highest probability and is suitable as a deterministic baseline. In random sampling, temperature adjusts how concentrated the probability distribution is; Top-k keeps only the k candidates with the highest scores, while Top-p keeps, from highest to lowest probability, the candidate set whose cumulative probability reaches the threshold, and then samples from the retained set. Comparisons across different generations need to record these parameters and the random seed in order to explain differences in token selection.

The choice of the current token determines the input of the next forward pass, so ordinary autoregressive generation for one request has a serial dependency. Reducing the cost of a single forward pass can shorten each step, but generating a longer answer still requires advancing step by step. A speculative scheme first supplies a segment of candidate input, letting the target model evaluate multiple positions in one forward pass; how many positions can be committed is then decided by the verification rule.

After each selection, it must also be decided whether to continue: reaching the protocol-specified end-of-sequence token (EOS) allows a normal stop, while reaching the maximum number of new tokens stops because of the length budget. Both cases end the current generation, but they cannot both be interpreted as the answer already being complete. In a multi-request batch, one request may finish first while the remaining requests can still continue; single-step selection, single-request stopping, and batch-member updates therefore need to be observed separately. For token selection, see [Decoding and Sampling](../../02_PyTorch_Algorithms/21_Decoding_Strategies.ipynb); output length and stop reason are saved with the request record.

When comparing, deterministic generation allows committed tokens to be checked item by item; random generation instead requires checking the sampling rule and distribution correctness, and the same seed does not guarantee that different execution paths produce the same sequence. Whether the task answer is correct and whether the format complies must be evaluated separately: distribution preservation, output reproducibility, and task quality answer different questions.

| Generation stage | Core question | Evidence to fix or record |
|:---|:---|:---|
| Reading historical state | How much KV Cache did this round access? | Context length, cache representation, per-round latency |
| Computation and selection | Greedy or random sampling? | Random seed, temperature, Top-k, Top-p |
| Stopping | Did it reach the end-of-sequence token or the length limit? | Number of generated tokens, stop reason |
| Quality check | Does the faster path change the output distribution or task quality? | Fixed input, independent quality; the output hash only aids reproducibility |

### Drafting, verification, and correction

Speculative decoding first uses a lower-cost path to propose a segment of candidates, and then the target model verifies multiple positions. Let the target distribution under the current context be $p$, the draft distribution be $q$, and the draft token be $x$. Standard random speculative sampling accepts a candidate with probability $\min(1,p(x)/q(x))$; the candidate is sampled from $q$, so its draft probability is positive. Verification proceeds from left to right, retaining the consecutive accepted prefix; at the first rejection, a corrected token is sampled from the normalized positive residual distribution:

$$
r(v)=\frac{\max(p(v)-q(v),0)}{\sum_{u\in\mathcal V}\max(p(u)-q(u),0)}.
$$

Here $\mathcal V$ is the vocabulary, $v$ is the token to be sampled, and $u$ is the summation index. This corrected distribution compensates for the probability bias introduced by the acceptance step and cannot be replaced by resampling directly from $p$. After correction, the subsequent drafts and their uncommitted state are discarded; if the entire draft is accepted, one more token is generated from the target distribution after the accepted prefix. Together, the acceptance and correction rules above preserve the target sampling distribution, and greedy verification uses the corresponding deterministic rule.

Take two tokens A and B as an example, with draft probabilities $(0.8,0.2)$ and target probabilities $(0.4,0.6)$. The acceptance probability of A is 0.5 and that of B is 1; after A is rejected, the positive residual has mass only on B, so the corrected token must be B. The final probability of A is $0.8\times0.5=0.4$ and that of B is $0.2+0.8\times0.5=0.6$, restoring the target distribution. If resampling were done directly from the target distribution after rejection, A would gain extra probability again. For a step-by-step implementation of acceptance, correction, and state rollback, see [Part 02 · 23 Speculative Decoding](../../02_PyTorch_Algorithms/23_Speculative_Decoding.ipynb), then use the commit count and timing below to judge the gain.

The real gain comes from “committing more effective tokens per round”, not from the number of candidates itself. An overly long candidate increases drafting and verification cost; an overly short one cannot amortize the target model call. The following therefore need to be observed together:

$$
\text{effective tokens per verification round}=\frac{\text{final committed tokens}}{\text{target verification rounds}}
$$

The committed tokens here include the accepted drafts, plus the corrected token produced per protocol or the bonus token after full acceptance, and are limited by EOS and the remaining length budget. The accepted prefix length counts only the draft prefix, so the two must be recorded separately; tokens advanced per round must also be observed together with the actual time that round took.

| Evidence | Question it answers |
|:---|:---|
| Accepted prefix length and total committed count | How much of the draft prefix was accepted, and how much is actually advanced after adding the correction or bonus token? |
| Acceptance rate and first rejection position | Where does the draft start to deviate from the target model? |
| Drafting and verification time | Does the acceptance gain cover the extra computation? |
| Rollback count | How often is the correction path triggered? |
| End-to-end latency and output quality | Does the local acceptance rate translate into a real gain? |

### From two-model drafting to built-in, feature, and block drafts

The classic two-model scheme uses a smaller autoregressive model to generate drafts token by token, which the target model then verifies. Drafts can also come from a built-in prediction head, an external feature drafter, or a parallel block draft. All of them must state how candidates are verified by the target model and how state is handled after a rejection; the specific acceptance protocol depends on the candidate structure, sampling method, and backend implementation, and the linear random-sampling formula above cannot be taken directly as the implementation for every candidate tree or block draft.

| Candidate source | How candidates are produced | Main gain | Main constraint |
|:---|:---|:---|:---|
| Classic two-model draft | A smaller autoregressive model proposes candidates token by token | Draft computation is usually cheaper than advancing the target model alone | The tokenization and generation protocols of the two models must match, and the draft cost must be counted |
| Native multi-token prediction (MTP) | A prediction layer inside the target model proposes subsequent tokens | No separate draft model needs to be loaded | The model must include the corresponding prediction layer, and the backend must support it |
| EAGLE | An external lightweight drafter reads the target model's hidden representations and expands the candidate tree | Candidates are more consistent with the target model's features | The draft weights must be paired with the target model version |
| DFlash / DSpark | Block diffusion proposes candidates in parallel; DSpark additionally adds intra-block dependency and confidence control | Reduces the serial cost of token-by-token drafting | Requires dedicated draft assets and an execution backend |

DFlash focuses on proposing one candidate block at a time; DSpark adds a lightweight sequential dependency and confidence estimation alongside the parallel backbone to decide the candidate prefix dynamically. They are not mandatory steps of classic two-model speculative decoding but rather extension branches of candidate generation.

### Dynamic candidate budget and net gain

A fixed candidate length cannot adapt to all inputs: when draft confidence is high, more candidates can be added, and when the risk of deviation rises, drafting should stop earlier. A dynamic budget adjusts the candidate length for the current round based on confidence, historical acceptance, or serving load, but it cannot change the correctness rule that everything after the first rejection position is rolled back.

A set of constructed timings illustrates the trade-off: ordinary decoding takes 10 ms per committed token; one candidate scheme takes 4 ms of drafting, 12 ms of verification, and 2 ms of remaining processing such as sampling and rollback for one round, for a serial total of 18 ms. If three tokens are committed on average, the cost is 6 ms per token; if only one is committed, it is 18 ms. Candidate verification is performed in both cases, and only the former saves time over ordinary decoding. This assumes no overlap and no queueing; the numbers are used to explain cost, not as measured results.

A real comparison should use the cumulative generation time divided by the cumulative number of committed tokens under the same output and stopping protocol, avoiding directly averaging rounds with different advancement. Once candidates become variable-length, both the accepted amount and the total time change; adjusting the length based on confidence and historical acceptance requires explaining both at once. After serving load is introduced, it must also be observed whether longer verification occupies more batch and cache budget and delays other requests; combine this with [Serving Scheduling](./05_serving_scheduling_and_pd.md) before comparing tail latency.

Candidates also bring temporary state: for example, if four candidates are proposed and a rejection occurs after only the first two are accepted, the KV produced for the subsequent candidates during target-model verification cannot continue to be read as committed history. The implementation must retain the valid prefix, revoke the uncommitted part, and keep the cache progress of the corrected token consistent with the next round's input. The continuous appending of ordinary generation, the state rollback of speculative generation, and cross-request prefix sharing all depend on a correct mapping between logical positions and physical blocks; [Cache Management](./04_kv_cache_lifecycle_and_reuse.md) further explains how this state resides and is reclaimed.

The figure below contrasts ordinary decoding with standard linear speculation: the rejection branch commits the accepted prefix and the corrected token, while the all-accepted branch appends an additional target token; both check the stopping condition at commit time.

![Ordinary decoding loop and the verification, correction, and state rollback of linear speculation](../../docs/public/topic_discussion/inference_optimization/decode_strategies_zh.svg)

## Selection Conditions and Verification Evidence

| Symptom | Check first | Action |
|:---|:---|:---|
| High acceptance rate but no drop in end-to-end latency | Extra overhead of the drafter and verifier | Shorten candidates or switch to a lighter draft path |
| First rejection position stays early | Draft and target model do not match | Check model versions, tokenizer, and sampling configuration |
| Short candidates are stable while long candidates degrade | Candidate budget is too large | Shrink the budget using confidence or historical acceptance length |
| Single-request speedup but worse tail latency under high load | Candidate occupancy squeezes the batching or cache budget | Move to the serving scheduling experiment and re-measure |

When comparing ordinary decoding with speculative candidates, focus on retaining the accepted prefix length, the final committed count, and the drafting, verification, and rollback time. Request pairing, quality gates, and multi-round statistics use the methods in [Benchmark and Decision](./07_benchmark_and_decision.md).

## Related Reading

- [Speculative decoding paper](https://arxiv.org/abs/2211.17192)
- [EAGLE-3 paper](https://arxiv.org/abs/2503.01840)
- [DFlash paper](https://arxiv.org/abs/2602.06036)
- [vLLM Speculators algorithm guide](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/decision_guide/)
