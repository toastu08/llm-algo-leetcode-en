# 01 Request Path and Metrics

## Learning Questions

One request waited a long time before seeing its first token, while another saw its first token quickly but kept stalling afterward. The two may have similar total elapsed time, yet the waiting happens at different places. When a request gains an execution chance, how the input establishes the cache, and when subsequent generation returns — all of these need to be observed along the same path.

First track how requests form an execution batch and how the model and cache support continuous generation, then use time records to distinguish the first-token wait, generation intervals, and request completion. Throughput, tail latency, and failures need to be compared under an explicit workload and service objective before it is possible to judge whether a change is useful.

## The Input Builds the Cache and Later Generation Keeps Reading and Writing

A text generation request contains a prompt and generation rules. The prompt is tokenized into input tokens, and the model progressively selects output tokens from the vocabulary; a token is the unit the model processes and is not equivalent to a single Chinese character or word. After arrival, a request may first queue, and only after it gains admission and its input is ready does it enter model execution. Prefill processes the input tokens, establishes at each layer the key-value cache (KV Cache) needed by later attention computation, and produces the result used for the first sampling. The longer the input, the more positions usually need to be processed, and the initial cache grows accordingly.

After the first sampling, decode keeps advancing with new tokens: it reads the previous cache, computes and appends keys and values for the new position, and then obtains the result needed for the next sampling. A request thus generates while its cache grows, and content can be returned to the client incrementally. The scheduler decides between these execution rounds which requests receive resources; KV Cache runs through prefill and decode, scheduling runs through queueing and execution, and both affect the time until output is seen.

Generation can stop normally on encountering the agreed end-of-sequence token (EOS), and also ends when it reaches the output length limit, but the latter may truncate an answer that is not yet complete. Cancellation, timeout, and execution failure must also each retain a termination state, and cannot all be counted as a successful return.

![A request passes through prefill and decode, with KV state running through generation](../../docs/public/topic_discussion/inference_optimization/request_lifecycle_zh.svg)

## Forming One Execution Batch from the Request Queue

When a single request runs, the time record mainly describes its own processing and return. Once other requests are added, every request still goes through the same states, but the moment it starts executing and its subsequent generation intervals may change because of resource competition. For example, while existing requests are decoding, a newly arrived long input that consumes a larger share of this round's time may delay the next token of those existing requests.

Concurrency describes how many requests have not yet finished at the same moment, arrival rate describes how many requests enter per unit time, and the execution batch (batch) is the set of requests actually selected for processing in this round. Suppose four requests A, B, C, and D have all arrived and have not yet finished: A is decoding, B is processing its input in chunks, and C and D are still waiting. If a given round selects A to advance one decode position and B to process four input tokens, that yields two batch members and five tokens to process. A concurrency of four does not mean this round's batch also has four requests, and even less does it mean this round only has four tokens of work.

From reading the queue and states, selecting members and workload, to model execution, necessary sampling, and state updates, these make up one serving iteration. One iteration may invoke multiple compute kernels, and it is not guaranteed that every request returns a new token: while B's input is not yet fully processed, there may be only cache-progress updates; if A finishes, only the next round has a chance to give the freed capacity to waiters. Even when a member slot frees up, the cache and this round's budget must still be checked to see whether admission is allowed.

| Quantity in the same round | Value in the example | What it describes |
| --- | --- | --- |
| Concurrent requests | 4: A, B, C, D | Requests that have arrived and not yet finished |
| Batch members | 2: A, B | Requests actually selected for processing in this round |
| This round's token workload | 5: A's 1 position, B's 4 input tokens | Number of token positions this round plans to hand to the model |
| Waiting requests | 2: C, D | Requests that did not gain an execution chance in this round |

## How Resources and the CPU–GPU Division of Labor Affect Waiting

In an ordinary single-instance GPU service, multiple requests usually share the same set of model weights, and each retains the KV state it still needs to read; compatible prefixes may also share part of the cache. The temporary activations and workspace produced during execution also occupy device memory. Adding requests can therefore both raise the utilization of the same set of weights and increase cache residency and this round's workload, so higher throughput and faster per-request completion need to be observed separately.

The CPU side usually handles input organization, queue management, batch preparation, compute submission, and return handling, while the GPU side mainly executes the model's tensor computations. After A and B above are selected, their inputs and state information must still be ready before the device can start this round's computation; even if the GPU computation is short, it may wait for the next batch of work. Whether the next round's preparation can overlap with the current computation depends on data dependencies and execution resources, and waiting cannot be eliminated merely by increasing concurrency.

When observing resources, first distinguish three kinds of limits: model computation takes time, reading and moving weights and historical state takes time, and device memory capacity limits how much state can be retained. GPU utilization or a single device-memory number cannot by itself determine which kind of limit is in play; execution intervals and the various kinds of residency need to be observed together. Hardware intuition can be revisited in [Part 01 · 03: GPU Architecture and Memory](../../01_Hardware_Math_and_Systems/03_GPU_Architecture_and_Memory.ipynb).

| Resource object | How long it is retained | The part that changes with requests |
| --- | --- | --- |
| Model weights | Usually resident for the lifetime of the model instance | More requests usually do not require copying the full weights for every request |
| KV state | Retained while later generation still needs to read it; released or reused after termination according to reference counting and cache policy | Grows with context and resident request count, and compatible prefixes may be shared |
| Temporary activations | Retained while subsequent operations of the current computation still need them | Varies with batch, token count, and computation shape |
| Execution workspace | Allocated by the execution backend and possibly reused | Varies with kernel and execution path, and is not equivalent to state exclusively owned by a single request |

## The Request May Not Be Finished After the Last Token

Construct a record that uses a single clock: the request arrives at 0 ms, gains admission at 12 ms, its input is ready at 15 ms, the first token returns at 45 ms, the remaining three tokens return at 55, 65, and 75 ms, and the termination signal is received at 80 ms. The first-token latency is 45 ms, including queueing, input preparation, prefill, and the first return; the three subsequent intervals are all 10 ms, and the span from first to last token is 30 ms. The 5 ms after the last token still counts as time spent waiting for the request to finish, so the end-to-end latency is 80 ms. These values explain the boundaries; they are not measured results.

Let $t_a$ be the arrival time, $t_1$ and $t_n$ the receipt times of the first and last output token, $t_e$ the normal or abnormal termination time, and $n$ the number of output tokens. Times use the same clock and unit; when output has been produced and the record is complete, the client-side metrics are:

$$
\mathrm{TTFT}=t_1-t_a,\qquad
\mathrm{E2E}=t_e-t_a,\qquad
\mathrm{TPOT}=\frac{t_n-t_1}{n-1}\quad(n>1).
$$

In the example above, the average time per output token (TPOT) is $(75-45)/(4-1)=10$ ms. If the termination instant is used for the calculation instead, the result is $(80-45)/3\approx11.7$ ms, which additionally counts the end tail. When only one token is output there is no subsequent interval, so TPOT is recorded as not applicable; a request cancelled before the first output still has a termination time and can compute E2E, but has no TTFT or TPOT, and the missing value must not be filled with zero.

A real streaming interface may place multiple tokens into one content block. In that case what is recorded directly is the first and last content instants, and even if the backend gives an accurate total token count, the interval computed from the content span is only an average-interval proxy. The average may also mask a single longer stall in the middle, so per-token or per-content-block intervals should be examined at the same time. Transfer and buffering change content arrival times, and client records alone cannot separate GPU computation time; the device time of prefill needs to be read from backend events separately.

## Single-Request Latency and Whole-Batch Throughput Use Different Samples

Latency describes one request, while throughput describes how much work was completed within an observation window. For example, two requests both complete successfully with 60 tokens of output in total, and 2 seconds pass from the start of sending until both requests terminate; the successful-request throughput is 1 request per second (requests/s), and the output throughput is 30 tokens per second (tokens/s). The two metrics use the same window yet count different work; input throughput must also be stated separately from output throughput. This window includes queueing, transfer, and the end tail, and averaging the generation rate of each request cannot replace the whole-batch output throughput.

Failure records also affect interpretation: a request cancelled before its first output still enters the termination state and the completion-rate count, but it cannot enter the TTFT sample. When computing metrics such as P95 (the 95th percentile), state whether normally completed requests or all requests that have produced a first token are used, and keep the failure count and sample count. Peak device memory is a resource observation, and it must further distinguish the usage of the serving process from the total device usage that includes other processes.

| Observation | Time or resource scope | What to check together |
| --- | --- | --- |
| TTFT | From arrival to the return of the first token | Queueing, input length, prefill, and return |
| TPOT | Average interval after the first token | Context, active batch, scheduling, and transfer |
| E2E | From arrival to normal or abnormal termination | Last content, end tail, and termination state |
| Throughput | Completed requests or effective output within one explicit observation window | Arrival rate, concurrency, failures, and actual output length |
| P50/P95/P99 | Percentiles of the same request metric | Sample count, request type, and statistics window |
| Peak device memory | Highest residency of weights, activations, KV, and workspace | Concurrency, length, execution path, and other processes |

## Reading From the Metrics Whether a Change Is Faster

Before comparing, decide which interval should be improved: interactive requests may care about the first-token wait, long answers may care about subsequent generation intervals, and offline batch jobs may care about effective output within a fixed window. Lower latency is better and higher throughput is better, so the two kinds of ratio point in different directions. For the same latency metric and the same statistical sample, the latency speedup is "baseline time ÷ candidate time"; the throughput improvement factor is "candidate throughput ÷ baseline throughput". The denominator must be greater than zero, and a missing metric stays not applicable and must not be filled with zero to compute a gain.

For example, in a set of constructed paired results, the TTFT P95 drops from 200 ms to 160 ms, a speedup of 1.25 and a latency reduction of 20%; if under the same workload and statistics-window definition the output throughput rises from 100 to 120 tokens/s, then throughput improves by 20% with an improvement factor of 1.2. The two answer different questions and are not guaranteed to improve together. When comparing P95, use the P95 of each of the two samples; computing per-request ratios first and then taking P95 yields a different statistic.

These ratios are meaningful only when placed back in the workload and quality conditions. If a candidate truncates answers early, or more requests fail, it may appear faster because it does less work; actual output length, stop reason, failures, and task quality must be checked together. A drop in device memory is a resource gain that may support longer context or more resident requests; whether it further improves throughput and waiting requires a separate comparison under the corresponding workload. A change must therefore state at the same time what it saves, what cost it adds, and under which request conditions it meets the goal.

## The Same Model Can Also Form Different Workloads

A fixed-workload single-concurrency measurement lets requests execute one after another, which makes it easier to first observe the time records of input processing, generation, and completion and to reduce competition between in-flight requests. Once the measurement is complete, use a multi-request comparison to observe waiting and batch changes, and only then is it easy to distinguish the basic execution cost from the extra time caused by competition. Complete records and recomputable metrics show that this baseline can be used for comparison; whether the SLO is met still needs to be checked separately against the target threshold.

Lengthen the input in the example, and the work before the first token and the initial KV usually grow accordingly; lengthen the output, and decode rounds increase, keeping the cache longer. If multiple requests arrive at the same time within a short period, they may queue because of resource competition even if each input is unchanged. Repeated prefixes offer a chance to reuse the cache, but whether existing computation can be skipped depends on the backend's reuse capability and on the hits in this run. The same average length cannot describe these differences.

Forcing a fixed generation length can isolate the workload, but it cannot at the same time claim to have verified natural stopping behavior; when natural termination is allowed, the actual output length and stop reason are retained to explain throughput. Which conditions baseline and candidate share and how configuration differences are recorded are covered in [Paired Comparison Method](./07_benchmark_and_decision.md).

Model structure is also a comparison condition: grouped-query attention (GQA) reduces the number of KV heads needed for multiple query heads, and a mixture of experts (MoE) selects the experts executed in this round according to routing. Models with the same parameter count may still differ in actual computation per round and in cache requirements.

## The Service Objective Decides Which Changes Are Worth Adopting

The service-level objective (SLO) writes usage-experience or reliability requirements as measurable thresholds. It must state the target workload, observation window, metric, and threshold at the same time. For example, a constructed objective could be: under an agreed set of request streams and statistics window, the first-content latency P95 of requests that have produced content does not exceed 300 ms, and the failure rate of all requests does not exceed 1%. This observes both the waiting of slower requests and the failures of all requests, avoiding a situation where failure records disappear from the latency sample and thereby hide a service problem. These thresholds are only examples.

If a candidate increases overall token throughput but pushes the first-content latency P95 beyond that threshold, it still does not meet this interactive service objective. Offline jobs can adopt different waiting and throughput objectives, so the performance ranking depends on the use case. Whether answers are correct and whether the format is compliant must still be checked separately with fixed task samples; non-empty output and a successful request only show that the corresponding execution completed, and cannot replace task quality. A record sufficient to recompute the metrics also does not mean those metrics have already met the objective.

## Use the Symptom to Choose the Next Observation

| Request symptom | What to distinguish first | Direct entry point |
| --- | --- | --- |
| The longer the input, the slower the first token | Queueing or in-layer computation | [Model Forward](./02_prefill_and_attention_kernel.md) |
| Continuous stalling after the first token | Generation advance, KV reads, or round waiting | [Decode](./03_decoding_strategies.md), [Cache](./04_kv_cache_lifecycle_and_reuse.md) |
| The long tail worsens as concurrency increases | Admission, batching, and stage quotas | [Serving Scheduling](./05_serving_scheduling_and_pd.md) |
| Weights or state approach capacity | Which kind of residency consumes the main budget | [Cache](./04_kv_cache_lifecycle_and_reuse.md), [Low-Precision Execution](./06_quantized_inference_and_deployment.md) |
| Local or throughput improvement, while overall waiting or failures still exceed the target | Input protocol, bottleneck shift, SLO, and failure samples | [Unified Benchmark](./07_benchmark_and_decision.md) |

## Related Reading

Use event replay to check states and metrics, then practice measurement verification with real client records:

- [Request Lifecycle Mechanism](../../02_PyTorch_Algorithms/INF-REQUEST-LIFECYCLE_Inference_Request_Lifecycle.ipynb): legal transitions, missing metrics, and statistical samples.
- [Part 02 · 66: Single-GPU Inference Measurement Baseline](../../02_PyTorch_Algorithms/66_Inference_Performance_Comparison.ipynb): content-block times, per-round statistics, and the conditions under which the baseline can be cited.
