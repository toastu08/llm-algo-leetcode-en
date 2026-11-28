# 01 · Inference Service Delivery Project

> Project type: integrated delivery　Environment: `INF-VLLM-011-CU128`

## Project Goal

This project independently fixes the model, request workload, and service threshold, and compares two combined configurations in the same single-GPU environment: the baseline (caching disabled, `max_num_seqs=4`) and the candidate (caching enabled, `max_num_seqs=8`). Based on answer accuracy, response completeness, latency, throughput, memory, and baseline recoverability, the project forms an `accept / tune / reject` decision; exact text match rate serves only as auxiliary information. The handoff checklist from Part 02 · 72 is optional and only records the candidate source; this project re-measures both candidates.

69 and 70 measure local mechanisms respectively; this project only determines whether the service configuration composed of caching and the concurrency limit is suitable for delivery, and does not separate the individual benefit of the two settings.

## Inputs and Outputs

| Project Stage | Required Inputs | Main Actions | Output |
|:---|:---|:---|:---|
| Independent admission | Fixed model cache, serving environment, and frozen request set | Check asset availability; optionally read the 72 handoff checklist as a source | Input identity for this experiment |
| Paired re-measurement | The same model, generation parameters, request set, and arrival pattern | Automatically start the baseline and candidate; save answer checks, stop reasons, request outputs, and GPU readings | Accuracy, completeness rate, latency, throughput, success rate, and memory |
| Delivery judgment | Paired results, service configuration, baseline configuration, and threshold | Check service failures, output changes, SLO, and resource constraints | `accept / tune / reject` decision record |

## How to Run

The project uses only one environment, `INF-VLLM-011-CU128`; the notebook starts the service per candidate, sends requests, and shuts down the service:

1. Create `INF-VLLM-011-CU128` according to the [Inference Optimization Quickstart](../../topic_discussion/inference_optimization/quickstart.md#inf-vllm-quickstart).
2. Open [`Inference_Service_Project.ipynb`](./Inference_Service_Project.ipynb) and set a unique `RUN_LABEL` in layer 1; in each round only change `ACTIVE_CANDIDATE` to select the baseline or the candidate. The model check only reads the local cache and does not download.
3. The default `RUN_STAGE` is `contract_check`; after completing the check and setting a unique label, switch to `measure`. The notebook starts and shuts down vLLM for the current candidate.
4. Using the same label, measure the baseline and the candidate in sequence, then run the result-check and close-out cells to generate a complete delivery record.

## Project Scope

This project compares the joint configuration of caching and the concurrency limit and does not separate the individual benefits; single-GPU results do not represent multi-GPU, disaggregated deployment, or failover behavior.

## Preregistered Metrics

These are the pre-experiment judgment metrics and directional hypotheses, not result commitments; do not fill in performance numbers before local measurement.

| Metric | Comparison Purpose | Expected Direction or Threshold |
|:---|:---|:---|
| Request success rate | Check service availability | Target 100%; any request failure cannot pass |
| Standard-answer accuracy | Check the final integer of 5 fixed arithmetic requests | Target 100%; repeat each of the 5 tasks 4 times, 3 rounds per group |
| Complete correct rate, normal stop rate | Check both answer correctness and `finish_reason=stop` | Target 100%; `length` counts as truncation and cannot be counted as complete correct |
| Answer format validity rate | Check whether `Answer: <integer>` is output | Target 100%; output not in the format does not count as a verifiable answer |
| Same-question answer repeat consistency | Check whether repeated requests for the same arithmetic problem obtain the same numeric answer | Record stability, and help explain whether different text is merely a wording change |
| Exact text match rate | Compare the complete text of the same request between baseline and candidate | Record differences as diagnostics; it does not replace answer correctness and does not block the candidate on its own |
| TTFT P95 | Measure the first-token wait | Expected not to rise under the shared-prefix workload; must be below the configured threshold |
| TPOT P95, output throughput | Check whether the generation phase regresses | TPOT does not exceed the threshold, and throughput is not below the threshold |
| GPU peak usage | Observe memory changes after adjusting the service configuration | Does not exceed the configuration limit; recorded readings include other processes on the same GPU |

Caching mainly reuses the prefill computation of repeated prefixes, so focus on TTFT; results from short experiments do not represent production traffic.

When multiple candidates pass at the same time, the project by default compares TPOT P95, TTFT P95, and throughput in that order; an actual project should predefine the ranking objective in the configuration.

## Follow-up Extensions

After Part 02 · 81 completes multi-GPU validation, a distributed service candidate can be added, but the same request and quality protocol is still required. Multi-machine fault injection, elastic scaling, and production traffic replay should be extensions of subsequent integrated projects, and are not replaced by the current single-GPU evidence.
