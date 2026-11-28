# 06 Visual and Multimodal Delivery Decision

The final comparison must take place within the same task branch. Detection candidates are compared with the detection baseline, and VLM candidates with the VLM baseline; the two branches may share resources and deployment constraints, but they do not share quality scores.

![The two vision branches pass the quality, performance, and compatibility gates separately](../../docs/public/topic_discussion/multimodal/multimodal_delivery_gates.svg)

## Which Gates Must a Candidate Pass

| Gate | Detection evidence | VLM evidence | Action on failure |
|:---|:---|:---|:---|
| Identity | Model, weights, input size, data version | Model, vision tower, processor, template, data version | Complete the identity and rerun |
| Quality | AP/AR, categories, and failure slices | Task score, format, safety, and failed responses | Reject or tune the candidate |
| Performance and capacity | End-to-end latency, P95, FPS, peak memory | TTFT, TPOT, throughput, cache, and peak memory | Return to critical-path attribution |
| Compatibility and recovery | Exported operators, runtime, fallback path | Processor, vision operators, backend, and rollback version | Change the path or keep the baseline |

## How Paired Re-measurement Avoids Invalid Comparisons

Change only the main candidate variable at a time, and fix the hardware, data, input specification, quality set, warm-up, and repetition rules. When model scale, image resolution, and runtime change at the same time, the result can only form a comparison of approaches; the difference cannot be attributed to a single mechanism.

![Baseline and candidate paired within a branch to form an adoption judgment](../../docs/public/topic_discussion/multimodal/multimodal_paired_decision.svg)

## How to Make the Adopt, Tune, or Reject Decision

- Adopt: the quality gate passes, the end-to-end gain is repeatable, capacity and runtime are compatible, and a rollback path exists.
- Tune: the direction holds, but the evidence on failure slices, repetition count, tail latency, or execution path is insufficient.
- Reject: quality degrades, the artifact cannot be loaded, capacity is unacceptable, or the local optimization brings no end-to-end gain.

## How the Two Branches Enter Integrated Delivery

Detection deployment and VLM serving each enter [Part 05 Integrated Projects](../../05_Integrated_Projects_and_Decisions/intro.md) carrying their own quality baseline, stage performance, runtime compatibility, and rollback evidence. Integrated delivery can compare resource and maintenance costs, but the adoption judgment must still be made within each task branch; detection AP/AR and VLM task scores cannot substitute for each other.
