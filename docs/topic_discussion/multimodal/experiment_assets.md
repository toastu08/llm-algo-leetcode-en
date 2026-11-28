# Multimodal and Vision Inference Experiment Assets

This topic does not yet have a fixed dedicated GPU environment. For now, fix the data, workloads, and result structure first; real detection and VLM experiments use isolated environments respectively, and the detection, Transformers, and serving backend dependencies must not be installed together just to share an environment.

## Data and Workload Roles

| Role | Must be fixed | Main use |
|:---|:---|:---|
| Detection sample | Image and annotation versions, category mapping, input size | AP/AR, missed/false detections, and stage latency |
| VLM sample | Image, question, reference answer, template, and output cap | Task quality, visual tokens, TTFT/TPOT |
| Failure slice | Corrupted media, extreme aspect ratios, small objects, OCR, or long responses | Validate degradation and rollback conditions |

## Environment Responsibilities

| Environment | Task | Should not be responsible for |
|:---|:---|:---|
| CPU input-contract environment | Image size, annotation, template, and result field tests | GPU performance conclusions |
| Single-GPU detection environment | Quality, stage latency, and peak memory of the fixed detector | VLM generation serving conclusions |
| Single-GPU VLM environment | Vision encoding, prefill, decode, and capacity comparison | Detection AP/AR |
| Serving backend environment | Concurrency, caching, runtime compatibility, and tail latency | Model training gains |

## Recommended Validation Order

1. Run the CPU input and result contract tests first.
2. Establish the detection baseline and the VLM baseline separately; do not rank across branches.
3. Collect stage time, peak memory, quality, and failure samples.
4. Change only one main variable and run paired re-measurement.
5. Check the processor, vision operators, artifacts, and fallback path on the target runtime.
6. After meeting the quality, performance, capacity, and recovery gates, enter Part 05 open practice.

## Real Evidence Still Missing

- Real-time detection: a single-GPU quality–latency baseline on a fixed public data slice and a comparison against the exported runtime.
- VLM: model roles, visual token budgets, and real request baselines suited to 12 GB and 24 GB single GPUs.
- Serving: concurrency, caching, and failure-recovery results for the multimodal backend.

These gaps should be filled in order; without real backend results, do not substitute a CPU probe or theoretical ledger for a deployment conclusion.
