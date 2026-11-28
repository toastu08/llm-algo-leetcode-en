# Deployment Question Chain: Tracking a Candidate Through Delivery

This question chain tracks the same model candidate throughout. The starting point is a locatable model and artifact; the end point is an adoption, tuning, or rejection decision made under fixed quality and service goals. Any identity change, silent fallback, or environment change along the way makes the earlier and later results non-comparable.

`Candidate identity → load gate → device execution path → serving topology → regression evidence → cost and rollback → delivery decision`

## What Objects Together Define a Deployment Candidate

A model name is not enough to identify a deployment. The model revision, weights or quantized artifact, tokenizer, input template, runtime configuration, and workload together determine the actual execution object; a change to any one of them must form a new candidate identity.

See [Model Artifacts and Deployment Contract](./01_model_artifact_and_deployment_contract.md) for candidate identity and pre-load checks.

## Why Files That Exist May Still Fail to Execute

The inference backend needs to recognize the model structure, artifact format, and configuration, and select the available data types and computation paths for the target device. Declared support, successful loading, and actually hitting the target compute kernel are three different levels of evidence; silent dequantization or fallback can only count as a functional path, not as a low-precision execution gain.

![Execution path from the model framework to the serving runtime](../../docs/public/topic_discussion/deployment_heterogeneous/framework_runtime_path.svg)

See [Inference Backend Compatibility and Single-Node Execution](./02_backend_compatibility_and_single_node_execution.md) for loading and backend differences, and [Accelerator and Runtime Compatibility](./07_accelerator_runtime_compatibility.md) for the device capability gate.

## Which Devices Requests and State Actually Pass Through

Input preparation, weight residency, KV state, computation results, and output write-back may be distributed across the host, GPU, other accelerators, or network nodes. Only transfers and synchronizations on the critical path change end-to-end time; observing device utilization alone cannot identify the bottleneck.

![Device coordination: requests, transfers, computation, state, and output](../../docs/public/topic_discussion/deployment_heterogeneous/device_coordination_path.svg)

You need to record object residency, transferred bytes, synchronization events, and stage times; see [Device Coordination and Data Path](./03_device_coordination_and_data_path.md) for the specific method.

## What Should Change When a Single Instance Is Insufficient

When capacity, throughput, or tail latency falls short, the candidate may add serving replicas, partition the model, separate prefill and decode, or change the device–edge–cloud placement. Different options change different objects, so state ownership, handoff bytes, network waits, failure domains, and degradation paths must be recorded separately.

![Choice of serving forms beyond a single instance](../../docs/public/topic_discussion/deployment_heterogeneous/service_tier_selection.svg)

See [Multi-Device and Service Tiers](./04_multi_device_and_service_tiers.md) for multiple devices and stage separation, and [Device–Edge–Cloud Placement and State Handoff](./08_edge_cloud_placement_and_handoff.md) for changes in region and device tier.

## How to Confirm That an Upgrade Has Not Changed Quality or the Execution Path

Results before and after a release are comparable only when the model, artifact, input protocol, workload, and statistical method can be mapped to each other. Run logs need to retain quality failures, load failures, capability fallbacks, resource shortages, and performance regressions at the same time; the failure type determines whether to block, re-test, degrade, or roll back.

See [Observability, Regression, and Release](./05_observability_regression_and_release.md) for paired regression and failure handling.

## Which Candidate Is Worth Delivering

First eliminate candidates with incomplete identity, failed loading, unqualified quality, or an unclear path, then compare effective throughput, tail latency, capacity, unit cost, and maintenance cost. Cost is meaningful only for results that meet the quality gate and complete requests stably; failed runs cannot gain an advantage through low cost.

![How deployment candidates are filtered by quality, resources, service goals, and cost](../../docs/public/topic_discussion/deployment_heterogeneous/deployment_decision_funnel.svg)

See [Heterogeneous Selection and Cost Decision](./06_heterogeneous_selection_and_cost_decision.md) for candidate comparison methods. Final delivery must also save the executable configuration, artifact manifest, environment snapshot, failure records, degradation path, and rollback version.
