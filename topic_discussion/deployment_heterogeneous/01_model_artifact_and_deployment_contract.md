# 01 Model Artifacts and Deployment Contract

Why is "having weight files" not the same as getting a deployable candidate? What actually executes at deployment time is a combination of model version, tokenizer, chat template, model artifact, and runtime configuration. If any one of these is missing, later benchmark tests cannot be reliably reproduced or compared even if the numbers exist.

## How the Candidate Identity Stays Traceable

![Deployment contract: from model source to observable results](../../docs/public/topic_discussion/deployment_heterogeneous/deployment_contract.svg)

| Contract layer | What should be fixed | Common mismatch |
|:---|:---|:---|
| Model identity | Name, revision, architecture, license, and source | Models with the same name but different revisions whose weights or configuration have changed |
| Input semantics | tokenizer, chat template, special tokens, modality processor | The prompt looks the same, but the actual token sequence differs |
| Model artifact | Weight format, quantization method, scaling metadata, checksum | The file is visible, but the inference backend cannot recognize it or a companion file is missing |
| Runtime | Engine, version, data type, key configuration, and launch parameters | The default configuration changes the context, cache, or execution path |
| Output and quality | Sampling parameters, stop conditions, task metrics, and failure rules | Only latency is compared, without confirming whether the output still meets the target |

The smallest unit of a deployment record is not the "model name" but `model + revision + artifact + tokenizer/template + backend config + workload`. This combination is the candidate identity used in later comparisons.

## How the Artifact Manifest Links the Three Gates

The artifact manifest does not replace the model repository or logs; it aggregates the key references needed for re-measurement alongside one experiment. It is recommended to record at least the following for every candidate:

```text
artifact_id / model_revision / tokenizer_revision / format / checksum
backend / backend_version / precision / launch_config
hardware / runtime / workload_id / quality_protocol
```

When loading fails, keep the same artifact manifest and an error summary as well. Failure is compatibility evidence and should not be silently discarded.

### A Reusable Artifact Manifest

The structure below is not tied to a particular inference backend. A project may add its own fields, but it must not omit the candidate identity, input contract, and quality protocol.

```json
{
  "candidate_id": "qwen-text-int4-v1",
  "model": {"name": "", "revision": "", "architecture": ""},
  "input_contract": {"tokenizer_revision": "", "chat_template": "", "modalities": ["text"]},
  "artifact": {"format": "", "precision": "", "path": "", "checksum": ""},
  "quality_gate": {"dataset": "", "metric": "", "threshold": null},
  "provenance": {"source": "", "created_at": "", "notes": ""}
}
```

`candidate_id` is used to link the artifact, the launch configuration, and the result JSON; it is not a name for model capability. If any one of the quantization format, revision, or template is changed, a new candidate identity should be generated so that incomparable results are not mixed together.

### Identity, Loading, and Quality Gates

| Gate | Facts that must be confirmed | Correct handling after a failure |
|:---|:---|:---|
| Identity gate | Model version, tokenizer, template, and model artifact references are complete | Complete the artifact manifest; do not start the performance comparison |
| Loading gate | The target runtime can recognize the model artifact and complete a minimal request | Record the compatibility failure and the environment; do not fill in performance fields |
| Quality gate | Outputs on the fixed quality set meet the threshold or the manual review rule | Mark it as `reject` or return to quantization/training adjustment; do not let a speed gain override a quality problem |

The order of these three gates matters: the performance comparison must come after the loading gate and the quality gate. [Part 02 · 82 Quantization Artifact Evaluation](../../02_PyTorch_Algorithms/82_Quantization_Artifact_Evaluation_Project.ipynb) carries artifact and quality admission; [Part 02 · 72 Single-GPU Multi-Model Deployment](../../02_PyTorch_Algorithms/72_Multi_Model_Deployment_Comparison.ipynb) and [Part 02 · 83 Quantized Serving Analysis](../../02_PyTorch_Algorithms/83_Quantized_Serving_Profile_Benchmark.ipynb) take over the serving comparison after admission.

![Identity, loading, and quality gates of a deployment candidate](../../docs/public/topic_discussion/deployment_heterogeneous/deployment_contract_gates.svg)

## Which Evidence May Enter the Performance Comparison

A model artifact passing the loading gate only means that the current environment can start it; only after passing the quality gate does it qualify for the performance comparison. Any result missing the model version, template, or quality protocol should be marked as "candidate identity incomplete" rather than having its speed compared with that of other candidates.

## From Artifacts to Backend Validation

The quantization topic explains format, scale, and error; the post-training topic produces adapters, merged models, or checkpoints. The deployment topic checks whether these artifacts carry a complete identity, whether the target runtime can load them, and whether they can enter a comparison under the same quality protocol.

Next, read [02 Inference Backend Compatibility and Single-Node Execution](./02_backend_compatibility_and_single_node_execution.md) to connect a static model artifact to an actual runtime.
