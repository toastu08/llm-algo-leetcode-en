# Verification Checklist for Inference Projects 66–72

This page is the execution checklist for the `Part 02` inference projects. It supplements the experiment notes in the notebooks and does not replace each section's problems, answers, and strategy explanations.

## Verification Sequence

```text
Static checks → answer-area regression → real backend smoke test → JSON schema check → conclude only after scaling up the workload
```

## 1. Static Checks and Answer-Area Regression

Run from the repository root:

```bash
python -m py_compile \
  tools/inference_result_schema.py \
  tools/inference_project_runtime.py \
  tools/benchmark_inference_backend.py

python tools/test_notebook_answers.py \
  --dir 02_PyTorch_Algorithms \
  --mode answer

python tools/check_docs_links.py \
  --skip-convert --skip-mirror-check --skip-build
```

To verify a single section only:

```bash
python tools/test_notebook_answers.py \
  02_PyTorch_Algorithms/66_Inference_Performance_Comparison.ipynb \
  --mode answer
```

## 2. Run Entry Points and Project Grading

| Project | Default level | Notebook switch | Result file | Verification boundary |
|---|---|---|---|---|
| 66 | Practice-P2 | `RUN_REAL_BACKEND = True` | `66_vllm_real.json` | Fully verifies model resolution, dtype, ports, the vLLM lifecycle, and the benchmark |
| 67 | Practice-P1; optional P2 | `RUN_REAL_BACKEND = True` | `67_quantized_deployment.json` | Defaults to a deployment smoke test; the quantized model and quantization launch parameters need separate configuration |
| 68 | Practice-P1; P2 extension | `RUN_BACKEND_SMOKE = True` | `68_backend_smoke.json` | Can only verify the baseline endpoint; speculative decoding cannot be claimed to be enabled on this basis |
| 69 | Practice-P1; optional P2 | `RUN_REAL_BACKEND = True` | `69_prefix_cache.json` | Must confirm the prefix cache switch, hit rate, and invalidation overhead, not just that the service started successfully |
| 70 | Practice-P1; optional P2 | `RUN_REAL_BACKEND = True` | `70_scheduler.json` | Requires a concurrent workload; a single smoke test cannot represent the scheduler's overall benefit |
| 72 | Practice-P1; optional P2 | Step 5 deployment switch | `72_model_deployment.json` | With a fixed workload, compares the specific model / revision / artifact / backend / hardware; records load status, TTFT, TPOT, throughput, P99, memory, and quality |

In a real GPU environment, the notebook uses `tools/inference_project_runtime.py` to:

- resolve the model from `auto`, `modelscope`, `huggingface`, or `local`;
- select an available dtype automatically;
- select a free port automatically and wait for the service to become ready;
- run an OpenAI-compatible benchmark;
- save the results to `benchmarks/results/`;
- stop the backend in `finally`.

66 uses a dedicated entry point compatible with older vLLM / multi-environment notebooks, but still reuses the same benchmark parameters and the `normalized_result` output; 67–70 use the shared runtime helper. For 72, configuration auditing and comparison records are completed first, while real backend startup and result persistence are a later increment. Every entry point connected to the runtime must satisfy the requirement that “a failed startup does not produce a successful conclusion, cleanup runs after the service ends, and results are written under the repository root”.

When opening a notebook from Colab / ModelScope, first make sure the repository is already cloned and run from the repository root; if there is no GPU, keep the real backend switch off.

## 3. 66 Real Backend Verification

In section 66's configuration cell, set:

```python
RUN_REAL_BACKEND = True
```

Run Step 6. After it completes, check:

```bash
ls -lh benchmarks/results/66_vllm_real.json
jq '.normalized_result' benchmarks/results/66_vllm_real.json
```

You should see fields such as model, backend, dtype, concurrency, TTFT, TPOT, E2E latency, throughput, and decision.

## 4. 67–72 Verification

Open the optional run cell of each corresponding notebook:

- 67: Set `RUN_REAL_BACKEND = True`. To verify a genuinely quantized deployment, replace `MODEL_ID` with a quantized model or a local quantized directory; the current default model only proves the serving pipeline.
- 68: Set `RUN_BACKEND_SMOKE = True`. The result is a backend smoke test of the speculative baseline; a real speculative experiment still requires a draft model and verify capability.
- 69: Set `RUN_REAL_BACKEND = True` and confirm that the backend's prefix-cache configuration is actually enabled.
- 70: Set `RUN_REAL_BACKEND = True`, use a workload with concurrency 4 at minimum, then compare TTFT, TPOT, throughput, and fairness.
- 72: Turn on the deployment switch in Step 5, first fix the 66 workload, then change only the model, model artifact, or backend at a time; you must record the model ID, revision, format, dtype, hardware, and load status.

The automation boundaries of each section are as follows:

| Project | Completed automatically | Still requires learner confirmation |
|---|---|---|
| 66 | Model resolution, ports, service lifecycle, benchmark, result saving | Whether vLLM matches the current CUDA/driver |
| 67 | Model resolution, service smoke, result saving | Quantization format, quantization launch parameters, and quality regression |
| 68 | baseline backend smoke, result saving, service cleanup | draft model, acceptance rate, verify cost, and the real speculative configuration |
| 69 | backend startup, benchmark, result saving, service cleanup | Whether the prefix cache is truly enabled, the hit rate, and the invalidation overhead |
| 70 | backend startup, concurrent benchmark, result saving, service cleanup | workload scale, fairness, queuing, and long-run stability |
| 72 | Model and backend configuration checks, comparison records, and result field preparation | Whether the specific model supports the target backend, whether the artifact / kernel matches, and real quality and performance evidence |

Therefore, `RUN_BACKEND_SMOKE = True` applies only to the pipeline check for 68; it does not automatically upgrade a baseline smoke test into a speculative decoding experiment. 67's default Qwen model also only verifies the deployment pipeline and cannot directly represent quantization gains. 72's CPU path only verifies configuration and decision logic and cannot replace deployment evidence for a real model and backend.

Check the result files:

```bash
ls -lh \
  benchmarks/results/67_quantized_deployment.json \
  benchmarks/results/68_backend_smoke.json \
  benchmarks/results/69_prefix_cache.json \
  benchmarks/results/70_scheduler.json \
  benchmarks/results/72_model_deployment.json
```

## 5. Unified JSON Schema Check

The 66–72 results may keep strategy-specific fields, but the common results are located in `normalized_result`, with version
`inference-benchmark/v1`. Run:

Historical 66 results may have only the old top-level fields. Do not overwrite the raw measurement files; you can use the tool below to save a separate normalized result:

```bash
python tools/normalize_inference_results.py \
  benchmarks/results/66_vllm_real.json \
  --output benchmarks/results/66_vllm_real_normalized.json \
  --project 66 \
  --strategy vllm-real
```

New runs have `normalized_result` written automatically by `tools/benchmark_inference_backend.py`; the migration tool is mainly used to preserve comparable fields from historical experiments.

```bash
for f in \
  benchmarks/results/66_vllm_real.json \
  benchmarks/results/67_quantized_deployment.json \
  benchmarks/results/68_backend_smoke.json \
  benchmarks/results/69_prefix_cache.json \
  benchmarks/results/70_scheduler.json \
  benchmarks/results/72_model_deployment.json; do
  echo "=== $f"
  jq -e '
    .normalized_result.schema_version and
    .normalized_result.config.model and
    .normalized_result.config.backend and
    .normalized_result.config.dtype and
    .normalized_result.config.batch and
    .normalized_result.config.concurrency and
    .normalized_result.config.cache_policy and
    .normalized_result.metrics.ttft_ms and
    .normalized_result.metrics.e2e_latency_ms and
    .normalized_result.decision
  ' "$f" >/dev/null && echo "schema OK" || echo "schema FAILED"
done
```

The common fields include:

```text
model / backend / dtype / prompt_tokens / generated_tokens
batch / concurrency / cache_policy
TTFT / TPOT / e2e_latency / throughput / P99 / peak_memory
quality / decision
```

`68`'s acceptance rate, `69`'s cache hit rate, and `70`'s fairness and queueing overhead go in
`strategy_metrics` and do not modify the common schema.

## 6. Result Interpretation Boundaries

- a smoke test can only prove that the pipeline runs and cannot represent stable online performance;
- real backend results must preserve the model, version, dtype, workload, and hardware environment at the same time;
- for interactive serving, look at TTFT / P99 first; for batch processing, look at throughput first;
- `accept` may be output only when quality, resource budget, and target metrics are all satisfied;
- output `tune` when the metrics are unstable or the evidence is insufficient, and do not expand the interpretation scope of a single test just to reach a conclusion.
