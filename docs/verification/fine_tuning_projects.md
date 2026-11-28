# Verification Checklist for Fine-Tuning Projects 60–65

This page unifies the project-verification contract for 60–65. It does not require every project to use the same metrics; it requires every project to use the same report skeleton:

```text
13 training baseline → 60–65 problem triage → 05 project delivery and decision
```

## Project Breakdown

| Project | Problem type | Core evidence | Project level |
|:---|:---|:---|:---|
| 60 | First complete LoRA delivery | adapter, quality, resources, reproducibility, and adoption decision | L1 core project |
| 61 | Model structure and target modules exploration | structural differences, parameter count, memory, step time, task score | L1 extension project |
| 62 | Instruction format and task adaptation | format pass rate, samples, training and validation results | L1 extension project |
| 63 | LoRA variant comparison | rank, alpha, dropout, target modules, quality/resource comparison | L1 extension project |
| 64 | SFT data quality audit | empty samples, duplicate samples, length, cleaning ratio, readiness | L0/L1 admission project |
| 65 | QLoRA and memory budget selection | bit width, memory, throughput, quality floor, feasibility | L1/L2 extension project |

`13` first provides a comparable training baseline; `60–65` are entered only when the corresponding problem appears, and all of them are not required to run consecutively; `05` finally checks whether the artifacts are complete and outputs the delivery decision.

## Unified Report Skeleton

Each project may keep its own strategy fields, but the results should at least contain:

```text
schema_version / project / stage
config / baseline / candidates
quality / resources / artifacts
decision / environment
```

| Area | Minimum record | Purpose |
|:---|:---|:---|
| `config` | model, dataset, dtype, batch, seq_len, seed | Fix the experiment convention |
| `baseline` | No fine-tuning, or the current default scheme | Provide the comparison reference |
| `candidates` | Each candidate scheme and its status | Keep the comparison process, not only the winner |
| `quality` | train/val loss, task metrics, sample checks | Judge whether the effect meets the target |
| `resources` | trainable parameters, memory, step time, throughput | Judge whether the cost is acceptable |
| `artifacts` | adapter, tokenizer, config, metrics, report | Support reproduction and delivery |
| `decision` | accept / tune / reject, reason, next step | Turn the experiment into a project conclusion |
| `environment` | Python, PyTorch, CUDA, device, run entry point | Explain environment differences |

The common protocol is provided by `tools/fine_tuning_result_schema.py`. It normalizes only the outer structure and does not fabricate missing quality or resource data for a project.

## 61–65 Automation Entry Points

61–65 are CPU-first project templates that do not download models or start training by default. The optional export cell at the end of each section uniformly uses `tools/fine_tuning_project_runtime.py`:

| Configuration | Default | Purpose |
|:---|:---:|:---|
| `PROJECT_ID` | Current project number | Project identifier written into the report |
| `PROJECT_RESULT_PATH` | `benchmarks/results/<project>.json` | Creates the directory automatically and saves the report |
| `PROJECT_CONFIG` | Notebook example configuration | Validate model, dtype, batch, seq_len, steps, seed |
| `RUN_PROJECT_EXPORT` | `False` | Export JSON only after the results are already complete |

Recommended workflow:

1. First complete the baseline, candidate, quality, and decision computations for this section.
2. Assemble these results into `PROJECT_REPORT`; do not replace measured data with template demo data.
3. After confirming `RUN_PROJECT_EXPORT = True`, run the export cell.
4. Check whether the generated JSON contains `baseline`, `candidates`, `quality`, `resources`, and `decision`.

If the notebook is not started from the repository root, the CPU-first problem tests can still run; to export a formal report, run from the repository root, or first add the repository root to `sys.path`.

### Minimal Report Template

The template below represents only the outer report structure and contains no experiment results. After completing this section's experiments, learners should replace the placeholder content with the real baseline, candidate, quality, and resources, then run the export cell:

```python
PROJECT_REPORT = {
    "schema_version": "fine-tuning-project/v1",
    "project": PROJECT_ID,
    "stage": "project_decision",
    "config": PROJECT_CONFIG,
    "baseline": {"status": "not_run"},
    "candidates": [],
    "quality": {"task_metrics": {}},
    "resources": {},
    "artifacts": {"report": PROJECT_RESULT_PATH},
    "decision": {
        "decision": "tune",
        "reason": "evidence_is_incomplete",
        "next_action": "complete_validation",
    },
    "environment": runtime_snapshot(),
}
```

Project-specific fields go directly in the corresponding area: 61 records structural differences, 62 records format and sample evaluation, 63 records LoRA variants, 64 records the data audit, and 65 records quantization and budget constraints. Do not treat an empty template as a formal experiment report.

## Project-Specific Fields

- `60`: LoRA configuration, adapter path, merge status.
- `61`: Architecture differences, parameter count, deployment cost, and structural score.
- `62`: instruction/chat template, format checks, and sample pass rate.
- `63`: rank, alpha, dropout, target modules, and variant ranking.
- `64`: Data audit counts, length quantiles, duplication rate, and cleaning rules.
- `65`: Quantization format, bit width, memory budget, throughput, and quality threshold.

`64`'s main output is the data-admission conclusion, and model throughput should not be fabricated just to “keep up” with other projects; `61`'s main output is the basis for structural choice, and data quality metrics need not be forced onto it either.

## Verification Sequence

Run from the repository root:

```bash
python -m py_compile tools/fine_tuning_result_schema.py
python tools/test_notebook_answers.py \
  --dir 02_PyTorch_Algorithms \
  --mode answer
python tools/check_docs_links.py \
  --skip-convert --skip-mirror-check --skip-build
```

When running on a real GPU or in Colab / ModelScope, also save the model, data, dtype, batch, seq_len, seed, training steps, and environment information; a CPU-first template can only prove that the flow runs and cannot replace real training conclusions.

The shared runtime for 61–65 is responsible only for configuration validation, environment snapshots, and report saving. It does not perform automatic hyperparameter tuning or automatically change the batch, and it will not secretly reduce the experiment scale after an OOM. This avoids “the program finished running” being misread as “the experiment conclusion holds”.

## 60 Real-Model Smoke Test

60's optional Step 6 is off by default. After setting `RUN_REAL_TRAINING = True`, the dependency-installation cell automatically installs `transformers`, `peft`, `accelerate`, `datasets`, and `httpx[socks]` using the current notebook kernel by default; if the model or data source uses ModelScope, it also installs `modelscope` automatically. `httpx[socks]` is used to support network environments with `socks5` / `all_proxy`. The cache, result, and local data paths are all derived automatically by the notebook from the repository root, so learners do not need to fill in paths. In restricted network environments, you can set `AUTO_INSTALL_REAL_DEPS = False` and switch to preinstalled or manual installation. The notebook then:

1. Resolve a local, Hugging Face, or ModelScope model automatically through `MODEL_SOURCE`.
2. Load the tokenizer and the real base model.
3. Attach the `q_proj / v_proj` LoRA adapter.
4. Run a small number of training steps on a fixed small batch of samples.
5. Save the adapter, the tokenizer, and `benchmarks/results/60_real_lora/60_real_lora.json`.

The default path conventions are: the model cache is placed in `model_cache/` under the repository root, and results are placed in `benchmarks/results/60_real_lora/`; when the `local` data source is selected, the notebook automatically searches `benchmarks/data/` and `data/` for JSON/JSONL files.

If automatic installation is turned off, you can install dependencies manually for each platform in Colab / ModelScope:

```bash
pip install -U transformers peft accelerate
# For ModelScope networks or model sources:
pip install -U modelscope
```

The decision of a real smoke test defaults to `tune`, because it has not run a comparable baseline and has no validation set. Only after a matched baseline, a validation set, and multi-step stability are added can the result be upgraded to a formal `accept / reject` conclusion.

A real dataset can be `inline`, Hugging Face, ModelScope, or local JSON/JSONL. Remote or local records should at least map to `instruction / input / output` or `prompt / response`; a formal experiment should also fix the dataset version, sample count, field mapping, and train/validation split, and write the data audit results into `quality.data_audit`.

### 60 Matched-Baseline Verification

In 60's Step 7, set `RUN_REAL_MATCHED = True`. The notebook automatically splits the data according to `MATCHED_VAL_RATIO`, batches it using `MATCHED_BATCH_SIZE`, runs the full-parameter baseline and LoRA separately, and saves:

```text
benchmarks/results/60_real_lora/60_real_lora_matched.json
benchmarks/results/60_real_lora/matched_adapter/
```

For the first run, we recommend `MATCHED_BATCH_SIZE = 1`, `MATCHED_STEPS = 10`, and `REAL_MAX_SEQ_LEN = 256`. On an environment with about 12 GB of GPU memory, keep the model small and the step count low first; if the baseline runs out of memory, keep the LoRA smoke test and mark the baseline as infeasible instead of forcing a comparison.

## Decision Boundaries

- `accept`: quality meets the target, the resource cost is acceptable, and the artifact and report are complete.
- `tune`: the direction holds, but the data, configuration, training control, or evidence chain still needs to be completed.
- `reject`: it is not shown to be better than the baseline, or the result cannot be reproduced or delivered.

Do not treat “loss decreased” directly as `accept`, and do not treat “some candidate is faster” as the final basis for adoption.
