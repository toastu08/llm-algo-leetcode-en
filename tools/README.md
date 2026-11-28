# Tools Directory

The formal tools cover documentation conversion, checks, environment preparation, experiment runs, and regression tests. Existing commands and Python imports keep their original paths for now.

## Temporary Scripts

One-off investigations and batch-migration drafts live in [`_scratch/`](./_scratch/README.md) rather than in the `tools/` root directory. That directory ignores local content by default and keeps only the description and ignore rules. Formal tests, shared runtime, and experiment results do not belong here.

## Long-Term Classification Plan

The table below is the target for the batch migrations. `tests/` has already received the first foundation-page regression test; the remaining formal categories have not been migrated as a whole yet. Directories are organized by tool responsibility, not by tutorial section number.

| Target directory | What it holds | Current examples |
|:---|:---|:---|
| `docs/` | Documentation conversion, mirrors, and navigation sync | `convert_notebook.py`, `sync_docs_navigation.py` |
| `checks/` | Check commands for source files, links, formulas, and images | `validate_notebook_format.py`, `check_svg_arrows.py` |
| `environment/` | Environment installation and preflight commands | `install_environment_profile.py`, `environment_preflight.py` |
| `runtime/` | Shared modules imported by notebooks or experiment entry points | `project_runtime.py`, `model_runtime.py` |
| `schemas/` | Result-structure and field-validation modules | `inference_result_schema.py`, `quantization_result_schema.py` |
| `benchmarks/` | Experiment runs, data preparation, normalization, and aggregation entry points | `benchmark_inference_backend.py`, `aggregate_distributed_evidence.py` |
| [`tests/`](./tests/README.md) | Long-term regression tests for verification tools and mechanism implementations | `test_foundation_performance_evidence.py` has been migrated in; other tests are handled in batches |
| `_scratch/` | One-off local scripts that formal code does not depend on | Temporary investigations, migration drafts |

## Migration Order and Checks

Migrate regression tests with few callers first, then organize the standalone check and conversion commands, and finally handle the shared runtime and result-validation modules. Although files such as `test_notebook_answers.py` and `test_framework_conformance.py` are named with the `test_` prefix, they actually serve as notebook validation commands, so classify them by purpose rather than moving them solely by filename prefix.

Each migration batch must also check the references among notebooks, documentation, `verify.py`, CI, and scripts; re-verify the project root derived from `__file__` and the import paths used when a script is executed directly. If a published command or `tools.*` import needs compatibility, keep a forwarding entry point at the old location rather than keeping two implementations. Migrate the next batch only after the old entry point, the new entry point, and the related regression tests pass.

The foundation-page regression test implementation lives in `tools/tests/test_foundation_performance_evidence.py`, and the old command `python tools/test_foundation_performance_evidence.py` still runs. The old file only launches the test and does not export test classes, so the same set of tests is not collected twice when `tools/` is scanned; to run all migrated tests, see [Regression Tests](./tests/README.md).

The automated check for the first batch of entry points lives in `tools/tests/test_test_entrypoints.py` and covers the old and new commands, argument selection, cross-directory runs, duplicate collection, and genuine assertion failures. When runtime modules or experiment entry points are migrated later, corresponding import, result-file, and caller verification must also be added; this batch of tests cannot replace it.

| Verification item | Pass condition |
|:---|:---|
| Behavior and results | Existing assertions pass; computation, fields, default values, and output semantics are unchanged by the move |
| Command entry | Both the old and new commands run, with arguments and success/failure exit codes kept consistent |
| Imports and paths | The import style actually in use works; the project root, relative resources, and output locations are still correct |
| Test discovery | The standard scan finds all test cases, and the compatibility entry does not collect tests twice |
| Callers | Notebooks, documentation, CI, `verify.py`, and other tools have no dangling references; affected callers have been verified |
| Side effects | No new installation, download, GPU launch, source-file overwrite, or output-location change |
