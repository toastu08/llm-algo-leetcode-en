# Regression Tests

This directory holds long-term regression tests for the tools and mechanism implementations. Notebook validation commands intended for learners keep their original entry points for now and are not migrated along with the rest just because their filenames start with `test_`.

Run the regression tests from the repository root; the training-semantics tests need a CPU PyTorch, and skip explicitly when it is missing:

```bash
python -m unittest discover -s tools/tests -p 'test_*.py'
```

| Test | What it checks | Dependencies |
|:---|:---|:---|
| `test_foundation_performance_evidence.py` | Resource accounting, timeline dependencies, comparison conditions, and compilation-plan checks on the foundation pages | Python standard library and the repository source notebooks; does not execute GPU or Profiler units |
| `test_foundation_hardware_constraints.py` | Device declarations, per-stage independent requirements, isolated metrics, cost denominators, and functional-test preconditions | Python standard library; reads the actual definitions in the source notebooks, and does not probe or configure devices |
| `test_foundation_training_semantics.py` | ReLU zero-point gradients, non-persistent buffers, snapshots and resuming, early stopping, skipped updates, evaluation aggregation, and Attention boundaries | CPU PyTorch; reads definitions from the source notebooks, and does not install dependencies or run GPU experiments |
| `test_test_entrypoints.py` | Old and new script commands, test arguments, cross-directory runs, duplicate collection, and assertion-failure exit codes | Python standard library; runs the foundation-page regression tests through a subprocess and does not modify source files |
