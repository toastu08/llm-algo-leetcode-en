# Open Practice Project Folder Template

Copy this directory and rename it to `X01_<topic>` or `X02_<topic>`, then fill in the content according to the actual project. Assign the number after the goal, workload, and run entry point are determined; do not create empty project pages for directions that are not yet determined.

Suggested directory layout:

```text
X01_<topic>/
├── index.md                    # Project question, scope, environment, and run order
├── project_config.example.yaml # Single configuration entry; do not store secrets or local absolute paths
├── Project.ipynb               # Preflight, preparation, experiment, verification, conclusion
└── assets/                     # Store only small static assets required by the project
```

The actual stages of the notebook are determined by the experiment; there is no need to copy fixed stage names. Before a formal experiment, the configuration and documentation should make it possible to confirm: code/model versions, data source and split, target hardware and environment, resource budget, quality thresholds, result paths, and how failures are handled. Place large weights, datasets, caches, and temporary logs in cache or result directories outside the project directory, and register their versions or hashes in the results.

An open practice project in Part 05 should provide a reproducible baseline, at least one candidate, a quality or correctness check, resource records, and conclusion boundaries. If a project forms a stable cross-topic delivery chain, then evaluate whether to include it among the core delivery projects; do not upgrade it to a core project merely because it involves a new model or framework.
