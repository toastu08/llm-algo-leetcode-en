# LLM Algorithm Practice Lab Page Template Guidelines

This file is the entry point for the tutorial page authoring guidelines. Determine the page type first, then go to the corresponding dedicated guidelines; environment facts, the result schema, and the web sync and release workflow are each owned by their own single maintenance source.

## 1. Choosing a Page Type

| Page or Task | Core Output | Guidelines Used |
| --- | --- | --- |
| Topic intro, walkthrough, casebook, and Quickstart | Learning path, page division of labor, environment entries, and evidence exits | [Topic Page Authoring Guidelines](./authoring/topic_pages.md) |
| Part 00–01 explanatory notebooks | Concept relationships, orders of magnitude, and minimal code verification | [Foundation Page Authoring Guidelines](./authoring/foundation_notebooks.md) |
| Part 02 non-project mechanism pages | Local mechanism implementation, tests, and controlled real-environment evidence | [Mechanism Page Authoring Guidelines](./authoring/part02_mechanism_notebooks.md) |
| Part 02 project pages | Fixed workload, real artifacts, project decisions, and handoff | [Project Page Authoring Guidelines](./authoring/part02_project_notebooks.md) |
| Notebook body diagrams and SVG | Object relationships, state changes, timelines, or evidence paths | [Diagram and SVG Guidelines](./authoring/visual_guidelines.md) |
| Source-to-web conversion, mirrors, build, and release | Reproducible documentation generation and verification | [Maintenance Handbook](./maintenance.md) |

The complete entry list is also available from the [Tutorial Page Authoring Guidelines Index](./authoring/README.md).

## 2. Rule Precedence and the Single Maintenance Source

When conflicts occur, resolve them in the following order:

1. The dedicated guidelines for the current page type take precedence over the shared rules in this overview.
2. Result fields, evidence levels, and the schema follow [Part 02 Result Assets and Evidence Contract](./part02_result_assets.md).
3. Profiles, dependency versions, drivers, and hardware facts follow the [GPU Environment Asset Index](./gpu_environment_assets.md).
4. Conversion, mirror, build, and release commands follow the [Maintenance Handbook](./maintenance.md).
5. Notes explicitly marked as historical compatibility cannot override the current templates.

Each fact is maintained only once: installation commands belong to the Quickstart, exact versions belong to the environment assets, experiment result labels belong to the topic experiment asset table and the result JSON, and a Notebook declares only this run's configuration and the evidence that learners need to observe.

## 3. Shared Rules for All Notebooks

- The Notebook is the single source of the teaching content; the generated web Markdown is not maintained in reverse.
- File name, H1, and page topic stay consistent; the number indicates catalog order, and the stable identity is recorded by a semantic ID, a registry, or a result asset.
- Every cell must have a unique id; code output must conform to a valid Notebook schema.
- Chinese carries the explanation; APIs, code identifiers, model IDs, protocol names, and JSON fields keep their original form.
- The body text directly states the object, the change, the reason, the cost, and the decision action, and does not use build status, template governance, or abstract slogans in place of teaching content.
- Prose poses questions and explains causality, tables express precise mappings, and images show relationships; the three do not restate each other item by item.
- CPU examples can only demonstrate formulas, state, control flow, or orders of magnitude; conclusions about GPUs, Kernels, backends, communication, and serving must come from real evidence under a fixed workload.
- Prerequisite reading keeps only the entries indispensable for understanding the current content; related reading is the last non-empty Markdown cell.

## 4. Notebook Structure Routing

Part 00–01 uses an explanatory structure that advances question by question; Part 02 mechanism pages and project pages use a structure of Step, TODO, tests, answers, and optional real experiments. The exact order is maintained only in the corresponding dedicated guidelines and is not copied in this overview.

<a id="part00-part01-template"></a>
## 5. Part 00–01 Foundation Pages

For Q progression, code roles, the main figure, reading links, metadata, and the acceptance checklist, see the [Foundation Page Authoring Guidelines](./authoring/foundation_notebooks.md).

<a id="二项目节分类与-step1-模板"></a>
## 6. Part 02 Project Pages

For the Project, Benchmark, Analysis, Decision, and Qualification classification, Step 1–5.6, the run state machine, result registration, and handoff rules, see the [Project Page Authoring Guidelines](./authoring/part02_project_notebooks.md).

<a id="五part-02-非项目机制页模板"></a>
## 7. Part 02 Non-Project Mechanism Pages

For the intro, Step 1–5, TODO, tests, answers, explanations, optional GPU experiments, and metadata rules, see the [Mechanism Page Authoring Guidelines](./authoring/part02_mechanism_notebooks.md).

## 8. Diagrams and SVG

For diagram responsibilities, layout, connectors, color, and automated verification rules, see the [Diagram and SVG Guidelines](./authoring/visual_guidelines.md). Prefer tables for field lists; add an image only when relationships, state changes, branches, or temporal order really are easier to express in a figure.

## 9. Verification Entries

After completing the dedicated acceptance checks for the page type, use the unified entries in the [Maintenance Handbook](./maintenance.md#同步与验证层级) to complete conversion, mirror, link, and site verification. When verification fails, fix the corresponding single maintenance source instead of adding temporary exceptions to the page body.
