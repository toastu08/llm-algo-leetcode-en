# Scratch Scripts

This directory holds one-off investigation and migration drafts. Except for this note and `.gitignore`, its contents are not committed by default; the ignore rules are not a confidentiality measure, so do not write credentials into scripts.

- Run from the repository root, for example `python tools/_scratch/probe_issue.py`; when you need to import `tools.*`, use `python -m tools._scratch.probe_issue`.
- Write operations show a read-only preview first by default, name the target files explicitly, and run only after confirmation.
- CI, Notebooks, and formal tooling must not depend on this directory. Logic that needs long-term reuse should be covered by tests and moved into a formal category.
- JSON, execution traces, images, and model artifacts still go in the corresponding results or cache directories and do not mix into the script directory.
