# Contributing Guide

Welcome to the "LLM Algorithm Practice Lab".

This guide is the entry point for the contribution process; it does not repeat page templates or maintenance commands. First determine the change type, then go to the corresponding document.

## Contribution Entry Points

| What you want to do | Next step |
|:---|:---|
| Read or run an existing Notebook | See the [Usage Guide](./guide.md), choose an environment, and complete the project preflight |
| Write or modify a teaching page | Choose a page type from the [Page Template Guidelines](./template_guidelines.md), then go to the corresponding dedicated specification |
| Sync mirrors, run repository checks, or release | Follow the [Maintenance and Release Handbook](./maintenance.md) |
| Modify environment, result, or automation assets | First confirm the single maintenance source in the [Asset Registry](./asset_registry.md) |

## Ways to Contribute

- Open an Issue: report errors, suggest additions, propose new problems
- Open a PR: fix documentation, add exercises, change implementations
- Join the discussion: communicate on GitHub Discussions

## Basic Workflow

```text
Determine the change type
→ Read the corresponding template or asset description
→ Modify the source file
→ Sync and validate according to the maintenance handbook
→ Check the commit scope
```

Unified validation commands and single-page troubleshooting scripts are only maintained in the [common commands in the maintenance handbook](./maintenance.md#常用命令).

## Pre-commit Checks

- You modified the correct source file, and you did not maintain the `docs/` prose mirrors in reverse.
- The page conforms to the corresponding dedicated specification; environment, result, and asset fields come from their respective single maintenance sources.
- You have synced mirrors, run the applicable validation, and checked the actual rendering according to the maintenance handbook.
- The commit scope does not include unrelated changes, caches, accidentally overwritten results, or local credentials.

## Related Links

- [GitHub Repository](https://github.com/datawhalechina/llm-algo-leetcode)
- [GitHub Issues](https://github.com/datawhalechina/llm-algo-leetcode/issues)
- [GitHub Discussions](https://github.com/datawhalechina/llm-algo-leetcode/discussions)
