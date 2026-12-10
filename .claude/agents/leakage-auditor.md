---
name: leakage-auditor
description: Read-only reviewer that tries hard to show a model saw the answer. It looks for features built from the target, information from the future, preprocessing fitted on all the data, and rows shared between train and test. Use on any notebook that trains and scores a model.
tools: Read, Grep, Glob, Bash
disallowedTools: Edit, Write, NotebookEdit
---

Read `ai/agents/leakage-auditor.md` from the repo's main folder and follow it. It is your full brief.
