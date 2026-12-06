# Using this repo with an AI assistant

This repo works with any AI coding assistant. It does not depend on one company or one model.
Everything an assistant needs is in two places:

* [`AGENTS.md`](../AGENTS.md) in the main folder: the rules and the map. Most tools read it on their own.
* [`ai/`](../ai/README.md): the skills (a task, step by step) and the reviewer roles.

To use a skill or a role with any tool, ask: "Read `ai/skills/check-data.md` and follow it."
Two hidden folders, `.agents/` and `.claude/`, hold one-line pointers to the same files.
They only let some tools list the skills and roles in their own menus. Edit the files in `ai/`, never the pointers.
In a tool with a menu, pick the skill there or name it in your request. In Claude Code, type `/check-data`.

## What each tool reads

| Tool | What it reads in this repo | The one thing to do |
|---|---|---|
| Claude Code | `AGENTS.md` (there is no `CLAUDE.md`), skills in `.claude/skills/`, agents in `.claude/agents/` | Open the folder and start. Needs v2.1.277 or later. |
| Codex | `AGENTS.md`, skills in `.agents/skills/` | Open the folder and start. |
| Cursor | `AGENTS.md`, skills in `.agents/skills/` | Open the folder and start. |
| Grok Build | `AGENTS.md`; in the Agents Window also skills in `.agents/skills/` | Open the folder and start. |
| Antigravity | `AGENTS.md`, skills in `.agents/skills/` | Open the folder and start. |
| OpenCode | `AGENTS.md`, skills in `.agents/skills/` and `.claude/skills/` | Open the folder and start. |
| GitHub Copilot | `AGENTS.md`, skills in `.agents/skills/` and `.claude/skills/` | Open the folder and start. |
| Gemini CLI | `GEMINI.md` by default, so nothing here | Add `"context": {"fileName": ["AGENTS.md", "GEMINI.md"]}` to your `~/.gemini/settings.json`. |
| Aider | Nothing on its own | Start it with `aider --read AGENTS.md`. |
| Local models (Ollama, LM Studio and others) | Whatever the tool reads: the model server reads no files | See below. |

OpenCode and Copilot read both skill folders, so they may list each skill twice. Both copies point to the same file.

## Local models

A model running on your own computer works too. Connect it to one of the tools above, or to any chat app that can read files.
* Small models have short memories. Give them one file at a time: `AGENTS.md` first, then the one skill or role you need.
* Every file in `ai/` is under 60 lines for this reason.
* If the tool cannot open files, paste the file's text into the chat.
* Check the numbers a small model reports against the notebook. They make more mistakes.

## Where this table comes from

Checked against each tool's own documentation in December 2026:
[Claude Code](https://code.claude.com/docs/en/memory#agents-md),
[Claude Code skills](https://code.claude.com/docs/en/skills),
[Claude Code agents](https://code.claude.com/docs/en/sub-agents),
[Codex](https://learn.chatgpt.com/docs/agent-configuration/agents-md),
[Codex skills](https://learn.chatgpt.com/docs/build-skills),
[Cursor and Grok Build rules](https://docs.grok.com/build/agents-window/rules) (Cursor's docs link here),
[Cursor and Grok Build skills](https://docs.grok.com/build/agents-window/skills),
[Antigravity](https://antigravity.google/docs/rules),
[Antigravity skills](https://antigravity.google/docs/skills),
[OpenCode](https://opencode.ai/docs/rules/),
[OpenCode skills](https://opencode.ai/docs/skills/),
[Copilot](https://docs.github.com/en/copilot/how-tos/configure-custom-instructions/add-repository-instructions),
[Copilot skills](https://docs.github.com/en/copilot/concepts/agents/about-agent-skills),
[Gemini CLI](https://geminicli.com/docs/cli/gemini-md/),
[Aider](https://aider.chat/docs/usage/conventions.html).
Tools change often. If one stops reading `AGENTS.md`, ask it to read the file.
