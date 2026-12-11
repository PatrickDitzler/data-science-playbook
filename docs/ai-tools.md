# Using this repo with an AI assistant

This repo works with any AI coding assistant.
It does not depend on one company or one model.
Everything an assistant needs is in two places:

* [`AGENTS.md`](../AGENTS.md) in the main folder: the rules and the map.
  Most tools read it on their own.
* [`ai/`](../ai/README.md): the skills (a task, step by step) and the reviewer roles.

To use a skill or a role with any tool, ask: "Read `ai/skills/check-data.md` and follow it."
Two hidden folders, `.agents/` and `.claude/`, hold one-line pointers to the same files.
They only let some tools list the skills and roles in their own menus.
Edit the files in `ai/`, never the pointers.
In a tool with a menu, pick the skill there or name it in your request.
In Claude Code, type `/check-data`.

## Start your tool

Claude Code, Codex, Cursor, Grok Build, Antigravity, OpenCode, and GitHub Copilot read `AGENTS.md` on their own.
Open the folder and start.
Claude Code needs version 2.1.277 or later.

Two tools need one extra step:

| Tool | What to do |
|---|---|
| Gemini CLI | Add `"context": {"fileName": ["AGENTS.md", "GEMINI.md"]}` to `~/.gemini/settings.json`. |
| Aider | Start it with `aider --read AGENTS.md`. |

Gemini CLI reads `GEMINI.md` by default, and Aider reads nothing on its own.

## Where each tool finds the skills

* Claude Code: `.claude/skills/` and `.claude/agents/`.
  There is no `CLAUDE.md`, so it reads `AGENTS.md`.
* Codex, Cursor, and Antigravity: `.agents/skills/`.
* Grok Build: `.agents/skills/`, in its Agents Window.
* OpenCode and GitHub Copilot: `.agents/skills/` and `.claude/skills/`.
  They may list each skill twice.
  Both copies point to the same file.

## Local models

A model running on your own computer works too.
Connect it to one of the tools above, or to any chat app that can read files.

* Small models have short memories.
  Give them one file at a time: `AGENTS.md` first, then the one skill or role you need.
* Every file in `ai/` is under 60 lines for this reason.
* If the tool cannot open files, paste the file's text into the chat.
* Check the numbers a small model reports against the notebook.
  Small models make more mistakes.

Ollama, LM Studio, and other model servers read no files.
The coding tool or chat app you connect to them decides what is read.

## Where this page comes from

Last checked: December 2026, against each tool's own documentation.
Tools change often.
If one stops reading `AGENTS.md`, ask it to read the file.

* [Claude Code](https://code.claude.com/docs/en/memory#agents-md), [its skills](https://code.claude.com/docs/en/skills), and [its agents](https://code.claude.com/docs/en/sub-agents)
* [Codex](https://learn.chatgpt.com/docs/agent-configuration/agents-md) and [its skills](https://learn.chatgpt.com/docs/build-skills)
* [Cursor and Grok Build rules](https://docs.grok.com/build/agents-window/rules) (Cursor's docs link here) and [skills](https://docs.grok.com/build/agents-window/skills)
* [Antigravity](https://antigravity.google/docs/rules) and [its skills](https://antigravity.google/docs/skills)
* [OpenCode](https://opencode.ai/docs/rules/) and [its skills](https://opencode.ai/docs/skills/)
* [Copilot](https://docs.github.com/en/copilot/how-tos/configure-custom-instructions/add-repository-instructions) and [its skills](https://docs.github.com/en/copilot/concepts/agents/about-agent-skills)
* [Gemini CLI](https://geminicli.com/docs/cli/gemini-md/)
* [Aider](https://aider.chat/docs/usage/conventions.html)
