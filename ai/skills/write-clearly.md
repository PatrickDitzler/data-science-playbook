# Write clearly

Use this when you write or edit any text in the repo: a README, a doc, Findings, a comment, a docstring, or an app caption.

The reader may know no data science.
Write for them; an expert will not mind.

## Rules
- Lead with the point. The first sentence of a section says what it is or what to do.
- One idea per paragraph. One instruction per step.
- Short sentences, under 20 words on average. Break any sentence over 30 words.
- Everyday words: "use", not "utilize"; "about", not "approximately".
- Define a term on first use in each file, in the same sentence, in plain words. Link it to `docs/glossary.md` once per file, at first use. A new term gets a glossary entry in the same change.
- Give a number or an example for every claim. "Recall 0.82" becomes "it catches about 8 in 10 real cases".
- Put the baseline beside every score: "always guessing no is right 76% of the time".
- Say how far to trust a number, and what it does not show.
- Use "is linked with", never "causes", unless an experiment shows cause.
- Active voice, and "you". Present tense.
- One name per thing: "stand-in data", "FAST mode", "recall (also called sensitivity)", "template", "worked example".
- US spelling in prose. Never rename files or folders to change spelling.
- In markdown files, put one sentence per line. Tables, glossary bullets, and the numbered steps and bullets of `AGENTS.md` files and `ai/` files are exempt.
- Use the Oxford comma: "A, B, and C".
- Every line follows from the one before it. No dropped-in tips, reminders, or "see the glossary" lines.
- Say a standalone fact once, in its own home, and link to it. FAST mode lives in `docs/commands.md`.
- Be approachable, informative, and objective. Cut any sentence the reader would not miss.

## Shapes
- A finding is the finding, its number, what it means in practice, and at most one caveat: four sentences. Put extra findings in their own bullets.
- An example README uses these headings, in order: What you'll learn, Result, Files and data, and Terms. Explain terms in plain words inline; only the Terms line links them to the glossary. Files and data ends with a link to how to run the example.
- A pitfall entry has these fields: What it is, Example, Why it hurts, How to spot it, How to fix it, In this repo.
- Table cells hold one short phrase each. Conditions go in text under the table.
- A comment says why, not what. An error message says what happened, why, and what to do next.

## Never
- Dashes as punctuation, emoji, exclamation points.
- These words: delve, leverage, utilize, robust, seamless, powerful, crucial, comprehensive, simply, easily, obviously, "of course", "best practices", "under the hood", "game-changer", "cutting-edge", "state-of-the-art", "it's worth noting", "it's important to note".
- Hype, rhetorical questions, chatty asides, and closing summaries that repeat the section.
- Invented numbers. Copy every number from the notebook output or the code. If you cannot check something, write `[check: what to verify]`.
- Removing a warning or a limit to make text shorter.

## Before you finish
- Read it as someone new to the topic. Could they do the next step?
- Read it as an expert. Is anything wrong, vague, or missing a caveat?
- Run `uv run poe test`. It checks banned words, spelling, glossary links, README headings, and stock call-out lines.
