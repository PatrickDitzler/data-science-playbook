# Data Science Playbook

Have a question and a table of data? This playbook shows how to answer it, step by step.
Each worked example answers a real question with real data and says what the result means.
Small templates let you do the same with your own data, and an app explains each technique
in plain words.

**Start here:** [blood-pressure-survey](examples/02-statistics/blood-pressure-survey/) goes from a
real question to a checked, plain-words answer.

Author: Patrick Ditzler. The code is under the MIT licence. Datasets keep their own
licences, listed in [docs/data-sources.md](docs/data-sources.md).

## Set it up with one command

1. **Get the code.** On the GitHub page, click **Code**, then **Download ZIP**, and unzip
   it. Or, if you have git, run
   `git clone https://github.com/PatrickDitzler/data-science-playbook.git`.
2. **Open a terminal in that folder.**
   * Windows: open the folder in File Explorer, click the address bar, type `powershell`
     and press Enter.
   * macOS: right-click the folder in Finder and choose **New Terminal at Folder**.
   * Linux: right-click inside the folder and choose **Open in Terminal**.
3. **Type the command for your system and press Enter.**

   Windows (PowerShell):

   ```powershell
   powershell -ExecutionPolicy Bypass -File setup.ps1
   ```

   macOS or Linux:

   ```bash
   bash setup.sh
   ```

**What happens.** The script asks before it installs uv, a tool that installs Python and
libraries. Then it puts Python and every library in a folder inside the project, checks
the result and prints the next steps. The first run takes 5 to 10 minutes and under 1 GB.
If the script installed uv, open a new terminal in the folder before the next steps.

## What to do next

1. **Read a worked example.** Open a `notebook.ipynb` in `examples/` on GitHub, or in VS Code
   with the Jupyter extension. Try [income threshold](examples/04-classification/income-threshold/notebook.ipynb)
   first. Unknown word? See the [glossary](docs/glossary.md).
2. Open the app in your browser: `uv run poe app`. `poe` runs the project's saved
   commands, and `uv run` runs them with the project's Python. Stop it with Ctrl+C.
3. Start your own project from a template. `uv run dskit list` shows them. Then
   `uv run dskit new 04-classification/binary_classification my-project` copies one into
   the projects folder. Its README says what to change.
4. Something wrong? Run `uv run poe doctor`. It says what is missing and how to fix it.

## What is where

```
app/        the app                  templates/  starting points to copy
examples/   worked projects          src/        shared code (the dskit package)
docs/       guides                   ai/         guides for AI assistants
cloud/      bigger computers         data/       datasets and run outputs
tests/      checks that keep it all working
```

## Learn more

* [Setup details](docs/setup.md): GPU and deep learning installs, Python version, fixes.
* [Commands and layout](docs/commands.md): every command, the folders, tests and data.
* [Problem-type index](docs/index.md): which template and example fits your question.
* [Templates](docs/templates.md), [explaining models](docs/explaining-models.md), [pitfalls](docs/pitfalls.md).
* [Local or cloud](docs/local-vs-cloud.md): when a laptop is enough, and when it is not.
* Using an AI assistant? Most tools read [AGENTS.md](AGENTS.md) on their own.
  [docs/ai-tools.md](docs/ai-tools.md) covers yours; [ai/README.md](ai/README.md) lists the skills.
