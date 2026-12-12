# Data Science Playbook

You have a question and a table of data.
This playbook shows how to get an answer and how to tell whether to trust it.

It has four parts:

- 36 worked examples.
  Most use real data, and a few teaching examples use simulated data and say so.
  Each one starts with a real question and ends by saying what the result means.
  One exception: the [feedback context pipeline](examples/13-experimental/feedback-context-pipeline/) is an experiment and a work in progress, built on invented data, and it may change without notice.
- 34 templates.
  Copy one, point it at your own data, and change one settings cell.
- An app where you can try a technique and watch what changes.
  For example, move the cut-off for a prediction and count how many cases you miss.
- Guides for AI assistants.
  Rules and reviewers that check an analysis for common mistakes.

To begin, read the [blood pressure survey](examples/02-statistics/blood-pressure-survey/).
It goes from a question to a checked answer, and you can read it on GitHub without installing anything.

## Who it is for

It is for anyone who can open a spreadsheet and wants to answer questions with data.
You do not need to know Python to read the examples.
To run them, you type a few commands in a [terminal](docs/glossary.md#tools-and-set-up), the window where you type commands.
The steps below show how.

Data science uses many acronyms and special terms.
The [glossary](docs/glossary.md) explains each one in plain words.

## Set it up

1. Get the code.
   On the GitHub page, click **Code**, then **Download ZIP**, and unzip it.
   Or, if you have git, run `git clone https://github.com/PatrickDitzler/data-science-playbook.git`.
2. Open a terminal in that folder.
   * Windows: open the folder in File Explorer, click the address bar, type `powershell`, and press Enter.
   * macOS: right-click the folder in Finder and choose **New Terminal at Folder**.
   * Linux: right-click inside the folder and choose **Open in Terminal**.
3. Type the command for your system and press Enter.

   Windows (PowerShell):

   ```powershell
   powershell -ExecutionPolicy Bypass -File setup.ps1
   ```

   macOS or Linux:

   ```bash
   bash setup.sh
   ```

The script asks before it installs [uv](docs/glossary.md#tools-and-set-up), a tool that installs Python and libraries.
Then it sets up Python, installs every library into a folder inside the project, checks the result, and prints the next steps.
The first run takes 5 to 10 minutes and needs under 1 GB.
If the script installed uv, open a new terminal in the folder before the next steps.

## What to do next

1. Read a worked example.
   Open a `notebook.ipynb` in `examples/` on GitHub, or in VS Code with the Jupyter extension.
   After the blood pressure survey, try [income threshold](examples/04-classification/income-threshold/notebook.ipynb).
2. Open the app in your browser with `uv run poe app`.
   [`poe`](docs/glossary.md#tools-and-set-up) runs the project's saved commands, and `uv run` runs them with the project's Python.
   Stop it with Ctrl+C.
3. Start your own project from a template.
   Try `uv run dskit find forecast` to search templates and worked examples, or `uv run dskit list` for all templates.
   Then `uv run dskit new 04-classification/binary_classification my-project` copies one into the projects folder.
   Its README says what to change.
   Git ignores that folder, so [where your own work lives](docs/templates.md#where-your-own-work-lives) says how to keep it safe.
4. If something is wrong, run `uv run poe doctor`.
   It says what is missing and how to fix it.

## What is where

```
app/        the app                  templates/  starting points to copy
examples/   worked examples          src/        shared code (the dskit package)
docs/       guides                   ai/         guides for AI assistants
cloud/      bigger computers         data/       datasets and run outputs
tests/      checks that keep it all working
```

## Learn more

* [Setup details](docs/setup.md): GPU and deep learning installs, the Python version, and fixes.
* [Commands and layout](docs/commands.md): every command, the folders, tests, and data.
* [Problem-type index](docs/index.md): which template and worked example fits your question.
* [Templates](docs/templates.md), [explaining models](docs/explaining-models.md), and [pitfalls](docs/pitfalls.md): how the templates work, how to read a model, and mistakes to avoid.
* [After the notebook](docs/after-the-notebook.md): handing a model over, watching it, and drift.
* [Local or cloud](docs/local-vs-cloud.md): when a laptop is enough, and when it is not.
* AI assistants: most tools read [AGENTS.md](AGENTS.md) on their own.
  [docs/ai-tools.md](docs/ai-tools.md) covers yours, and [ai/README.md](ai/README.md) lists the skills.
* [Responsible data](docs/responsible-data.md): keeping personal data safe, checking who a model works badly for, and writing down the limits.
* [Starting a data practice](docs/reading.md): a short reading list, with one line on why each link is worth your time.

## License

Author: Patrick Ditzler.
The code is under the MIT license.
Datasets keep their own licenses, listed in [docs/data-sources.md](docs/data-sources.md).
