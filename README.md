# Data Science Playbook

Start with a question, follow a worked example from the question to the evidence, or copy a template for your own data.
You can read the saved notebooks on GitHub without installing Python.
A [notebook](docs/glossary.md#tools-and-set-up) puts the explanation, code, and output together.

## Choose a starting point

| I want to | Start here |
|---|---|
| Learn how to read a table | [Check what's recorded in a student table](templates/01-data-wrangling/explore_table.ipynb) |
| See a complete analysis | [Can earlier grades flag students who might need help?](examples/03-regression/early-warning-grades/) |
| Explore my own file | [Make a first project](#make-a-first-project) |
| Choose a method | [Find a template by question](docs/index.md#find-a-template-by-question) |
| Check a model or study | [Audit the evidence](ai/skills/review-analysis.md) and [look for pitfalls](docs/pitfalls.md) |
| Work with an AI assistant | [Give it a goal and limits](#work-with-an-ai-assistant) |

For a first read, look for the question, the rows used to answer it, and what the author compared against.
For example, [forecasting with features](examples/07-time-series/forecast-with-features/) shows when a more complex model loses to a simple rule.
The [glossary](docs/glossary.md) explains the terms as you go.

## If you already work with data

Browse the [method index](docs/index.md), [shared Python helpers](src/dskit/), [data sources](docs/data-sources.md), and [tests](tests/).
Use the [decision brief](templates/decision_brief.md) to agree on the population, split, baseline, metric, and decision rule before modeling.
Read the [validation pitfalls](docs/pitfalls.md) before adapting a random split to repeated observations or time series.

- 36 worked examples.
  Most use real data, and the simulated examples identify their inputs.
  The [feedback context pipeline](examples/13-experimental/feedback-context-pipeline/) is an experiment and a work in progress on invented data that may change without notice.
- 35 templates.
  Each has a Python source file and a notebook with saved output.
  Some are recipes to adapt, and others run on your data by changing one settings cell.

## Set it up

1. Get the code.
   On the GitHub page, click **Code**, then **Download ZIP**, and unzip it.
   Or, if you have git, run `git clone https://github.com/PatrickDitzler/data-science-playbook.git`.
2. Open a [terminal](docs/glossary.md#tools-and-set-up), a window for typing commands, in the folder containing the setup scripts.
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
Then it sets up Python, installs the standard libraries into a folder inside the project, checks the result, and prints the next steps.
For neural networks or installation problems, see [setup details](docs/setup.md).
If the script installed uv, open a new terminal in the folder before the next steps.

## Make a first project

Try this offline after setup.
The practice question is whether every student row has a recorded number of absences.
You are deciding whether to ask the data provider about missing entries.
Run these commands in the playbook folder.

```shell
uv run dskit new 01-data-wrangling/explore_table attendance
uv run dskit run projects/attendance/explore_table.py
uv run dskit status projects/attendance/explore_table.py
```

Open `projects/attendance/explore_table.ipynb` in a notebook viewer such as VS Code with the Jupyter extension.
You can also [read the same demonstration on GitHub](templates/01-data-wrangling/explore_table.ipynb).
Look for `absences` in the first table.
All 395 practice rows have a value, so there are no blanks to ask about.
That does not tell you whether every absence was recorded correctly.

For your own question, fill in the copied `decision_brief.md` before opening the data.
Edit the settings called `CONFIG` in the copied `.py` file.
Set `DATA` to your file path, then run the last two commands again.
For a prediction project, [set aside test rows first](docs/templates.md#bring-your-own-data).
Git ignores `projects/`, so [back up your work privately](docs/templates.md#where-your-own-work-lives).

To find another project, try `uv run dskit find forecast` or `uv run dskit list`.
To explore interactively, run `uv run poe app` and stop it with Ctrl+C.
If setup fails, run `uv run poe doctor` for the next step.

## Work with an AI assistant

Open this folder in your assistant and adapt this request.

> Read `AGENTS.md` and follow `ai/skills/start-project.md`.
> Our support lead needs to decide whether the queue needs more weekend coverage.
> Each row is a ticket. We have opening and first reply times.
> Help me define what counts as a late reply before reading any records.
> Check data quality, including tickets still waiting for a reply.
> Keep the records private. Ask before removing any data.
> Show the counts behind each comparison, what could change the answer, and which checks you could not complete.

Ask for a [review of the finished notebook](ai/skills/review-analysis.md) before acting.
Check the cited cells yourself.
A successful run shows that the code ran, and the review should explain whether the evidence answers your question.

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
