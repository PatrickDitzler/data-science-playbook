# Commands and layout

Type these in a [terminal](glossary.md#tools-and-set-up) inside the project folder.
The [README](../README.md) shows how to open one.

## Commands

| Command | What it does | Needs the internet |
|---|---|---|
| `uv run poe app` | starts the app in your browser | not to start |
| `uv run poe doctor` (or `uv run dskit doctor`) | checks the setup | no |
| `uv run dskit list` | lists the templates | no |
| `uv run dskit find <words>` | searches templates and worked examples | no |
| `uv run dskit new <category>/<template> <name>` | copies a template into a new project folder | no |
| `uv run dskit run <file>` | runs your project and saves the notebook | depends on the notebook |
| `uv run dskit run <file> --fast` | checks the project in FAST mode | depends on the notebook |
| `uv run dskit status <file>` | checks a saved run against its source | no |
| `uv run poe test` | runs the fast tests | no |
| `uv run poe test-notebooks` | runs every template and worked example in FAST mode | no |
| `uv run poe check` | runs every test plus the style checks | no |
| `uv run poe fetch` | downloads the full datasets into `data/raw/` | yes |
| `uv run poe import-data --from <folder>` | copies your own files for local-only datasets | no |
| `uv run poe test-full` | runs every notebook on the full data | yes |
| `uv run poe build` | runs every notebook on the full data and saves the results | yes |

The first time you open an app page, it tries to download its data and tells you what it is showing.
`uv run poe doctor` shows how to fix anything missing.
`uv run poe import-data` is for the datasets that cannot be downloaded (see [data sources](data-sources.md)).
`test-notebooks` skips a notebook that needs an extra you have not installed, and says why.
`check` also skips notebooks whose pretrained model is not downloaded yet.

## Run an example

Each worked example in `examples/` has a finished notebook, `notebook.ipynb`, with its results already in it.
To read it, open it on GitHub, or in VS Code with the Jupyter extension.
You do not need to run anything.

To run it yourself on the full data, use its folder name:

```powershell
uv run poe build --only income-threshold
```

It downloads the data if needed and runs every cell.
It replaces the notebook and its saved scores only after the run passes the warning and local path checks.
It prints `building ...`, then `wrote ...` and the time it took, or `PROBLEM` and what went wrong.
A few datasets cannot be downloaded; [data sources](data-sources.md) says how to bring your own.

To check only that the code works, run it in FAST mode:

```powershell
uv run poe test-notebooks -k income-threshold
```

It runs the notebook on a small sample or stand-in data.
The last line says `1 passed`, or `1 skipped` with the reason, such as a missing extra.
You can also run `uv run poe build --only income-threshold --fast` to check the build without replacing the notebook or its saved scores.

## FAST mode

Use `dskit run <file> --fast` or set `DSKIT_FAST=1` for a code check.
The loader uses shared samples or [stand-in data](glossary.md#data-and-set-up), invented records with the expected columns, for registered names.
Your own file can still be read in full.
Some notebooks still need pretrained models or run the final scoring cell.
Use separate practice inputs to avoid seeing the final test answers.
FAST mode numbers are never results.

A project check writes `<name>.fast.ipynb` and leaves the standard notebook alone.
The default output folder for a project is `data/outputs/projects/<name>/`.
FAST mode adds a `fast/` subfolder for helpers using that output folder.
Check any custom save paths separately.

## Check a saved project run

Pass the project's Python file to `uv run dskit status <file>`.
It checks the source, the library versions recorded in `uv.lock`, saved cells and outputs, execution counts, and Python warning messages.
It shows when the run finished and which settings changed for that run.
It cannot confirm the file contents of your data, helper versions, or whether the method fits the question.
Record those details in the project README.

A failed run leaves the previous notebook in place.
Check the timestamp before using it.
A standard project run stops if the requested registered dataset is unavailable.
A template can still use invented data by design, so check its settings.
Use `dskit new` before running a template and the [build command](#run-an-example) for published notebooks.

## Change a setting without editing the file

`uv run dskit run <file> --set KEY=VALUE` changes one CONFIG value for that run.
The environment variable `DSKIT_SET_<KEY>` does the same.
The notebook records the values of these settings, so keep secrets out of them.
`DSKIT_DATA_DIR`, `DSKIT_OUTPUT_DIR`, and `DSKIT_DEVICE` set the data folder, the output folder, and the device.
See [local or cloud](local-vs-cloud.md).

## Start a new project from a template

Try `uv run dskit find survey` to see matching worked examples and commands for copying templates.
Add a word to narrow the list, as in `uv run dskit find survey cleaning`.
You can also search from the app's home page.

```powershell
uv run dskit new 04-classification/binary_classification my-project
```

This copies the template, a short README, and a [decision brief](../templates/decision_brief.md) into `projects/my-project/`, which git ignores, so your data and results stay on your machine.
[How the templates work](templates.md) explains the next steps.
The [problem-type index](index.md) says which template fits your question.

## Layout

| Folder | What is in it |
|---|---|
| app | the [Streamlit](glossary.md#tools-and-set-up) app |
| templates | one fill-in-the-CONFIG notebook per technique |
| examples | worked examples: code, results, and a README |
| src | the dskit package of shared helpers |
| docs | these guides |
| ai | skills and reviewers for AI assistants |
| cloud | running a template on bigger computers |
| data | small committed samples; everything else stays local |
| tests | the checks that keep it all working |
| projects | your own projects (git-ignored) |

Each template runs on a demo dataset.
Each worked example folder holds `notebook.py` (code), `notebook.ipynb` (with results), and `README.md`.
The dskit package has helpers for the data registry, exploring data, wrangling, tabular models, clustering, PCA, time series, statistics, text, Keras, fine-tuning, anomaly detection, experiment logs, model explanations, chat models, and decision models.
It also runs the commands above.
In `data/`, only `data/sample` is committed.
Downloads, processed files, and run outputs are git-ignored.
The tests cover units, notebook runs, the app, the scrub check, the data registry, the agent guidance, and the root listing.
`uv run dskit new` creates `projects/` when you first need it.

Notebooks are written as `.py` files.
`uv run poe build` turns them into `.ipynb` files and runs them.
Both the `.py` source and the finished `.ipynb` are in the repo.

## Worked examples by problem type

| Problem type | Worked examples |
|---|---|
| 01 Data wrangling | [LEGO catalog](../examples/01-data-wrangling/lego-catalogue), [candy survey cleaning](../examples/01-data-wrangling/candy-survey-cleaning), [city payroll](../examples/01-data-wrangling/city-payroll), [reality-show winners](../examples/01-data-wrangling/reality-show-winners) |
| 02 Statistics | [hypothesis-testing cookbook](../examples/02-statistics/hypothesis-testing-cookbook), [blood-pressure survey](../examples/02-statistics/blood-pressure-survey) |
| 03 Regression | [early-warning grades](../examples/03-regression/early-warning-grades), [credit balance diagnostics](../examples/03-regression/credit-balance-diagnostics), [least squares from first principles](../examples/03-regression/linear-regression-first-principles) |
| 04 Classification | [income threshold](../examples/04-classification/income-threshold), [insurance claims](../examples/04-classification/insurance-claims-imbalance), [mushroom safety](../examples/04-classification/mushroom-safety), [symptom screening](../examples/04-classification/symptom-screening), [explain groups and route feedback](../examples/04-classification/explain-groups-and-route-feedback), [multiclass origin](../examples/04-classification/multiclass-origin) |
| 05 Clustering | [workforce segments](../examples/05-clustering/workforce-segments), [choosing a method](../examples/05-clustering/choosing-a-method) |
| 06 Dimensionality reduction | [PCA from scratch](../examples/06-dimensionality-reduction/pca-from-scratch), [PCA and t-SNE](../examples/06-dimensionality-reduction/pca-tsne-visualisation) |
| 07 Time series | [forecasting baselines](../examples/07-time-series/forecasting-baselines), [forecast with features](../examples/07-time-series/forecast-with-features) |
| 08 NLP | [movie-review sentiment](../examples/08-nlp/movie-review-sentiment), [n-gram language models](../examples/08-nlp/ngram-language-models), [HMM part-of-speech tagging](../examples/08-nlp/hmm-pos-tagging), [feedback themes](../examples/08-nlp/feedback-themes), [LLM eval first](../examples/08-nlp/llm-eval-first), [feedback tagging](../examples/08-nlp/feedback-tagging) |
| 09 Deep learning | [backprop by hand](../examples/09-deep-learning/backprop-by-hand), [transfer learning](../examples/09-deep-learning/transfer-learning), [physics-informed network](../examples/09-deep-learning/physics-informed-network) |
| 10 Model fine-tuning | [sentiment fine-tune](../examples/10-model-finetuning/sentiment-finetune), [LoRA instruction tuning](../examples/10-model-finetuning/lora-instruction-tuning) |
| 11 Experiments | [experiment log](../examples/11-experiments/experiment-log) |
| 12 Anomaly detection | [autoencoder anomalies](../examples/12-anomaly-detection/autoencoder-anomalies) |
| 13 Experimental | [self-improving loop](../examples/13-experimental/self-improving-loop), [feedback context pipeline](../examples/13-experimental/feedback-context-pipeline) (an experiment and a work in progress on invented data; it may change without notice) |
