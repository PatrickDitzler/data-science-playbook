# Commands and layout

Type these in a terminal inside the project folder. The [README](../README.md) shows how
to open one.

## Commands

| Command | What it does | Needs the internet or downloaded data |
|---|---|---|
| `uv run poe app` | starts the app in your browser | no. A page downloads its dataset the first time if it can, and says which data it shows |
| `uv run poe doctor` (or `uv run dskit doctor`) | checks the setup and shows how to fix anything missing | no |
| `uv run dskit list` | lists the templates | no |
| `uv run dskit new <category>/<template> <name>` | copies a template into a new project folder | no |
| `uv run dskit run <file>` | runs a notebook `.py` file and saves the executed `.ipynb` next to it | depends on the notebook |
| `uv run poe test` | runs the quick tests | no |
| `uv run poe test-notebooks` | runs every template and example on small samples. Notebooks that need an extra you have not installed are skipped, with the reason | no |
| `uv run poe check` | runs everything the tests run, plus style checks. It skips notebooks whose pretrained model is not downloaded yet | no |
| `uv run poe fetch` | downloads the full datasets into `data/raw/` | yes |
| `uv run poe import-data --from <folder>` | copies your own files for the datasets that cannot be downloaded into `data/raw/` | no |
| `uv run poe test-full` | runs every notebook on the full data | yes |
| `uv run poe build` | runs every notebook on the full data and saves the results | yes |

**Small samples (FAST mode).** With `DSKIT_FAST=1`, every notebook uses a small sample, or
made-up data with the same columns, instead of the full dataset. It also trains smaller
models. That way everything runs offline in a few minutes. The tests always work this way.
The numbers it produces only show that the code runs. They are not results.

**Changing a setting without editing the file.** `uv run dskit run <file> --set KEY=VALUE`
changes one CONFIG value for that run. The environment variable `DSKIT_SET_<KEY>` does the
same. `DSKIT_DATA_DIR`, `DSKIT_OUTPUT_DIR` and `DSKIT_DEVICE` set the data folder, the
output folder and the device. See [local or cloud](local-vs-cloud.md).

## Start a new project from a template

```powershell
uv run dskit new 04-classification/binary_classification my-project
```

This copies the template into the projects folder (projects/my-project) with a short
README to fill in. Git ignores the projects folder, so your data and results stay on your
machine. The `.py` file is a notebook saved as plain text: each `# %%` line starts a cell.
Open it in [VS Code](https://code.visualstudio.com/) with the Python and Jupyter
extensions, and pick the project's `.venv` as the Python to use. Point `CONFIG["DATA"]`
at your file, set the column lists and run each cell. `uv run dskit run <file>` runs it
all from the terminal instead.

The [problem-type index](index.md) says which template fits your question.

## Layout

| Folder | What is in it |
|---|---|
| app | the Streamlit app (scikit-learn models only) |
| templates | one fill-in-the-CONFIG notebook per technique; runs on a demo dataset |
| examples | worked projects: notebook.py (code), notebook.ipynb (with results), README.md |
| src | the dskit package: data registry, EDA, wrangling, tabular ML, clustering, PCA, time series, statistics, NLP, Keras and fine-tuning helpers, and the commands above |
| docs | these guides |
| ai | skills and reviewers for AI assistants (see AGENTS.md) |
| cloud | examples of running a template on bigger computers |
| data | small committed samples in data/sample; downloads, processed files and run outputs stay local and are git-ignored |
| tests | unit, notebook-execution, app, scrub, registry, agent-guidance and root-listing tests |
| projects | your own projects from `uv run dskit new` (git-ignored, created when you need it) |

Notebooks are written as `.py` files. `uv run poe build` turns them into `.ipynb` files
and runs them. Both the `.py` source and the finished `.ipynb` are in the repo.

## Worked examples by problem type

| Problem type | Worked examples |
|---|---|
| 01 Data wrangling | [LEGO catalogue](../examples/01-data-wrangling/lego-catalogue), [candy survey cleaning](../examples/01-data-wrangling/candy-survey-cleaning), [city payroll](../examples/01-data-wrangling/city-payroll), [reality-show winners](../examples/01-data-wrangling/reality-show-winners) |
| 02 Statistics | [hypothesis-testing cookbook](../examples/02-statistics/hypothesis-testing-cookbook), [blood-pressure survey](../examples/02-statistics/blood-pressure-survey) |
| 03 Regression | [early-warning grades](../examples/03-regression/early-warning-grades), [credit balance diagnostics](../examples/03-regression/credit-balance-diagnostics), [least squares from first principles](../examples/03-regression/linear-regression-first-principles) |
| 04 Classification | [income threshold](../examples/04-classification/income-threshold), [insurance claims](../examples/04-classification/insurance-claims-imbalance), [mushroom safety](../examples/04-classification/mushroom-safety), [symptom screening](../examples/04-classification/symptom-screening), [explain groups and route feedback](../examples/04-classification/explain-groups-and-route-feedback) |
| 05 Clustering | [workforce segments](../examples/05-clustering/workforce-segments), [choosing a method](../examples/05-clustering/choosing-a-method) |
| 06 Dimensionality reduction | [PCA from scratch](../examples/06-dimensionality-reduction/pca-from-scratch), [PCA and t-SNE](../examples/06-dimensionality-reduction/pca-tsne-visualisation) |
| 07 Time series | [forecasting baselines](../examples/07-time-series/forecasting-baselines) |
| 08 NLP | [movie-review sentiment](../examples/08-nlp/movie-review-sentiment), [n-gram language models](../examples/08-nlp/ngram-language-models), [HMM part-of-speech tagging](../examples/08-nlp/hmm-pos-tagging), [feedback themes](../examples/08-nlp/feedback-themes) |
| 09 Deep learning | [backprop by hand](../examples/09-deep-learning/backprop-by-hand), [transfer learning](../examples/09-deep-learning/transfer-learning), [physics-informed network](../examples/09-deep-learning/physics-informed-network) |
| 10 Model fine-tuning | [sentiment fine-tune](../examples/10-model-finetuning/sentiment-finetune), [LoRA instruction tuning](../examples/10-model-finetuning/lora-instruction-tuning) |
