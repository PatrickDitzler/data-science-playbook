# Problem-type index

## The lifecycle of a project

Most projects move through the same seven stages.
The table says what each stage is for, and where this playbook helps with it.

| Stage | What you do | Where to look |
|---|---|---|
| 1. Frame | Agree on the decision, its owner, the metric, and the bar, before any data. | [Decision brief](../templates/decision_brief.md), [A/B test plan](../templates/02-statistics/ab_test.py) (sample size before the test starts) |
| 2. Get data | Find and load the data, check what it covers, and keep personal data safe. | [Bring your own data](templates.md#bring-your-own-data), [data sources](data-sources.md), [responsible data](responsible-data.md) |
| 3. Explore | Clean, join, summarize, and plot, check whether a difference is real, and find odd rows. For a model, set the test rows aside first. | Sections 01, 02, and 12 below |
| 4. Model | Fit a model and beat a simple baseline, one change at a time. | Sections 03 to 11 below |
| 5. Evaluate | Score once on held-out data, with an interval, and read the misses. | Section 11 below, [pitfalls](pitfalls.md), [explaining models](explaining-models.md), [LLM eval first](../examples/08-nlp/llm-eval-first/README.md), [A/B test planning](../examples/02-statistics/hypothesis-testing-cookbook/README.md) |
| 6. Ship | Hand the model over with a model card and an owner. | [After the notebook](after-the-notebook.md#hand-it-over), [model card](../templates/model_card.md) |
| 7. Monitor | Watch inputs, outputs, and results, and notice drift. | [After the notebook](after-the-notebook.md#watch-it) |

Your own projects live in `projects/`, which git ignores.
[Where your own work lives](templates.md#where-your-own-work-lives) says how to keep it safe.

## Find a template by question

Start from the question you are asking.
Each section lists the templates to copy with `uv run dskit new <category>/<template> <name>`.
Follow a template link to see the code and saved output.
The worked examples show the question and findings, and the function lists point to the shared code.
Examples marked optional deep dive build a method by hand to show how it works inside.
You do not need them to use the templates, so skip them on a first pass.
Category 13 holds experimental examples: ideas to explore, not recommended practice.
Every template folder has an `AGENTS.md` with the steps, what a good result looks like, and what to watch out for.
Every template runs the same way on a laptop, a rented cloud machine, or a cluster.
See [local or cloud](local-vs-cloud.md).

## 01 Data wrangling: "clean, combine, or summarize my data"
| Template | Use it for |
|---|---|
| [`01-data-wrangling/explore_table`](../templates/01-data-wrangling/explore_table.ipynb) | explore a table, count gaps and repeated keys, and check ranges |
| [`01-data-wrangling/cleaning_pipeline`](../templates/01-data-wrangling/cleaning_pipeline.ipynb) | survey-style cleaning: names, duplicates, categories, outliers |
| [`01-data-wrangling/multi_table_join`](../templates/01-data-wrangling/multi_table_join.ipynb) | joining several tables on keys and checking coverage |
| [`01-data-wrangling/groupby_pivot`](../templates/01-data-wrangling/groupby_pivot.ipynb) | shares, top groups, named summaries, pivots with totals |
| [`01-data-wrangling/excel_multisheet`](../templates/01-data-wrangling/excel_multisheet.ipynb) | one workbook, many sheets |
| [`01-data-wrangling/missing_data_and_outliers`](../templates/01-data-wrangling/missing_data_and_outliers.ipynb) | recipes: where the gaps are, fill or drop, outlier rules |
| [`01-data-wrangling/text_columns_and_regex`](../templates/01-data-wrangling/text_columns_and_regex.ipynb) | recipes: normalizing, splitting, and extracting text |
| [`01-data-wrangling/groupby_and_multiindex`](../templates/01-data-wrangling/groupby_and_multiindex.ipynb) | recipes: group-by chains and multi-level indexes |
| [`01-data-wrangling/vectorisation_benchmark`](../templates/01-data-wrangling/vectorisation_benchmark.ipynb) | recipes: loops versus vectorized pandas, timed |

Examples: [candy survey cleaning](../examples/01-data-wrangling/candy-survey-cleaning/), [city payroll](../examples/01-data-wrangling/city-payroll/), [LEGO catalog](../examples/01-data-wrangling/lego-catalogue/), [reality show winners](../examples/01-data-wrangling/reality-show-winners/).
Key functions: `dskit.wrangle.cleaning`, `dskit.wrangle.merging`, `dskit.wrangle.aggregation`, `dskit.eda.summaries`.

## 02 Statistics: "is this difference real?"
| Template | Use it for |
|---|---|
| [`02-statistics/compare_groups`](../templates/02-statistics/compare_groups.ipynb) | check assumptions, run the right test, measure the effect size |
| [`02-statistics/survey_recode`](../templates/02-statistics/survey_recode.ipynb) | coded survey data, codebooks, weighted estimates |
| [`02-statistics/ab_test`](../templates/02-statistics/ab_test.ipynb) | plan an A/B test's sample size, then read the result with an interval |

Examples: [hypothesis testing cookbook](../examples/02-statistics/hypothesis-testing-cookbook/), [blood pressure survey](../examples/02-statistics/blood-pressure-survey/).
Key functions: `dskit.stats.tests` (`compare_groups`, `cohens_d`, `tukey_hsd`), `dskit.stats.ab` (`sample_size`, `detectable_lift`), `dskit.eda.plots.box_by_group`.

## 03 Regression: "predict or explain a number"
| Template | Use it for |
|---|---|
| [`03-regression/tabular_regression`](../templates/03-regression/tabular_regression.ipynb) | prediction: beat the average, tune, test once |
| [`03-regression/ols_diagnostics`](../templates/03-regression/ols_diagnostics.ipynb) | explanation: OLS regression, VIF, residuals, prediction ranges |

Examples: [early warning grades](../examples/03-regression/early-warning-grades/), [credit balance diagnostics](../examples/03-regression/credit-balance-diagnostics/), [linear regression first principles](../examples/03-regression/linear-regression-first-principles/) (optional deep dive).
Key functions: `dskit.tabular.pipelines`, `dskit.tabular.model_selection`, `dskit.tabular.metrics.regression_report`, `dskit.tabular.diagnostics`, `dskit.tabular.ols`.

## 04 Classification: "predict yes or no, or one of several classes"
| Template | Use it for |
|---|---|
| [`04-classification/binary_classification`](../templates/04-classification/binary_classification.ipynb) | compare models, choose the threshold, test once |
| [`04-classification/multiclass_classification`](../templates/04-classification/multiclass_classification.ipynb) | three or more classes: per-class recall, macro and weighted averages |
| [`04-classification/imbalanced_classification`](../templates/04-classification/imbalanced_classification.ipynb) | rare "yes" cases, with recall first |
| [`04-classification/keras_tabular_classifier`](../templates/04-classification/keras_tabular_classifier.ipynb) | a small neural network on a table |
| [`04-classification/explain_groups`](../templates/04-classification/explain_groups.ipynb) | explain groups, or route messages to teams |
| [`04-classification/explain_a_model`](../templates/04-classification/explain_a_model.ipynb) | why a tabular model made each prediction, with SHAP and LIME |

Examples: [income threshold](../examples/04-classification/income-threshold/), [insurance claims imbalance](../examples/04-classification/insurance-claims-imbalance/), [mushroom safety](../examples/04-classification/mushroom-safety/), [symptom screening](../examples/04-classification/symptom-screening/), [explain groups and route feedback](../examples/04-classification/explain-groups-and-route-feedback/), [multiclass origin](../examples/04-classification/multiclass-origin/).
Key functions: `dskit.tabular.thresholds`, `dskit.tabular.multiclass`, `dskit.tabular.metrics.classification_summary`, `dskit.deep.keras_tabular`.

## 05 Clustering: "find natural groups"
| Template | Use it for |
|---|---|
| [`05-clustering/segmentation`](../templates/05-clustering/segmentation.ipynb) | choose k, describe each k-means group, cross-check |
| [`05-clustering/compare_clustering`](../templates/05-clustering/compare_clustering.ipynb) | compare four clustering methods |

Examples: [workforce segments](../examples/05-clustering/workforce-segments/), [choosing a method](../examples/05-clustering/choosing-a-method/).
Key functions: `dskit.cluster.segmentation`.
To flag a few unusual rows instead of finding groups, see section 12.

## 06 Dimensionality reduction: "see many columns in two"
| Template | Use it for |
|---|---|
| [`06-dimensionality-reduction/embed_and_plot`](../templates/06-dimensionality-reduction/embed_and_plot.ipynb) | PCA directions, plus PCA and t-SNE maps |

Examples: [PCA from scratch](../examples/06-dimensionality-reduction/pca-from-scratch/) (optional deep dive), [PCA and t-SNE plots](../examples/06-dimensionality-reduction/pca-tsne-visualisation/).
Key functions: `dskit.reduce.pca`.

## 07 Time series: "forecast the next values"
| Template | Use it for |
|---|---|
| [`07-time-series/forecast_baselines`](../templates/07-time-series/forecast_baselines.ipynb) | simple forecasts, scored on held-back data |
| [`07-time-series/forecast_with_features`](../templates/07-time-series/forecast_with_features.ipynb) | lag and calendar features with gradient boosting, scored by a rolling backtest |

Examples: [forecasting baselines](../examples/07-time-series/forecasting-baselines/), [forecast with features](../examples/07-time-series/forecast-with-features/).
Key functions: `dskit.timeseries.smoothing`, `dskit.timeseries.trend`, `dskit.timeseries.errors`, `dskit.timeseries.features`.

## 08 NLP (natural language processing): "sort text into categories, or find its themes"
| Template | Use it for |
|---|---|
| [`08-nlp/text_classification`](../templates/08-nlp/text_classification.ipynb) | sort text into labels, against a baseline |
| [`08-nlp/feedback_themes`](../templates/08-nlp/feedback_themes.ipynb) | themes in unlabeled messages, and their trends |

Examples: [movie review sentiment](../examples/08-nlp/movie-review-sentiment/), [n-gram language models](../examples/08-nlp/ngram-language-models/) (optional deep dive), [part-of-speech tagging](../examples/08-nlp/hmm-pos-tagging/) (optional deep dive), [feedback themes](../examples/08-nlp/feedback-themes/), [LLM evaluation](../examples/08-nlp/llm-eval-first/), [feedback tagging](../examples/08-nlp/feedback-tagging/).
Key functions: `dskit.nlp.themes`, `dskit.nlp.text`, `dskit.nlp.classify`, `dskit.nlp.ngram`, `dskit.nlp.hmm`, `dskit.nlp.transformer`, `dskit.nlp.tagging`, `dskit.llm`, `dskit.decisions`.

## 09 Deep learning: "images, and networks from the inside"
| Template | Use it for |
|---|---|
| [`09-deep-learning/image_classifier`](../templates/09-deep-learning/image_classifier.ipynb) | sort images into classes with a pretrained network, against a pixel baseline |
| [`09-deep-learning/physics_informed_network`](../templates/09-deep-learning/physics_informed_network.ipynb) | few measurements plus a known equation (a PINN) |

For tables, use [`04-classification/keras_tabular_classifier`](../templates/04-classification/keras_tabular_classifier.ipynb).

Examples: [backpropagation by hand](../examples/09-deep-learning/backprop-by-hand/) (optional deep dive), [transfer learning](../examples/09-deep-learning/transfer-learning/), [physics-informed network](../examples/09-deep-learning/physics-informed-network/) (optional deep dive).
Key functions: `dskit.deep.backprop`, `dskit.deep.training`, `dskit.deep.keras_tabular`, `dskit.deep.pinn`.
For a network that flags unusual rows, see section 12.

## 10 Model fine-tuning: "adapt an open-weight model to my data"
| Template | Use it for |
|---|---|
| [`10-model-finetuning/finetune_text_classifier`](../templates/10-model-finetuning/finetune_text_classifier.ipynb) | fine-tune a small, already-trained classifier on your labels |
| [`10-model-finetuning/lora_finetune`](../templates/10-model-finetuning/lora_finetune.ipynb) | teach a small language model one narrow task (LoRA) |

Examples: [fine-tuning for sentiment](../examples/10-model-finetuning/sentiment-finetune/), [LoRA instruction tuning](../examples/10-model-finetuning/lora-instruction-tuning/).
Key functions: `dskit.finetune.device`, `dskit.finetune.data`, `dskit.finetune.classifier`, `dskit.finetune.lora`, `dskit.finetune.evaluate`.

## 11 Experiments: "try many things without fooling yourself"
| Template | Use it for |
|---|---|
| [`11-experiments/experiment_log`](../templates/11-experiments/experiment_log.ipynb) | several tries on one problem: log each, choose on validation, test once |
| [`11-experiments/tune_a_model`](../templates/11-experiments/tune_a_model.ipynb) | tune one model with a fixed budget of tries, against its default settings |

Examples: [experiment log](../examples/11-experiments/experiment-log/).
Key functions: `dskit.experiments`.

## 12 Anomaly detection: "which few rows look unlike the rest?"
Anomaly detection scores how unusual each row looks, with no labels.
It does not say why a row is unusual, or whether it is an error, fraud, or only rare: a person checks the flags.

| Template | Use it for |
|---|---|
| [`12-anomaly-detection/anomaly_detection`](../templates/12-anomaly-detection/anomaly_detection.ipynb) | flag unusual rows with an isolation forest, then check the flags by hand |
| [`12-anomaly-detection/autoencoder_anomalies`](../templates/12-anomaly-detection/autoencoder_anomalies.ipynb) | flag rows a network rebuilds badly, against PCA and an isolation forest |

Examples: [autoencoder anomalies](../examples/12-anomaly-detection/autoencoder-anomalies/).
Key functions: `dskit.anomaly`, `dskit.deep.autoencoder`.

## 13 Experimental: "ideas to explore, not recommended practice"
The examples here try ideas that are not yet methods to reuse.
Read them to explore and question an idea, not as a recipe for real work.
Each one says in its first sentence what it does and what it does not do.

The [self-improving loop](../examples/13-experimental/self-improving-loop/) proposes a change to a model's settings, keeps it if the validation score improves, and reports the gain on untouched test data.
It is an automated search over settings, not a system that makes itself smarter.

The [feedback context pipeline](../examples/13-experimental/feedback-context-pipeline/) is an experiment and a work in progress on invented data that may change without notice.
So far it invents feedback from six made-up tools, with text made hard on purpose, reads each tool's export into common records, and stores them in one SQLite file.
It then cleans the records by source type, splits them into passages, marks the passages that state something, and measures each step against the planted truth.
It tags every passage through several channels, from word counts to chat models, rolls the tags up to items, and compares the channels on accuracy, cost, and time; the channels that need keys have not been run.
It finds a taxonomy in the text by clustering, with no labels, tags against it, and lets flags on wrong tags correct the tags and propose a new version of the taxonomy; a page in the app browses and flags a small invented world.
It answers questions with summary tables and context packs that fit a token budget, read from the store with a small phrase parser and no language model, and scores them on questions with known answers.
Key functions: `dskit.feedback` (`synth`, `readers`, `store`, `clean`, `signal`, `tag`, `taxonomy`, `flags`, `context`, `score`).
