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
It also lists worked examples that use the same methods on real data, and the `dskit` functions that do the work (for code readers).
Examples marked optional deep dive build a method by hand to show how it works inside.
You do not need them to use the templates, so skip them on a first pass.
Category 13 holds experimental examples: ideas to explore, not recommended practice.
Every template folder has an `AGENTS.md` with the steps, what a good result looks like, and what to watch out for.
Every template runs the same way on a laptop, a rented cloud machine, or a cluster.
See [local or cloud](local-vs-cloud.md).

## 01 Data wrangling: "clean, combine, or summarize my data"
| Template | Use it for |
|---|---|
| `01-data-wrangling/cleaning_pipeline` | survey-style cleaning: names, duplicates, categories, outliers |
| `01-data-wrangling/multi_table_join` | joining several tables on keys and checking coverage |
| `01-data-wrangling/groupby_pivot` | shares, top groups, named summaries, pivots with totals |
| `01-data-wrangling/excel_multisheet` | one workbook, many sheets |
| `01-data-wrangling/missing_data_and_outliers` | recipes: where the gaps are, fill or drop, outlier rules |
| `01-data-wrangling/text_columns_and_regex` | recipes: normalizing, splitting, and extracting text |
| `01-data-wrangling/groupby_and_multiindex` | recipes: group-by chains and multi-level indexes |
| `01-data-wrangling/vectorisation_benchmark` | recipes: loops versus vectorized pandas, timed |

Examples: `examples/01-data-wrangling/candy-survey-cleaning`, `examples/01-data-wrangling/city-payroll`, `examples/01-data-wrangling/lego-catalogue`, `examples/01-data-wrangling/reality-show-winners`.
Key functions: `dskit.wrangle.cleaning`, `dskit.wrangle.merging`, `dskit.wrangle.aggregation`, `dskit.eda.summaries`.

## 02 Statistics: "is this difference real?"
| Template | Use it for |
|---|---|
| `02-statistics/compare_groups` | check assumptions, run the right test, measure the effect size |
| `02-statistics/survey_recode` | coded survey data, codebooks, weighted estimates |
| `02-statistics/ab_test` | plan an A/B test's sample size, then read the result with an interval |

Examples: `examples/02-statistics/hypothesis-testing-cookbook`, `examples/02-statistics/blood-pressure-survey`.
Key functions: `dskit.stats.tests` (`compare_groups`, `cohens_d`, `tukey_hsd`), `dskit.stats.ab` (`sample_size`, `detectable_lift`), `dskit.eda.plots.box_by_group`.

## 03 Regression: "predict or explain a number"
| Template | Use it for |
|---|---|
| `03-regression/tabular_regression` | prediction: beat the average, tune, test once |
| `03-regression/ols_diagnostics` | explanation: OLS regression, VIF, residuals, prediction ranges |

Examples: `examples/03-regression/early-warning-grades`, `examples/03-regression/credit-balance-diagnostics`, `examples/03-regression/linear-regression-first-principles` (optional deep dive).
Key functions: `dskit.tabular.pipelines`, `dskit.tabular.model_selection`, `dskit.tabular.metrics.regression_report`, `dskit.tabular.diagnostics`, `dskit.tabular.ols`.

## 04 Classification: "predict yes or no, or one of several classes"
| Template | Use it for |
|---|---|
| `04-classification/binary_classification` | compare models, choose the threshold, test once |
| `04-classification/multiclass_classification` | three or more classes: per-class recall, macro and weighted averages |
| `04-classification/imbalanced_classification` | rare "yes" cases, with recall first |
| `04-classification/keras_tabular_classifier` | a small neural network on a table |
| `04-classification/explain_groups` | explain groups, or route messages to teams |
| `04-classification/explain_a_model` | why a tabular model made each prediction, with SHAP and LIME |

Examples: `examples/04-classification/income-threshold`, `examples/04-classification/insurance-claims-imbalance`, `examples/04-classification/mushroom-safety`, `examples/04-classification/symptom-screening`, `examples/04-classification/explain-groups-and-route-feedback`, `examples/04-classification/multiclass-origin`.
Key functions: `dskit.tabular.thresholds`, `dskit.tabular.multiclass`, `dskit.tabular.metrics.classification_summary`, `dskit.deep.keras_tabular`.

## 05 Clustering: "find natural groups"
| Template | Use it for |
|---|---|
| `05-clustering/segmentation` | choose k, describe each k-means group, cross-check |
| `05-clustering/compare_clustering` | compare four clustering methods |

Examples: `examples/05-clustering/workforce-segments`, `examples/05-clustering/choosing-a-method`.
Key functions: `dskit.cluster.segmentation`.
To flag a few unusual rows instead of finding groups, see section 12.

## 06 Dimensionality reduction: "see many columns in two"
| Template | Use it for |
|---|---|
| `06-dimensionality-reduction/embed_and_plot` | PCA directions, plus PCA and t-SNE maps |

Examples: `examples/06-dimensionality-reduction/pca-from-scratch` (optional deep dive), `examples/06-dimensionality-reduction/pca-tsne-visualisation`.
Key functions: `dskit.reduce.pca`.

## 07 Time series: "forecast the next values"
| Template | Use it for |
|---|---|
| `07-time-series/forecast_baselines` | simple forecasts, scored on held-back data |
| `07-time-series/forecast_with_features` | lag and calendar features with gradient boosting, scored by a rolling backtest |

Examples: `examples/07-time-series/forecasting-baselines`, `examples/07-time-series/forecast-with-features`.
Key functions: `dskit.timeseries.smoothing`, `dskit.timeseries.trend`, `dskit.timeseries.errors`, `dskit.timeseries.features`.

## 08 NLP (natural language processing): "sort text into categories, or find its themes"
| Template | Use it for |
|---|---|
| `08-nlp/text_classification` | sort text into labels, against a baseline |
| `08-nlp/feedback_themes` | themes in unlabeled messages, and their trends |

Examples: `examples/08-nlp/movie-review-sentiment`, `examples/08-nlp/ngram-language-models` (optional deep dive), `examples/08-nlp/hmm-pos-tagging` (optional deep dive), `examples/08-nlp/feedback-themes`, `examples/08-nlp/llm-eval-first`, `examples/08-nlp/feedback-tagging`.
Key functions: `dskit.nlp.themes`, `dskit.nlp.text`, `dskit.nlp.classify`, `dskit.nlp.ngram`, `dskit.nlp.hmm`, `dskit.nlp.transformer`, `dskit.nlp.tagging`, `dskit.llm`, `dskit.decisions`.

## 09 Deep learning: "images, and networks from the inside"
| Template | Use it for |
|---|---|
| `09-deep-learning/image_classifier` | sort images into classes with a pretrained network, against a pixel baseline |
| `09-deep-learning/physics_informed_network` | few measurements plus a known equation (a PINN) |

For tables, use `04-classification/keras_tabular_classifier`.

Examples: `examples/09-deep-learning/backprop-by-hand` (optional deep dive), `examples/09-deep-learning/transfer-learning`, `examples/09-deep-learning/physics-informed-network` (optional deep dive).
Key functions: `dskit.deep.backprop`, `dskit.deep.training`, `dskit.deep.keras_tabular`, `dskit.deep.pinn`.
For a network that flags unusual rows, see section 12.

## 10 Model fine-tuning: "adapt an open-weight model to my data"
| Template | Use it for |
|---|---|
| `10-model-finetuning/finetune_text_classifier` | fine-tune a small, already-trained classifier on your labels |
| `10-model-finetuning/lora_finetune` | teach a small language model one narrow task (LoRA) |

Examples: `examples/10-model-finetuning/sentiment-finetune`, `examples/10-model-finetuning/lora-instruction-tuning`.
Key functions: `dskit.finetune.device`, `dskit.finetune.data`, `dskit.finetune.classifier`, `dskit.finetune.lora`, `dskit.finetune.evaluate`.

## 11 Experiments: "try many things without fooling yourself"
| Template | Use it for |
|---|---|
| `11-experiments/experiment_log` | several tries on one problem: log each, choose on validation, test once |
| `11-experiments/tune_a_model` | tune one model with a fixed budget of tries, against its default settings |

Examples: `examples/11-experiments/experiment-log`.
Key functions: `dskit.experiments`.

## 12 Anomaly detection: "which few rows look unlike the rest?"
Anomaly detection scores how unusual each row looks, with no labels.
It does not say why a row is unusual, or whether it is an error, fraud, or only rare: a person checks the flags.

| Template | Use it for |
|---|---|
| `12-anomaly-detection/anomaly_detection` | flag unusual rows with an isolation forest, then check the flags by hand |
| `12-anomaly-detection/autoencoder_anomalies` | flag rows a network rebuilds badly, against PCA and an isolation forest |

Examples: `examples/12-anomaly-detection/autoencoder-anomalies`.
Key functions: `dskit.anomaly`, `dskit.deep.autoencoder`.

## 13 Experimental: "ideas to explore, not recommended practice"
The examples here try ideas that are not yet methods to reuse.
Read them to explore and question an idea, not as a recipe for real work.
Each one says in its first sentence what it does and what it does not do.

Examples: `examples/13-experimental/self-improving-loop`: a loop that proposes a change to a model's settings, keeps it if the validation score improves, and reports the gain on untouched test data.
It is an automated search over settings, not a system that makes itself smarter.

`examples/13-experimental/feedback-context-pipeline`: the feedback context pipeline is an experiment and a work in progress; its code and file formats may change without notice, and its results come from invented data.
So far it invents feedback from six made-up tools, with text made hard on purpose, reads each tool's export into common records, and stores them in one SQLite file.
It then cleans the records by source type, splits them into passages, marks the passages that state something, and measures each step against the planted truth.
It tags every passage through several channels, from word counts to chat models, rolls the tags up to items, and compares the channels on accuracy, cost, and time; the channels that need keys have not been run.
It finds a taxonomy in the text by clustering, with no labels, tags against it, and lets flags on wrong tags correct the tags and propose a new version of the taxonomy; a page in the app browses and flags a small invented world.
It answers questions with summary tables and context packs that fit a token budget, read from the store with a small phrase parser and no language model, and scores them on questions with known answers.
Key functions: `dskit.feedback` (`synth`, `readers`, `store`, `clean`, `signal`, `tag`, `taxonomy`, `flags`, `context`, `score`).
