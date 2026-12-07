# Problem-type index

Start from the question you are asking. Each section lists the templates to copy with
`uv run dskit new <category>/<template> <name>`. It also lists worked examples that use the
same methods on real data, and the `dskit` functions that do the work (for code readers).
An unfamiliar word? See the [glossary](glossary.md). Every template folder
has an `AGENTS.md` with the steps, what a good result looks like and what to watch out for.
Every template runs the same way on a laptop, a rented cloud machine or a cluster.
See [local or cloud](local-vs-cloud.md).

## 01 Data wrangling: "clean, combine or summarise my data"
| Template | Use it for |
|---|---|
| `01-data-wrangling/cleaning_pipeline` | survey-style cleaning: names, duplicates, categories, outliers |
| `01-data-wrangling/multi_table_join` | joining several tables on keys and checking coverage |
| `01-data-wrangling/groupby_pivot` | shares, top groups, named summaries, pivots with totals |
| `01-data-wrangling/excel_multisheet` | one workbook, many sheets |
| `01-data-wrangling/missing_data_and_outliers` | recipes: where the gaps are, fill or drop, outlier rules |
| `01-data-wrangling/text_columns_and_regex` | recipes: normalising, splitting and extracting text |
| `01-data-wrangling/groupby_and_multiindex` | recipes: group-by chains and multi-level indexes |
| `01-data-wrangling/vectorisation_benchmark` | recipes: loops versus vectorised pandas, timed |

Examples: `examples/01-data-wrangling/candy-survey-cleaning`, `examples/01-data-wrangling/city-payroll`, `examples/01-data-wrangling/lego-catalogue`, `examples/01-data-wrangling/reality-show-winners`.
Key functions: `dskit.wrangle.cleaning`, `dskit.wrangle.merging`, `dskit.wrangle.aggregation`, `dskit.eda.summaries`.

## 02 Statistics: "is this difference real?"
| Template | Use it for |
|---|---|
| `02-statistics/compare_groups` | check the test's assumptions, then run the right test and measure the size of the difference |
| `02-statistics/survey_recode` | coded survey data, codebooks, weighted estimates |

Examples: `examples/02-statistics/hypothesis-testing-cookbook`, `examples/02-statistics/blood-pressure-survey`.
Key functions: `dskit.stats.tests` (`compare_groups`, `cohens_d`, `tukey_hsd`), `dskit.eda.plots.box_by_group`.

## 03 Regression: "predict or explain a number"
| Template | Use it for |
|---|---|
| `03-regression/tabular_regression` | prediction: compare models with always guessing the average, tune, test once |
| `03-regression/ols_diagnostics` | explanation: ordinary least squares (OLS) regression, a check for columns that overlap (VIF), residuals (the misses), prediction ranges |

Examples: `examples/03-regression/early-warning-grades`, `examples/03-regression/credit-balance-diagnostics`, `examples/03-regression/linear-regression-first-principles`.
Key functions: `dskit.tabular.pipelines`, `dskit.tabular.model_selection`, `dskit.tabular.metrics.regression_report`, `dskit.tabular.diagnostics`, `dskit.tabular.ols`.

## 04 Classification: "predict yes or no"
| Template | Use it for |
|---|---|
| `04-classification/binary_classification` | compare models, choose the threshold, test once |
| `04-classification/imbalanced_classification` | rare "yes" cases: weights, resampling, and scores that put finding them (recall) first |
| `04-classification/keras_tabular_classifier` | a small neural network on a table |
| `04-classification/explain_groups` | XGBoost to explain groups from clustering, or to route messages to teams |
| `04-classification/explain_a_model` | why a tabular model made each prediction, with SHAP and LIME |

Examples: `examples/04-classification/income-threshold`, `examples/04-classification/insurance-claims-imbalance`, `examples/04-classification/mushroom-safety`, `examples/04-classification/symptom-screening`, `examples/04-classification/explain-groups-and-route-feedback`.
Key functions: `dskit.tabular.thresholds`, `dskit.tabular.metrics.classification_summary`, `dskit.deep.keras_tabular`.

## 05 Clustering: "find natural groups"
| Template | Use it for |
|---|---|
| `05-clustering/segmentation` | choose the number of groups, describe each k-means group, cross-check with a second method |
| `05-clustering/compare_clustering` | try k-means, hierarchical, Gaussian mixture and density methods, scored on how well separated (silhouette) and how repeatable (stability) the groups are |

Examples: `examples/05-clustering/workforce-segments`, `examples/05-clustering/choosing-a-method`.
Key functions: `dskit.cluster.segmentation`.

## 06 Dimensionality reduction: "see many columns in two"
| Template | Use it for |
|---|---|
| `06-dimensionality-reduction/embed_and_plot` | principal component analysis (PCA): what each direction keeps and is made of, plus PCA and t-SNE maps |

Examples: `examples/06-dimensionality-reduction/pca-from-scratch`, `examples/06-dimensionality-reduction/pca-tsne-visualisation`.
Key functions: `dskit.reduce.pca`.

## 07 Time series: "forecast the next values"
| Template | Use it for |
|---|---|
| `07-time-series/forecast_baselines` | naive, moving average, smoothing and trend forecasts, scored on held-back data |

Examples: `examples/07-time-series/forecasting-baselines`.
Key functions: `dskit.timeseries.smoothing`, `dskit.timeseries.trend`, `dskit.timeseries.errors`.

## 08 NLP (natural language processing): "sort text into categories, or find its themes"
| Template | Use it for |
|---|---|
| `08-nlp/text_classification` | a most-common-label baseline, Naive Bayes, and TF-IDF (word counts weighted by rarity) with linear models |
| `08-nlp/feedback_themes` | themes in unlabelled messages (topic modelling with NMF, or k-means), example messages, trends over time |

Examples: `examples/08-nlp/movie-review-sentiment`, `examples/08-nlp/ngram-language-models`, `examples/08-nlp/hmm-pos-tagging`, `examples/08-nlp/feedback-themes`.
Key functions: `dskit.nlp.themes`, `dskit.nlp.text`, `dskit.nlp.classify`, `dskit.nlp.ngram`, `dskit.nlp.hmm`, `dskit.nlp.transformer`.

## 09 Deep learning: "a neural network, from the inside"
| Template | Use it for |
|---|---|
| `09-deep-learning/physics_informed_network` | a few measurements over time plus a known equation: a physics-informed neural network (PINN), checked on held-back measurements |

For tables, use `04-classification/keras_tabular_classifier`.

Examples: `examples/09-deep-learning/backprop-by-hand`, `examples/09-deep-learning/transfer-learning`, `examples/09-deep-learning/physics-informed-network`.
Key functions: `dskit.deep.backprop`, `dskit.deep.training`, `dskit.deep.keras_tabular`, `dskit.deep.pinn`.

## 10 Model fine-tuning: "adapt an open-weight model to my data"
| Template | Use it for |
|---|---|
| `10-model-finetuning/finetune_text_classifier` | fine-tune a small, already-trained classifier on your labels |
| `10-model-finetuning/lora_finetune` | teach a small language model one narrow task with a LoRA adapter, a small add-on trained instead of the whole model |

Examples: `examples/10-model-finetuning/sentiment-finetune`, `examples/10-model-finetuning/lora-instruction-tuning`.
Key functions: `dskit.finetune.device`, `dskit.finetune.data`, `dskit.finetune.classifier`, `dskit.finetune.lora`, `dskit.finetune.evaluate`.
