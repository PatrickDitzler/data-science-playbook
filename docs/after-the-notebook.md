# After the notebook

A finished notebook is the start of a model's working life, not the end.
This page covers handing a model over, watching it once it runs, and noticing when the world changes under it.

## Hand it over

Before anyone else relies on the model, check that:

- the model still supports the decision it was built for, as written in its [decision brief](../templates/decision_brief.md);
- a [model card](../templates/model_card.md) says what it is for, how well it does, and where not to use it;
- the code that prepares data for training is the same code that prepares it in use;
- the environment is pinned (`uv.lock`) and the run is repeatable from a clean folder;
- one person owns it and knows what to do when it misbehaves.

The [income threshold](../examples/04-classification/income-threshold/model_card.md) example has a filled-in card.

## Watch it

A model can fail without raising an error.
A data feed stops updating, a column changes meaning, and the predictions quietly get worse.
Watch three things:

- **Inputs:** the share of missing values, and the range and mix of each important column, against the training data.
- **Outputs:** the share of rows flagged, or the average prediction, over time.
- **Results:** the real score once true outcomes arrive, which can take weeks.

Decide in advance what level of change triggers a review, and who looks.

## Drift

[Data drift](glossary.md#patterns-time-and-text) means the inputs change: new kinds of customers, a new product, a new form.
Concept drift means the link between inputs and outcome changes: the same customer now behaves differently.
Both make a model trained on the past less right about the present.
A time-based split, training on older rows and testing on newer ones, shows how fast a model ages before you ship it.

## Prove it helps

A better offline score does not guarantee a better result in the business.
Booking.com checked about 150 of its models with randomized trials.
One lesson from that work, in Adrian Colyer's summary, is that model performance is not the same as business performance.
When the stakes allow it, test the model against the current way of working in a controlled experiment.

## Read more

- Google's [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) (Martin Zinkevich): start simple, watch for silent failures (rule 10), and guard against training-serving skew.
- Chip Huyen's [Designing Machine Learning Systems](https://github.com/chiphuyen/dmls-book), and her notes on [data distribution shifts and monitoring](https://huyenchip.com/2022/02/07/data-distribution-shifts-and-monitoring.html).
- Sculley and others, [Hidden Technical Debt in Machine Learning Systems](https://proceedings.neurips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) (NIPS 2015): why machine learning systems carry large ongoing maintenance costs.
- [150 Successful Machine Learning Models: 6 Lessons Learned at Booking.com](https://www.kdd.org/kdd2019/accepted-papers/view/150-successful-machine-learning-models-6-lessons-learned-at-booking.com) (KDD 2019), by Booking.com data scientists, with a readable [summary by Adrian Colyer](https://blog.acolyer.org/2019/10/07/150-successful-machine-learning-models/).
- Mitchell and others, [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993): where the model card comes from.

Last checked: December 2026.
