# Responsible data

Most projects use data about people, or about things people did.
This page covers three habits: keep personal data safe, check who a model works badly for, and write down the limits.
It is a starting point, not legal advice.
Your organization's privacy and legal teams have the final word.

## Keep personal data safe

- Keep only the columns the decision needs.
- Drop direct identifiers, such as names, email addresses, and account numbers, before you explore.
  If you must link back later, keep the key in a separate, locked place.
- Keep raw data out of git.
  This repository ignores `data/raw/` and `data/processed/` on purpose, and notebooks commit only summaries.
- Watch small groups in tables and charts.
  A count of 3 people in one cell can point to who they are.
  Hide or merge any count below the cut-off your organization sets.
- Check that the people in the data agreed to this use, or that another lawful reason covers it.
  Ask your privacy lead before you start, not after.

## Check who it works badly for

A model that scores well overall can still do badly for one group.

- Score the model for each group that matters, such as age band, region, or sex, and compare the scores.
  Fairlearn's `MetricFrame` does this in a few lines (a separate install, which this playbook does not include).
- Check who is missing from the data.
  A group that is rare in training tends to get worse predictions.
- Watch for proxies: inputs that stand in for a protected trait, one the law shields from unfair treatment, such as race.
  A postal code can carry much of the same information even when the trait itself is left out.
- Agree with the decision's owner which gaps are acceptable before you see the results.

## Write down the limits

Every example in this playbook ends its Findings with what the result does not show.
That covers who the data describes, when it was collected, and which checks were not run.
Do the same in your own work, in three places:

- **Findings:** a limits line under the results, in plain words, such as "the data is from 1994, so pay has changed since".
- **Model card:** a short document that travels with a model.
  It says what the model is for, how well it does and for whom, and where not to use it.
  Its "Not for" and "Limits" parts repeat the limits lines from the Findings.
  Start from the [model card template](../templates/model_card.md).
- **Datasheet:** the same idea for a dataset: where it came from, who is in it, and what it should not be used for.

A limit you write down is one the next person does not have to find the hard way.

## Read more

- [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993), by Mitchell and others: the paper that proposed model cards.
- [Datasheets for Datasets](https://arxiv.org/abs/1803.09010), by Gebru and others: the same idea for datasets, with a list of questions to answer.
- [Fairlearn](https://fairlearn.org/): a Python toolkit and guides for checking how a model treats different groups.
- [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework): a free, voluntary framework for spotting and managing the risks of AI systems.
- [NIST Privacy Framework](https://www.nist.gov/privacy-framework): the same kind of framework for privacy risks.

Last checked: December 2026.
