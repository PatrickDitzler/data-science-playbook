# Plan how to check the answer

Use this before opening records, exploring a model's inputs, or choosing between methods.
Work from the decision brief, collection notes, and column definitions.
Record the plan in the project's brief and name anything the owner still needs to decide.

## 1. Match the check to the question
| Goal | What would count as evidence | What to keep separate |
|---|---|---|
| Describe a table or join files | Counts and totals reconcile with the source | Missing, unmatched, repeated, and excluded records |
| Find groups or themes | Groups recur on another sample and beat shuffled inputs | Messages or records used to name and check groups |
| Flag unusual items | A reviewer checks flagged and unflagged items | Labels used for checking and the rule for choosing flags |
| Compare groups | A difference in real units, with uncertainty | Planned comparisons and patterns noticed later |
| Test a change | Random assignment, a fixed stopping rule, and complete outcomes | Who was assigned and who completed the study |
| Predict a value or label | Improvement over a simple rule on new cases | Training, validation, and final test rows |
| Forecast | Errors across earlier dates at the required horizon | Past information and future observations |
| Evaluate generated text | Agreed scoring rules and blinded human checks | Prompt examples, tuning cases, and final questions |

## 2. Define the boundary
- Name the population, the unit counted once, and when each input becomes available.
- For prediction, define the target, when it becomes known, and the date by which each answer must be complete.
- For new people, sites, or documents, keep all records of one unit together, including near copies.
- For future cases, train on earlier periods and validate on later ones. Leave time for outcomes to arrive. Repeat at several dates.
- When both matter, check both time order and group separation. A random row split needs independent, interchangeable rows.
- Respect existing split assignments. Check key overlap, dates, and outcome windows without reading test scores.
- Use the same boundary inside every round of [cross-validation](../../docs/glossary.md#splitting-and-validation), which tests on different slices of the training rows.
- If the template uses the wrong split, stop before running it. Explain which copied cells need adapting. Keep the original template unchanged.

## 3. Specify how to decide
Agree with the owner on the metric, the simplest comparison, the cost of each mistake, and the smallest useful gain.
For a prediction, choose models, prompts, and cutoffs using training and validation only.
For an experiment, record the assignment unit, sample size, stopping rule, and outcomes before collecting results.
For a survey, check who could respond, how participants were sampled, and what any weights represent.
Choose how to show uncertainty at the level of independent units.
Repeated visits by one person do not count as independent people.

## 4. Record the plan
Give the question, eligible rows, split rule or study design, information cutoff, baseline, score, success bar, and limits.
Mark a field inapplicable with a reason when the task only describes data.
State which result would change the decision.
If the final evidence already influenced a choice, label the result exploratory and identify what fresh evidence would test it.
Return **READY** or **NEEDS A DECISION** with the unresolved question.
