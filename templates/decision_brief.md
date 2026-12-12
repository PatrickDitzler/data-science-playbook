# Decision brief

Fill this in before you open the data.
It fits on one page and takes about 15 minutes with the person who owns the decision.
Write the answers in your project copy.
For exploration, name what you need to learn and which follow-up it would change.
Mark prediction questions that do not apply and say why.

## 1. The decision

What will someone do differently because of this work?
Write it as a choice between actions.

> Example: decide whether to test a retention offer with customers at risk of leaving.

## 2. Who owns it

The one person or role who makes the decision and can act on the result.

> Example: the head of customer support.

## 3. What success looks like

What changes for the business if the work goes well, in the owner's words, not in model terms.

> Example: fewer customers leave in the three months after the offer.

## 4. The metric

The one number that says whether the analysis is good enough to act on.
Give the bar it must clear and the baseline it must beat.
Agree on both before anyone looks at the results.

> Example: we can afford offers for 1,000 of our 10,000 customers.
> The model's 1,000 picks include at least 6 in 10 of the customers who leave, where 1,000 picks at random include about 1 in 10.

A model can identify people at risk without telling you whether an offer will help.
Check the effect of the offer separately with a randomized comparison.

## 5. What counts as evidence

- What does one row represent, and who or what could be missing?
- Which source, version, dates, units, and permissions apply?
- Which records are eligible, how do we count repeats, and how will we handle missing answers?
- For prediction, what is the outcome, when is it known, and what can we know at the time of the decision?
- What stays separate during development, and how will we handle repeat visits, future dates, and existing test groups?
- Which comparison and error costs matter?
- How will we show uncertainty or harm to specific groups?
- Where may we store results, what is safe to share, and what time and compute budget do we have?

## 6. What happens after each result

| If the result | The owner will |
|---|---|
| clears the bar | |
| falls short | |
| is unclear | |

If every row leads to the same action, the analysis cannot change the decision.
Rethink the question before you spend time on it.

## Where this comes from

- Cassie Kozyrkov's [decision intelligence](https://decision.substack.com/) starts from the decision, not the data.
  In an [interview with Cloudera](https://www.cloudera.com/blog/business/redesigning-decisions-how-enterprises-can-unlock-ai-s-true-potential.html), she lists what to define first: the decision, the information that supports it, who owns the outcome, and the action it should drive.
- The [Business Understanding stage](https://github.com/Azure/Microsoft-TDSP/blob/master/Docs/lifecycle-detail.md#1-business-understanding) of Microsoft's Team Data Science Process asks for sharp questions, success metrics, and a project charter before any modeling.

Last checked: December 2026.
