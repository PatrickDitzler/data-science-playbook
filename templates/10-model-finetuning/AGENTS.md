# 10 Model fine-tuning

## Use this when
A classical model is not good enough, and you want to teach an open-weight model your own labels.
Open-weight means anyone can download the trained model and run it on their own computer.
Example: "Teach a small pretrained model our own support-ticket categories."

## Your data needs
- A text column and a label column (classifier), or prompt and answer pairs (LoRA).
- At least a few hundred labelled examples. A few thousand is better.
- The `finetune` extra (`uv sync --inexact --extra finetune`). The first run needs internet access to download the base model.
- Before you start, check the base model's licence and any access rules on its model card.

## Steps
1. Fit the classical baseline first with `08-nlp/text_classification`. That is the score to beat.
2. Classifier: `uv run dskit new 10-model-finetuning/finetune_text_classifier projects/<name>`.
   Text generation: `10-model-finetuning/lora_finetune`. LoRA trains a small add-on instead of the whole model.
3. Fill in `CONFIG`: base model id, text and label columns, and an output folder. It is saved under `data/outputs/` (git ignores it).
4. Fix the run size in `CONFIG`, then check how long it will take: `dskit.finetune.device.describe_device`,
   `time_train_step`, `estimate_run_seconds`. A fixed size means a rerun repeats the same experiment.
5. Set the test rows aside first. Split the rest with `dskit.finetune.data.training_split`.
6. Train: `dskit.finetune.classifier.train_classifier`, or `dskit.finetune.lora.attach_lora` then `train_lora`.
7. Score on the same test rows with `dskit.finetune.evaluate`: `classification_metrics` or `exact_match`.
   Add `accuracy_interval`, or `paired_difference` for a gap between two models.

## A good result looks like
- The fine-tuned model beats the classical baseline on the same test rows (LoRA: and the base model too).
- Training loss falls. For the classifier, validation loss does not rise. Loss is the model's error while it learns.
- Suspicious: a large gain from a few dozen examples, or validation loss rising while training loss falls.

## Watch out for
- [No baseline](../../docs/pitfalls.md#no-baseline): compare with TF-IDF, not only with the base model.
- [Overfitting](../../docs/pitfalls.md#overfitting): watch the validation loss each epoch (one pass over the data).
- [Result within noise](../../docs/pitfalls.md#result-within-noise): a few hundred test rows leave a wide margin of error.
- Never commit weights or adapters. Keep them in `data/outputs/`.
- Run `fit-auditor` and `evaluation-skeptic`.
