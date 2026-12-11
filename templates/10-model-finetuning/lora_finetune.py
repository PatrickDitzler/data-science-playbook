# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Teach a small open language model a narrow task with LoRA
#
# Can a small chat model learn to answer exactly the way your examples do? Before
# training, it answers in its own words and format. Training it on pairs of a prompt and
# the response you want teaches it yours. This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data.
#
# It uses [LoRA](../../docs/glossary.md#patterns-time-and-text), which trains a small
# add-on, called an adapter, instead of changing the whole model. That keeps training
# cheap and the saved file small.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run every cell from the top. Set `DATA`, `PROMPT_COLUMN`, and
# `RESPONSE_COLUMN` first. The demo turns labeled movie reviews into pairs whose answer
# is one line, `sentiment: positive` or `sentiment: negative`.
#
# Your data needs one row per example, with a prompt column and a response column.
# Short responses you can check for right or wrong work best.
#
# The steps:
# 1. Keep some pairs aside for scoring.
# 2. Time one training step and print how long the whole run should take.
# 3. Score the untouched model, train the adapter, then score again.
# 4. Compare the answers side by side.
# 5. Load the model plus adapter again, the way you would to use it.
#
# Only the small adapter is saved, under `OUTPUT_DIR`, inside the output folder
# (`data/outputs/`), which git ignores.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/10-model-finetuning/lora-instruction-tuning/`.

# %%
# Stop here with the install command if the libraries this notebook needs are missing.
from dskit.extras import require

require("finetune")

# %%
CONFIG = {
    # The model to start from: an open chat model id from the Hugging Face Hub. Check
    # its license on its model card first.
    "BASE_MODEL": "HuggingFaceTB/SmolLM2-135M-Instruct",
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "imdb_reviews",
    # The column with the prompts.
    "PROMPT_COLUMN": "prompt",
    # The column with the response you want for each prompt.
    "RESPONSE_COLUMN": "response",
    # The adapter's size (its rank). Higher can learn more but trains slower.
    # 4 to 16 is typical. Do not choose it from the held-out scores this notebook
    # prints: those are the scores you report, and a rank chosen from them makes the
    # reported gain too hopeful. To compare ranks, keep a second set of pairs out of
    # your data file, compare the ranks on it, and then run this notebook once with
    # the rank you chose.
    "LORA_RANK": 8,
    # How many passes over the training pairs (epochs). Start with 1. More passes can
    # overfit: the model memorizes the pairs and does worse on new prompts.
    "EPOCHS": 1,
    # How many pairs to train on. The size is fixed, so a rerun repeats the same
    # experiment. The next section prints how long the run should take. Lower this or
    # MAX_LENGTH if that is too long for you.
    "TRAIN_PAIRS": 1_000,
    # The longest prompt plus answer the model reads, in tokens (word pieces, about 3/4
    # of a word each). Longer texts are cut. Raise it if your prompts are long.
    "MAX_LENGTH": 256,
    # The longest answer the model may write, in tokens. Raise it if your expected
    # responses are longer. An answer that is cut short can never match exactly.
    "MAX_NEW_TOKENS": 24,
    # How many pairs the model sees before each update. Lower it if you run out of
    # memory.
    "BATCH_SIZE": 8,
    # "auto" uses a GPU if PyTorch can, else the CPU. "cpu" or "gpu" forces one.
    # The DSKIT_DEVICE environment variable overrides it.
    "DEVICE": "auto",
    # The folder where the adapter is saved, inside the output folder (data/outputs/
    # unless DSKIT_OUTPUT_DIR says otherwise). Git ignores it, so it is never committed.
    "OUTPUT_DIR": "my-lora-adapter",
}

# %%
# dskit: network hf-model=HuggingFaceTB/SmolLM2-135M-Instruct
import pandas as pd

from dskit import device as hardware
from dskit import settings
from dskit.data import load_table
from dskit.finetune import data, device, evaluate, lora

DEVICE = hardware.pick(CONFIG["DEVICE"], "torch")
device.limit_threads()  # DSKIT_THREADS limits the CPU threads PyTorch uses.
print(device.describe_device(DEVICE))

df = load_table(CONFIG["DATA"])
if CONFIG["DATA"] == "imdb_reviews":
    # Demo only: turn labeled reviews into prompt and response pairs.
    df = data.make_sentiment_pairs(df.sample(n=min(len(df), 2_000), random_state=settings.SEED))
df = df.dropna(subset=[CONFIG["PROMPT_COLUMN"], CONFIG["RESPONSE_COLUMN"]])
print(f"{len(df):,} pairs")
df[[CONFIG["PROMPT_COLUMN"], CONFIG["RESPONSE_COLUMN"]]].head(3)

# %% [markdown]
# ## Hold out evaluation pairs and estimate the run time
#
# The notebook times one training step and scales it up to the whole run. This tells
# you how long to wait. Writing the answers before and after training adds a little more.
# [FAST mode](../../docs/commands.md#fast-mode) uses 64 training pairs and 32 held-out
# pairs.

# %%
held_out = df.sample(n=settings.pick(32, min(200, len(df) // 5)), random_state=settings.SEED)
train_pool = df.drop(index=held_out.index)
max_new_tokens = settings.pick(12, CONFIG["MAX_NEW_TOKENS"])
prompts = held_out[CONFIG["PROMPT_COLUMN"]]
expected = held_out[CONFIG["RESPONSE_COLUMN"]]
n_train = settings.pick(64, CONFIG["TRAIN_PAIRS"])
max_length = settings.pick(64, CONFIG["MAX_LENGTH"])

model, tokenizer = lora.load_causal_lm(CONFIG["BASE_MODEL"])
model.to(DEVICE)
if not settings.FAST:
    probe = lora.attach_lora(model, CONFIG["LORA_RANK"])
    step_seconds = device.time_train_step(probe, CONFIG["BATCH_SIZE"], max_length, task="causal_lm")
    model = probe.unload()
    estimate = device.estimate_run_seconds(
        step_seconds, min(n_train, len(train_pool)), CONFIG["BATCH_SIZE"], CONFIG["EPOCHS"]
    )
    print(f"estimated training: about {max(10, round(estimate / 600) * 10)} min")

train_pairs = train_pool.sample(n=min(n_train, len(train_pool)), random_state=settings.SEED)
print(
    f"train {len(train_pairs):,} pairs, held out {len(held_out):,}; max length {max_length} tokens"
)

# %% [markdown]
# ## Score the base model, train the adapter, score again
#
# "Exact match" is the share of answers that match the expected response, ignoring
# letter case and extra spaces. So "Sentiment: positive" counts as a match for
# "sentiment: positive".
#
# Parameters are the numbers a model learns. The first print shows how few of them
# LoRA trains.
#
# A few hundred held-out pairs leave room for chance. The gain from training counts only
# pairs where exactly one of the two answers matches. Its 95%
# [interval](../../docs/glossary.md#statistics) (a confidence interval) is a range built
# so that it covers the true gain 95 times in 100. If it includes zero, the gain could
# be chance.

# %%
answers_before = lora.generate(
    model, tokenizer, prompts, max_length=max_length, max_new_tokens=max_new_tokens
)

model = lora.attach_lora(model, CONFIG["LORA_RANK"])
print(
    "trainable share of parameters: {trainable_share:.2%}".format(**lora.trainable_summary(model))
)
run_config = {
    **CONFIG,
    "MAX_LENGTH": max_length,
    "EPOCHS": settings.pick(1, CONFIG["EPOCHS"]),
    "MAX_STEPS": settings.pick(20, None),
}
run = lora.train_lora(run_config, train_pairs, model=model, tokenizer=tokenizer)
print(f"trained; adapter saved to {run.output_dir}/")

answers_after = lora.generate(
    run.model, tokenizer, prompts, max_length=max_length, max_new_tokens=max_new_tokens
)


def tidy(texts):
    """Ignore letter case and extra spaces, as exact match does."""
    return [" ".join(str(text).split()).lower() for text in texts]


if settings.FAST:
    print("FAST mode: 64 training pairs and at most 20 training steps, so the scores "
          "below are not results.")  # fmt: skip
gain = evaluate.paired_difference(tidy(expected), tidy(answers_after), tidy(answers_before))
print(f"gain in exact match: {gain['difference']:+.3f} "
      f"(95% interval {gain['low']:+.3f} to {gain['high']:+.3f})")  # fmt: skip
pd.DataFrame(
    {
        "exact match": [
            evaluate.exact_match(answers_before, expected),
            evaluate.exact_match(answers_after, expected),
        ],
    },
    index=["before (base model)", "after (base + LoRA)"],
)

# %%
pd.DataFrame(
    {
        "prompt": [prompt[-120:] for prompt in prompts.head(5)],
        "expected": expected.head(5).to_numpy(),
        "before": answers_before[:5],
        "after": answers_after[:5],
    }
)

# %% [markdown]
# ## Reload the base model plus adapter to use it

# %%
reloaded, reloaded_tokenizer = lora.load_adapter(CONFIG["BASE_MODEL"], CONFIG["OUTPUT_DIR"])
lora.generate(reloaded, reloaded_tokenizer, prompts.iloc[:2], max_length=max_length,
              max_new_tokens=max_new_tokens)  # fmt: skip
