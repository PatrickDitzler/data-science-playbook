"""Turn data tables into what the trainers need.

* :func:`test_subset` / :func:`training_split`: the fixed test rows, and a training and
  validation split from the rest. The test rows hold the same number of rows for every
  label, whatever the mix in the data. The split keeps the label mix of its pool (stratified).
* :func:`tokenize_frame`: turn text and label columns into a ``datasets.Dataset`` of tokens.
* :func:`make_sentiment_pairs`, :func:`chat_prompt`, :func:`chat_dataset`: question and
  answer pairs in the model's own chat format. The model learns from the answer only.
"""

from __future__ import annotations

import re

import pandas as pd
from sklearn.model_selection import train_test_split

from dskit import settings

#: Number of movie reviews in the shared test subset (the classical models use it too)
TEST_SUBSET_SIZE = 1_000
#: Instruction put before every review in the LoRA task
SENTIMENT_INSTRUCTION = (
    "Classify the sentiment of the movie review below. Answer with exactly one line: "
    "'sentiment: positive' or 'sentiment: negative'."
)
SENTIMENT_NAMES = ("negative", "positive")
_BREAKS = re.compile(r"<br\s*/?>", re.IGNORECASE)
_SPACES = re.compile(r"\s+")


def clean_review(text: str) -> str:
    """Return the text with HTML line breaks as spaces and repeated spaces squeezed to one."""
    return _SPACES.sub(" ", _BREAKS.sub(" ", str(text))).strip()


def test_subset(
    df: pd.DataFrame,
    n: int = TEST_SUBSET_SIZE,
    *,
    label_column: str = "label",
    split_column: str = "split",
    seed: int = settings.SEED,
) -> pd.DataFrame:
    """Return the fixed test subset: the same number of rows per label from the ``test`` split.

    Rule: keep rows whose ``split`` is ``"test"`` (all rows if there is no split column).
    Each label gets ``n`` divided by the number of labels, rounded down: 500 each for two
    labels and ``n=1000``. Then ``groupby(label).sample(n=that, random_state=seed)`` and
    sort by the original index. The index stays, so other notebooks can line up with the
    same rows. The subset is balanced on purpose, so it does not keep the data's label mix.
    """
    pool = df[df[split_column] == "test"] if split_column in df.columns else df
    per_label = n // pool[label_column].nunique()
    smallest = pool[label_column].value_counts().min()
    if smallest < per_label:
        raise ValueError(
            f"only {smallest} rows in the smallest class, but {per_label} are needed for an "
            f"even split of {n}. Pass a smaller n."
        )
    return pool.groupby(label_column).sample(n=per_label, random_state=seed).sort_index()


def training_pool(
    df: pd.DataFrame, exclude: pd.DataFrame | None = None, *, split_column: str = "split"
) -> pd.DataFrame:
    """Return the rows you can train on: the ``train`` split if there is one, else all rows.

    Rows whose index is in ``exclude``, such as the test subset, are always dropped.
    """
    pool = df
    if split_column in df.columns and (df[split_column] == "train").any():
        pool = df[df[split_column] == "train"]
    if exclude is not None:
        pool = pool.drop(index=exclude.index, errors="ignore")
    return pool


def training_split(
    pool: pd.DataFrame,
    n_train: int,
    n_eval: int,
    *,
    label_column: str = "label",
    seed: int = settings.SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return ``n_train`` training and ``n_eval`` validation rows, keeping the label mix."""
    wanted = n_train + n_eval
    if wanted > len(pool):
        raise ValueError(
            f"asked for {wanted} rows (n_train plus n_eval) but the pool has only "
            f"{len(pool)}. Lower n_train or n_eval."
        )
    if wanted < len(pool):
        pool, _ = train_test_split(
            pool, train_size=wanted, stratify=pool[label_column], random_state=seed
        )
    train, valid = train_test_split(
        pool, test_size=n_eval, stratify=pool[label_column], random_state=seed
    )
    return train, valid


def tokenize_frame(
    df: pd.DataFrame,
    tokenizer,
    text_column: str,
    label_column: str | None = None,
    *,
    max_length: int = 256,
):
    """Return a ``datasets.Dataset`` of ``input_ids``, ``attention_mask``, and ``labels``.

    Texts are cut to ``max_length`` tokens. Padding happens later, batch by batch.
    """
    from datasets import Dataset

    texts = [str(text) for text in df[text_column]]
    encoded = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
    columns = {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
    if label_column is not None:
        columns["labels"] = [int(label) for label in df[label_column]]
    return Dataset.from_dict(columns)


def make_sentiment_pairs(
    df: pd.DataFrame,
    text_column: str = "text",
    label_column: str = "label",
    *,
    instruction: str = SENTIMENT_INSTRUCTION,
    names: tuple[str, str] = SENTIMENT_NAMES,
) -> pd.DataFrame:
    """Return a table of ``prompt`` (instruction plus review) and ``response`` pairs.

    The response is the single line ``sentiment: positive`` or ``sentiment: negative``.
    The original label stays in a ``label`` column, and the index is kept.
    """
    prompts = [f"{instruction}\n\nReview: {clean_review(text)}" for text in df[text_column]]
    responses = [f"sentiment: {names[int(label)]}" for label in df[label_column]]
    return pd.DataFrame(
        {"prompt": prompts, "response": responses, "label": df[label_column].astype(int)},
        index=df.index,
    )


def _ids(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def chat_prompt(prompt: str, tokenizer) -> str:
    """Return ``prompt`` as a user message in the model's chat format, ready for an answer."""
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )


def _chat_parts(prompt: str, response: str, tokenizer) -> tuple[str, str]:
    """Return one formatted chat split into its prompt part and answer part."""
    head = chat_prompt(prompt, tokenizer)
    full = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}],
        tokenize=False,
    )
    if full.startswith(head):
        return head, full[len(head) :]
    return head, response + (tokenizer.eos_token or "")


def prompt_token_budget(tokenizer, max_length: int, response: str = "sentiment: negative") -> int:
    """Return the tokens left for the user prompt after the chat format and the answer."""
    head, tail = _chat_parts("", response, tokenizer)
    overhead = len(_ids(tokenizer, head)) + len(_ids(tokenizer, tail))
    budget = max_length - overhead
    if budget < 8:
        raise ValueError(
            f"max_length {max_length} leaves only {budget} tokens for the prompt after the "
            "chat format and the answer, and at least 8 are needed. Raise max_length."
        )
    return budget


def clip_prompt(prompt: str, tokenizer, max_tokens: int) -> str:
    """Return the first ``max_tokens`` tokens of ``prompt``, turned back into text."""
    token_ids = _ids(tokenizer, prompt)
    if len(token_ids) <= max_tokens:
        return prompt
    return tokenizer.decode(token_ids[:max_tokens], skip_special_tokens=True)


def chat_dataset(
    df: pd.DataFrame,
    tokenizer,
    prompt_column: str = "prompt",
    response_column: str = "response",
    *,
    max_length: int = 256,
):
    """Return a ``datasets.Dataset`` to train a text-generating model on chat pairs.

    Each prompt is cut so that it and its own answer fit in ``max_length`` tokens, so no
    answer loses its end. The prompt's ``labels`` are ``-100``, so the model is graded on
    the answer only.
    """
    from datasets import Dataset

    # The room left for a prompt depends on its answer's length in tokens, not characters.
    budgets: dict[str, int] = {}
    input_ids, masks, labels = [], [], []
    for prompt, response in zip(df[prompt_column], df[response_column], strict=True):
        response = str(response)
        if response not in budgets:
            budgets[response] = prompt_token_budget(tokenizer, max_length, response)
        head, tail = _chat_parts(
            clip_prompt(str(prompt), tokenizer, budgets[response]), response, tokenizer
        )
        head_ids, tail_ids = _ids(tokenizer, head), _ids(tokenizer, tail)
        token_ids = (head_ids + tail_ids)[:max_length]
        # -100 tells the trainer to skip the prompt tokens when it scores the answer.
        label_ids = ([-100] * len(head_ids) + tail_ids)[:max_length]
        input_ids.append(token_ids)
        masks.append([1] * len(token_ids))
        labels.append(label_ids)
    return Dataset.from_dict({"input_ids": input_ids, "attention_mask": masks, "labels": labels})
