"""Score a movie review and show the words behind the score."""

import re

import matplotlib.pyplot as plt
import streamlit as st
from charts import chart_style, push_bars
from common import (
    LIME_TEXT_SAMPLES,
    data_source,
    sentiment_model,
    sentiment_why,
    word_contributions,
)
from guide import (
    closing,
    controls,
    data_note,
    explain_look_for,
    explain_opening,
    look_for,
    opening,
    panel,
    results,
    tile,
)

#: words marked in the review: the ones LIME gives the largest pushes
MARKED = 6
PUNCTUATION = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~:$&\"'=^%@;,?/])")


def escape(text: str) -> str:
    """Return text escaped so Markdown shows it as typed: no links, styles, math, or emoji codes."""
    return PUNCTUATION.sub(r"\\\1", text)


def marked_text(text: str, weights: dict[str, float]) -> str:
    """Return the review as Markdown, each word in ``weights`` on a blue or orange background.

    LIME splits text on anything that is not a letter or digit, so the same split finds
    the words it scored. Everything else is escaped, so the review shows as typed.
    """
    parts = []
    for piece in re.split(r"(\W+)", text):
        if piece in weights:
            colour = "blue" if weights[piece] > 0 else "orange"
            parts.append(f":{colour}-background[**{escape(piece)}**]")
        else:
            parts.append(escape(piece))
    return "".join(parts).replace("\n", "  \n")


opening("sentiment")

model = sentiment_model()
with controls():
    text = st.text_area(
        "Movie review",
        value="A beautiful, moving film with a brilliant cast, though the ending dragged a little.",
        height=120,
        help="Type or paste any review. The score updates when you click outside the box.",
    )
    data_note(
        data_source("imdb_reviews")
        + f" The model learns from {model.n_reviews_:,} reviews. On {model.n_test_:,} "
        f"held-out reviews it is right {model.test_accuracy_:.0%} of the time."
    )

if not text.strip():
    st.info("Type a review to score it.")
    st.stop()

proba = float(model.predict_proba([text])[0, 1])
label = "positive" if proba >= 0.5 else "negative"
sure = proba if label == "positive" else 1 - proba
words = word_contributions(model, text)
lime = sentiment_why(text)
top = lime[lime["weight"].abs() > 1e-6].head(MARKED)

with results():
    left, right = st.columns([1, 2], gap="medium")
    with left:
        tile(
            "Predicted sentiment",
            label,
            f"In plain words: the model is about {round(sure * 100)}% sure this review is {label}.",
        )
    with right:
        st.markdown("**Your review, with the words that pushed the score most marked**")
        if lime.empty:
            st.caption("There are no words to explain in this text.")
        elif top.empty:
            st.caption("None of these words moved the score.")
        else:
            st.markdown(marked_text(text, dict(zip(top["word"], top["weight"], strict=True))))
            st.caption(
                "Blue words pushed toward positive. Orange words pushed toward negative. "
                f"These are LIME's top {len(top)} words."
            )
look_for("sentiment")

with panel("Why this score?", ":material/help:"):
    explain_opening("sentiment_why")
    lime_tab, own_tab = st.tabs(
        [":material/bar_chart: LIME word weights", ":material/functions: The model's own weights"]
    )
    with lime_tab:
        if lime.empty:
            st.caption("There are no words to explain in this text.")
        else:
            with chart_style():
                fig, ax = plt.subplots(figsize=(7, 0.35 * len(lime) + 1))
                push_bars(
                    ax,
                    lime["word"],
                    lime["weight"] * 100,
                    xlabel="push on the chance of positive (percentage points)",
                    title="Words LIME found pushing the score",
                )
                st.pyplot(fig)
                plt.close(fig)
            st.dataframe(
                lime.assign(points=(lime["weight"] * 100).round(2))[["word", "points"]],
                hide_index=True,
            )
        st.caption(
            f"LIME made {LIME_TEXT_SAMPLES:,} copies of your review with words removed at random, "
            "then rescored each copy. Right of zero pushed toward positive."
        )
    with own_tab:
        if words.empty:
            st.caption("None of these words appear in the model's vocabulary.")
        else:
            st.bar_chart(words.set_index("term")["contribution"], height=260)
            st.caption(
                "Each bar is a word or word pair from your review, times the model's weight for "
                "it. Above zero pushed toward positive. These are exact for this model."
            )
            st.dataframe(words.round(3), hide_index=True, width="stretch")
    if not words.empty and not lime.empty:
        single = words[~words["term"].str.contains(" ")]
        own = single.reindex(single["contribution"].abs().sort_values(ascending=False).index)
        lime_top = set(lime["word"].str.lower().head(3))
        own_top = set(own["term"].head(3))
        shared, n = len(lime_top & own_top), min(len(lime_top), len(own_top))
        st.markdown(
            f"Where they agree: LIME and the model's own weights share {shared} of their "
            f"top {n} single words."
        )
    explain_look_for("sentiment_why")

closing("sentiment")
