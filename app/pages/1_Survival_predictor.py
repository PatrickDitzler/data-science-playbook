"""Titanic survival predictor: logistic regression on age, sex, and passenger class."""

import matplotlib.pyplot as plt
import streamlit as st
from charts import chart_style, push_bars, rank_bars
from common import (
    data_source,
    survival_background,
    survival_model,
    survival_probability,
    survival_ranking,
    survival_why,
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

NAMES = {"age": "Age", "sex": "Sex", "pclass": "Passenger class"}
CLASSES = {1: "First", 2: "Second", 3: "Third"}


def show(fig) -> None:
    """Draw a figure on the page, then close it to free its memory."""
    st.pyplot(fig)
    plt.close(fig)


def fact_label(feature: str, value) -> str:
    """Return one input as a bar label, such as 'Passenger class = First'."""
    shown = CLASSES.get(int(value), value) if feature == "pclass" else value
    return f"{NAMES[feature]} = {shown}"


opening("survival")

model = survival_model()

with controls():
    age_column, sex_column, class_column = st.columns(3)
    age = age_column.number_input(
        "Age (years)",
        min_value=0.0,
        max_value=100.0,
        value=30.0,
        step=1.0,
        help="Any age from 0 to 100.",
    )
    sex = sex_column.radio(
        "Sex",
        options=["female", "male"],
        horizontal=True,
        help="As written on the passenger list.",
    )
    pclass = class_column.selectbox(
        "Passenger class",
        options=[1, 2, 3],
        format_func=CLASSES.get,
        help="First class was the most expensive ticket. Third was the cheapest.",
    )
    data_note(data_source("titanic"))

probability = survival_probability(model, age, sex, pclass)

with results():
    tile_column, bar_column = st.columns([1, 2], gap="medium", vertical_alignment="center")
    with tile_column:
        tile(
            "Estimated chance of survival",
            f"{probability:.0%}",
            f"In plain words: the model thinks about {round(probability * 100)} in 100 "
            "passengers like this survived.",
        )
    with bar_column:
        st.progress(probability)
        st.caption(
            "This is a teaching model of a historical event. It is not a prediction about any "
            "person."
        )
        st.caption(
            f"On passengers it did not learn from, the model guesses survival right "
            f"{model.held_out_accuracy_:.0%} of the time. Always guessing "
            f"'{model.baseline_guess_}' would be right {model.baseline_accuracy_:.0%} of the time."
        )
look_for("survival")

explanation = survival_why(age, sex, pclass)

with panel("Why this prediction?", ":material/help:"):
    explain_opening("survival_why")
    base, chance = explanation["base"], explanation["chance"]
    shap_table = explanation["shap"]
    labels = [
        fact_label(feature, value)
        for feature, value in zip(shap_table["feature"], shap_table["value"], strict=True)
    ]

    with chart_style():
        fig, ax = plt.subplots(figsize=(7, 2.6))
        push_bars(
            ax,
            labels,
            shap_table["contribution"] * 100,
            xlabel="push on the chance (percentage points)",
            title=f"From the average passenger ({base:.0%}) to yours ({chance:.0%})",
        )
        show(fig)
    st.markdown(
        f"In plain words: the average passenger had a {base:.1%} chance. The three SHAP bars "
        f"sum to {shap_table['contribution'].sum() * 100:+.1f} points. Added to the average, "
        f"they give this passenger's {chance:.1%}."
    )
    st.caption(f"SHAP's average is over {len(survival_background())} sampled passengers.")
    with st.expander("Show the numbers"):
        st.dataframe(
            shap_table.assign(
                fact=shap_table["feature"].map(NAMES),
                value=shap_table["value"].astype(str),
                shap_points=(shap_table["contribution"] * 100).round(1),
            )[["fact", "value", "shap_points"]],
            hide_index=True,
        )
    explain_look_for("survival_why")

ranking = survival_ranking()

with panel("Across everyone", ":material/groups:"):
    explain_opening("survival_everyone")
    with chart_style():
        fig, ax = plt.subplots(figsize=(7, 2.2))
        rank_bars(
            ax,
            ranking["feature"].map(NAMES),
            ranking["mean_abs_shap"] * 100,
            xlabel="average push, either way (percentage points)",
            title=f"How far each fact moves the chance, over {ranking['passengers'][0]} passengers",
        )
        show(fig)
    st.caption(
        "Each bar is the average size of one fact's SHAP push, ignoring its direction. "
        "The passengers are a fixed random sample of the ones the model learned from, so "
        "the ranking stays put as you change the controls."
    )
    explain_look_for("survival_everyone")

closing("survival")
