"""Move a classifier's decision threshold and watch precision and recall pull against each other."""

import matplotlib.pyplot as plt
import streamlit as st
from charts import chart_style, recolor_black
from common import data_source, income_model
from guide import closing, controls, data_note, look_for, opening, results, tile

from dskit.eda.plots import confusion_heatmap
from dskit.tabular.thresholds import sweep_plot, threshold_table

opening("threshold")

trained = income_model()
y_test, scores = trained["y_test"], trained["probabilities"]
# A model that always says "no" is right this often, because most people earn under 50K.
always_no = 1 - float(y_test.mean())

with controls():
    threshold = st.slider(
        "Decision threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.01,
        help="People with a score at or above this line are called high earners.",
    )
    data_note(data_source("adult_income"))

metrics = threshold_table(y_test, scores, [threshold]).iloc[0]

with results():
    precision_column, recall_column, f1_column, accuracy_column = st.columns(4)
    with precision_column:
        tile(
            "Precision",
            f"{metrics['precision']:.2f}",
            f"Of the people flagged, about {round(metrics['precision'] * 100)} in 100 really earn "
            "over 50K.",
        )
    with recall_column:
        tile(
            "Recall",
            f"{metrics['recall']:.2f}",
            "Of the real high earners, the model finds about "
            f"{round(metrics['recall'] * 100)} in 100.",
        )
    with f1_column:
        tile(
            "F1",
            f"{metrics['f1']:.2f}",
            "One number from 0 to 1 that balances the two above. "
            "It is high only when both are high.",
        )
    with accuracy_column:
        tile(
            "Accuracy",
            f"{metrics['accuracy']:.2f}",
            f"About {round(metrics['accuracy'] * 100)} in 100 calls are right. Always saying no "
            f"would get {round(always_no * 100)} in 100.",
        )

    matrix_column, sweep_column = st.columns(2, gap="medium")
    with matrix_column, chart_style():
        fig, ax = plt.subplots(figsize=(4.5, 4))
        matrix = [
            [int(metrics["tn"]), int(metrics["fp"])],
            [int(metrics["fn"]), int(metrics["tp"])],
        ]
        confusion_heatmap(
            matrix, labels=["<=50K", ">50K"], title=f"Threshold {threshold:.2f}", ax=ax
        )
        ax.grid(False)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"At this threshold the model finds {int(metrics['tp']):,} real high earners and "
            f"misses {int(metrics['fn']):,}. It wrongly flags {int(metrics['fp']):,} people and "
            f"correctly passes {int(metrics['tn']):,}."
        )
    with sweep_column, chart_style():
        sweep = threshold_table(y_test, scores)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        sweep_plot(sweep, marker=threshold, ax=ax)
        recolor_black(ax)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Each line shows one score at every threshold, with its own color and dash. "
            "The dotted line is your choice. Lower thresholds raise recall and lower precision."
        )
    st.caption(
        "These people were held out from training. If you pick the threshold by looking at "
        "them, they are no longer a fair test of that choice. In a real project, pick it on "
        "separate validation rows."
    )

look_for("threshold")

closing("threshold")
