"""Move a classifier's decision threshold and watch precision and recall pull against each other."""

import matplotlib.pyplot as plt
import streamlit as st
from charts import chart_style, fix_black
from common import data_source, income_model
from guide import closing, controls, data_note, look_for, opening, results, tile

from dskit.eda.plots import confusion_heatmap
from dskit.tabular.thresholds import sweep_plot, threshold_table

opening("threshold")

trained = income_model()
y_test, proba = trained["y_test"], trained["proba"]
# A model that always says "no" is right this often, because most people earn under 50K.
always_no = 1 - float(y_test.mean())

with controls():
    threshold = st.slider(
        "Decision threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.01,
        help="People with a score above this line are called high earners.",
    )
    data_note(data_source("adult_income"))
row = threshold_table(y_test, proba, [threshold]).iloc[0]

with results():
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        tile(
            "Precision",
            f"{row['precision']:.2f}",
            f"Of the people flagged, about {round(row['precision'] * 100)} in 100 really earn "
            "over 50K.",
        )
    with c2:
        tile(
            "Recall",
            f"{row['recall']:.2f}",
            f"Of the real high earners, the model finds about {round(row['recall'] * 100)} in 100.",
        )
    with c3:
        tile(
            "F1",
            f"{row['f1']:.2f}",
            "One number from 0 to 1 that balances the two above. "
            "It is high only when both are high.",
        )
    with c4:
        tile(
            "Accuracy",
            f"{row['accuracy']:.2f}",
            f"About {round(row['accuracy'] * 100)} in 100 calls are right. Always saying no "
            f"would get {round(always_no * 100)} in 100.",
        )

    left, right = st.columns(2, gap="medium")
    with left, chart_style():
        fig, ax = plt.subplots(figsize=(4.5, 4))
        matrix = [[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]]
        confusion_heatmap(
            matrix, labels=["<=50K", ">50K"], title=f"Threshold {threshold:.2f}", ax=ax
        )
        ax.grid(False)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            f"At this threshold the model finds {int(row['tp']):,} real high earners and misses "
            f"{int(row['fn']):,}. It wrongly flags {int(row['fp']):,} people and correctly "
            f"passes {int(row['tn']):,}."
        )
    with right, chart_style():
        table = threshold_table(y_test, proba)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        sweep_plot(table, marker=threshold, ax=ax)
        fix_black(ax)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Each line shows one score at every threshold, with its own colour and dash. "
            "The dotted line is your choice. Lower thresholds raise recall and lower precision."
        )
    st.caption(
        "These people were held out from training. If you pick the threshold by looking at "
        "them, they are no longer a fair test of that choice. In a real project, pick it on "
        "separate validation rows."
    )
look_for("threshold")

closing("threshold")
