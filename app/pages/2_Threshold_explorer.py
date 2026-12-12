"""Move a classifier's decision threshold and watch precision and recall pull against each other."""

import matplotlib.pyplot as plt
import streamlit as st
from charts import chart_style, recolor_black
from common import data_source, income_model, income_test
from guide import closing, controls, data_note, look_for, opening, results, tile

from dskit.eda.plots import confusion_heatmap
from dskit.tabular.thresholds import sweep_plot

opening("threshold")

trained = income_model()
sweep = trained["validation"]
always_no = trained["always_no"]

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

metrics = sweep.set_index("threshold").loc[round(threshold, 2)]
total = int(metrics[["tp", "fp", "tn", "fn"]].sum())

with results(f"Validation on {total:,} records"):
    st.caption(
        "These rows help you choose a threshold. Once you use them to choose, they are "
        "no longer a fair test of that choice."
    )
    precision_column, recall_column, f1_column, accuracy_column = st.columns(4)
    with precision_column:
        tile(
            "Precision",
            f"{metrics['precision']:.2f}" if metrics["tp"] + metrics["fp"] else "No flags",
            f"Of the people flagged, about {round(metrics['precision'] * 100)} in 100 really earn "
            "over 50K."
            if metrics["tp"] + metrics["fp"]
            else "No one was flagged, so precision is undefined.",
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
        fig, ax = plt.subplots(figsize=(5.5, 4))
        sweep_plot(sweep, marker=threshold, ax=ax)
        recolor_black(ax)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Each line shows one score at every threshold, with its own color and dash. "
            "The dotted line is your choice. Lowering it can add both hits and false alarms."
        )
    st.download_button(
        "Download validation scores",
        sweep.to_csv(index=False),
        "threshold-validation.csv",
        mime="text/csv",
        icon=":material/download:",
    )

look_for("threshold")

with results("Final check"):
    st.markdown(
        f"The test set contains **{len(trained['y_test']):,} records** set aside at the start. "
        "Choose once. Moving the slider afterward only changes the validation results."
    )
    if "income_result" not in st.session_state and st.button(
        f"Test threshold {threshold:.2f}", type="primary"
    ):
        st.session_state.income_result = income_test(trained, threshold)
    if "income_result" in st.session_state:
        table = st.session_state.income_result
        st.dataframe(table.style.format({"Accuracy": "{:.1%}"}), width="stretch")
        row = table.iloc[1]
        st.caption(
            f"Compared with always saying no, the chosen rule finds {int(row['Found']):,} "
            f"more high earners and raises {int(row['False alarms']):,} more false alarms. "
            "A new session reuses the same records, so it cannot give you a fresh test."
        )

closing("threshold")
