"""Choose columns and a number of groups, then see the groups k-means finds."""

import matplotlib.pyplot as plt
import streamlit as st
from charts import chart_style, cluster_scatter, ink
from common import data_source, dataset
from guide import closing, controls, data_note, look_for, opening, results

from dskit.cluster.segmentation import (
    cluster_profile,
    elbow_data,
    elbow_plot,
    kmeans_clusters,
    scale_frame,
)

opening("segmentation")

employees = dataset("employee_attrition")
# Skip columns with one value for everyone (they cannot be scaled) and the ID column.
numeric = [
    c
    for c in employees.select_dtypes("number")
    if employees[c].nunique() > 1 and c != "EmployeeNumber"
]
default = [
    c for c in ["Age", "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany"] if c in numeric
]

with controls():
    left, right = st.columns([2, 1], gap="medium")
    features = left.multiselect(
        "Features",
        options=numeric,
        default=default or numeric[:4],
        help="The columns used to judge how alike two employees are.",
    )
    k = right.slider(
        "Number of clusters (k)",
        min_value=2,
        max_value=8,
        value=4,
        help="How many groups the computer should look for.",
    )
    data_note(data_source("employee_attrition"))

if len(features) < 2:
    st.warning("Pick at least two features. One column cannot show how groups differ.")
    st.stop()

# Put every column on the same scale, so large numbers like income do not decide alone.
scaled = scale_frame(employees, features)
labels = kmeans_clusters(scaled, k)

with results():
    left, right = st.columns(2, gap="medium")
    with left, chart_style():
        fig, ax = plt.subplots(figsize=(5.5, 4))
        elbow_plot(elbow_data(scaled, range(1, 9)), ax=ax)
        ax.axvline(k, color=ink(), linestyle="--", linewidth=1)
        ax.set_title("How tightly the groups fit, for each number of groups")
        ax.set_ylabel("spread inside the groups")
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Lower means the groups fit the employees more tightly. Where the line stops "
            "falling fast, more groups add little. The dashed line is your choice."
        )
    with right, chart_style():
        fig, ax = plt.subplots(figsize=(5.5, 4))
        cluster_scatter(scaled, labels, ax=ax)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Each dot is one employee, placed by the two strongest patterns in your columns. "
            "Each group has its own color and marker, and its number sits at its center. "
            "Clear gaps between groups mean clear groups."
        )

    st.markdown("**Cluster profiles (averages of the original values)**")
    profile = cluster_profile(employees[features], labels)
    st.dataframe(profile.round(1), width="stretch")
    largest = profile.drop(index="overall")["size"].max()
    st.caption(
        "Each row is a group: how many employees it has and their average for each column. "
        f"The last row is everyone, for comparison. The largest group holds {int(largest):,} "
        f"of {len(employees):,} employees."
    )
look_for("segmentation")

closing("segmentation")
