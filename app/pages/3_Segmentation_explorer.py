"""Choose columns and a number of groups, then see the groups k-means finds."""

import matplotlib.pyplot as plt
import streamlit as st
from charts import chart_style, cluster_scatter, text_color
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
numeric_columns = [
    column
    for column in employees.select_dtypes("number")
    if employees[column].nunique() > 1 and column != "EmployeeNumber"
]
default_features = [
    column
    for column in ["Age", "MonthlyIncome", "TotalWorkingYears", "YearsAtCompany"]
    if column in numeric_columns
]

with controls():
    features_column, clusters_column = st.columns([2, 1], gap="medium")
    features = features_column.multiselect(
        "Features",
        options=numeric_columns,
        default=default_features or numeric_columns[:4],
        help="The columns used to judge how alike two employees are.",
    )
    k = clusters_column.slider(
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
    elbow_column, scatter_column = st.columns(2, gap="medium")
    with elbow_column, chart_style():
        fig, ax = plt.subplots(figsize=(5.5, 4))
        elbow_plot(elbow_data(scaled, range(1, 9)), ax=ax)
        ax.axvline(k, color=text_color(), linestyle="--", linewidth=1)
        ax.set_title("How tightly the groups fit, for each number of groups")
        ax.set_ylabel("spread inside the groups")
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Lower means the groups fit the employees more tightly. Where the line stops "
            "falling fast, more groups add little. The dashed line is your choice."
        )
    with scatter_column, chart_style():
        fig, ax = plt.subplots(figsize=(5.5, 4))
        cluster_scatter(scaled, labels, ax=ax)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Each dot is one employee, placed by the two strongest patterns in your columns. "
            "Each group has its own color and marker, and its number sits at its center. "
            "This view can hide differences. Check whether the groups persist on another sample."
        )

    st.markdown("**Cluster profiles (averages of the original values)**")
    profile = cluster_profile(employees[features], labels)
    st.dataframe(profile.round(1), width="stretch")
    largest_size = profile.drop(index="overall")["size"].max()
    st.caption(
        "Each row is a group: how many employees it has and their average for each column. "
        f"The last row is everyone, for comparison. The largest group holds {int(largest_size):,} "
        f"of {len(employees):,} employees."
    )

look_for("segmentation")

closing("segmentation")
