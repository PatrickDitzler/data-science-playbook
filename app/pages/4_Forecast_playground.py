"""Compare simple forecasts, and naive ones, on the last stretch of a real series."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from charts import LINE_STYLES, MARKERS, chart_style, colors, palette, text_color
from common import data_source, dataset
from guide import closing, controls, data_note, look_for, opening, results

from dskit.timeseries.errors import accuracy_table
from dskit.timeseries.smoothing import exponential_smoothing, moving_average
from dskit.timeseries.trend import fit_trend

opening("forecast")

with controls():
    series_choice = st.radio(
        "Series",
        ["Airline passengers (monthly)", "Airline passengers (yearly totals)"],
        horizontal=True,
        help="Monthly passengers repeat a pattern every year. Yearly totals have no such pattern.",
    )
    alpha_column, window_column = st.columns(2, gap="medium")
    alpha = alpha_column.slider(
        "Smoothing alpha",
        min_value=0.05,
        max_value=0.95,
        value=0.3,
        step=0.05,
        help="High values follow the latest values closely. Low values smooth more.",
    )
    window = window_column.slider(
        "Moving-average window",
        min_value=2,
        max_value=12,
        value=3,
        help="How many of the latest values the moving average uses.",
    )

    passengers = dataset("air_passengers")
    series = pd.Series(
        passengers["passengers"].to_numpy(), index=pd.DatetimeIndex(passengers["month"])
    )
    if series_choice.endswith("(monthly)"):
        period, holdout, trend_kind = 12, 24, "seasonal"
    else:
        series = series.groupby(series.index.year).sum()
        period, holdout, trend_kind = None, 3, "linear"

    # These periods become validation data if a reader uses the sliders to choose a method.
    train, test = series.iloc[:-holdout], series.iloc[-holdout:]

    # A window longer than the training values has nothing to average, so it is cut.
    if window > len(train):
        window_column.caption(
            f"This series has only {len(train)} values to learn from, so the window is "
            f"{len(train)}, not {window}."
        )
        window = len(train)
    data_note(data_source("air_passengers"))

# The last smoothed value is the forecast for every later period.
last_average = moving_average(train, window).iloc[-1]
last_smoothed = exponential_smoothing(train, alpha).iloc[-1]
trend = fit_trend(train, trend_kind, period=period)

forecasts = {
    f"Moving average ({window})": pd.Series(last_average, index=test.index),
    f"Exponential smoothing (alpha {alpha:.2f})": pd.Series(last_smoothed, index=test.index),
    f"{trend_kind.capitalize()} trend": pd.Series(
        trend.forecast(holdout).to_numpy(), index=test.index
    ),
    # Naive forecasts: any method worth using should beat these.
    "Last value": pd.Series(train.iloc[-1], index=test.index),
}
if period:
    # Repeat the last full year of training values across the held-back stretch.
    same_month = [train.iloc[-period + i % period] for i in range(holdout)]
    forecasts["Same month last year"] = pd.Series(same_month, index=test.index)

with results():
    with chart_style():
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.plot(series.index, series.to_numpy(), color=text_color(), linewidth=2.5, label="actual")
        for i, (name, values) in enumerate(forecasts.items()):
            ax.plot(
                values.index,
                values.to_numpy(),
                color=palette()[i],
                linestyle=LINE_STYLES[i + 1],
                marker=MARKERS[i],
                markersize=4,
                label=name,
            )
        ax.axvspan(test.index[0], test.index[-1], color=colors()["borderColor"], alpha=0.35)
        ax.legend()
        ax.set_title("Held-out forecasts")
        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        "The solid line is what really happened. Each forecast has its own color, dash, and "
        "marker. The shaded part is the stretch the methods never saw."
    )

    st.markdown("**How far off each forecast was**")
    scores = accuracy_table(test, forecasts).drop(columns="MSE")
    st.dataframe(scores.round(2), width="stretch")
    best = scores["MAE"].idxmin()
    st.caption(
        "MAE is the average size of a miss, in thousands of passengers. RMSE gives large "
        "misses more weight. MAPE averages the percentage misses. Lower is better."
    )
    st.markdown(
        f"In plain words: **{best}** had the lowest MAE here. It missed by about "
        f"{scores.loc[best, 'MAE'] * 1_000:,.0f} passengers on average over the last "
        f"{holdout} values."
    )
    st.caption(
        "The naive rows repeat a past value. A method that cannot beat them is not "
        "worth using. If you tune the sliders until a method wins here, this stretch is no "
        "longer a fair test of it."
    )

look_for("forecast")

closing("forecast")
