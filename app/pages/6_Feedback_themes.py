"""Find themes in a pile of messages and see which ones grow, on example data or your own CSV."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from charts import chart_style
from guide import closing, controls, look_for, opening, results

from dskit import settings
from dskit.data import registry, synthetic
from dskit.nlp import themes

MAX_ROWS = 20_000
REAL = "VS Code issues (real)"
MADE_UP = "Example messages (made up)"
UPLOAD = "Upload my own CSV"


@st.cache_data
def real_issues(fast: bool) -> pd.DataFrame | None:
    """Return the downloaded VS Code issues, or None if they are not on this computer."""
    entry = registry.get("customer_feedback")
    if fast or not entry.is_cached():  # FAST mode and the tests use stand-in data only
        return None

    frame = pd.read_parquet(entry.raw_path)
    return frame if "date" in frame.columns else None  # the offline fallback has no dates


def read_upload(upload) -> pd.DataFrame | None:
    """Return the uploaded CSV, or None if it cannot be read.

    It tries UTF-8 first, then Latin-1, because Excel often saves CSVs as Latin-1.
    """
    for encoding in ("utf-8", "latin-1"):
        upload.seek(0)
        try:
            return pd.read_csv(upload, nrows=MAX_ROWS + 1, encoding=encoding)
        except UnicodeDecodeError:
            continue
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            return None
    return None


def theme_name(top_words: str, max_terms: int = 3) -> str:
    """Return a short theme name from its top words, with no word used twice."""
    picked: list[str] = []
    for term in top_words.split(", "):
        words = set(term.split())
        if len(words) > 1:  # a pair replaces the single words it contains
            picked = [kept for kept in picked if kept not in words]

        used_words = {word for kept in picked for word in kept.split()}
        if words & used_words:
            continue

        picked.append(term)
        if len(picked) == max_terms:
            break
    return " / ".join(picked)


opening("feedback")

issues = real_issues(settings.FAST)
with controls():
    choices = [REAL, MADE_UP, UPLOAD] if issues is not None else [MADE_UP, UPLOAD]
    source = st.radio(
        "Messages to use",
        choices,
        horizontal=True,
        help="The real example is a year of VS Code bug reports and feature requests. "
        "The made-up example is stand-in data: 1,500 customer messages over two years.",
    )
    if settings.FAST:
        st.caption("FAST mode skips the full dataset. Use the example messages for practice only.")
    elif issues is None:
        st.caption(
            "The real example, a year of VS Code issues, is not on this computer. Its text belongs "
            "to the people who wrote it, so the repo cannot include it. Get it with "
            "`uv run poe fetch --only customer_feedback`."
        )

    if source == REAL:
        messages = issues
        text_column, date_column = "text", "date"
        st.caption(
            f"{len(messages):,} issues people opened on VS Code, with usernames, links, code, and "
            "system details removed."
        )
    elif source == MADE_UP:
        messages = synthetic.make("customer_feedback", n=1500)
        text_column, date_column = "text", "date"
        st.caption(
            "These messages are stand-in data, with six planted themes. Two of them change over "
            "time. Use these numbers for practice only."
        )
    else:
        st.info(
            "When you run this app on your own computer with `uv run poe app`, your file stays on "
            "your computer. On a hosted app, the server receives your file. "
            "Remove personal details before uploading."
        )
        upload = st.file_uploader(
            "CSV file", type="csv", help="One row per message, with a column of text."
        )
        if upload is None:
            st.stop()
        messages = read_upload(upload)
        if messages is None:
            st.error(
                "This file could not be read. It may be empty or not a CSV. "
                "Check that it is a CSV with a header row, then upload it again."
            )
            st.stop()
        if len(messages) > MAX_ROWS:
            messages = messages.head(MAX_ROWS)
            st.warning(
                f"Your file has more than {MAX_ROWS:,} rows. Only the first {MAX_ROWS:,} are used."
            )
        text_options = [
            column for column in messages.columns if pd.api.types.is_string_dtype(messages[column])
        ]
        if not text_options:
            st.error(
                "This file has no text columns, so there are no messages to read. "
                "Add a column with the message text, then upload it again."
            )
            st.stop()
        # Messages are the longest text, so the column with the longest values comes first.
        mean_lengths = {
            column: messages[column].fillna("").astype(str).str.len().mean()
            for column in text_options
        }
        text_options.sort(key=lambda column: -mean_lengths[column])
        text_column = st.selectbox(
            "Text column", text_options, help="The column that holds the message text."
        )
        date_column = st.selectbox(
            "Date column (optional)",
            [None, *messages.columns],
            format_func=lambda column: "No dates" if column is None else column,
            help="If each message has a date, pick its column to see trends by month.",
        )

    left, right = st.columns(2, gap="medium")
    n_themes = left.slider(
        "Number of themes",
        min_value=3,
        max_value=12,
        value=6,
        help="The method always finds this many themes. Try a few values and keep the clearest.",
    )
    method = right.radio(
        "Method",
        ["nmf", "kmeans"],
        horizontal=True,
        format_func={"nmf": "Topic model (NMF)", "kmeans": "k-means"}.get,
        help="Two different ways to find themes. Themes both methods find are more trustworthy.",
    )

texts = messages[text_column].fillna("").astype(str)


@st.cache_data(show_spinner="Finding themes...", scope="session", max_entries=4)
def find_named_themes(texts: tuple[str, ...], n_themes: int, method: str):
    """Find themes and return the labels, the named theme table, and example messages."""
    found = themes.find_themes(list(texts), n_themes, method=method, min_df=2)
    table = themes.label_themes(found)
    table["name"] = table["top words"].map(theme_name)
    # Two themes can have the same top words. Keep both visible in the trend table.
    repeated = table["name"].duplicated(keep=False)
    for number in table.index[repeated]:
        table.at[number, "name"] += f" ({number})"
    return found.labels, table, themes.example_texts(list(texts), found)


try:
    labels, table, examples = find_named_themes(tuple(texts), n_themes, method)
except (ValueError, ZeroDivisionError):
    st.error(
        "There are too few messages or words to find this many themes. Check that the Text "
        "column holds the messages. If it does, try fewer themes or a file with more messages."
    )
    st.stop()

with results():
    themes_tab, examples_tab, trend_tab = st.tabs(
        [
            ":material/category: Themes",
            ":material/forum: Example messages",
            ":material/show_chart: Trend over time",
        ]
    )
    with themes_tab:
        st.dataframe(table, width="stretch")
        biggest = table["share %"].idxmax()
        st.caption(
            "Each row is a theme, named from its most telling words, each word used once. "
            "'share %' is the share of all messages. "
            f"The biggest theme, '{table.loc[biggest, 'name']}', holds "
            f"{table.loc[biggest, 'share %']:.0f}% of messages."
        )
    with examples_tab:
        examples["theme"] = examples["theme"].map(table["name"])
        st.dataframe(examples, hide_index=True, width="stretch")
        st.caption(
            "The three messages that fit each theme best. Read them to check each name makes sense."
        )
    with trend_tab:
        if not date_column:
            st.info("Pick a date column to see how each theme changes over time.")
        else:
            dates = pd.to_datetime(
                messages[date_column].astype("string"), errors="coerce", format="mixed", utc=True
            )
            has_date = dates.notna()
            usable = int((has_date & (labels > 0)).sum())
            st.caption(
                f"The trend covers {usable:,} of {len(messages):,} messages with both a theme "
                "and a readable date. Months use Coordinated Universal Time (UTC)."
            )
            shares = None
            if has_date.sum() >= 2:
                shares = themes.theme_trends(labels[has_date], dates[has_date], freq="M")

            if shares is None:
                st.warning("The trend needs at least two readable dates. Check the date column.")
            elif len(shares) < 2:  # a trend compares months, so it needs two of them
                st.info(
                    "The dated messages that have a theme cover fewer than two months, so "
                    "there is no trend to show."
                )
            else:
                shares.columns = shares.columns.map(table["name"])
                shares.index = shares.index.to_timestamp()
                with chart_style():
                    fig, ax = plt.subplots(figsize=(10, 4.5))
                    shares.plot(ax=ax)
                    ax.set_ylabel("share of messages (%)")
                    ax.set_xlabel("")
                    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
                    ax.set_title("Each theme's share of messages, by month")
                    st.pyplot(fig)
                    plt.close(fig)

                st.caption(
                    "Each line is one theme's share of the messages in each month. Each theme "
                    "has its own color and dash."
                )

                # Compare the first and last 3 months, or single months on a short history.
                window = 3 if len(shares) >= 6 else 1
                growth = themes.growth_table(shares, first=window, last=window)
                st.dataframe(growth, width="stretch")

                top_theme = growth.index[0]
                months = "month" if window == 1 else f"{window} months"
                change = growth.loc[top_theme, "change (points)"]
                if change > 0:
                    st.markdown(
                        f"**{top_theme}** grew the most, by {change:.1f} percentage points "
                        f"between the first and last {months}. Small changes can reflect chance."
                    )
                else:
                    st.markdown("No theme gained share at the precision shown.")

look_for("feedback")

closing("feedback")
