# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Feedback themes template
#
# What are people writing to you about, and which topics are growing? Reading thousands
# of messages by hand is slow. This [template](../../docs/glossary.md#data-and-set-up)
# is a notebook you copy and point at your own data. It finds the main themes in
# messages such as customer feedback or support requests. Then it charts how they
# change over time. It uses classic methods only, with no language model, so it runs in
# seconds on a laptop.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run top to bottom. Set `DATA`, `TEXT_COLUMN`, and `DATE_COLUMN` first.
# The demo uses a year of VS Code bug reports and feature requests
# (`uv run poe fetch --only customer_feedback`). Until you download them, it uses
# [stand-in data](../../docs/glossary.md#data-and-set-up): made-up messages whose themes
# mean nothing.
#
# The steps:
# 1. Set aside messages no customer wrote, such as text a report button fills in, or
#    your own team's test items. Left in, each kind becomes a theme of its own.
# 2. Try a few numbers of themes and compare their scores and top words. The themes come
#    from a [topic model](../../docs/glossary.md#patterns-time-and-text), which finds
#    themes without labels.
# 3. Find the themes and name each one from its top words.
# 4. Read three real messages per theme to check the names.
# 5. Chart each theme's share of messages over time, and list the biggest changes.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/08-nlp/feedback-themes/`.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "customer_feedback",
    # The column that holds the message text.
    "TEXT_COLUMN": "text",
    # The column that says when each message came in, or None to skip trends.
    # Dates give a monthly chart. Labels such as "earlier" and "later" are compared as
    # they are.
    "DATE_COLUMN": "date",
    # Messages to set aside before finding themes, as patterns (regular expressions,
    # case ignored). These fit the demo only: report-button text and the VS Code team's
    # test items. For your own data, set this to [] first, which keeps every message.
    # Then read the example messages of a first run to find your own patterns.
    "SET_ASIDE": [
        r"sorry, your request failed",
        r"chat took too long to get ready",
        r"copilot completion feedback",
        r"unhandled ?error",
        r"error message\W*stack trace",
        r"\btesting #",
    ],
    # How many themes to find. Read the table under "Choose the number of themes",
    # then set this.
    "N_THEMES": 6,
    # How to find themes. Try both and keep the one whose themes read better.
    # - "nmf" (non-negative matrix factorization): each message is a mix of themes.
    #   Each theme is a set of words that often appear together.
    # - "kmeans": each message goes into exactly one group of similar messages.
    "METHOD": "nmf",
}

# %%
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display

from dskit import settings
from dskit.data import load_table
from dskit.nlp import themes

pd.set_option("display.max_colwidth", 200)
df = load_table(CONFIG["DATA"]).dropna(subset=[CONFIG["TEXT_COLUMN"]]).reset_index(drop=True)
texts = df[CONFIG["TEXT_COLUMN"]].astype(str)
print(f"{len(df):,} messages")

kept = pd.Series(True, index=df.index)
for pattern in CONFIG["SET_ASIDE"]:
    matches = texts.str.contains(pattern, case=False, regex=True)
    print(f"{matches.sum():,} set aside for {pattern!r}")
    kept &= ~matches
df = df[kept].reset_index(drop=True)
texts = texts[kept].reset_index(drop=True)
print(f"{len(df):,} messages are analyzed")

# %% [markdown]
# ## Choose the number of themes
#
# The [silhouette score](../../docs/glossary.md#patterns-time-and-text) (from -1 to 1)
# says how much closer messages sit to their own theme than to others. Higher is better,
# but on text it is usually low. Pick a number where the top words of each theme clearly
# belong together. This is a judgment call.

# %%
themes.choose_n_themes(texts, candidates=(4, 6, 8, 10), method=CONFIG["METHOD"])

# %% [markdown]
# ## The themes

# %%
found = themes.find_themes(texts, CONFIG["N_THEMES"], method=CONFIG["METHOD"], seed=settings.SEED)
theme_table = themes.label_themes(found)
theme_table

# %% [markdown]
# These are real people's words. Keep them out of anything you publish.

# %%
examples = themes.example_texts(texts, found, n=3, max_chars=250)
examples["theme"] = examples["theme"].map(theme_table["name"])
examples

# %% [markdown]
# ## Trends
#
# Each theme's share of messages per month, or per period. The table lists the change
# from the start to the end, in percentage points. With dates, the start and end are the
# first and last three months, or the first and last month when there are fewer than
# six. A share going from 10% to 15% is a rise of 5 points. Messages whose date cannot
# be read are left out of the trend, and the cell prints how many.
#
# Read a change with care. Shares add up to 100%, so one growing theme pushes the others
# down. A jump can come from a product launch or a changed form, not from what people
# write. And every method returns the number of themes you ask for, even from noise. The
# worked example shows how to test that a theme is stable and beats shuffled words.

# %%
date_column = CONFIG["DATE_COLUMN"]
if date_column and date_column not in df.columns:
    print(f"There is no column called {date_column!r}, so there is no trend to show.")
elif date_column:
    dates = pd.to_datetime(df[date_column], errors="coerce", format="mixed")
    readable = dates.notna()
    # A few unreadable cells must not turn every date into a label of its own.
    has_dates = readable.mean() > 0.8
    if has_dates:
        if not readable.all():
            print(f"{(~readable).sum():,} messages have a date that cannot be read. "
                  "They are left out of the trend.")  # fmt: skip
        shares = themes.theme_trends(found.labels[readable], dates[readable], freq="M")
    else:
        shares = themes.theme_trends(found.labels, df[date_column], freq="M")
    shares.columns = shares.columns.map(theme_table["name"])
    if has_dates:
        ax = shares.plot(figsize=(11, 4.5), marker="o", ms=3)
        ax.set_ylabel("share of messages (%)")
    else:
        ax = shares.T.plot.barh(figsize=(11, 4.5))
        ax.set_xlabel("share of messages (%)")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    plt.show()

    # Compare the first and last three months, or the first and last label. With fewer
    # than six months, three-month windows would overlap, so compare single months.
    window = 3 if has_dates and len(shares) >= 6 else 1
    display(themes.growth_table(shares, first=window, last=window))
else:
    print("No DATE_COLUMN set, so there is no trend to show.")
