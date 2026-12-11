# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # What are people writing in about, and which topics are growing?
#
# A support team gets thousands of messages and nobody can read them all. The team
# still needs to know the main topics, and which ones are getting bigger. That tells it
# where to put people and what to fix first.
#
# This notebook finds those themes with classic methods that run in seconds on a laptop.
# It uses no large language model (LLM) and no neural network.
#
# The steps:
#
# 1. Turn each message into word counts, weighted so rare words count for more than
#    common ones. This is called TF-IDF (term frequency, inverse document frequency).
# 2. Try a few numbers of themes and look at the scores and words for each.
# 3. Find themes two ways and compare them. Topic modeling finds groups of words that
#    tend to appear together; here it uses NMF (non-negative matrix factorization).
#    k-means puts similar messages into a fixed number of groups.
# 4. Name each theme from its top words, and read real examples to check it.
# 5. Compare each theme's share of messages over time.
#
# **Data.** This notebook uses a year of issues people opened on VS Code, the code
# editor, from December 2025 to November 2026. Each one has the date it was opened. The
# reporter or the VS Code team marks it as a bug, a feature request, or neither
# ("other"). The download keeps the title, the text the person wrote, the date, and the
# labels. It drops @mentions, account names in pasted diagnostics, email addresses,
# links, IP and MAC addresses, folder paths, code, logs, and system details. The text
# belongs to the people who wrote it. So the full data is not committed. This notebook
# shows only short excerpts of up to 250 characters. Get the data with
# `uv run poe fetch --only customer_feedback`.
#
# The complaint database of the US Consumer Financial Protection Bureau (CFPB) would fit
# a support team better. But it no longer publishes the complaint text. GitHub's free
# search returns at most 100 issues per request. So the download takes the first 100
# issues from six windows in each month, about 500 a month. Most issues therefore come
# from the first day or two of each window. The monthly **counts** say nothing about
# volume. The monthly **shares** of each theme are what this notebook compares.
#
# FAST mode uses stand-in data instead: made-up customer messages with dates.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from dskit import settings
from dskit.data import load_dataset
from dskit.nlp import themes

pd.set_option("display.max_colwidth", 200)
N_THEMES = settings.pick(6, 8)

# %%
feedback = load_dataset("customer_feedback")
by_month = "date" in feedback.columns
when = pd.to_datetime(feedback["date"]) if by_month else feedback["period"]
print(f"{len(feedback):,} messages")
print(feedback["category"].value_counts().to_string())
if by_month:
    on_start_day = when.dt.day.isin([1, 2, 6, 7, 11, 12, 16, 17, 21, 22, 26, 27])
    print(f"Opened on the first or second day of a search window: {on_start_day.mean():.0%}")

# %% [markdown]
# ## Set aside reports a button wrote
#
# Some issues are filed by a "report" button inside the product. The button writes the
# text, so every such issue reads the same, such as "Sorry, your request failed". They
# show how often something broke, but they say nothing in the user's own words. Left in,
# each kind becomes a theme of its own and pushes real topics out.
#
# The phrases below were found by reading the example messages of a first run. Each
# one is a sentence the product writes, not a person. The button sometimes puts a
# backtick between "Error Message" and "Stack Trace", so that pattern allows any
# punctuation in between. The stand-in messages of FAST mode contain none of them.

# %%
FORM_PHRASES = [
    r"sorry, your request failed",
    r"chat took too long to get ready",
    r"copilot completion feedback",
    r"unhandled ?error",
    r"error message\W*stack trace",
]
lowered = feedback["text"].str.lower()
from_button = pd.Series(False, index=feedback.index)
for phrase in FORM_PHRASES:
    from_button |= lowered.str.contains(phrase, regex=True)
print(f"{from_button.sum():,} reports written by a button ({from_button.mean():.1%}) set aside")
if by_month and from_button.any():
    button_share = 100 * from_button.groupby(when.dt.to_period("M")).mean()
    print("Share of issues written by a button, by month (%):")
    print(button_share.round(1).to_string())
feedback = feedback[~from_button].reset_index(drop=True)
when = when[~from_button].reset_index(drop=True)
print(f"{len(feedback):,} messages written by people are left")

# %% [markdown]
# ## Set aside the team's own test items
#
# The VS Code team files issues while it tests new features. These say "Testing #" and
# the number of the test plan. They are not feedback from users. Their share swings a
# lot from month to month, so left in they would move the theme shares.

# %%
team_test = feedback["text"].str.contains(r"\bTesting #", regex=True)
print(f"{team_test.sum():,} team test items ({team_test.mean():.1%}) set aside")
if by_month and team_test.any():
    test_share = 100 * team_test.groupby(when.dt.to_period("M")).mean()
    print("Share of team test items, by month (%):")
    print(test_share.round(1).to_string())
feedback = feedback[~team_test].reset_index(drop=True)
when = when[~team_test].reset_index(drop=True)
print(f"{len(feedback):,} messages are analyzed")

# %% [markdown]
# ## How many themes?
#
# Every method here returns exactly the number of themes you ask for, even if the text
# has fewer real topics. So you choose the number. The table tries several values.
#
# The silhouette score says how much closer messages are to their own theme than to
# other themes. It runs from -1 to 1, and higher is better, but scores on text are
# usually low. Read the top words too: good themes have words that clearly belong
# together.

# %%
candidates = settings.pick((4, 6, 8), (4, 6, 8, 10, 12))
themes.choose_n_themes(feedback["text"], candidates=candidates, seed=settings.SEED)

# %% [markdown]
# The silhouette score rises a little with every extra theme (0.041 at 4, 0.085 at 12).
# Both are close to 0, so the themes overlap a lot, and the score does not point to one
# answer. At 8 themes the top words of each theme still belong together. The smallest
# theme holds 6.3% of issues. At 10 and 12, the extra themes split extension errors into
# smaller pieces. At 12 the smallest theme holds only 1.2%.
#
# This notebook uses 8. That is a judgment call. The number was chosen before the team
# test items were set aside, and kept. (FAST mode uses 6, because its stand-in messages
# have six planted themes.)

# %% [markdown]
# ## Themes from topic modeling (NMF)
#
# NMF treats each message as a mix of themes, and each theme as a mix of words. Each
# message is then given its strongest theme. The name is the theme's top three words.
# It is only a starting point: rename it after you read the examples.

# %%
nmf = themes.find_themes(feedback["text"], N_THEMES, method="nmf", seed=settings.SEED)
nmf_table = themes.label_themes(nmf)
nmf_table

# %% [markdown]
# Three real messages from each theme, the ones that fit it best. Read them before you
# trust a theme's name.

# %%
examples = themes.example_texts(feedback["text"], nmf, n=3, max_chars=250)
examples["theme"] = examples["theme"].map(nmf_table["name"])
examples

# %% [markdown]
# ## The same question with k-means
#
# k-means first squeezes the word counts down to 100 columns. That step, TruncatedSVD
# (truncated singular value decomposition), keeps the main patterns and drops the rest.
# Then k-means puts each message in the group with the nearest center.
#
# If both methods find a theme, you can trust it more. But check below that their
# agreement beats the noise baseline. A baseline is the score you get with no real
# signal, so a real result has to beat it.

# %%
kmeans = themes.find_themes(feedback["text"], N_THEMES, method="kmeans", seed=settings.SEED)
kmeans_table = themes.label_themes(kmeans)
kmeans_table

# %%
agreement = adjusted_rand_score(nmf.labels, kmeans.labels)
print(f"Agreement between the two methods (adjusted Rand index, 1 = identical): {agreement:.2f}")
overlap = pd.crosstab(
    nmf.labels.map(nmf_table["name"]).rename("NMF theme"),
    kmeans.labels.map(kmeans_table["name"]).rename("k-means theme"),
)
overlap

# %% [markdown]
# Each row is an NMF theme and each column a k-means theme. A row with one large number
# means k-means found the same theme.
#
# ## Are the themes stable?
#
# Two checks, one row per NMF theme:
#
# * **k-means match**: the share of the theme's messages that land in one k-means theme.
# * **half-sample match**: split the messages at random into two halves. Find themes in
#   each half on its own. For each half, take the share of the theme's messages that
#   land in one of the new themes. This is repeated for two random splits, so four
#   halves, and the table shows the average.
#
# A theme with a high share in both checks is solid. A low share means the theme depends
# on the method or on which messages happen to be in the data.
#
# High shares alone prove little. Any text gives some stable groups, even nonsense. So
# the same checks also run on a noise version of the data. It shuffles all words across
# messages and keeps each message's length. The noise rows show the lowest, average, and
# highest theme. A real theme should beat the highest noise theme.


# %%
def best_match_share(labels_a, labels_b):
    """For each theme in ``labels_a``: share of its messages in one theme of ``labels_b``."""
    table = pd.crosstab(labels_a, labels_b)
    return 100 * table.max(axis=1) / table.sum(axis=1)


def stability_checks(texts, nmf_fit, kmeans_fit):
    """Per-theme match shares and overall adjusted Rand indexes for one set of texts."""
    half_shares, half_ari = [], []
    for split in range(settings.pick(1, 2)):
        rng = np.random.default_rng(settings.SEED + split)
        in_first = rng.permutation(len(texts)) < len(texts) // 2

        for half in (in_first, ~in_first):
            half_texts = texts[half].reset_index(drop=True)
            refit = themes.find_themes(half_texts, N_THEMES, method="nmf", seed=settings.SEED)
            full_labels = nmf_fit.labels[half].reset_index(drop=True)
            half_shares.append(best_match_share(full_labels, refit.labels))
            half_ari.append(adjusted_rand_score(full_labels, refit.labels))

    shares = pd.DataFrame({
        "k-means match %": best_match_share(nmf_fit.labels, kmeans_fit.labels),
        "half-sample match %": pd.concat(half_shares, axis=1).mean(axis=1),
    }).drop(index=0, errors="ignore")  # fmt: skip
    ari = {
        "k-means vs NMF": adjusted_rand_score(nmf_fit.labels, kmeans_fit.labels),
        "half-sample, lowest": min(half_ari),
        "half-sample, highest": max(half_ari),
    }
    return shares, ari


# Noise: the same words, shuffled across messages, each message keeping its length.
word_lists = [text.split() for text in feedback["text"]]
all_words = np.array([word for words in word_lists for word in words])
np.random.default_rng(settings.SEED).shuffle(all_words)
message_ends = np.cumsum([len(words) for words in word_lists])[:-1]
noise_texts = pd.Series([" ".join(words) for words in np.split(all_words, message_ends)])
noise_nmf = themes.find_themes(noise_texts, N_THEMES, method="nmf", seed=settings.SEED)
noise_kmeans = themes.find_themes(noise_texts, N_THEMES, method="kmeans", seed=settings.SEED)

real_shares, real_ari = stability_checks(feedback["text"], nmf, kmeans)
noise_shares, noise_ari = stability_checks(noise_texts, noise_nmf, noise_kmeans)
noise_rows = pd.DataFrame({
    "noise: lowest theme": noise_shares.min(),
    "noise: average theme": noise_shares.mean(),
    "noise: highest theme": noise_shares.max(),
}).T  # fmt: skip
stability = pd.concat([real_shares.rename(index=nmf_table["name"]), noise_rows]).round(0)
stability["half-sample gap over highest noise"] = (
    stability["half-sample match %"] - stability.loc["noise: highest theme", "half-sample match %"]
)
stability

# %% [markdown]
# The adjusted Rand index (ARI) sums up all themes at once: 1 means identical groups, 0
# means chance. Compare the real row with the noise row.

# %%
pd.DataFrame({"real issues": real_ari, "shuffled words (noise)": noise_ari}).T.round(2)

# %% [markdown]
# ## Is a theme really one kind of issue?
#
# A theme can look like a topic but really be one kind of message. This table shows, for
# each NMF theme, how its issues split into bug reports, feature requests, and others.
# A theme that is mostly feature requests is a wish list, not a list of problems.

# %%
by_group = pd.crosstab(
    nmf.labels.map(nmf_table["name"]).rename("theme"), feedback["category"], normalize="index"
)
(100 * by_group).round(0)

# %% [markdown]
# Labels need time. An issue opened last week may not be sorted yet. So the share left
# as "other" depends on how old the issue is. The next table shows this by month.

# %%
if by_month:
    label_mix = 100 * pd.crosstab(when.dt.to_period("M"), feedback["category"], normalize="index")
    display_labels = label_mix.round(0)
else:
    display_labels = 100 * pd.crosstab(when, feedback["category"], normalize="index").round(2)
display_labels

# %% [markdown]
# Themes that are common in later months will have more "other" labels for that reason
# alone. A fairer check compares each theme with the label mix of its own months. The
# "expected" column is the bug share the theme would have if it matched the overall mix
# in the months its messages come from.

# %%
period = when.dt.to_period("M") if by_month else when
monthly_bug = (feedback["category"] == "bug").groupby(period).mean()
theme_names = nmf.labels.map(nmf_table["name"])
bug_check = pd.DataFrame({
    "bug %": 100 * (feedback["category"] == "bug").groupby(theme_names).mean(),
    "expected bug % from its months": 100 * period.map(monthly_bug).groupby(theme_names).mean(),
}).round(0)  # fmt: skip
bug_check["difference"] = bug_check["bug %"] - bug_check["expected bug % from its months"]
bug_check.sort_values("difference")

# %% [markdown]
# ## Which themes are growing?

# %%
shares = themes.theme_trends(nmf.labels, when, freq="M")
shares.columns = shares.columns.map(nmf_table["name"])
fig, ax = plt.subplots(figsize=(11, 4.5))
if by_month:
    shares.plot(ax=ax, marker="o", ms=3)
    ax.set_xlabel("month")
else:
    shares.T.plot.barh(ax=ax)
    ax.set_xlabel("share of messages (%)")
ax.set_ylabel("share of messages (%)" if by_month else "")
ax.set_title("Share of messages in each theme", fontweight="bold")
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5))
plt.tight_layout()
plt.show()

# %%
shares.round(1)

# %%
# With fewer than six months, three-month windows would overlap, so compare single months.
window = 3 if by_month and len(shares) >= 6 else 1
growth = themes.growth_table(shares, first=window, last=window)
if by_month:
    # The last month can hold a one-off jump. Show the change without it too.
    without_last = themes.growth_table(shares.iloc[:-1], first=window, last=window)
    growth["change without last month (points)"] = without_last["change (points)"]
growth

# %% [markdown]
# ### Growth in an existing topic, or a new feature?
#
# A theme can grow as more people write about an existing topic. Or the product may
# have launched something new. The table counts messages that name the two new
# features directly, by month. It also counts "issue details", a heading that VS Code's
# built-in issue form adds. That shows when the form text changed.

# %%
new_features = ["agents window", "agent host", "issue details"]
lowered = feedback["text"].str.lower()
mentions = (
    pd.DataFrame({name: 100 * lowered.str.contains(name, regex=False) for name in new_features})
    .groupby(period)
    .mean()
)
mentions.round(1).T

# %% [markdown]
# Inside each theme, the next table splits the share of all issues in two. One part
# names a new feature ("agents window" or "agent host"). The other part does not. If a
# theme's growth sits only in the first part, it is linked with the new features.

# %%
names_feature = lowered.str.contains("agents window|agent host", regex=True)
periods = list(shares.index)
breakdown = {}
for label, window_periods in [("first", periods[:window]), ("last", periods[-window:])]:
    in_window = period.isin(window_periods) & (nmf.labels > 0)
    feature_split = pd.crosstab(theme_names[in_window], names_feature[in_window])
    feature_split = 100 * (feature_split / in_window.sum()).reindex(
        columns=[True, False], fill_value=0.0
    )
    breakdown[f"{label} {window}: names a feature %"] = feature_split[True]
    breakdown[f"{label} {window}: does not %"] = feature_split[False]
pd.DataFrame(breakdown).round(1)

# %% [markdown]
# The change is in percentage points: a theme that goes from 10% to 15% of messages has
# grown by 5 points. Small changes of 1 or 2 points can be noise, especially with few
# messages per period.

# %% [markdown]
# ## Findings
#
# These come from 5,994 VS Code issues opened from December 2025 to November 2026. After
# setting aside button reports and team test items, 5,127 are analyzed.
#
# * **Reports written by a button are not user feedback.** 468 issues (7.8%) were
#   written by a report button. Their share peaked at 19.5% in February 2026 and fell to
#   0.8% in November, so left in they would move theme shares over time.
# * **The team's own test items are not user feedback either.** Another 399 issues (7.2%
#   of the rest) are test items the VS Code team files. Their share swings from 0% to
#   17.3% by month, so left in they would move every theme's share.
# * **Seven of the eight themes are topics, and one is form text.** The topics are files
#   and editors, Copilot chat, the agent host, the terminal, language models, chat
#   sessions and the agents window, and extension errors. The eighth, "code / issue /
#   studio", is the text of VS Code's built-in issue form, so leave it out when you rank
#   themes. The agent host theme covers agents, tools, and MCP servers (add-ons that
#   give an agent extra tools).
# * **Files and editors is the largest theme.** It holds 25.1% of the 5,127 issues. It
#   is broad: its top words (file, editor, open, changes, markdown, tab) cover many
#   kinds of issue.
# * **On shuffled words, the two methods agree as well as on real issues.** The adjusted
#   Rand index between k-means and NMF is 0.33 on both, where 0 is chance and 1 is
#   identical groups. So agreement between the methods is weak, and it is no evidence
#   that the themes are real.
# * **Half-sample agreement is only a little higher on real issues than on noise.** The
#   adjusted Rand index between halves is 0.64 to 0.80 on real issues and 0.39 to 0.75
#   on shuffled words. The ranges overlap, so this check alone does not show that the
#   themes are real.
# * **Only three themes keep more of their messages than the best noise theme.** On
#   random halves, the best noise theme keeps 90% of its messages. The terminal (95%),
#   language models (93%), and files and editors (93%) beat it. Extension errors keep
#   only 51%, below the worst noise theme (63%), so trust a theme for its words and
#   examples, not for these checks.
# * **The two agent themes grew.** The agent host theme went from 11.3% of issues in the
#   first three months to 20.1% in the last three. Chat sessions and the agents window
#   went from 7.2% to 15.5%. Without November, the two themes still grew by 8.6 and 8.1
#   points.
# * **That growth is linked with issues that name the new features.** The words "agents
#   window" and "agent host" appear in 0.0% of issues through March, and in 16.6% and
#   16.1% in November. Agent host issues that name neither feature went from 11.3% to
#   8.6% of all issues, and chat session issues from 7.2% to 7.0%. So the growth sits in
#   issues about the two new agent features.
# * **The issue-form theme jumped in November and did not trend up.** Its share was 6.6%
#   to 11.8% from December to October and 23.0% in November. Its heading "issue details"
#   went from 0.7% of issues in October to 19.0% in November, which points to a change
#   in the form, not in what users write. With November its change is 4.6 points, and
#   without it -0.2 points.
# * **Older topics lost share.** Copilot chat fell from 20.7% to 12.7%, extension errors
#   from 10.0% to 5.8%, and the terminal from 8.2% to 3.6%. Shares add up to 100%, so
#   growing themes push the others down even if their own volume does not change.
# * **Labels shift with issue age.** The share marked bug falls from 63% in December to
#   19% in November, and the share marked "other" rises from 27% to 77%. Recent issues
#   are mostly not sorted yet. Compared with the label mix of its own months, every
#   theme is within 6 points of the expected bug share.
#
# **What this means for a decision:** in the last three months, the two agent themes
# hold 20.1% and 15.5% of issues in this sample. The themes are not much more stable
# than noise, so read the examples and the issue tracker before acting on that. The
# download takes about 500 issues a month, mostly from six days in each month. So these
# are shares, not volumes, and they say nothing about whether total feedback rose.
#
# **Reuse:** `dskit.nlp.themes`: `find_themes`, `label_themes`, `example_texts`,
# `choose_n_themes`, `theme_trends`, `growth_table`. Template:
# `templates/08-nlp/feedback_themes.py`.
