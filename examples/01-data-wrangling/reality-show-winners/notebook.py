# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # What do reality-competition winners have in common?
#
# **This notebook asks whether there is a "type" of person who wins *Survivor*.**
# The data lets you check whether winners really differ from the players they beat, or
# whether the gaps are small enough to be luck.
#
# This data covers forty-one seasons of the US edition of *Survivor*. It is one Excel
# workbook with many sheets. One sheet lists contestants per season. Another holds
# their personal details. Others hold every vote at tribal council, the final jury
# votes, and more.
#
# You combine those sheets to compare winners with everyone else on three things:
#
# * age
# * personality type, split into its four letters
# * how they won: a unanimous jury, or the rarer "perfect game", where the winner never
#   got a vote at tribal council
#
# Along the way you see two ways to store a text category for analysis: as a pandas
# category, and as one 0/1 column per letter.
#
# **Data:** tables from the open-source `survivoR` R package (MIT license), exported
# to Excel. The workbook is not copied into this repo. FAST mode uses made-up stand-in
# data with five of the sheets.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

from dskit import settings
from dskit.data import load_dataset
from dskit.wrangle.merging import normalize_names, split_and_encode_letters

# %% [markdown]
# ## Load every sheet
#
# `load_dataset` returns one table per sheet, looked up by sheet name. `normalize_names`
# tidies the sheet and column names of *all* sheets: lower case, with underscores for spaces.
# Then you can refer to every table the same way.

# %%
workbook = load_dataset("survivor")
if settings.FAST:
    print("FAST mode: stand-in data, so no conclusion below applies to it")

survivor = normalize_names(workbook)

pd.DataFrame(
    {name: {"rows": len(sheet), "columns": len(sheet.columns)} for name, sheet in survivor.items()}
).T

# %%
castaway_details = survivor["castaway_details"]
castaways = survivor["castaways"]
jury_votes = survivor["jury_votes"]
vote_history = survivor["vote_history"]
season_summary = survivor["season_summary"]

castaways[["season", "castaway_id", "age", "personality_type", "day", "order", "result"]].head()

# %% [markdown]
# ## The winners
#
# Each season has one row with the result "Sole Survivor". That is the winner.

# %%
winners = castaways[castaways["result"] == "Sole Survivor"]
print(f"seasons: {castaways['season'].nunique()}, winners: {len(winners)}")
wins_per_person = winners["castaway_id"].value_counts()
print(f"people who won more than once: {(wins_per_person > 1).sum()}")

# %%
players = castaways.drop_duplicates(subset=["season", "castaway_id"])
print(f"mean age of all contestants: {round(players['age'].mean())}")
print(f"mean age of winners:         {round(winners['age'].mean())}")

# %% [markdown]
# ### Extroverts and introverts
#
# Myers-Briggs is a four-letter personality type. Its first letter is E (extrovert) or
# I (introvert). You work out the share of each, first for all contestants, then for
# the winners.


# %%
def extrovert_share(frame):
    unique_castaways = frame.drop_duplicates(subset="castaway_id").dropna(
        subset=["personality_type"]
    )
    total_players = unique_castaways["castaway_id"].count()
    first_letter = unique_castaways["personality_type"].str.lower().str[0]
    total_extroverts = (first_letter == "e").sum()
    total_introverts = (first_letter == "i").sum()
    return {
        "players": total_players,
        "extrovert_%": round((total_extroverts / total_players) * 100, 2),
        "introvert_%": round((total_introverts / total_players) * 100, 2),
    }


pd.DataFrame(
    {
        "all contestants": extrovert_share(castaway_details),
        "winners": extrovert_share(winners),
    }
).T

# %% [markdown]
# ## Two ways to store the personality type
#
# 1. **As a pandas category.** pandas keeps the sixteen labels once and stores a small
#    code per row. A model that needs numbers can one-hot encode it later, which gives
#    each label its own 0/1 column. Do not feed the codes in directly: they suggest an
#    order that does not exist.
# 2. **As one 0/1 column per letter** (E/I, N/S, F/T, P/J). Each column means something
#    on its own, so shares and comparisons are one line each. People with no recorded
#    type are left out here, so they cannot skew the shares.

# %%
types = castaway_details["personality_type"].astype("category")
print(f"{len(types.cat.categories)} types, {types.isna().sum()} people with no type")
types.value_counts().head()

# %%
letters = ["extrovert", "intuitive", "feeling", "perceiving"]
known = castaway_details.dropna(subset=["personality_type"])[
    ["castaway_id", "personality_type"]
].copy()
known[letters] = split_and_encode_letters(known["personality_type"], positives="ENFP",
                                          names=letters)  # fmt: skip
known.head()

# %% [markdown]
# With one column per letter, comparing winners with everyone is a filter and an
# average.

# %%
winner_ids = winners["castaway_id"].unique()
letter_share = pd.DataFrame(
    {
        "all contestants": known[letters].mean() * 100,
        "winners": known[known["castaway_id"].isin(winner_ids)][letters].mean() * 100,
    }
)
letter_share.index = ["Extrovert (E)", "Intuitive (N)", "Feeling (F)", "Perceiving (P)"]
print(f"winners with a known type: {known['castaway_id'].isin(winner_ids).sum()}")
letter_share.round(1)

# %% [markdown]
# With under 40 winners, a gap of a few people can appear by chance. A binomial test
# works out how often you would see a count this far from the expected one, if winners
# were picked at random from all contestants. That chance is the p-value.
#
# A small p-value means luck alone rarely gives a gap this big. Below 0.05 (1 in 20)
# is the usual bar for calling a gap "significant".

# %%
known_winners = known[known["castaway_id"].isin(winner_ids)]
letter_tests = pd.DataFrame(
    {
        "winners_with_letter": known_winners[letters].sum().to_numpy(),
        "expected": len(known_winners) * letter_share["all contestants"].to_numpy() / 100,
        "p_value": [
            binomtest(int(known_winners[letter].sum()), len(known_winners), share / 100).pvalue
            for letter, share in zip(letters, letter_share["all contestants"], strict=True)
        ],
    },
    index=letter_share.index,
)
letter_tests.round(3)

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
positions = np.arange(len(letter_share))
ax.bar(
    positions - 0.2,
    letter_share["all contestants"],
    width=0.4,
    label="all contestants",
    color="tab:blue",
)
ax.bar(positions + 0.2, letter_share["winners"], width=0.4, label="winners", color="tab:orange")
ax.axhline(50, color="gray", linewidth=0.8, linestyle="--")
ax.set_xticks(positions, letter_share.index)
ax.set_ylabel("% of people with the letter")
ax.set_title("Personality components: winners vs everyone")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Age bands
#
# `pd.cut` groups ages into bands. Then you compare the share in each band for all
# contestants (one row per contestant per season) and for winners.

# %%
seasons_played = castaways.drop_duplicates(subset=["season", "castaway_id"])
age_band = pd.cut(seasons_played["age"], bins=[0, 29, 39, 49, 120],
                labels=["under 30", "30s", "40s", "50 and over"])  # fmt: skip
is_winner = seasons_played["result"] == "Sole Survivor"
age_share = pd.DataFrame(
    {
        "all contestants": age_band.value_counts(normalize=True, sort=False) * 100,
        "winners": age_band[is_winner].value_counts(normalize=True, sort=False) * 100,
    }
)
age_share.round(1)

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
positions = np.arange(len(age_share))
ax.bar(
    positions - 0.2,
    age_share["all contestants"],
    width=0.4,
    label="all contestants",
    color="tab:blue",
)
ax.bar(positions + 0.2, age_share["winners"], width=0.4, label="winners", color="tab:orange")
ax.set_xticks(positions, age_share.index.astype(str))
ax.set_xlabel("Age band")
ax.set_ylabel("%")
ax.set_title("Age at time of play: winners vs everyone")
ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# Run the same binomial test for each age band, and for 40 and over together. You
# look at five gaps here, so one of them could pass the 0.05 bar by luck alone.

# %%
winner_bands = age_band[is_winner].dropna()
n_winners = len(winner_bands)
band_groups = {str(band): [band] for band in age_share.index}
band_groups["40 and over"] = ["40s", "50 and over"]
age_tests = []
for label, bands in band_groups.items():
    expected_share = age_share.loc[bands, "all contestants"].sum() / 100
    winners_in_band = int(winner_bands.isin(bands).sum())
    age_tests.append(
        {
            "band": label,
            "winners": winners_in_band,
            "expected": n_winners * expected_share,
            "p_value": binomtest(winners_in_band, n_winners, expected_share).pvalue,
        }
    )
pd.DataFrame(age_tests).set_index("band").round(3)

# %% [markdown]
# ## How they won
#
# ### Unanimous juries
#
# For every finalist, count the jury votes they got and the number of jurors. If the
# two numbers match, every juror voted for them. A join with the season summary keeps
# only the actual winners.

# %%
jury_tally = (
    jury_votes.groupby(["season", "finalist_id"])
    .agg(votes=("vote", "sum"), jurors=("vote", "count"))
    .reset_index()
)
season_winners = season_summary[["season", "winner_id"]]
unanimous = jury_tally.merge(
    season_winners, left_on=["season", "finalist_id"], right_on=["season", "winner_id"]
).query("votes == jurors")[["season", "winner_id", "jurors"]]

print(f"unanimous winners: {len(unanimous)} of {season_summary['season'].nunique()} seasons")
unanimous

# %% [markdown]
# ### Perfect games
#
# A perfect game is a unanimous win by someone who never got a vote at tribal council.
# Count each player's votes from the vote history. Then attach them to the unanimous
# winners with a *left join*. A left join keeps every winner, even one with no votes,
# so a winner with no votes shows up as missing. Fill that with 0.

# %%
votes_against = vote_history.groupby(["season", "vote_id"]).size().rename("votes_against")
unanimous = (
    unanimous.merge(votes_against, left_on=["season", "winner_id"], right_index=True, how="left")
    .fillna({"votes_against": 0})
    .astype({"votes_against": int})
)
unanimous[unanimous["votes_against"] == 0]

# %% [markdown]
# ## Findings
#
# These numbers come from the run on the full data (the executed notebook in this
# folder).
#
# * **No age gap is significant.** 39.0% of winners were in their 30s when they played,
#   against 27.9% of all contestants: 16 winners where 11.4 were expected. A binomial
#   test gives p = 0.12, so pure luck would give a gap this big about 12% of the time.
#   Five gaps were checked and none passes the usual 0.05 bar, so treat the age pattern
#   as a hint, not a result.
# * **Fewer winners are 40 or over than expected, but the gap could be luck.** Only 5 of
#   41 winners were 40 or over, where 10.4 were expected (p = 0.070). Mean age is 31 for
#   winners and 33 overall. The p-value is above the 0.05 bar, and this is one of five
#   gaps checked.
# * **No personality gap is significant either.** Of the 39 different people who won
#   (two of them won twice), 61.5% are extroverts, against 53.6% of 606 contestants.
#   With 39 winners, an 8-point gap is about three people. The binomial tests give
#   p = 0.20 to 1.00 across the four letters, so these gaps fit chance.
# * **On the other letters, winners differ from everyone else by chance-sized gaps.**
#   51.3% of winners are intuitive (44.9% of all contestants), 43.6% are feeling types
#   (54.5%), and 59.0% are perceiving types (59.9%). None of these gaps passes the 0.05
#   bar.
# * **Unanimous juries are rare.** 5 of 41 seasons had one. Only 2 of those winners
#   (seasons 18 and 26) also never got a vote at tribal council, the "perfect game".
# * **Two people have won twice.**
# * **Split a code into letters when each letter means something.** The category type
#   keeps 16 labels in one column, and the letter split gives 4 columns. Only the letter
#   split lets you compare winners with everyone at a glance.
#
# ## Reuse
#
# * Template: `templates/01-data-wrangling/excel_multisheet.py`. It loads every sheet,
#   tidies names, summarizes and joins sheets, and turns a text category into numbers.
# * Functions: `dskit.wrangle.merging.normalize_names` (tidies every sheet and column
#   name in one call), `split_and_encode_letters`.
