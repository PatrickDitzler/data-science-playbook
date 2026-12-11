# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Where does a city's payroll go?
#
# **How does a city split its pay between agencies, boroughs, job titles, and years, and
# where does overtime pile up?** Payroll is one of a city's biggest costs. Knowing where
# it goes is the first step for anyone planning a budget or asking about overtime.
#
# New York City publishes a pay summary for every city worker since fiscal year 2014.
# (A fiscal year is the city's budget year, which ends on June 30.) There is one row per
# worker per year. Each row has the agency, work borough, job title, and base salary. It
# also has what was actually paid as regular pay, overtime, and other pay.
#
# You only see group totals and averages. No single person's record is shown, and
# names are never downloaded.
#
# **Data:** NYC Open Data, *Citywide Payroll Data (Fiscal Year)* (`k397-673e`), NYC Open
# Data terms of use. The default run reads 300,000 of about 7.3 million rows through
# the `$limit` option of the Socrata API (application programming interface: the web
# address a program queries for data). Rows are ordered by surname, so the sample
# covers every agency and year. (The file itself is stored agency by agency.)
#
# But it is not a random sample, where every worker has the same chance of being
# picked. It holds the people whose surnames sort first. Totals below are totals *of
# the sample* only. Near the end, you check the sample's shares and medians against
# summary figures for the whole city.

# %%
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import requests
from IPython.display import display

from dskit import settings
from dskit.data import load_dataset, registry
from dskit.wrangle.aggregation import (
    apply_dtypes,
    normalize_text_columns,
    percent_of_total,
    pivot_with_totals,
    top_groups,
    top_n,
)

pd.set_option("display.float_format", "{:,.2f}".format)

# %% [markdown]
# ## Load
#
# Set each column's data type yourself. That keeps the 300,000-row table small, and the
# types do not depend on what the CSV reader guesses. Then make text upper case and
# trim spaces, so `"Manhattan "` and `"MANHATTAN"` count as the same group.

# %%
PAYROLL_DTYPES = {
    "fiscal_year": "int64",
    "payroll_number": "float64",
    "agency_name": "str",
    "agency_start_date": "str",
    "work_location_borough": "str",
    "title_description": "str",
    "leave_status_as_of_june_30": "str",
    "base_salary": "float64",
    "pay_basis": "str",
    "regular_hours": "float64",
    "regular_gross_paid": "float64",
    "ot_hours": "float64",
    "total_ot_paid": "float64",
    "total_other_pay": "float64",
}

nyc_full = load_dataset("nyc_payroll", limit=300_000)
nyc = normalize_text_columns(apply_dtypes(nyc_full, PAYROLL_DTYPES))
nyc.info()

# %%
print(f"rows: {len(nyc):,}")
print(
    f"agencies: {nyc['agency_name'].nunique()}, job titles: {nyc['title_description'].nunique():,}"
)
nyc.groupby("fiscal_year").size().rename("rows").to_frame().T

# %% [markdown]
# Check how complete the grouping columns are in each year (as % filled in). If a year
# has no agency or borough, you cannot use it to split pay by agency or borough.

# %%
group_cols = ["agency_name", "work_location_borough", "title_description", "pay_basis"]
(nyc[group_cols].notna().groupby(nyc["fiscal_year"]).mean() * 100).round(1).T

# %% [markdown]
# ## Derived pay
#
# What a worker was actually paid in a year is regular pay plus overtime plus other
# pay. Other pay covers lump sums, shift extras, and back pay for raises.

# %%
nyc["total_gross_paid"] = nyc["regular_gross_paid"] + nyc["total_ot_paid"] + nyc["total_other_pay"]
# Use the latest year that has agency names, so the agency breakdowns work
latest_year = nyc.loc[nyc["agency_name"].notna(), "fiscal_year"].max()
nyc_latest = nyc[nyc["fiscal_year"] == latest_year]

print(f"fiscal year {latest_year}: {len(nyc_latest):,} rows")
print(f"mean total paid:   {nyc_latest['total_gross_paid'].mean():,.0f}")
print(f"median total paid: {nyc_latest['total_gross_paid'].median():,.0f}")

# %% [markdown]
# The mean is the plain average. The median is the middle worker: half earn less, half
# earn more. A few large values pull the mean up but barely move the median.
#
# Here the mean is far above the median. Many rows are part-year, hourly, or seasonal
# workers, such as poll workers and per-session teachers. The pay-basis mix (paid per
# year, day, or hour, in %) shows how many.

# %%
pay_basis_percentages = percent_of_total(nyc_latest["pay_basis"])
pay_basis_percentages.round(1)

# %%
# A blank cell (NaN) means the agency has no rows of that pay basis.
pivot_table = pivot_with_totals(
    nyc_latest,
    values="total_gross_paid",
    index="agency_name",
    columns="pay_basis",
    aggfunc="median",
)
biggest_agencies = nyc_latest["agency_name"].value_counts().head(10).index
pivot_table.loc[list(biggest_agencies) + ["All"]]

# %% [markdown]
# ## By agency
#
# Leave agencies with fewer than 30 rows out of the median rankings. Otherwise a
# ranking could rest on a handful of people.

# %%
MIN_ROWS = settings.pick(5, 30)
agency_rows = nyc_latest.groupby("agency_name").size()
large_agency = nyc_latest["agency_name"].isin(agency_rows[agency_rows >= MIN_ROWS].index)

agency_median = nyc_latest[large_agency].groupby("agency_name")["total_gross_paid"].median()
print(f"Highest median agency: {agency_median.idxmax()} = {agency_median.max():,.0f}")
print(f"Lowest median agency: {agency_median.idxmin()} = {agency_median.min():,.0f}")

# %%
agency_total = top_groups(nyc_latest, "agency_name", "total_gross_paid", n=12)
agency_share = agency_total / nyc_latest["total_gross_paid"].sum() * 100
agency_share.rename("% of total paid").round(1).to_frame()

# %%
fig, ax = plt.subplots(figsize=(9, 5.5))
agency_share.iloc[::-1].plot.barh(ax=ax, color="tab:blue")
ax.set_title(f"Share of total pay by agency, fiscal year {latest_year} (sample)")
ax.set_xlabel("% of total gross paid")
ax.set_ylabel("")
plt.tight_layout()
plt.show()

# %% [markdown]
# You can put several summaries per agency into one table, each with its own name.
# `Std` is the standard deviation: how far a typical worker's pay sits from the
# agency's average. A large value means pay varies a lot inside that agency.
# `Base_Salary_Mean` mixes yearly, daily, and hourly rates, so a mean of 1.00 is a rate,
# not a salary. The next section compares yearly-salary rows only.

# %%
summary_stats = (
    nyc_latest[large_agency]
    .groupby("agency_name")
    .agg(
        Base_Salary_Mean=("base_salary", "mean"),
        Total_OT_Paid_Median=("total_ot_paid", "median"),
        Total_Gross_Paid_Std=("total_gross_paid", "std"),
        Rows=("total_gross_paid", "size"),
    )
)
summary_stats.loc[[agency for agency in biggest_agencies if agency in summary_stats.index]]

# %% [markdown]
# ## By borough and title
#
# Base salary means different things for different pay bases. It can be a yearly
# salary, an hourly rate, or a daily rate. So compare salaries using yearly-salary rows
# only.

# %%
annual = nyc_latest[nyc_latest["pay_basis"] == "PER ANNUM"]
borough_salary = annual.groupby("work_location_borough")["base_salary"].agg(
    ["mean", "median", "size"]
)
# Hide work locations with fewer than MIN_ROWS rows, as their medians are unreliable
borough_salary[borough_salary["size"] >= MIN_ROWS]

# %%
borough_agency = annual.groupby(["work_location_borough", "agency_name"])["base_salary"].agg(
    ["median", "size"]
)
grouped_median_salaries = borough_agency.loc[borough_agency["size"] >= MIN_ROWS, "median"]
sorted_median_salaries = grouped_median_salaries.sort_values(ascending=False)
sorted_median_salaries.head(5)

# %%
title_stats = nyc_latest.groupby("title_description")["total_gross_paid"].agg(["median", "size"])
title_stats[title_stats["size"] >= MIN_ROWS].sort_values("median", ascending=False).head(10)

# %% [markdown]
# ## Where overtime sits
#
# You can measure overtime two ways: hours worked (`ot_hours`) and money paid
# (`total_ot_paid`). The two rankings differ. Overtime pay per hour depends on each
# worker's normal pay rate, so well-paid staff cost more per overtime hour.

# %%
ot_by_agency = (
    nyc_latest.groupby("agency_name")
    .agg(ot_hours=("ot_hours", "sum"), ot_paid=("total_ot_paid", "sum"),
         total_paid=("total_gross_paid", "sum"), rows=("ot_hours", "size"))
    .sort_values("ot_hours", ascending=False)
)  # fmt: skip
ot_by_agency["share_of_city_ot_hours_%"] = (
    ot_by_agency["ot_hours"] / ot_by_agency["ot_hours"].sum() * 100
)
ot_by_agency["ot_share_of_agency_pay_%"] = (
    ot_by_agency["ot_paid"] / ot_by_agency["total_paid"] * 100
)
ot_by_agency["paid_per_ot_hour"] = ot_by_agency["ot_paid"] / ot_by_agency["ot_hours"]
ot_by_agency.head(10)

# %%
ot_titles = (
    nyc_latest.groupby("title_description")
    .agg(ot_hours=("ot_hours", "sum"), median_ot_hours=("ot_hours", "median"),
         rows=("ot_hours", "size"))
    .query("rows >= @MIN_ROWS")
    .sort_values("ot_hours", ascending=False)
)  # fmt: skip
ot_titles["share_of_city_ot_hours_%"] = ot_titles["ot_hours"] / nyc_latest["ot_hours"].sum() * 100
ot_titles.head(10)

# %%
top_ot = ot_by_agency.head(8).iloc[::-1]
fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
axes[0].barh(top_ot.index, top_ot["share_of_city_ot_hours_%"], color="tab:orange")
axes[0].set_title("Share of all overtime hours")
axes[0].set_xlabel("%")
axes[1].barh(top_ot.index, top_ot["ot_share_of_agency_pay_%"], color="tab:red")
axes[1].set_title("Overtime as a share of the agency's own pay")
axes[1].set_xlabel("%")
fig.suptitle(f"Overtime by agency, fiscal year {latest_year} (sample)")
plt.tight_layout()
plt.show()

# %% [markdown]
# Next, the highest earners: the same number of highest-paid rows in each year, set to
# 1% of the smallest year's rows. So in a larger year the group is a little under 1%.
# You see only a summary of this group, not the rows themselves.

# %%
top_share = settings.pick(0.05, 0.01)
top_per_year = max(int(nyc.groupby("fiscal_year").size().min() * top_share), 1)
top_earners = top_n(nyc, "total_gross_paid", n=top_per_year, by="fiscal_year")
top_profile = top_earners.groupby("fiscal_year").agg(
    rows=("total_gross_paid", "size"),
    min_total_paid=("total_gross_paid", "min"),
    median_total_paid=("total_gross_paid", "median"),
    ot_share_pct=("total_ot_paid", "sum"),
)
top_profile["ot_share_pct"] = (
    top_profile["ot_share_pct"] / top_earners.groupby("fiscal_year")["total_gross_paid"].sum() * 100
)
top_profile

# %%
top_earners[top_earners["fiscal_year"] == latest_year]["agency_name"].value_counts().head(8)

# %% [markdown]
# ## Over the years

# %%
yearly = nyc.groupby("fiscal_year").agg(
    rows=("total_gross_paid", "size"),
    total_paid=("total_gross_paid", "sum"),
    ot_paid=("total_ot_paid", "sum"),
)
yearly["ot_share_%"] = yearly["ot_paid"] / yearly["total_paid"] * 100
yearly["median_annual_salary"] = (
    nyc[nyc["pay_basis"] == "PER ANNUM"].groupby("fiscal_year")["base_salary"].median()
)
yearly

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].plot(yearly.index, yearly["median_annual_salary"], marker="o", color="tab:blue")
axes[0].set_title("Median annual base salary (annual-salary rows)")
axes[0].set_xlabel("Fiscal year")
axes[1].plot(yearly.index, yearly["ot_share_%"], marker="o", color="tab:orange")
axes[1].set_title("Overtime as a share of total pay")
axes[1].set_xlabel("Fiscal year")
axes[1].set_ylabel("%")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## How far is the sample from the whole city?
#
# The sample is the first 300,000 rows in surname order. Surnames are not spread
# evenly across agencies, so the sample's shares can be off. To measure how far off,
# ask the API for summary figures over *all* rows: sums per agency and year, and the
# median yearly salary per year. These queries return only totals, never a person's
# row. Answers are cached in your system's temp folder, not in the repo. The check
# needs the internet, so FAST mode skips it.


# %%
def city_summary(name, **params):
    """Run one summary query over the whole dataset, cached in the temp folder."""
    path = Path(tempfile.gettempdir()) / f"dskit_nyc_payroll_{name}.csv"
    if not path.exists():
        url = registry.get("nyc_payroll").source
        response = requests.get(url, params=params, timeout=900)
        response.raise_for_status()
        path.write_bytes(response.content)
    return pd.read_csv(path)


if settings.FAST:
    print("FAST mode: stand-in data, so the city-wide check is skipped")
else:
    city_agency = city_summary(
        f"agencies_{latest_year}",
        **{
            "$select": "agency_name, count(*) AS rows, sum(regular_gross_paid) AS regular, "
            "sum(total_ot_paid) AS ot_paid, sum(total_other_pay) AS other, "
            "sum(ot_hours) AS ot_hours",
            "$where": f"fiscal_year = {latest_year}",
            "$group": "agency_name",
            "$limit": 5000,
        },
    )
    city_agency["agency_name"] = city_agency["agency_name"].str.upper().str.strip()
    city_agency = city_agency.groupby("agency_name").sum()
    city_agency["total_paid"] = city_agency[["regular", "ot_paid", "other"]].sum(axis=1)

    agency_check = pd.DataFrame(
        {
            "sample_pay_%": ot_by_agency["total_paid"] / ot_by_agency["total_paid"].sum() * 100,
            "city_pay_%": city_agency["total_paid"] / city_agency["total_paid"].sum() * 100,
            "sample_ot_hours_%": ot_by_agency["share_of_city_ot_hours_%"],
            "city_ot_hours_%": city_agency["ot_hours"] / city_agency["ot_hours"].sum() * 100,
            "sample_ot_of_pay_%": ot_by_agency["ot_share_of_agency_pay_%"],
            "city_ot_of_pay_%": city_agency["ot_paid"] / city_agency["total_paid"] * 100,
        }
    ).sort_values("city_pay_%", ascending=False)
    print(f"fiscal year {latest_year}: {len(nyc_latest):,} sample rows of "
          f"{city_agency['rows'].sum():,} in the city")  # fmt: skip
    display(agency_check.head(10).round(1))

# %%
if not settings.FAST:
    city_year = city_summary(
        "years",
        **{
            "$select": "fiscal_year, count(*) AS rows, sum(regular_gross_paid) AS regular, "
            "sum(total_ot_paid) AS ot_paid, sum(total_other_pay) AS other",
            "$group": "fiscal_year",
            "$order": "fiscal_year",
        },
    ).set_index("fiscal_year")
    city_salary = city_summary(
        "salary",
        **{
            "$select": "fiscal_year, median(base_salary) AS median_salary",
            "$where": "upper(pay_basis) = 'PER ANNUM'",
            "$group": "fiscal_year",
            "$order": "fiscal_year",
        },
    ).set_index("fiscal_year")
    city_total = city_year[["regular", "ot_paid", "other"]].sum(axis=1)
    year_check = pd.DataFrame(
        {
            "sample_rows_%": yearly["rows"] / city_year["rows"] * 100,
            "sample_ot_%": yearly["ot_share_%"],
            "city_ot_%": city_year["ot_paid"] / city_total * 100,
            "sample_median_salary": yearly["median_annual_salary"],
            "city_median_salary": city_salary["median_salary"],
        }
    )
    year_check["salary_gap_%"] = (
        year_check["sample_median_salary"] / year_check["city_median_salary"] - 1
    ) * 100
    display(year_check.round(1))

# %% [markdown]
# ## Findings
#
# These numbers come from the run on the full data (the executed notebook in this
# folder).
#
# * **The sample is close on shares but low on salaries.** For the ten largest
#   agencies, its shares of pay and overtime are within 4.1 percentage points (the plain
#   gap between two percentages) of the city-wide figures. Its yearly overtime share of
#   pay is within 0.3 points, but its median yearly salary is 5.6% to 7.9% below the
#   city's in every year. Surname order is not random, so the bullets below give
#   city-wide figures where the check measured them.
# * **Two agencies take almost half the money.** City-wide in fiscal year 2025, teachers
#   (DEPT OF ED PEDAGOGICAL, 31.2%) and the Police Department (17.4%) get almost half of
#   total pay, and Fire is next at 7.1%. The sample said 28.9% and 18.9%, and only 5.5%
#   for Fire. 2025 is the latest year with agency names, because the 2026 rows have none.
# * **Overtime sits mostly in uniformed services.** City-wide, the Police Department
#   logs 36.6% of all overtime hours, Fire 17.8%, and Correction 10.4%. In the sample,
#   police officers alone log 18.7% of the overtime hours. The data shows where
#   overtime sits, not what would reduce it.
# * **Correction relies on overtime most.** City-wide, overtime is 29.2% of its pay,
#   against 18.1% for Police. So almost a third of what Correction pays is overtime.
# * **Overtime's share of pay has grown.** City-wide, overtime was 6.0-7.4% of total
#   pay from 2014 to 2021, and 8.1-8.6% from 2023 to 2026.
# * **Among the highest earners, overtime's share has nearly doubled.** These are the
#   194 highest-paid rows in each year, 1% of the smallest year. In the sample, overtime
#   rose from 16.5% of their pay (2014) to about 30% (2024-2026), and in 2025 most of the
#   194 rows are Police (53), Fire (42), or Correction (41). These figures were not
#   checked city-wide.
# * **Yearly salaries rose steadily.** City-wide, the median yearly base salary went from
#   67,095 in 2014 to 91,756 in 2026 (+37%). These are dollars of each year, not adjusted
#   for inflation, so the rise in what a salary buys is smaller. The sample shows the
#   same rise from a lower level.
# * **Total pay in the sample has a median far below its mean.** In the 2025 sample the
#   median total pay of all rows was 47,263 and the mean was 60,247. Many rows are paid
#   by the day or hour, which pulls the median down.
# * **Manhattan has the highest median base salary of the five boroughs, and the Bronx
#   the lowest.** Among yearly-salary rows in the sample, the medians are 88,715 and
#   65,387. Sample salaries run low, so read these as a ranking, not as city-wide pay.
#
# The sample is the first 300,000 rows in surname order, about 4% of each year. Its
# sums are only a few percent of the city's real totals.
#
# ## Reuse
#
# * Template: `templates/01-data-wrangling/groupby_pivot.py`
# * Functions: `dskit.wrangle.aggregation.apply_dtypes`, `normalize_text_columns`,
#   `top_n` (top rows per group through `sort_values().groupby().head(n)`, with no
#   `groupby().apply` needed), `top_groups`, `percent_of_total`,
#   `pivot_with_totals`.
