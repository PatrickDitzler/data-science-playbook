"""Stand-in data with the same columns as every listed dataset.

They let tests and FAST-mode notebooks run offline, without data that cannot be shared.
The values are random but hold a few planted patterns, so models have something
to find. Never draw conclusions from them.

Each factory takes ``n`` (rows, default 200) and ``seed`` (the random starting
point). It returns an object shaped like the real data (``frame``, ``tables``, or ``arrays``).
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

FACTORIES: dict[str, Callable] = {}


def factory(name: str):
    """Return a decorator that registers a stand-in data builder under ``name``."""

    def register(func):
        FACTORIES[name] = func
        return func

    return register


def make(name: str, n: int = 200, seed: int = 42):
    """Build and return the stand-in data for ``name``."""
    if name not in FACTORIES:
        raise KeyError(
            f"No stand-in data builder for {name!r}, so there is nothing to make. "
            "Use a dataset name from datasets.toml."
        )
    data = FACTORIES[name](n=n, seed=seed)
    if isinstance(data, pd.DataFrame):
        data.attrs["synthetic"] = True
    elif isinstance(data, dict):
        for value in data.values():
            if isinstance(value, pd.DataFrame):
                value.attrs["synthetic"] = True
    return data


def _choice(rng, values, n, probs=None):
    return rng.choice(np.asarray(values, dtype=object), size=n, p=probs)


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


# Tables


@factory("student_performance")
def student_performance(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    yes_no = ["yes", "no"]
    df = pd.DataFrame(
        {
            "school": _choice(rng, ["GP", "MS"], n, [0.85, 0.15]),
            "sex": _choice(rng, ["F", "M"], n),
            "age": rng.integers(15, 23, n),
            "address": _choice(rng, ["U", "R"], n, [0.75, 0.25]),
            "famsize": _choice(rng, ["GT3", "LE3"], n, [0.7, 0.3]),
            "Pstatus": _choice(rng, ["T", "A"], n, [0.9, 0.1]),
            "Medu": rng.integers(0, 5, n),
            "Fedu": rng.integers(0, 5, n),
            "Mjob": _choice(rng, ["at_home", "health", "other", "services", "teacher"], n),
            "Fjob": _choice(rng, ["at_home", "health", "other", "services", "teacher"], n),
            "reason": _choice(rng, ["course", "home", "reputation", "other"], n),
            "guardian": _choice(rng, ["mother", "father", "other"], n, [0.7, 0.23, 0.07]),
            "traveltime": rng.integers(1, 5, n),
            "studytime": rng.integers(1, 5, n),
            "failures": rng.choice([0, 1, 2, 3], n, p=[0.79, 0.12, 0.05, 0.04]),
        }
    )
    for column in ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet"]:
        df[column] = _choice(rng, yes_no, n)
    df["romantic"] = _choice(rng, yes_no, n, [0.33, 0.67])
    for column in ["famrel", "freetime", "goout", "health"]:
        df[column] = rng.integers(1, 6, n)
    df["Dalc"] = rng.choice([1, 2, 3, 4, 5], n, p=[0.7, 0.18, 0.07, 0.03, 0.02])
    df["Walc"] = rng.integers(1, 6, n)
    df["absences"] = rng.poisson(5, n)
    ability = rng.normal(11, 3, n) - 1.5 * df["failures"] + 0.6 * df["studytime"] - 0.3 * df["Dalc"]
    df["G1"] = np.clip(np.round(ability + rng.normal(0, 1.5, n)), 0, 20).astype(int)
    df["G2"] = np.clip(np.round(ability + rng.normal(0, 1.5, n)), 0, 20).astype(int)
    df["G3"] = np.clip(np.round(ability + rng.normal(0, 1.5, n)), 0, 20).astype(int)
    # Put the columns back in the order of the real file.
    moved = {"Dalc", "Walc", "health", "absences", "G1", "G2", "G3"}
    columns = [column for column in df.columns if column not in moved]
    order = columns[:23] + ["famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"]
    order = list(dict.fromkeys(order + ["G1", "G2", "G3"]))
    return df[order]


@factory("adult_income")
def adult_income(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    education = [
        "HS-grad",
        "Some-college",
        "Bachelors",
        "Masters",
        "Assoc-voc",
        "11th",
        "Doctorate",
    ]
    years_by_level = {"11th": 7, "HS-grad": 9, "Some-college": 10, "Assoc-voc": 11,
                      "Bachelors": 13, "Masters": 14, "Doctorate": 16}  # fmt: skip
    level = _choice(rng, education, n, [0.32, 0.22, 0.17, 0.06, 0.08, 0.12, 0.03])
    age = rng.integers(17, 80, n)
    hours = np.clip(rng.normal(40, 11, n).round(), 1, 99).astype(int)
    sex = _choice(rng, ["Male", "Female"], n, [0.67, 0.33])
    gain = np.where(rng.random(n) < 0.08, rng.integers(1000, 30000, n), 0)
    loss = np.where(rng.random(n) < 0.05, rng.integers(500, 2500, n), 0)
    years = np.array([years_by_level[name] for name in level])
    logit = -9 + 0.04 * age + 0.35 * years + 0.03 * hours + 0.7 * (sex == "Male") + gain / 8000
    target = np.where(rng.random(n) < _sigmoid(logit), ">50K", "<=50K")
    return pd.DataFrame(
        {
            "age": age,
            "workclass": _choice(rng, ["Private", "Self-emp-not-inc", "Local-gov", "State-gov"], n),
            "fnlwgt": rng.integers(20_000, 600_000, n),
            "education": level,
            "education_num": years,
            "marital_status": _choice(rng, ["Married-civ-spouse", "Never-married", "Divorced"], n),
            "occupation": _choice(
                rng,
                ["Prof-specialty", "Craft-repair", "Exec-managerial", "Sales", "Other-service"],
                n,
            ),
            "relationship": _choice(rng, ["Husband", "Not-in-family", "Own-child", "Wife"], n),
            "race": _choice(rng, ["White", "Black", "Asian-Pac-Islander", "Other"], n),
            "sex": sex,
            "capital_gain": gain,
            "capital_loss": loss,
            "hours_per_week": hours,
            "native_country": _choice(
                rng, ["United-States", "Mexico", "Philippines", "Germany"], n
            ),
            "class": target,
        }
    )


MUSHROOM_LEVELS = {
    "cap_shape": "bcxfks", "cap_surface": "fgys", "cap_color": "nbcgrpuewy", "bruises": "tf",
    "odor": "alcyfmnps", "gill_attachment": "af", "gill_spacing": "cw", "gill_size": "bn",
    "gill_color": "knbhgropuewy", "stalk_shape": "et", "stalk_root": "bcer?",
    "stalk_surface_above_ring": "fyks", "stalk_surface_below_ring": "fyks",
    "stalk_color_above_ring": "nbcgopewy", "stalk_color_below_ring": "nbcgopewy",
    "veil_type": "p", "veil_color": "nowy", "ring_number": "not", "ring_type": "ceflp",
    "spore_print_color": "knbhrouwy", "population": "acnsvy", "habitat": "glmpuwd",
}  # fmt: skip


@factory("mushroom")
def mushroom(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {column: _choice(rng, list(levels), n) for column, levels in MUSHROOM_LEVELS.items()}
    poisonous_odor = np.isin(data["odor"], list("cyfmps"))
    flip = rng.random(n) < 0.03
    data = {"class": np.where(poisonous_odor ^ flip, "p", "e"), **data}
    return pd.DataFrame(data)


@factory("insurance_claims")
def insurance_claims(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "KIDSDRIV": rng.choice([0, 1, 2], n, p=[0.88, 0.09, 0.03]),
            "AGE": rng.integers(18, 80, n),
            "HOMEKIDS": rng.choice([0, 1, 2, 3], n, p=[0.65, 0.12, 0.15, 0.08]),
            "INCOME": rng.gamma(2.0, 30_000, n).round().astype(int),
            "HOMEOWN": rng.integers(0, 2, n),
            "MSTATUS": rng.integers(0, 2, n),
            "GENDER": rng.integers(0, 2, n),
            "EDUCATION": rng.integers(0, 2, n),
            "TRAVTIME": rng.integers(5, 75, n),
            "CAR_USE": rng.integers(0, 2, n),
            "BLUEBOOK": rng.integers(1500, 40_000, n),
            "TWC": rng.integers(1, 15, n),
            "RED_CAR": rng.integers(0, 2, n),
            "CLM_BEF": rng.choice([0, 1], n, p=[0.6, 0.4]),
            "REVOKED": rng.choice([0, 1], n, p=[0.88, 0.12]),
            "MVR_PTS": rng.poisson(1.5, n),
            "CAR_AGE": rng.integers(1, 20, n),
            "URBANICITY": rng.choice([0, 1], n, p=[0.2, 0.8]),
        }
    )
    logit = (
        -2.6 + 0.9 * df["URBANICITY"] + 0.5 * df["CLM_BEF"] + 0.6 * df["REVOKED"]
        + 0.15 * df["MVR_PTS"] - 0.000008 * df["INCOME"] + 0.4 * df["CAR_USE"]
    )  # fmt: skip
    df.insert(0, "CLAIM", (rng.random(n) < _sigmoid(logit)).astype(int))
    return df


@factory("covid_symptoms")
def covid_symptoms(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    positive = rng.random(n) < 0.08
    symptom_rates = {
        "Cough_symptoms": (0.12, 0.5),
        "Fever": (0.05, 0.45),
        "Sore_throat": (0.005, 0.08),
        "Shortness_of_breath": (0.003, 0.06),
        "Headache": (0.004, 0.12),
    }
    df = pd.DataFrame(
        {
            "Ind_ID": np.arange(1, n + 1),
            "Test_date": pd.date_range("2020-03-11", periods=n, freq="h").strftime("%d-%m-%Y"),
        }
    )
    for column, (rate_negative, rate_positive) in symptom_rates.items():
        df[column] = rng.random(n) < np.where(positive, rate_positive, rate_negative)
    other = rng.random(n) < 0.015
    df["Corona"] = np.where(positive, "positive", np.where(other, "other", "negative"))
    df["Age_60_above"] = _choice(rng, ["No", "Yes", None], n, [0.45, 0.1, 0.45])
    df["Sex"] = _choice(rng, ["female", "male", None], n, [0.47, 0.47, 0.06])
    df["Known_contact"] = np.where(
        positive & (rng.random(n) < 0.5),
        "Contact with confirmed",
        _choice(rng, ["Other", "Abroad"], n, [0.9, 0.1]),
    )
    return df


@factory("employee_attrition")
def employee_attrition(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    level = rng.choice([1, 2, 3, 4, 5], n, p=[0.37, 0.36, 0.15, 0.07, 0.05])
    years_total = np.clip((level * 4 + rng.normal(0, 3, n)).round(), 0, 40).astype(int)
    at_company = np.minimum(years_total, rng.integers(0, 20, n))
    return pd.DataFrame(
        {
            "Age": np.clip(18 + years_total + rng.integers(0, 15, n), 18, 60),
            "BusinessTravel": _choice(
                rng, ["Travel_Rarely", "Travel_Frequently", "Non-Travel"], n, [0.71, 0.19, 0.1]
            ),
            "DailyRate": rng.integers(100, 1500, n),
            "Department": _choice(
                rng, ["Research & Development", "Sales", "Human Resources"], n, [0.65, 0.3, 0.05]
            ),
            "DistanceFromHome": rng.integers(1, 30, n),
            "Education": rng.integers(1, 6, n),
            "EducationField": _choice(
                rng, ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other"], n
            ),
            "EnvironmentSatisfaction": rng.integers(1, 5, n),
            "Gender": _choice(rng, ["Male", "Female"], n, [0.6, 0.4]),
            "HourlyRate": rng.integers(30, 101, n),
            "JobInvolvement": rng.integers(1, 5, n),
            "JobLevel": level,
            "JobRole": _choice(
                rng,
                ["Sales Executive", "Research Scientist", "Laboratory Technician", "Manager"],
                n,
            ),
            "JobSatisfaction": rng.integers(1, 5, n),
            "MaritalStatus": _choice(rng, ["Married", "Single", "Divorced"], n, [0.46, 0.32, 0.22]),
            "MonthlyIncome": (level * 3500 + rng.normal(0, 1200, n)).clip(1000).round().astype(int),
            "MonthlyRate": rng.integers(2000, 27000, n),
            "NumCompaniesWorked": rng.integers(0, 10, n),
            "OverTime": _choice(rng, ["No", "Yes"], n, [0.72, 0.28]),
            "PercentSalaryHike": rng.integers(11, 26, n),
            "PerformanceRating": rng.choice([3, 4], n, p=[0.85, 0.15]),
            "RelationshipSatisfaction": rng.integers(1, 5, n),
            "TotalWorkingYears": years_total,
            "WorkLifeBalance": rng.integers(1, 5, n),
            "YearsAtCompany": at_company,
            "YearsInCurrentRole": np.minimum(at_company, rng.integers(0, 15, n)),
            "YearsSinceLastPromotion": np.minimum(at_company, rng.integers(0, 10, n)),
            "YearsWithCurrManager": np.minimum(at_company, rng.integers(0, 15, n)),
        }
    )


@factory("credit")
def credit(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    income = rng.gamma(2.2, 20, n).round(3)
    limit = (1500 + 55 * income + rng.normal(0, 900, n)).clip(900).round().astype(int)
    rating = (limit / 14 + rng.normal(0, 8, n)).round().astype(int)
    student = _choice(rng, ["No", "Yes"], n, [0.88, 0.12])
    balance = -500 + 0.27 * limit - 7.5 * income + 420 * (student == "Yes") + rng.normal(0, 90, n)
    return pd.DataFrame(
        {
            "Income": income,
            "Limit": limit,
            "Rating": rating,
            "Cards": rng.integers(1, 9, n),
            "Age": rng.integers(23, 95, n),
            "Education": rng.integers(5, 21, n),
            "Gender": _choice(rng, ["Male", "Female"], n),
            "Student": student,
            "Married": _choice(rng, ["Yes", "No"], n, [0.6, 0.4]),
            "Ethnicity": _choice(
                rng, ["Caucasian", "Asian", "African American"], n, [0.5, 0.25, 0.25]
            ),
            "Balance": balance.clip(1).round().astype(int),
        }
    )


@factory("air_passengers")
def air_passengers(n: int = 144, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = max(n, 36)
    month = np.arange(n)
    season = 1 + 0.18 * np.sin(2 * np.pi * (month % 12 - 3) / 12)
    level = 110 * np.exp(0.0105 * month) * season + rng.normal(0, 4, n)
    return pd.DataFrame(
        {"month": pd.date_range("1949-01-01", periods=n, freq="MS"), "passengers": level.round()}
    )


@factory("brfss_2021")
def brfss_2021(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age_group = rng.integers(1, 14, n).astype(float)
    age_group[rng.random(n) < 0.02] = 14  # don't know / refused
    pounds = rng.normal(180, 40, n).clip(90, 400).round()
    weight = pounds.copy()
    metric = rng.random(n) < 0.02
    weight[metric] = 9000 + (pounds[metric] / 2.2046).round()  # metric answers are coded 9000 + kg
    weight[rng.random(n) < 0.04] = 9999  # refused
    weight[rng.random(n) < 0.02] = 7777  # don't know
    income = rng.integers(1, 12, n).astype(float)
    income[rng.random(n) < 0.12] = 99
    income[rng.random(n) < 0.06] = 77
    fries = rng.choice([101, 102, 103, 201, 202, 203, 204, 301, 302, 555], n).astype(float)
    fries[rng.random(n) < 0.03] = 777
    fruit = rng.choice([101, 102, 201, 203, 205, 300, 301, 555], n).astype(float)
    logit = -3.2 + 0.25 * age_group.clip(0, 13) + 0.012 * (pounds - 180) - 0.06 * income.clip(0, 11)
    blood_pressure = np.where(rng.random(n) < _sigmoid(logit), 1.0, 3.0)
    blood_pressure[rng.random(n) < 0.01] = 4.0  # borderline
    blood_pressure[rng.random(n) < 0.01] = 2.0  # during pregnancy only
    blood_pressure[rng.random(n) < 0.01] = 7.0
    return pd.DataFrame(
        {
            "_STATE": rng.choice([1.0, 6.0, 12.0, 36.0, 48.0], n),
            "SEXVAR": rng.choice([1.0, 2.0], n),
            "_AGEG5YR": age_group,
            "GENHLTH": rng.choice(
                [1.0, 2.0, 3.0, 4.0, 5.0, 7.0], n, p=[0.17, 0.33, 0.31, 0.13, 0.05, 0.01]
            ),
            "CHECKUP1": rng.choice([1.0, 2.0, 3.0, 4.0, 8.0], n, p=[0.75, 0.11, 0.06, 0.06, 0.02]),
            "BPHIGH6": blood_pressure,
            "WEIGHT2": weight,
            "INCOME3": income,
            "FRUIT2": fruit,
            "FRENCHF1": fries,
            "_LLCPWT": rng.gamma(1.5, 400, n).round(2),
        }
    )


@factory("lego")
def lego(n: int = 200, seed: int = 42) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n_sets = max(n // 4, 20)
    themes = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "name": ["Town", "Space", "Castle", "Pirates", "City Police", "Star Base"],
            "parent_id": [np.nan, np.nan, np.nan, np.nan, 1, 2],
        }
    )
    colors = pd.DataFrame(
        {
            "id": [0, 1, 4, 14, 15, 71],
            "name": ["Black", "Blue", "Red", "Yellow", "White", "Light Bluish Gray"],
            "rgb": ["05131D", "0055BF", "C91A09", "F2CD37", "FFFFFF", "A0A5A9"],
            "is_trans": ["f"] * 6,
        }
    )
    part_categories = pd.DataFrame({"id": [1, 2, 3], "name": ["Bricks", "Plates", "Minifig Parts"]})
    part_nums = [f"30{i:02d}" for i in range(30)]
    parts = pd.DataFrame(
        {
            "part_num": part_nums,
            "name": [f"Brick {i}" for i in range(30)],
            "part_cat_id": rng.choice([1, 2, 3], 30),
            "part_material": ["Plastic"] * 30,
        }
    )
    part_relationships = pd.DataFrame(
        {"rel_type": ["M", "P"], "child_part_num": part_nums[:2], "parent_part_num": part_nums[2:4]}
    )
    elements = pd.DataFrame(
        {
            "element_id": np.arange(300000, 300030),
            "part_num": part_nums,
            "color_id": rng.choice(colors["id"], 30),
            "design_id": np.arange(3000, 3030),
        }
    )
    set_nums = [f"{1000 + i}-1" for i in range(n_sets)]
    sets = pd.DataFrame(
        {
            "set_num": set_nums,
            "name": [f"Set {i}" for i in range(n_sets)],
            "year": rng.integers(1975, 2025, n_sets),
            "theme_id": rng.choice(themes["id"], n_sets),
            "num_parts": rng.integers(5, 1500, n_sets),
            "img_url": ["" for _ in range(n_sets)],
        }
    )
    fig_nums = [f"fig-{i:06d}" for i in range(12)]
    minifigs = pd.DataFrame(
        {
            "fig_num": fig_nums,
            "name": [f"Figure {i}" for i in range(12)],
            "num_parts": rng.integers(3, 6, 12),
            "img_url": ["" for _ in range(12)],
        }
    )
    inventories = pd.DataFrame({"id": np.arange(1, n_sets + 1), "version": 1, "set_num": set_nums})
    inventory_parts = pd.DataFrame(
        {
            "inventory_id": rng.choice(inventories["id"], n * 2),
            "part_num": rng.choice(part_nums, n * 2),
            "color_id": rng.choice(colors["id"], n * 2),
            "quantity": rng.integers(1, 12, n * 2),
            "is_spare": rng.choice(["f", "t"], n * 2, p=[0.9, 0.1]),
            "img_url": "",
        }
    )
    with_figs = rng.choice(inventories["id"], n_sets // 2, replace=False)
    inventory_minifigs = pd.DataFrame(
        {
            "inventory_id": with_figs,
            "fig_num": rng.choice(fig_nums, len(with_figs)),
            "quantity": rng.integers(1, 4, len(with_figs)),
        }
    )
    inventory_sets = pd.DataFrame(
        {"inventory_id": inventories["id"][:3], "set_num": set_nums[-3:], "quantity": 1}
    )
    return {
        "themes": themes, "colors": colors, "part_categories": part_categories, "parts": parts,
        "part_relationships": part_relationships, "elements": elements, "sets": sets,
        "minifigs": minifigs, "inventories": inventories, "inventory_parts": inventory_parts,
        "inventory_sets": inventory_sets, "inventory_minifigs": inventory_minifigs,
    }  # fmt: skip


CANDIES = [
    "100 Grand Bar", "Any full-sized candy bar", "Butterfinger", "Candy Corn", "Caramellos",
    "Hershey's Milk Chocolate", "Kit Kat", "Licorice (yes black)", "Peanut M&M's", "Reese's Peanut Butter Cups",
    "Skittles", "Smarties (American)", "Tootsie Rolls", "Twix", "Box'o'Raisins",
    "York Peppermint Patties",
]  # fmt: skip


@factory("candy_2017")
def candy_2017(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    countries = ["USA", "United States", "usa", "US", "USA ", "Canada", "canada", "UK", "Mexico",
                 "U.S.", "united states of america", "Netherlands", np.nan]  # fmt: skip
    country_probs = [0.3, 0.2, 0.09, 0.06, 0.04, 0.08, 0.03, 0.04, 0.02, 0.02, 0.04, 0.02, 0.06]
    ages = np.array(rng.integers(8, 75, n), dtype=object)
    # A few odd answers, as in the real survey: text, blanks, and impossible ages.
    odd_draw = rng.random(n)
    ages[odd_draw < 0.04] = "old enough"
    ages[(odd_draw >= 0.04) & (odd_draw < 0.09)] = np.nan
    ages[(odd_draw >= 0.09) & (odd_draw < 0.1)] = "1000"
    df = pd.DataFrame(
        {
            "Internal ID": rng.integers(90_000_000, 90_400_000, n),
            "Q1: GOING OUT?": _choice(rng, ["No", "Yes", np.nan], n, [0.78, 0.15, 0.07]),
            "Q2: GENDER": _choice(
                rng,
                ["Male", "Female", "I'd rather not say", "Other", np.nan],
                n,
                [0.55, 0.33, 0.04, 0.02, 0.06],
            ),
            "Q3: AGE": ages.astype(str),
            "Q4: COUNTRY": _choice(rng, countries, n, country_probs),
            "Q5: STATE, PROVINCE, COUNTY, ETC": _choice(rng, ["CA", "NY", "ON", "TX", np.nan], n),
        }
    )
    df.loc[df["Q3: AGE"] == "nan", "Q3: AGE"] = np.nan
    sweet_tooth = rng.normal(0, 1, n)
    for candy in CANDIES:
        bias = -1.5 if candy in {"Candy Corn", "Box'o'Raisins", "Licorice (yes black)"} else 0.5
        score = bias + 0.8 * sweet_tooth + rng.normal(0, 1, n)
        rating = np.where(score > 0.6, "JOY", np.where(score < -0.6, "DESPAIR", "MEH"))
        rating = np.where(rng.random(n) < 0.08, None, rating)
        df[f"Q6 | {candy}"] = rating
    duplicates = df.sample(n=max(n // 50, 1), random_state=seed)
    df = pd.concat([df, duplicates], ignore_index=True)
    df["Q10: DRESS"] = _choice(
        rng, ["White and gold", "Blue and black", np.nan], len(df), [0.45, 0.45, 0.1]
    )
    df["Unnamed: 113"] = np.nan  # an empty column the real export carries
    df["Q11: DAY"] = _choice(rng, ["Friday", "Sunday", np.nan], len(df), [0.6, 0.35, 0.05])
    return df


@factory("survivor")
def survivor(n: int = 200, seed: int = 42) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n_seasons = max(n // 20, 6)
    per_season = 16
    personalities = ["ENFP", "ISTJ", "ESTP", "INTJ", "ENTJ", "ISFP", "ESFJ", "INFP"]
    rows = []
    for season in range(1, n_seasons + 1):
        for order in range(1, per_season + 1):
            castaway_id = (season - 1) * per_season + order
            rows.append(
                {
                    "Season Name": f"Season {season}",
                    "Season": season,
                    "Full Name": f"Player {castaway_id}",
                    "Castaway Id": castaway_id,
                    "Castaway": f"P{castaway_id}",
                    "Age": int(rng.integers(20, 65)),
                    "City": "Springfield",
                    "State": "Ohio",
                    "Personality Type": str(rng.choice(personalities)),
                    "Episode": min(order, 14),
                    "Day": order * 3,
                    "Order": order,
                    "Result": "Sole Survivor" if order == per_season else f"{order} voted out",
                    "Jury Status": "Jury" if order > per_season - 9 else np.nan,
                    "Original Tribe": str(rng.choice(["Tribe A", "Tribe B"])),
                    "Total Votes Received": int(rng.integers(0, 12)),
                    "Immunity Idols Won": int(rng.integers(0, 4)),
                }
            )
    castaways = pd.DataFrame(rows)
    details = castaways[["Castaway Id", "Full Name", "Castaway", "Personality Type"]].rename(
        columns={"Castaway": "Short Name"}
    )
    details["Gender"] = rng.choice(["Male", "Female"], len(details))
    winners = castaways[castaways["Result"] == "Sole Survivor"]
    jury_rows = []
    for _, winner in winners.iterrows():
        season = winner["Season"]
        jurors = castaways[(castaways["Season"] == season) & (castaways["Jury Status"] == "Jury")]
        finalists = castaways[
            (castaways["Season"] == season) & (castaways["Order"] >= per_season - 1)
        ]
        unanimous = rng.random() < 0.3
        for _, juror in jurors.iterrows():
            if juror["Order"] >= per_season - 1:
                continue
            for _, finalist in finalists.iterrows():
                is_winner = finalist["Order"] == per_season
                vote = (
                    int(is_winner) if unanimous else int(rng.random() < (0.7 if is_winner else 0.3))
                )
                jury_rows.append(
                    {
                        "Season Name": f"Season {season}",
                        "Season": season,
                        "Castaway": juror["Castaway"],
                        "Finalist": finalist["Castaway"],
                        "Vote": vote,
                        "Castaway Id": juror["Castaway Id"],
                        "Finalist Id": finalist["Castaway Id"],
                    }
                )
    summary = winners[["Season Name", "Season", "Full Name", "Castaway Id", "Castaway"]].rename(
        columns={"Castaway Id": "Winner Id", "Castaway": "Winner"}
    )
    summary["Viewers Mean"] = rng.normal(15, 4, len(summary)).round(2)
    votes = castaways.sample(n=min(len(castaways), n), random_state=seed)[
        ["Season Name", "Season", "Episode", "Castaway", "Castaway Id"]
    ]
    # each vote targets someone from the same season, as in the real sheet
    season_ids = {
        season: ids.to_numpy() for season, ids in castaways.groupby("Season")["Castaway Id"]
    }
    votes["Vote Id"] = [int(rng.choice(season_ids[season])) for season in votes["Season"]]
    short_names = dict(zip(castaways["Castaway Id"], castaways["Castaway"], strict=True))
    votes["Vote"] = votes["Vote Id"].map(short_names)
    return {
        "Castaway Details": details.reset_index(drop=True),
        "Castaways": castaways,
        "Vote History": votes.reset_index(drop=True),
        "Jury Votes": pd.DataFrame(jury_rows),
        "Season Summary": summary.reset_index(drop=True),
    }


@factory("nyc_payroll")
def nyc_payroll(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    agencies = ["POLICE DEPARTMENT", "DEPT OF ED PEDAGOGICAL", "FIRE DEPARTMENT",
                "DEPARTMENT OF SANITATION", "DEPT OF HEALTH/MENTAL HYGIENE"]  # fmt: skip
    titles = ["POLICE OFFICER", "TEACHER", "FIREFIGHTER", "SANITATION WORKER", "CLERICAL ASSOCIATE"]
    job = rng.integers(0, 5, n)
    basis = _choice(rng, ["per Annum", "per Hour", "per Day"], n, [0.8, 0.15, 0.05])
    salary = np.where(basis == "per Annum", rng.normal(80_000, 20_000, n), rng.normal(35, 8, n))
    regular_hours = np.where(basis == "per Annum", 1825.0, rng.uniform(100, 1800, n)).round(1)
    regular_paid = np.where(basis == "per Annum", salary, salary * regular_hours).round(2)
    ot_hours = np.where(job < 3, rng.gamma(2, 120, n), rng.gamma(1, 20, n)).round(2)
    return pd.DataFrame(
        {
            "fiscal_year": rng.choice([2021, 2022, 2023, 2024], n),
            "payroll_number": rng.integers(1, 999, n),
            "agency_name": np.asarray(agencies, dtype=object)[job],
            "agency_start_date": pd.to_datetime("2000-01-01")
            + pd.to_timedelta(rng.integers(0, 8000, n), unit="D"),
            "work_location_borough": _choice(
                rng, ["MANHATTAN", "BROOKLYN", "QUEENS", "BRONX", "RICHMOND", "Manhattan  "], n
            ),
            "title_description": np.asarray(titles, dtype=object)[job],
            "leave_status_as_of_june_30": _choice(
                rng, ["ACTIVE", "CEASED", "ON LEAVE"], n, [0.85, 0.1, 0.05]
            ),
            "base_salary": salary.round(2),
            "pay_basis": basis,
            "regular_hours": regular_hours,
            "regular_gross_paid": regular_paid,
            "ot_hours": ot_hours,
            "total_ot_paid": (ot_hours * rng.normal(55, 10, n)).round(2),
            "total_other_pay": rng.gamma(1, 1500, n).round(2),
        }
    )


@factory("penguins")
def penguins(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    species = _choice(rng, ["Adelie", "Gentoo", "Chinstrap"], n, [0.44, 0.36, 0.2])
    # Female means of bill length, bill depth, flipper length, and body mass.
    species_means = {"Adelie": (38.8, 18.3, 190, 3700), "Gentoo": (47.5, 15.0, 217, 5076),
                     "Chinstrap": (48.8, 18.4, 196, 3733)}  # fmt: skip
    means = np.array([species_means[name] for name in species])
    sex = _choice(rng, ["Male", "Female"], n)
    male = (sex == "Male").astype(float)
    island = np.where(
        species == "Gentoo",
        "Biscoe",
        np.where(
            species == "Chinstrap", "Dream", _choice(rng, ["Torgersen", "Biscoe", "Dream"], n)
        ),
    )
    df = pd.DataFrame(
        {
            "species": species,
            "island": island,
            "bill_length_mm": (means[:, 0] + 2 * male + rng.normal(0, 2.5, n)).round(1),
            "bill_depth_mm": (means[:, 1] + 0.8 * male + rng.normal(0, 0.8, n)).round(1),
            "flipper_length_mm": (means[:, 2] + 4 * male + rng.normal(0, 6, n)).round(),
            "body_mass_g": (means[:, 3] + 400 * male + rng.normal(0, 350, n)).round(-1),
            "sex": sex,
        }
    )
    df.loc[rng.random(n) < 0.02, "sex"] = np.nan
    return df


@factory("diamonds")
def diamonds(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    carat = rng.gamma(2.5, 0.32, n).round(2).clip(0.2)
    cut = _choice(
        rng, ["Fair", "Good", "Very Good", "Premium", "Ideal"], n, [0.03, 0.09, 0.22, 0.26, 0.4]
    )
    color = _choice(rng, list("DEFGHIJ"), n)
    clarity = _choice(rng, ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"], n)
    x = (6.4 * carat ** (1 / 3) + rng.normal(0, 0.05, n)).round(2)
    price = (3900 * carat**1.7 * np.exp(rng.normal(0, 0.15, n))).round().astype(int)
    return pd.DataFrame(
        {
            "carat": carat, "cut": cut, "color": color, "clarity": clarity,
            "depth": rng.normal(61.7, 1.4, n).round(1), "table": rng.normal(57.5, 2.2, n).round(),
            "price": price, "x": x, "y": (x + rng.normal(0, 0.03, n)).round(2),
            "z": (x * 0.62).round(2),
        }
    )  # fmt: skip


@factory("mpg")
def mpg(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cylinders = rng.choice([4, 6, 8], n, p=[0.5, 0.22, 0.28])
    weight = (1400 + 380 * cylinders + rng.normal(0, 300, n)).round().astype(int)
    horsepower = (20 + 15 * cylinders + rng.normal(0, 12, n)).round()
    horsepower[rng.random(n) < 0.02] = np.nan
    return pd.DataFrame(
        {
            "mpg": (52 - 0.0075 * weight + rng.normal(0, 3, n)).round(1),
            "cylinders": cylinders,
            "displacement": (cylinders * 38 + rng.normal(0, 20, n)).round(),
            "horsepower": horsepower,
            "weight": weight,
            "acceleration": rng.normal(15.5, 2.7, n).round(1),
            "model_year": rng.integers(70, 83, n),
            "origin": _choice(rng, ["usa", "japan", "europe"], n, [0.62, 0.2, 0.18]),
            "name": [f"car {i}" for i in range(n)],
        }
    )


@factory("titanic")
def titanic(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pclass = rng.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
    sex = _choice(rng, ["male", "female"], n, [0.65, 0.35])
    age = rng.normal(30, 14, n).clip(0.5, 80).round()
    age[rng.random(n) < 0.2] = np.nan
    sibsp = rng.choice([0, 1, 2, 3], n, p=[0.68, 0.23, 0.05, 0.04])
    parch = rng.choice([0, 1, 2], n, p=[0.76, 0.13, 0.11])
    fare = (rng.gamma(2, 8, n) * (4 - pclass) ** 1.5).round(2)
    logit = 2.2 - 2.5 * (sex == "male") - 0.9 * (pclass - 1) - 0.02 * np.nan_to_num(age, nan=30)
    survived = (rng.random(n) < _sigmoid(logit)).astype(int)
    embarked = _choice(rng, ["S", "C", "Q"], n, [0.72, 0.19, 0.09])
    towns = {"S": "Southampton", "C": "Cherbourg", "Q": "Queenstown"}
    who = np.where(
        np.nan_to_num(age, nan=30) < 16, "child", np.where(sex == "male", "man", "woman")
    )
    return pd.DataFrame(
        {
            "survived": survived, "pclass": pclass, "sex": sex, "age": age, "sibsp": sibsp,
            "parch": parch, "fare": fare, "embarked": embarked,
            "class": pd.Series(pclass).map({1: "First", 2: "Second", 3: "Third"}).to_numpy(),
            "who": who, "adult_male": who == "man",
            "deck": _choice(rng, ["A", "B", "C", "D", "E", np.nan], n, [0.03, 0.05, 0.07, 0.04, 0.04, 0.77]),
            "embark_town": [towns[port] for port in embarked],
            "alive": np.where(survived == 1, "yes", "no"),
            "alone": (sibsp + parch) == 0,
        }
    )  # fmt: skip


@factory("tips")
def tips(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    size = rng.choice([1, 2, 3, 4, 5, 6], n, p=[0.02, 0.64, 0.15, 0.15, 0.02, 0.02])
    bill = (5 + 6 * size + rng.gamma(2, 3, n)).round(2)
    day = _choice(rng, ["Thur", "Fri", "Sat", "Sun"], n, [0.25, 0.08, 0.36, 0.31])
    return pd.DataFrame(
        {
            "total_bill": bill,
            "tip": (bill * rng.normal(0.16, 0.05, n)).clip(1).round(2),
            "sex": _choice(rng, ["Male", "Female"], n, [0.64, 0.36]),
            "smoker": _choice(rng, ["No", "Yes"], n, [0.62, 0.38]),
            "day": day,
            "time": np.where(np.isin(day, ["Thur"]) & (rng.random(n) < 0.9), "Lunch", "Dinner"),
            "size": size,
        }
    )


@factory("nycflights13")
def nycflights13(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    month = rng.integers(1, 13, n)
    day = rng.integers(1, 29, n)
    hour = rng.integers(5, 23, n)
    minute = rng.choice([0, 15, 30, 45], n)
    sched_dep = hour * 100 + minute
    dep_delay = (rng.gamma(1.2, 15, n) - 10).round()
    distance = rng.choice([200, 760, 1065, 1400, 2475], n)
    air_time = (distance / 7.5 + rng.normal(0, 10, n)).round()
    arr_delay = (dep_delay + rng.normal(-5, 10, n)).round()
    canceled = rng.random(n) < 0.02
    for values in (dep_delay, arr_delay, air_time):
        values[canceled] = np.nan
    time_hour = [
        f"2013-{month_no:02d}-{day_no:02d} {hour_no:02d}:00:00"
        for month_no, day_no, hour_no in zip(month, day, hour)
    ]
    return pd.DataFrame(
        {
            "year": 2013, "month": month, "day": day,
            "dep_time": np.where(canceled, np.nan, sched_dep + dep_delay.clip(0)),
            "sched_dep_time": sched_dep, "dep_delay": dep_delay,
            "arr_time": np.where(canceled, np.nan, (sched_dep + 300) % 2400),
            "sched_arr_time": (sched_dep + 300) % 2400, "arr_delay": arr_delay,
            "carrier": _choice(rng, ["UA", "B6", "EV", "DL", "AA"], n),
            "flight": rng.integers(1, 5000, n),
            "tailnum": [f"N{rng.integers(100, 999)}UA" for _ in range(n)],
            "origin": _choice(rng, ["EWR", "JFK", "LGA"], n),
            "dest": _choice(rng, ["ATL", "ORD", "LAX", "BOS", "MCO"], n),
            "air_time": air_time, "distance": distance, "hour": hour, "minute": minute,
            "time_hour": time_hour,
        }
    )  # fmt: skip


# Text

POSITIVE_WORDS = ["great", "wonderful", "brilliant", "moving", "superb", "delightful", "best",
                  "funny", "beautiful", "loved", "masterpiece", "touching"]  # fmt: skip
NEGATIVE_WORDS = ["awful", "boring", "worst", "terrible", "dull", "waste", "poor", "mess",
                  "annoying", "predictable", "stupid", "disappointing"]  # fmt: skip
NEUTRAL_WORDS = ["the", "film", "movie", "a", "and", "of", "plot", "acting", "story", "it", "was",
                 "is", "this", "with", "director", "scene", "cast", "ending", "character", "really",
                 "but", "not", "very", "an", "in", "script", "music", "time"]  # fmt: skip


@factory("imdb_reviews")
def imdb_reviews(n: int = 200, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    texts = []
    for label in labels:
        length = int(rng.integers(25, 80))
        own, other = (
            (POSITIVE_WORDS, NEGATIVE_WORDS) if label == 1 else (NEGATIVE_WORDS, POSITIVE_WORDS)
        )
        pool = rng.choice(NEUTRAL_WORDS, length).tolist()
        for _ in range(int(rng.integers(2, 6))):
            pool[int(rng.integers(0, length))] = str(rng.choice(own))
        if rng.random() < 0.3:
            pool[int(rng.integers(0, length))] = str(rng.choice(other))
        sentence = " ".join(pool)
        texts.append(
            sentence[0].upper() + sentence[1:] + ". <br /><br />" + " ".join(pool[:8]) + "!"
        )
    split = np.where(np.arange(n) < n // 2, "train", "test")
    return pd.DataFrame({"text": texts, "label": labels, "split": split})


TAG_WORDS = {
    "DET": ["the", "a", "this", "every"],
    "NOUN": [
        "dog",
        "city",
        "man",
        "report",
        "house",
        "election",
        "jury",
        "court",
        "time",
        "people",
    ],
    "VERB": ["said", "saw", "is", "made", "found", "gave", "took", "runs", "was"],
    "ADJ": ["new", "old", "good", "large", "first", "local", "young"],
    "ADP": ["of", "in", "to", "on", "with", "for"],
    "PRON": ["he", "it", "they", "she", "we"],
    "ADV": ["quickly", "not", "also", "very", "then"],
    "CONJ": ["and", "but", "or"],
    ".": [".", ",", ";"],
}
TAG_TRANSITIONS = {
    "START": {"DET": 0.5, "PRON": 0.3, "NOUN": 0.1, "ADV": 0.1},
    "DET": {"NOUN": 0.7, "ADJ": 0.3},
    "ADJ": {"NOUN": 0.85, "ADJ": 0.05, "CONJ": 0.1},
    "NOUN": {"VERB": 0.45, "ADP": 0.25, ".": 0.2, "CONJ": 0.1},
    "VERB": {"DET": 0.4, "ADP": 0.2, "ADV": 0.15, "PRON": 0.1, "ADJ": 0.15},
    "ADP": {"DET": 0.65, "NOUN": 0.2, "PRON": 0.15},
    "PRON": {"VERB": 0.8, "ADV": 0.2},
    "ADV": {"VERB": 0.6, "ADJ": 0.4},
    "CONJ": {"DET": 0.5, "PRON": 0.3, "NOUN": 0.2},
    ".": {"DET": 0.5, "PRON": 0.3, "CONJ": 0.2},
}


@factory("brown_corpus")
def brown_corpus(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Return ``n`` made-up sentences, one row per word, each tagged noun, verb, and so on.

    A small hidden Markov model writes them: each tag is drawn from the tag before it, and
    each word from its tag.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for sentence_id in range(n):
        state = "START"
        for _ in range(25):
            options = TAG_TRANSITIONS[state]
            state = str(rng.choice(list(options), p=list(options.values())))
            rows.append((sentence_id, str(rng.choice(TAG_WORDS[state])), state))
            if state == "." and rng.random() < 0.6:
                break
        if rows[-1][2] != ".":
            rows.append((sentence_id, ".", "."))
    frame = pd.DataFrame(rows, columns=["sent_id", "word", "tag"])
    genres = np.array(["news", "editorial", "reviews", "fiction"])
    frame.insert(1, "category", genres[frame["sent_id"].to_numpy() % len(genres)])
    return frame


@factory("shakespeare")
def shakespeare(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Return twelve made-up plays, each ``n`` short lines long."""
    rng = np.random.default_rng(seed)
    subjects = [
        "the king",
        "my lord",
        "good sir",
        "fair lady",
        "the queen",
        "thy father",
        "this night",
    ]
    verbs = ["doth love", "shall see", "hath slain", "must speak", "will not hear", "did command"]
    objects = ["the crown", "thy heart", "my sword", "the morning", "our cause", "his honor"]
    works = []
    for play in range(12):
        lines = []
        for _ in range(max(n, 20)):
            line = f"{rng.choice(subjects)} {rng.choice(verbs)} {rng.choice(objects)}"
            lines.append(line[0].upper() + line[1:] + str(rng.choice([".", ",", "!", "?"])))
        works.append({"work": f"THE TRAGEDY OF PLAY {play + 1}", "text": "\n".join(lines)})
    return pd.DataFrame(works)


FEEDBACK_THEMES = {
    # theme: (team the feedback belongs to, share at the start,
    #         share at the end, phrases)
    "late delivery": (
        "Delivery",
        0.26,
        0.10,
        [
            "my parcel arrived two weeks late",
            "the courier never turned up",
            "delivery was delayed again",
            "tracking says the box is stuck in the depot",
            "the package came after the date promised",
        ],
    ),
    "refunds": (
        "Billing",
        0.18,
        0.14,
        [
            "I am still waiting for my refund",
            "the refund has not reached my card",
            "I returned the item but got no money back",
            "please refund the canceled order",
        ],
    ),
    "charged twice": (
        "Billing",
        0.14,
        0.12,
        [
            "I was charged twice for one order",
            "there is an extra fee on my bill",
            "the invoice shows the wrong amount",
            "my card was billed for a payment I did not make",
        ],
    ),
    "app login": (
        "App",
        0.08,
        0.30,
        [
            "I cannot log in to the app",
            "the password reset email never arrives",
            "the app crashes on the login screen",
            "after the update the app keeps logging me out",
            "two step verification code does not work",
        ],
    ),
    "feature requests": (
        "App",
        0.14,
        0.18,
        [
            "please add a dark mode",
            "it would help to export my order history",
            "I would like to save more than one address",
            "please let me pick a delivery time slot",
        ],
    ),
    "friendly staff": (
        "Service",
        0.20,
        0.16,
        [
            "the support agent was friendly and helpful",
            "thanks to the staff who sorted my problem",
            "great service from the team on the phone",
            "the person on chat was patient and kind",
        ],
    ),
}
FEEDBACK_FILLER = ["Hello.", "Hi team.", "Please help.", "Thanks.", "This is my third message."]


@factory("customer_feedback")
def customer_feedback(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Return made-up customer messages over two years, with six planted themes.

    One theme (app login problems) grows and one (late delivery) shrinks, so trend
    charts have something to show. A fifth of messages mention a second theme.
    """
    rng = np.random.default_rng(seed)
    names = list(FEEDBACK_THEMES)
    days = np.sort(rng.integers(0, 731, n))
    rows = []
    for day in days:
        progress = day / 730
        weights = np.array(
            [start + (end - start) * progress for _, start, end, _ in FEEDBACK_THEMES.values()]
        )
        theme = names[rng.choice(len(names), p=weights / weights.sum())]
        team, _, _, phrases = FEEDBACK_THEMES[theme]
        parts = [str(rng.choice(FEEDBACK_FILLER))] if rng.random() < 0.5 else []
        picked = rng.choice(phrases, 2, replace=False)
        parts += [phrase[0].upper() + phrase[1:] + "." for phrase in picked]
        if rng.random() < 0.2:
            other_phrases = FEEDBACK_THEMES[names[rng.integers(len(names))]][3]
            parts.append("Also, " + str(rng.choice(other_phrases)) + ".")
        rows.append(
            {
                "text": " ".join(parts),
                "date": pd.Timestamp("2023-01-01") + pd.Timedelta(days=int(day)),
                "category": team,
                "labels": team.lower(),
                "period": "earlier" if day < 365 else "later",
            }
        )
    return pd.DataFrame(rows)


# Images


@factory("cifar10")
def cifar10(n: int = 200, seed: int = 42) -> dict[str, np.ndarray]:
    """Return tiny 32x32 color images. Each class is a noisy blob in its own color."""
    rng = np.random.default_rng(seed)
    palette = rng.uniform(40, 215, (10, 3))  # one color per class, shared by train and test

    def images(count):
        labels = rng.integers(0, 10, count)
        pixels = rng.normal(0, 25, (count, 32, 32, 3))
        pixels += palette[labels][:, None, None, :]

        # A bright stripe whose height and color channel depend on the class.
        stripe_top = (labels * 3) % 24
        for i in range(count):
            pixels[i, stripe_top[i] : stripe_top[i] + 8, :, labels[i] % 3] += 60
        return np.clip(pixels, 0, 255).astype("uint8"), labels.astype("uint8")

    x_train, y_train = images(n)
    x_test, y_test = images(max(n // 5, 20))
    return {"x_train": x_train, "y_train": y_train, "x_test": x_test, "y_test": y_test}


@factory("covertype")
def covertype(n: int = 200, seed: int = 42) -> pd.DataFrame:
    """Forest plots: mostly lodgepole pine (type 2), a few spruce/fir (1), and about 1%
    cottonwood/willow (4), which sit lower and closer to water, on their own soils."""
    rng = np.random.default_rng(seed)
    cover = rng.choice([2, 1, 4], n, p=[0.79, 0.2, 0.01])
    # Always a few rare rows, even in a small sample, spread through the table.
    cover[rng.choice(n, max(2, n // 100), replace=False)] = 4
    rare = cover == 4
    elevation = np.where(
        rare, rng.normal(2200, 80, n), rng.normal(2900, 200, n) + 150 * (cover == 1)
    )
    frame = pd.DataFrame(
        {
            "elevation": elevation.round(),
            "aspect": rng.uniform(0, 360, n).round(),
            "slope": rng.gamma(3, 4.5, n).round().clip(0, 60),
            "horizontal_distance_to_hydrology": np.where(
                rare, rng.gamma(2, 40, n), rng.gamma(2, 140, n)
            ).round(),
            "vertical_distance_to_hydrology": rng.normal(45, 55, n).round(),
            "horizontal_distance_to_roadways": rng.gamma(2, 1200, n).round(),
            "hillshade_9am": rng.normal(212, 25, n).round().clip(0, 255),
            "hillshade_noon": rng.normal(223, 19, n).round().clip(0, 255),
            "hillshade_3pm": rng.normal(142, 38, n).round().clip(0, 255),
            "horizontal_distance_to_fire_points": rng.gamma(2, 1000, n).round(),
        }
    )
    area = np.where(rare, 3, rng.choice([0, 1, 2], n, p=[0.5, 0.1, 0.4]))
    for area_id in range(4):
        frame[f"wilderness_area_{area_id}"] = (area == area_id).astype(int)
    soil = np.where(rare, rng.choice([2, 5, 9], n), rng.choice(np.arange(10, 40), n))
    for soil_id in range(40):
        frame[f"soil_type_{soil_id}"] = (soil == soil_id).astype(int)
    frame["cover_type"] = cover
    return frame.astype("int32")
