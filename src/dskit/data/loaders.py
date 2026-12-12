"""Load any listed dataset by name.

``load_dataset(name)`` tries these in order:

1. FAST mode: the shared sample in ``data/sample/`` if there is one, otherwise
   stand-in data with the same columns. At most ``settings.MAX_ROWS`` rows.
2. A saved copy in ``data/raw/``.
3. A download (``url`` and ``library`` kinds), which is then saved.
4. If that all fails: the sample or stand-in data, plus a printed note on how to
   get the real data. In STRICT mode it raises an error instead.
"""

from __future__ import annotations

import gzip
import io
import zipfile
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from dskit import settings
from dskit.data import registry, synthetic

TIMEOUT = 120


class DataUnavailable(RuntimeError):
    """Raised in STRICT mode when the real data is missing and cannot be downloaded."""


def _http_get(url: str, **params) -> bytes:
    """Download ``url`` and return its bytes. A failed request raises an error."""
    import requests

    response = requests.get(url, params=params or None, timeout=TIMEOUT)
    response.raise_for_status()
    return response.content


def _cap(data, n: int):
    """Return at most ``n`` rows of a table, picked at random."""
    if isinstance(data, pd.DataFrame):
        if len(data) <= n:
            return data.reset_index(drop=True)
        return data.sample(n=n, random_state=settings.SEED).sort_index().reset_index(drop=True)
    # Multi-table samples are already cut to size. Arrays are always stand-in data.
    return data


# Downloaders. Each returns the dataset in the shape datasets.toml lists for it
# (frame, tables, or arrays).


def _fetch_student_performance(**_) -> pd.DataFrame:
    outer = zipfile.ZipFile(io.BytesIO(_http_get(registry.get("student_performance").source)))
    inner_name = next(member for member in outer.namelist() if member.endswith(".zip"))
    inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
    with inner.open("student-mat.csv") as file:
        return pd.read_csv(file, sep=";")


def _fetch_adult_income(**_) -> pd.DataFrame:
    from sklearn.datasets import fetch_openml

    frame = fetch_openml("adult", version=2, as_frame=True, data_home=str(settings.RAW_DIR)).frame
    frame.columns = [column.replace("-", "_") for column in frame.columns]
    for column in frame.columns:
        if isinstance(frame[column].dtype, pd.CategoricalDtype):
            frame[column] = frame[column].astype("string")
    return frame


MUSHROOM_COLUMNS = [
    "class", "cap_shape", "cap_surface", "cap_color", "bruises", "odor",
    "gill_attachment", "gill_spacing", "gill_size", "gill_color", "stalk_shape",
    "stalk_root", "stalk_surface_above_ring", "stalk_surface_below_ring",
    "stalk_color_above_ring", "stalk_color_below_ring", "veil_type", "veil_color",
    "ring_number", "ring_type", "spore_print_color", "population", "habitat",
]  # fmt: skip


def _fetch_mushroom(**_) -> pd.DataFrame:
    archive = zipfile.ZipFile(io.BytesIO(_http_get(registry.get("mushroom").source)))
    with archive.open("agaricus-lepiota.data") as file:
        return pd.read_csv(file, header=None, names=MUSHROOM_COLUMNS, dtype="string")


def _fetch_credit(**_) -> pd.DataFrame:
    from statsmodels.datasets import get_rdataset

    frame = get_rdataset("Credit", "ISLR").data
    id_columns = [column for column in frame.columns if column in {"ID", "Unnamed: 0"}]
    frame = frame.drop(columns=id_columns)
    return frame[frame["Balance"] > 0].reset_index(drop=True)


def _fetch_air_passengers(**_) -> pd.DataFrame:
    from statsmodels.datasets import get_rdataset

    raw = get_rdataset("AirPassengers").data
    months = pd.date_range("1949-01-01", periods=len(raw), freq="MS")
    return pd.DataFrame({"month": months, "passengers": raw["value"].to_numpy()})


BRFSS_COLUMNS = [
    "_STATE", "SEXVAR", "_AGEG5YR", "GENHLTH", "CHECKUP1", "BPHIGH6",
    "WEIGHT2", "INCOME3", "FRUIT2", "FRENCHF1", "_LLCPWT",
]  # fmt: skip


def _fetch_brfss_2021(**_) -> pd.DataFrame:
    archive = zipfile.ZipFile(io.BytesIO(_http_get(registry.get("brfss_2021").source)))
    member = next(
        member for member in archive.namelist() if member.strip().upper().endswith(".XPT")
    )
    with archive.open(member) as file:
        frame = pd.read_sas(io.BytesIO(file.read()), format="xport")
    frame.columns = [column.strip() for column in frame.columns]
    return frame[BRFSS_COLUMNS].astype("float64")


LEGO_TABLES = [
    "themes", "colors", "part_categories", "parts", "part_relationships", "elements",
    "sets", "minifigs", "inventories", "inventory_parts", "inventory_sets", "inventory_minifigs",
]  # fmt: skip


def _fetch_lego(**_) -> dict[str, pd.DataFrame]:
    base = "https://cdn.rebrickable.com/media/downloads/"
    tables = {}
    for table in LEGO_TABLES:
        content = gzip.decompress(_http_get(f"{base}{table}.csv.gz"))
        tables[table] = pd.read_csv(io.BytesIO(content), keep_default_na=False, na_values=[""])
    return tables


def _drop_candy_free_text(frame: pd.DataFrame) -> pd.DataFrame:
    markers = ("OTHER", "COMMENT", "MEDIA", "CLICK COORD")
    free_text = [
        column for column in frame.columns if any(marker in column.upper() for marker in markers)
    ]
    return frame.drop(columns=free_text)


def _fetch_candy_2017(**_) -> pd.DataFrame:
    content = _http_get(registry.get("candy_2017").source)
    frame = pd.read_csv(io.BytesIO(content), encoding="latin-1")
    return _drop_candy_free_text(frame)


PAYROLL_DROP = ["last_name", "first_name", "mid_init"]
PAYROLL_COLUMNS = [
    "fiscal_year", "payroll_number", "agency_name", "agency_start_date",
    "work_location_borough", "title_description", "leave_status_as_of_june_30",
    "base_salary", "pay_basis", "regular_hours", "regular_gross_paid", "ot_hours",
    "total_ot_paid", "total_other_pay",
]  # fmt: skip


def _fetch_nyc_payroll(limit: int = 300_000, **_) -> pd.DataFrame:
    """Download and return ``limit`` rows, leaving out the name columns.

    The export is stored agency by agency, so the first rows cover only a few
    agencies. Sorting by surname mixes every agency, job title, and year. The names
    themselves are never downloaded.
    """
    import requests

    params = {
        "$select": ",".join(PAYROLL_COLUMNS),
        "$order": "last_name, first_name, fiscal_year, :id",
        "$limit": limit,
    }
    response = requests.get(registry.get("nyc_payroll").source, params=params, timeout=900)
    response.raise_for_status()
    frame = pd.read_csv(io.BytesIO(response.content), low_memory=False)
    return frame.drop(columns=[column for column in PAYROLL_DROP if column in frame.columns])


def _fetch_seaborn(name: str) -> Callable[..., pd.DataFrame]:
    def fetch(**_) -> pd.DataFrame:
        import seaborn as sns

        return sns.load_dataset(name)

    return fetch


def _fetch_nycflights13(**_) -> pd.DataFrame:
    from statsmodels.datasets import get_rdataset

    return get_rdataset("flights", "nycflights13").data


def _fetch_imdb_reviews(**_) -> pd.DataFrame:
    from datasets import load_dataset as hf_load

    parts = []
    for split in ("train", "test"):
        part = hf_load("stanfordnlp/imdb", split=split).to_pandas()
        part["split"] = split
        parts.append(part)
    return pd.concat(parts, ignore_index=True)[["text", "label", "split"]]


# Offline fallback only. These help-forum groups read most like support requests.
FEEDBACK_GROUPS = [
    "comp.graphics",
    "comp.os.ms-windows.misc",
    "comp.sys.ibm.pc.hardware",
    "comp.sys.mac.hardware",
    "comp.windows.x",
    "misc.forsale",
    "rec.autos",
    "sci.electronics",
]
# A fixed year, so every download gets the same months:
# December 2025 to November 2026.
FEEDBACK_FIRST_MONTH = (2025, 12)


def _newsgroup_feedback(limit: int = 30_000) -> pd.DataFrame:
    from sklearn.datasets import fetch_20newsgroups

    parts = []
    # scikit-learn splits these posts by date: "train" is older, "test" is newer.
    for subset, period in (("train", "earlier"), ("test", "later")):
        posts = fetch_20newsgroups(
            subset=subset, categories=FEEDBACK_GROUPS, remove=("headers", "footers", "quotes")
        )
        names = [posts.target_names[target] for target in posts.target]
        parts.append(pd.DataFrame({"text": posts.data, "category": names, "period": period}))
    frame = pd.concat(parts, ignore_index=True)
    # Very short posts are mostly empty after quotes are removed.
    frame = frame[frame["text"].str.split().str.len() >= 15]
    return frame.head(limit).reset_index(drop=True)


def _fetch_customer_feedback(**_) -> pd.DataFrame:
    """Return dated issues from the VS Code project, or 20 Newsgroups posts if GitHub fails."""
    from datetime import date

    from dskit.data import github_issues

    try:
        return github_issues.fetch_issues(date(*FEEDBACK_FIRST_MONTH, 1), months=12)
    except Exception as exc:
        if settings.STRICT:
            raise DataUnavailable(
                "Could not download the VS Code issues. Retry the fetch."
            ) from exc
        print(
            f"[dskit] GitHub issues could not be downloaded ({exc}). Using 20 Newsgroups "
            "posts instead. Run the fetch again later to get the VS Code issues."
        )
        frame = _newsgroup_feedback()
        frame.attrs["fallback"] = True  # tells fetch not to save these posts as the issues
        return frame


def _fetch_brown_corpus(**_) -> pd.DataFrame:
    import nltk

    nltk.download("brown", quiet=True)
    nltk.download("universal_tagset", quiet=True)
    from nltk.corpus import brown

    rows = []
    sentence_id = 0
    for file_id in brown.fileids():
        category = brown.categories(file_id)[0]
        for sentence in brown.tagged_sents(file_id, tagset="universal"):
            rows.extend((sentence_id, category, word, tag) for word, tag in sentence)
            sentence_id += 1
    return pd.DataFrame(rows, columns=["sent_id", "category", "word", "tag"])


def _strip_gutenberg(text: str) -> str:
    start = text.find("*** START OF")
    end = text.find("*** END OF")
    if start != -1:
        text = text[text.find("\n", start) + 1 :]
        end = text.find("*** END OF")
    return text[:end] if end != -1 else text


def split_shakespeare_works(text: str) -> pd.DataFrame:
    """Return the complete works split into one row per play or poem, by the contents list."""
    lines = [line.rstrip() for line in text.splitlines()]
    try:
        start = next(i for i, line in enumerate(lines) if line.strip() == "Contents")
    except StopIteration:
        return pd.DataFrame({"work": ["complete works"], "text": [text]})

    # The contents list runs until the first non-blank line that is not indented.
    titles = []
    line_no = start + 1
    while line_no < len(lines) and (
        not lines[line_no].strip() or len(titles) == 0 or lines[line_no].startswith(" ")
    ):
        if lines[line_no].strip():
            titles.append(lines[line_no].strip())
        line_no += 1
    body = lines[line_no:]

    # Find each title's heading line in the body, in contents order.
    headings = []
    cursor = 0
    for title in titles:
        for body_line in range(cursor, len(body)):
            if body[body_line].strip() == title:
                headings.append((title, body_line))
                cursor = body_line + 1
                break

    # Each work runs from its heading to the next work's heading.
    rows = []
    for number, (title, heading_line) in enumerate(headings):
        stop = headings[number + 1][1] if number + 1 < len(headings) else len(body)
        rows.append({"work": title, "text": "\n".join(body[heading_line + 1 : stop]).strip()})
    return pd.DataFrame(rows)


def _fetch_shakespeare(**_) -> pd.DataFrame:
    text = _http_get(registry.get("shakespeare").source).decode("utf-8-sig")
    return split_shakespeare_works(_strip_gutenberg(text))


def _fetch_covertype(**_) -> pd.DataFrame:
    from sklearn.datasets import fetch_covtype

    frame = fetch_covtype(as_frame=True).frame
    frame.columns = [column.lower() for column in frame.columns]
    return frame.astype({column: "int32" for column in frame.columns})


def _fetch_cifar10(**_) -> dict[str, np.ndarray]:
    import keras

    (x_train, y_train), (x_test, y_test) = keras.datasets.cifar10.load_data()
    return {
        "x_train": x_train,
        "y_train": y_train.ravel(),
        "x_test": x_test,
        "y_test": y_test.ravel(),
    }


FETCHERS: dict[str, Callable] = {
    "student_performance": _fetch_student_performance,
    "adult_income": _fetch_adult_income,
    "mushroom": _fetch_mushroom,
    "credit": _fetch_credit,
    "air_passengers": _fetch_air_passengers,
    "brfss_2021": _fetch_brfss_2021,
    "lego": _fetch_lego,
    "candy_2017": _fetch_candy_2017,
    "nyc_payroll": _fetch_nyc_payroll,
    "penguins": _fetch_seaborn("penguins"),
    "diamonds": _fetch_seaborn("diamonds"),
    "mpg": _fetch_seaborn("mpg"),
    "titanic": _fetch_seaborn("titanic"),
    "tips": _fetch_seaborn("tips"),
    "nycflights13": _fetch_nycflights13,
    "imdb_reviews": _fetch_imdb_reviews,
    "customer_feedback": _fetch_customer_feedback,
    "brown_corpus": _fetch_brown_corpus,
    "shakespeare": _fetch_shakespeare,
    "cifar10": _fetch_cifar10,
    "covertype": _fetch_covertype,
}

#: how to read each ``local`` file when you import your own copy
LOCAL_READERS: dict[str, Callable[[Path], object]] = {
    "insurance_claims": lambda path: pd.read_csv(path),
    "covid_symptoms": lambda path: pd.read_csv(path, low_memory=False),
    "employee_attrition": lambda path: pd.read_csv(path),
    "candy_2017": lambda path: _drop_candy_free_text(pd.read_csv(path, encoding="latin-1")),
    "survivor": lambda path: pd.read_excel(path, sheet_name=None),
}


def _write(dataset: registry.Dataset, data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if dataset.returns == "frame":
        data.to_parquet(path, index=False)
    elif dataset.returns == "tables":
        path.mkdir(parents=True, exist_ok=True)
        for table, frame in data.items():
            frame.to_parquet(path / f"{_safe(table)}.parquet", index=False)
    else:
        np.savez_compressed(path, **data)


def _safe(table: str) -> str:
    chars = (char if char.isalnum() else "_" for char in table.strip().lower())
    return "".join(chars).strip("_")


def _read_raw(dataset: registry.Dataset):
    path = dataset.raw_path
    if dataset.returns == "frame":
        return pd.read_parquet(path)
    if dataset.returns == "tables":
        return {file.stem: pd.read_parquet(file) for file in sorted(path.glob("*.parquet"))}
    with np.load(path) as arrays:
        return {key: arrays[key] for key in arrays.files}


def _read_sample(dataset: registry.Dataset):
    path = dataset.sample_path
    if dataset.returns == "frame":
        frame = pd.read_csv(path)
        frame.attrs["shared_sample"] = True
        return frame
    tables = {file.stem: pd.read_csv(file) for file in sorted(path.glob("*.csv"))}
    for frame in tables.values():
        frame.attrs["shared_sample"] = True
    return tables


def cache_dataset(name: str, data) -> Path:
    """Save ``data`` to ``data/raw`` for dataset ``name`` and return the path."""
    dataset = registry.get(name)
    _write(dataset, data, dataset.raw_path)
    return dataset.raw_path


def write_sample(name: str, data) -> Path:
    """Save the shared sample for ``name`` as CSV, one file per table, and return the path."""
    dataset = registry.get(name)
    path = dataset.sample_path
    path.parent.mkdir(parents=True, exist_ok=True)
    if dataset.returns == "frame":
        data.to_csv(path, index=False)
    else:
        path.mkdir(parents=True, exist_ok=True)
        for table, frame in data.items():
            frame.to_csv(path / f"{_safe(table)}.csv", index=False)
    return path


def fetch(name: str, **kwargs):
    """Download a dataset (or load it from a library), save it, and return it.

    A fetcher that had to fall back to other data marks its result, and that result is
    returned without being saved.
    """
    dataset = registry.get(name)
    if name not in FETCHERS:
        raise DataUnavailable(f"{name} cannot be downloaded. To get it: {dataset.how_to_get()}")
    data = FETCHERS[name](**kwargs)
    # A fallback is not the dataset, so it is not saved, and the next load tries again.
    if getattr(data, "attrs", {}).get("fallback"):
        if settings.STRICT:
            raise DataUnavailable(
                f"Only substitute data was available for {name}. Retry the fetch."
            )
        return data
    _write(dataset, data, dataset.raw_path)
    return data


def stand_in(name: str, n: int | None = None):
    """Return the shared sample if there is one, otherwise stand-in data.

    For a few small datasets the shared sample is the whole dataset.
    """
    dataset = registry.get(name)
    if dataset.has_sample():
        return _cap(_read_sample(dataset), n or settings.MAX_ROWS)
    return synthetic.make(name, n=n or settings.SYNTHETIC_ROWS, seed=settings.SEED)


def load_dataset(name: str, *, fast: bool | None = None, download: bool = True, **kwargs):
    """Load and return a listed dataset. The module docstring lists the order it tries."""
    dataset = registry.get(name)
    fast = settings.FAST if fast is None else fast
    if fast:
        return stand_in(name)
    if dataset.is_cached():
        return _read_raw(dataset)
    problem = f"{name} is not in data/raw."
    if download and name in FETCHERS:
        try:
            return fetch(name, **kwargs)
        except Exception as exc:  # noqa: BLE001 - network, format change, or missing library
            problem = f"{name} could not be downloaded ({type(exc).__name__}: {exc})."
    if settings.STRICT:
        raise DataUnavailable(f"{problem} To get it: {dataset.how_to_get()}")
    kind = "shared sample" if dataset.has_sample() else "stand-in data"
    print(
        f"[dskit] {problem} Using the {kind} instead. To get the real data: {dataset.how_to_get()}"
    )
    return stand_in(name)


def is_stand_in(frame) -> bool:
    """Return True when ``frame`` is stand-in data, which carries a flag in ``attrs``."""
    return bool(getattr(frame, "attrs", {}).get("synthetic", False))


def load_table(source, *, fast: bool | None = None, download: bool = True, **kwargs):
    """Return a listed dataset by name, or a CSV, Parquet, or Excel file read from a path.

    Templates use this, so ``CONFIG["DATA"]`` can be a demo dataset name or the
    path to your own file. A relative path that is not found from the current folder is
    looked up in the data folder. In strict mode this requires a custom ``DSKIT_DATA_DIR``.
    Only listed datasets use ``fast`` and ``download``. Your own file keeps
    every row unless you pass a reader option such as ``nrows``.
    """
    if isinstance(source, pd.DataFrame):
        return source
    if isinstance(source, str) and source in registry.names():
        return load_dataset(source, fast=fast, download=download, **kwargs)
    path = Path(source)
    search_data_dir = not settings.STRICT or settings.DATA_DIR != settings.ROOT / "data"
    if (
        search_data_dir
        and not path.is_absolute()
        and not path.exists()
        and (settings.DATA_DIR / path).is_file()
    ):
        path = settings.DATA_DIR / path
    suffix = path.suffix.lower()
    if suffix in {".csv", ".txt"}:
        table = pd.read_csv(path, **kwargs)
    elif suffix == ".parquet":
        table = pd.read_parquet(path, **kwargs)
    elif suffix in {".xlsx", ".xls"}:
        table = pd.read_excel(path, **kwargs)
    else:
        raise ValueError(
            f"{source!r} is not a listed dataset or a CSV, Parquet, or Excel file, so it cannot "
            "be loaded. Pass a name from datasets.toml or a .csv, .txt, .parquet, .xlsx, or .xls path."
        )
    if path.resolve().is_relative_to(settings.SAMPLE_DIR.resolve()):
        print("Practice only. This table comes with the playbook.")
        if isinstance(table, pd.DataFrame):
            table.attrs["shared_sample"] = True
    return table
