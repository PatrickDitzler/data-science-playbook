"""Put a label path on every passage through one interface, and roll the tags up to items.

Part of the feedback context experiment, a work in progress: the channels, the tables,
and the roll-up may change without notice, and every number comes from invented data.

A taxonomy file lists every theme, category, and subcategory with a definition, as if a
person had written it. A channel reads that file and the cleaned passages, never the
truth, and returns for each passage a path that may stop at theme or category level, a
confidence per level when it has one, and the cost and seconds it spent:

* :class:`NgramChannel`: TF-IDF on word and character n-grams, with a linear model per
  level, trained on passages a person has labeled. Its cost is those labels.
* :class:`ChatChannel`: a chat model reads one passage at a time. With ``hosted=False``
  it is the playbook's small local model; with ``hosted=True`` it is any
  OpenAI-compatible endpoint set through :mod:`dskit.llm`. The prompt and the answer
  check come from :mod:`dskit.nlp.tagging`.
* :class:`DecisionsChannel`: a decisions model, through :mod:`dskit.decisions`, chooses
  the theme, then a category of that theme, then a subcategory of that category.

:func:`run` keeps every run and tag in the store, and resumes a run with the same
settings. :func:`roll_up` turns passage tags into one main path per item, cut at the
deepest level whose confidence clears a threshold, plus up to two secondary paths.
:func:`cascade` sends items with low confidence from a cheap channel to a costly one.
"""

from __future__ import annotations

import csv
import hashlib
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from dskit import decisions, llm
from dskit.feedback import store, synth
from dskit.nlp import tagging

LEVELS = ("theme", "category", "subcategory")
OTHER = tagging.OTHER
#: what the feedback is about, for the chat prompt
ABOUT = "a planning app for teams"
QUESTIONS = {
    "theme": "Which theme best describes this feedback about a planning app?",
    "category": "Which category of the theme '{parent}' best describes this feedback?",
    "subcategory": "Which subcategory of the category '{parent}' best describes this feedback?",
}
_OTHER_DEFINITION = "no problem or request about the app, or none of the other themes"


def write_taxonomy(path: str | Path) -> Path:
    """Write the taxonomy file, one row per node with a definition, and return its path.

    The nodes are the invented world's own taxonomy. The definitions name what each node
    covers, as a person who knows the product would.
    """
    rows = synth.taxonomy()
    out = [("theme", OTHER, "", "", _OTHER_DEFINITION)]
    for theme in dict.fromkeys(row["theme"] for row in rows):
        categories = list(dict.fromkeys(r["category"] for r in rows if r["theme"] == theme))
        out.append(("theme", theme, "", "", "problems and requests about " + _words(categories)))
        for category in categories:
            subs = [r for r in rows if r["category"] == category]
            text = "problems and requests about " + _words([r["subcategory"] for r in subs])
            out.append(("category", theme, category, "", text))
            for row in subs:
                example = row["problems"][0]
                text = f"the {_words(row['objects'])}; for example, it {example}"
                out.append(("subcategory", theme, category, row["subcategory"], text))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["level", "theme", "category", "subcategory", "definition"])
        writer.writerows(out)
    return path


def _words(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) < 3:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


@dataclass
class Taxonomy:
    """The taxonomy file, read: definitions, the parent of every node, and a version."""

    table: pd.DataFrame
    version: str
    parent: dict[str, str] = field(init=False)

    def __post_init__(self):
        rows = self.table
        self.parent = {
            **dict(zip(rows["category"], rows["theme"], strict=True)),
            **dict(zip(rows["subcategory"], rows["category"], strict=True)),
        }
        self.parent.pop("", None)

    def children(self, level: str, parent: str | None = None) -> dict[str, str]:
        """Return the nodes at ``level`` under ``parent``, each with its definition."""
        rows = self.table[self.table["level"] == level]
        if parent is not None:
            above = LEVELS[LEVELS.index(level) - 1]
            rows = rows[rows[above] == parent]
        return dict(zip(rows[level], rows["definition"], strict=True))

    def path(self, subcategory: str) -> tuple[str, str, str]:
        """Return the full path of a subcategory."""
        category = self.parent[subcategory]
        return self.parent[category], category, subcategory

    def flat(self) -> pd.DataFrame:
        """Return the theme, subcategory, and definition table that :mod:`tagging` reads."""
        subs = self.table[self.table["level"] == "subcategory"]
        table = pd.DataFrame(
            {
                "theme": subs["theme"],
                "subcategory": subs["subcategory"],
                "definition": subs["category"] + ": " + subs["definition"],
            }
        )
        other = pd.DataFrame([{"theme": OTHER, "subcategory": OTHER,
                               "definition": _OTHER_DEFINITION}])  # fmt: skip
        return pd.concat([table, other], ignore_index=True)


def load_taxonomy(path: str | Path) -> Taxonomy:
    """Return the taxonomy file, with a version that changes when the file changes."""
    path = Path(path)
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(table.columns) != ["level", "theme", "category", "subcategory", "definition"]:
        raise ValueError(f"{path} must have the columns level, theme, category, subcategory, "
                         "definition.")  # fmt: skip
    version = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    return Taxonomy(table, version)


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def _tag(target_id: str, path: Sequence[str | None] = (), confidence=(), cost=None, seconds=None):
    """Return one tag row; missing levels and confidences are None."""
    path = list(path) + [None] * (3 - len(path))
    confidence = list(confidence) + [None] * (3 - len(confidence))
    return {
        "target": "passage",
        "target_id": target_id,
        "rank": 0,
        **dict(zip(LEVELS, path, strict=True)),
        **{f"confidence_{level}": value for level, value in zip(LEVELS, confidence, strict=True)},
        "cost": cost,
        "seconds": seconds,
    }


class Channel:
    """The interface every channel follows.

    ``name`` and ``model`` say what answers, ``settings`` holds everything else that
    changes its answers, and :meth:`missing` says why it cannot run here, or None.
    """

    name = "channel"
    model = ""

    @property
    def settings(self) -> dict:
        return {}

    def missing(self) -> str | None:
        return None

    def tag(self, passages: list[dict], taxonomy: Taxonomy) -> list[dict]:
        raise NotImplementedError


class NgramChannel(Channel):
    """TF-IDF on word and character n-grams, with a logistic regression per level.

    :meth:`fit` takes passages with a path each, such as ``("Planning",)`` for a passage
    that only supports the theme, or ``("other",)`` for one that raises no issue. A level
    is trained on the passages whose path reaches it. At tagging time the category is
    chosen among the children of the chosen theme, and the subcategory among the children
    of the chosen category, so the path always exists in the taxonomy. The confidence of
    a level is that level's probability for the node chosen.
    """

    name = "word and character n-grams"
    model = "tf-idf + logistic regression"

    def __init__(self, c: float = 10.0, seed: int = 42):
        self.c = c
        self.seed = seed
        self.labeled_items = 0
        self.labels_hash = ""
        self.fit_seconds = 0.0

    @property
    def settings(self) -> dict:
        return {"C": self.c, "items with labeled passages": self.labeled_items,
                "labels": self.labels_hash}  # fmt: skip

    def fit(
        self,
        texts: Sequence[str],
        paths: Sequence[tuple],
        items: Sequence[str],
        weights: Sequence[float] | None = None,
    ):
        """Fit on labeled passages; ``items`` are their item ids, for the run's settings.

        ``weights``, one per passage, lets some labels count more than others, such as a
        person's correction above a cluster's guess.
        """
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import FeatureUnion

        started = time.perf_counter()
        self.labeled_items = len(set(items))
        digest = hashlib.sha256()
        weights = [1.0] * len(paths) if weights is None else [float(w) for w in weights]
        for row in sorted(zip(items, map(tuple, paths), weights, strict=True)):
            digest.update(repr(row).encode())
        self.labels_hash = digest.hexdigest()[:12]
        self.features = FeatureUnion(
            [
                ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                (
                    "chars",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        min_df=2,
                        sublinear_tf=True,
                        max_features=60_000,
                    ),
                ),
            ]
        )
        matrix = self.features.fit_transform(texts)
        self.models = {}
        for depth, level in enumerate(LEVELS):
            # an "other" passage stops at theme level, but still teaches every level
            keep = [i for i, path in enumerate(paths) if len(path) > depth or path[0] == OTHER]
            y = [paths[i][depth] if len(paths[i]) > depth else OTHER for i in keep]
            if len(set(y)) < 2:
                continue
            model = LogisticRegression(C=self.c, max_iter=3000, random_state=self.seed)
            self.models[level] = model.fit(
                matrix[keep], y, sample_weight=[weights[i] for i in keep]
            )
        self.fit_seconds = time.perf_counter() - started
        return self

    def tag(self, passages: list[dict], taxonomy: Taxonomy) -> list[dict]:
        if not passages:
            return []
        started = time.perf_counter()
        matrix = self.features.transform([p["text"] for p in passages])
        probabilities = {
            level: pd.DataFrame(model.predict_proba(matrix), columns=model.classes_)
            for level, model in self.models.items()
        }
        rows = []
        for i, passage in enumerate(passages):
            path, confidence, parent = [], [], None
            for level in LEVELS:
                if level not in probabilities:
                    break
                found = probabilities[level].iloc[i]
                options = taxonomy.children(level, None if level == "theme" else parent)
                options = [name for name in options if name in found.index]
                if not options:
                    break
                choice = max(options, key=lambda name: found[name])
                path.append(choice)
                confidence.append(float(found[choice]))
                if choice == OTHER:
                    break
                parent = choice
            rows.append(_tag(passage["id"], path, confidence, cost=0.0))
        seconds = (time.perf_counter() - started) / len(passages)
        for row in rows:
            row["seconds"] = seconds
        return rows


class ChatChannel(Channel):
    """A chat model reads one passage and answers with a theme and a subcategory.

    The category follows from the subcategory. An answer that is not a pair from the
    taxonomy is a format failure and gets no path. Chat answers carry no confidence.
    ``hosted=False`` runs the local model, and is skipped when that model is not
    downloaded. ``hosted=True`` runs the endpoint set in the ``DSKIT_LLM_*`` settings,
    and is skipped when they are not set. ``ask`` can stand in for either, in tests.
    """

    def __init__(
        self,
        model_id: str = llm.LOCAL_MODEL,
        *,
        hosted: bool = False,
        max_chars: int = 300,
        max_new_tokens: int = 40,
        max_length: int = 2048,
        device: str = "cpu",
        batch_size: int = 4,
        ask: Callable[[list[str]], list[str]] | None = None,
    ):
        self.hosted = hosted
        self.name = "hosted chat model" if hosted else "local chat model"
        self.model_id = model_id
        self.max_chars = max_chars
        self.max_new_tokens = max_new_tokens
        self.max_length = max_length
        self.device = device
        self.batch_size = batch_size
        self._ask = ask

    @property
    def model(self) -> str:
        if self.hosted:
            found = self._endpoint()
            return found["model"] if found else ""
        return self.model_id

    @property
    def settings(self) -> dict:
        prompt = hashlib.sha256((tagging.PROMPT + ABOUT).encode()).hexdigest()[:8]
        found = {"max chars": self.max_chars, "max new tokens": self.max_new_tokens,
                 "prompt": prompt}  # fmt: skip
        if not self.hosted:
            found["max length"] = self.max_length
        elif self._endpoint():  # the address can be private: keep only its hash
            found["endpoint"] = _hash(self._endpoint()["base_url"])
        return found

    def _endpoint(self) -> dict | None:
        try:
            return llm.endpoint()
        except ValueError:  # an address with no model name
            return None

    def missing(self) -> str | None:
        if self._ask is not None:
            return None
        if self.hosted:
            if self._endpoint() is None:
                return "DSKIT_LLM_BASE_URL and DSKIT_LLM_MODEL are not set"
            return None
        from dskit import nbrun
        from dskit._progress import plain_progress_bars

        plain_progress_bars()  # the cache check imports huggingface_hub, and so tqdm
        if not nbrun.hf_model_cached(self.model_id):
            return f"{self.model_id} is not downloaded"
        return None

    def _answers(self, prompts: list[str]) -> list[str]:
        if self._ask is not None:
            return self._ask(prompts)
        if self.hosted:
            return llm.ask_endpoint(prompts, **llm.endpoint(), max_tokens=self.max_new_tokens)
        if not hasattr(self, "_loaded"):
            from dskit._progress import plain_progress_bars

            plain_progress_bars()  # before transformers imports tqdm
            from transformers.utils import logging as hf_logging

            from dskit.finetune import lora

            hf_logging.disable_progress_bar()  # no loading bar in saved outputs
            self._loaded = lora.load_causal_lm(self.model_id)
        model, tokenizer = self._loaded
        return llm.ask_local(prompts, self.model_id, device=self.device, model=model,
                             tokenizer=tokenizer, max_new_tokens=self.max_new_tokens,
                             max_length=self.max_length)  # fmt: skip

    def tag(self, passages: list[dict], taxonomy: Taxonomy) -> list[dict]:
        flat = taxonomy.flat()
        rows = []
        for start in range(0, len(passages), self.batch_size):
            batch = passages[start : start + self.batch_size]
            prompts = [tagging.build_prompt(p["text"], flat, self.max_chars, about=ABOUT)
                       for p in batch]  # fmt: skip
            started = time.perf_counter()
            answers = self._answers(prompts)
            seconds = (time.perf_counter() - started) / len(batch)
            for passage, answer in zip(batch, answers, strict=True):
                found = tagging.parse_answer(answer, flat)
                if found is None:
                    path = ()
                elif found["subcategory"] == OTHER:
                    path = (OTHER,)
                else:
                    path = taxonomy.path(found["subcategory"])
                cost = None if self.hosted else 0.0  # the endpoint reports no cost
                rows.append(_tag(passage["id"], path, cost=cost, seconds=seconds))
        return rows


def decide_path(text: str, taxonomy: Taxonomy, decide: Callable[..., dict], **found) -> dict:
    """Ask a decisions model for the theme, then a category of it, then a subcategory of that.

    Each question offers only the children of the previous answer. The path stops at
    "other", at a format failure, or at a node with no children. ``cost`` adds up every
    question, and is None when the service did not report one.
    """
    path, confidence, costs, parent = [], [], [], None
    for level in LEVELS:
        options = taxonomy.children(level, parent)
        if not options:
            break
        answer = decide(text, QUESTIONS[level].format(parent=parent), options, **found)
        costs.append(answer["cost"])
        if answer["choice"] is None:
            break
        path.append(answer["choice"])
        confidence.append((answer["probabilities"] or {}).get(answer["choice"]))
        if answer["choice"] == OTHER:
            break
        parent = answer["choice"]
    cost = None if None in costs else float(sum(costs))
    return {"path": path, "confidence": confidence, "cost": cost}


class DecisionsChannel(Channel):
    """A decisions model chooses the path one level at a time, with a probability per level.

    Runs only when ``DSKIT_DECISIONS_API_KEY`` is set; ``decide`` can stand in for the
    service, in tests.
    """

    name = "decisions model"

    def __init__(self, max_chars: int = 300, decide: Callable[..., dict] | None = None):
        self.max_chars = max_chars
        self._decide = decide

    @property
    def model(self) -> str:
        return decisions.describe()

    @property
    def settings(self) -> dict:
        found = decisions.endpoint()  # the address can be private: keep only its hash
        return {"max chars": self.max_chars, **({"endpoint": _hash(found["base_url"])}
                                                if found and not self._decide else {})}  # fmt: skip

    def missing(self) -> str | None:
        if self._decide is None and decisions.endpoint() is None:
            return "DSKIT_DECISIONS_API_KEY is not set"
        return None

    def tag(self, passages: list[dict], taxonomy: Taxonomy) -> list[dict]:
        decide = self._decide or decisions.decide
        found = {} if self._decide else decisions.endpoint()
        rows = []
        for passage in passages:
            started = time.perf_counter()
            text = tagging.excerpt(passage["text"], self.max_chars)
            answer = decide_path(text, taxonomy, decide, **found)
            seconds = time.perf_counter() - started
            rows.append(_tag(passage["id"], answer["path"], answer["confidence"],
                             answer["cost"], seconds))  # fmt: skip
        return rows


def run(
    store_path: str | Path,
    channel: Channel,
    passages: list[dict],
    taxonomy: Taxonomy,
    cleaning_channel: str,
    batch_size: int = 256,
) -> tuple[int, pd.DataFrame, int]:
    """Tag the passages through ``channel`` and keep every tag in the store.

    Return the run id, the run's tags for these passages, and how many were new. A run
    with the same channel and settings resumes: passages it already tagged are skipped,
    and tags are saved after every batch, so a stopped run loses at most one batch.
    """
    run_id, _ = store.start_run(store_path, channel.name, channel.model, taxonomy.version,
                                cleaning_channel, channel.settings)  # fmt: skip
    done = store.tagged(store_path, run_id)
    todo = [p for p in passages if p["id"] not in done]
    for start in range(0, len(todo), batch_size):
        store.add_tags(store_path, run_id, channel.tag(todo[start : start + batch_size], taxonomy))
    store.finish_run(store_path, run_id)
    wanted = {p["id"] for p in passages}
    tags = store.read_tags(store_path, run_id)
    return run_id, tags[tags["target_id"].isin(wanted)].reset_index(drop=True), len(todo)


def _sure(value) -> float:
    """A missing confidence, from a channel that gives none, counts as sure."""
    return 1.0 if value is None or pd.isna(value) else float(value)


def roll_up(
    passages: list[dict],
    tags: pd.DataFrame,
    items: Sequence[str],
    thresholds: dict[str, float],
) -> pd.DataFrame:
    """Return the item tags: one main path per item, plus up to two secondary paths.

    Passages that raise no issue, or got no path, are left out. The others are grouped by
    their path, and a group scores the sum of its theme confidences, so agreeing passages
    add up. The best group is the main path, and the next two whose subcategory
    confidence reaches ``thresholds["second"]`` are secondary paths. Each path keeps its
    category only when its confidence reaches ``thresholds["category"]``, and its
    subcategory only when that reaches ``thresholds["subcategory"]`` too. An item with
    no group gets the path ``("other",)``, unless every one of its passages got no path,
    such as a chat answer in the wrong format: then it gets no path either, which counts
    as wrong. ``certainty``, for a cascade, is the main group's subcategory confidence
    before the cut; for an item tagged "other" it is the highest "other" confidence among
    its passages, 0 when every passage failed, and 1 when it has no passage. ``cost`` and
    ``seconds`` add up the item's passages and sit on the main row only.
    """
    by_passage = {row.target_id: row for row in tags.itertuples(index=False)}
    order = {p["id"]: i for i, p in enumerate(passages)}
    groups: dict[str, dict] = {item: {} for item in items}
    spent: dict[str, list[float]] = {item: [0.0, 0.0, 0] for item in items}
    answered: dict[str, bool] = {}  # an item with tags: did one get a path, if only "other"?
    noise: dict[str, float] = {}  # how sure the channel is that an item raises no issue
    for passage in passages:
        item = passage["document_id"]
        row = by_passage.get(passage["id"])
        if item not in groups or row is None:
            continue
        spent[item][0] += row.cost if row.cost is not None and not pd.isna(row.cost) else 0.0
        spent[item][1] += row.seconds or 0.0
        if row.cost is None or pd.isna(row.cost):
            spent[item][2] = 1  # some cost was not reported
        answered[item] = answered.get(item, False) or isinstance(row.theme, str)
        if row.theme == OTHER:
            noise[item] = max(noise.get(item, 0.0), _sure(row.confidence_theme))
        if not isinstance(row.theme, str) or row.theme == OTHER:
            continue
        path = tuple(v for v in (row.theme, row.category, row.subcategory) if isinstance(v, str))
        group = groups[item].setdefault(path, {"score": 0.0, "first": order[passage["id"]],
                                               "confidence": [0.0, 0.0, 0.0]})  # fmt: skip
        group["score"] += _sure(row.confidence_theme)
        for depth, value in enumerate(
            (row.confidence_theme, row.confidence_category, row.confidence_subcategory)
        ):
            if depth < len(path):
                group["confidence"][depth] = max(group["confidence"][depth], _sure(value))
    out = []
    for item in items:
        ranked = sorted(
            groups[item].items(), key=lambda pair: (-pair[1]["score"], pair[1]["first"])
        )
        deepest = [group["confidence"][len(path) - 1] for path, group in ranked]
        chosen = ranked[:1] + [
            pair for pair, sure in zip(ranked[1:], deepest[1:], strict=True)
            if sure >= thresholds["second"]
        ][:2]  # fmt: skip
        if not chosen:
            failed = answered.get(item) is False
            sure = 0.0 if failed else noise.get(item, 1.0)  # an item with no passage: 1.0
            out.append(_item_row(item, 0, () if failed else (OTHER,), [sure], sure))
        seen = set()
        for path, group in chosen:
            conf = group["confidence"]
            cut = list(path[:1])
            if len(path) > 1 and conf[1] >= thresholds["category"]:
                cut.append(path[1])
                if len(path) > 2 and conf[2] >= thresholds["subcategory"]:
                    cut.append(path[2])
            if tuple(cut) in seen:  # two paths cut to the same one count once
                continue
            certainty = conf[len(path) - 1] if not seen else None
            out.append(_item_row(item, len(seen), cut, conf, certainty))
            seen.add(tuple(cut))
    table = pd.DataFrame(out)
    costs = pd.DataFrame(
        [
            {"target_id": item, "cost": None if missing else total, "seconds": seconds}
            for item, (total, seconds, missing) in spent.items()
        ]
    )
    table = table.merge(costs, on="target_id", how="left")
    table.loc[table["rank"] > 0, ["cost", "seconds"]] = None
    return table


def _item_row(item: str, rank: int, path, confidence, certainty) -> dict:
    path = list(path)
    return {
        "target_id": item,
        "rank": rank,
        **dict(zip(LEVELS, [*path, None, None, None][:3], strict=True)),
        **{
            f"confidence_{level}": confidence[depth] if depth < len(path) else None
            for depth, level in enumerate(LEVELS)
        },
        "certainty": certainty,
    }


def save_roll_up(
    store_path: str | Path,
    passage_run: int,
    item_tags: pd.DataFrame,
    thresholds: dict[str, float],
    taxonomy: Taxonomy,
    cleaning_channel: str,
) -> int:
    """Keep the item tags as a run of their own, tied to the passage run and thresholds."""
    found = store.query(store_path, "SELECT channel, model FROM runs WHERE id = ?", (passage_run,))
    items = hashlib.sha256("\n".join(sorted(item_tags["target_id"].unique())).encode())
    settings = {"passage run": int(passage_run), "items": items.hexdigest()[:12], **thresholds}
    run_id, _ = store.start_run(store_path, f"{found['channel'][0]}, rolled up",
                                found["model"][0], taxonomy.version, cleaning_channel,
                                settings)  # fmt: skip
    rows = item_tags.assign(target="item").replace({np.nan: None}).to_dict("records")
    store.add_tags(store_path, run_id, rows)
    store.finish_run(store_path, run_id)
    return run_id


def cascade(cheap: pd.DataFrame, costly: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Return item tags where items whose cheap ``certainty`` is under ``threshold`` take
    the costly channel's tags instead, with an ``escalated`` column.

    Only items the costly channel tagged can be escalated. Any two channels' roll-ups
    work, so the same code can escalate to a keyed channel when one is set.
    """
    main = cheap[cheap["rank"] == 0].set_index("target_id")
    unsure = main["certainty"].fillna(1.0) < threshold
    move = set(main.index[unsure]) & set(costly["target_id"])
    kept = cheap[~cheap["target_id"].isin(move)].assign(escalated=False)
    sent = costly[costly["target_id"].isin(move)].assign(escalated=True)
    return pd.concat([kept, sent], ignore_index=True).sort_values(["target_id", "rank"])
