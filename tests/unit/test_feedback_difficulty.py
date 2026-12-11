"""A guard: the invented feedback must stay hard enough that simple methods are imperfect.

If a change to the generator made the text regular again, a later comparison between
cheap and costly tagging channels would say nothing. At a small size, the cue-rule
baseline and a plain TF-IDF model on the true subcategory must both land well below
perfect and well above chance. The bounds are wide on purpose: this checks the kind of
data, not a target score.
"""

import pytest

from dskit.feedback import clean, readers, score, signal, synth

N_ITEMS = 1500


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    made = synth.generate(tmp_path_factory.mktemp("world"), N_ITEMS, seed=42)
    documents, segments = readers.read_all(made["exports"])
    return documents, segments, score.read_truth(made["truth"])


def test_cue_rules_are_useful_but_imperfect(world):
    documents, segments, truth = world
    found = clean.passages(documents, segments, "layout rules")
    true = score.labels(found, truth)
    every = {doc["id"] for doc in documents}
    sources = {doc["id"]: doc["source_type"] for doc in documents}
    marks = {"cue rules": signal.rule_scores([p["text"] for p in found])}
    row = score.marking(found, true, marks, every, sources).loc[("all", "cue rules")]
    chance = true.mean()  # the precision of marking every passage
    assert chance + 0.1 < row["precision"] < 0.97
    assert 0.4 < row["recall"] < 0.9


def test_a_plain_tfidf_model_cannot_name_every_subcategory(world):
    documents, segments, truth = world
    found = clean.passages(documents, segments, "rules")
    labeled = score.train_documents(documents, share=0.5, seed=42)
    result = score.subcategory_baseline(documents, found, truth, labeled)
    assert result["chance (most common subcategory)"] + 0.15 < result["subcategory accuracy"]
    assert result["subcategory accuracy"] < 0.92
    # vague items exist, true only at theme or category level
    depths = [label["depth"] for label in truth.values() if label["path"]]
    assert 0.03 < sum(depth < 3 for depth in depths) / len(depths) < 0.3
